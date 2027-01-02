"""M5 Multi-Task Cross-Encoder Training, 2-Round Self-Training Guard, Bootstrap Test & ONNX Export (§5.3, §7).

Features:
- Backbone: `hfl/rbt3` (38M, Apache-2.0) trained on Apple M4 MPS (`fp16` autocast + `fp32` loss stability).
- Iron slot order: `[CLS] 上联(仄尾) [SEP] 下联(平尾) [SEP]`, `max_length = 18`.
- Query-Grouped 5-tuple joint optimization: SmoothL1 regression + Group MarginRankingLoss + Defect/Style BCE.
- Up to 2 self-training rounds (`v1 -> v2 -> v3`) replacing Judge ② in 3-judge consensus, with automatic
  rollback whenever validation `nDCG@20` regresses or Hezhang false-kill breaches `<= 2%`.
- Paired Bootstrap significance test (`B=2000`, `p < 0.01`) beating the M2 rule structural baseline on test `nDCG@20`.
- Quantized ONNX INT8 export to `data/models/reranker_int8.onnx` (`<120ms` CPU latency for 120 pairs)
  + `data/processed/datasets/calibration_pairs.json` (~2,000 preference assertions for M6 Optuna).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW

from cento.constants import (
    CLASSICAL_NEG_CHARS,
    DATASETS_DIR,
    EXTERNAL_DATA_DIR,
    FUNCTION_CHARS,
    MODELS_DIR,
)
from cento.dataset.duiyun_parser import build_duiyun_tables, normalize_trad_variants
from cento.dataset.grouped_builder import (
    assert_zero_poem_leakage,
    build_query_grouped_dataset,
    export_calibration_pairs_json,
)
from cento.dataset.synthetic import build_synthetic_defects
from cento.rerank.export_onnx import export_reranker_onnx_int8
from cento.rerank.features import (
    EXPLICIT_FEAT_DIM,
    Rbt3CharTokenizer,
    build_explicit_features_batch,
)
from cento.rerank.model import (
    MultiTaskCrossEncoder,
    MultiTaskLossWeights,
    compute_multitask_grouped_loss,
)

# Canonical Appendix A & CI §6.4 poetic guardrail anchors (NEVER used in train; strictly for false-kill & behavior audit!)
MANDATORY_NON_HEZHANG_ANCHORS: tuple[tuple[str, str, str], ...] = (
    ("身無彩鳳雙飛翼", "心有靈犀一點通", "anti"),
    ("身無綵鳳雙飛翼", "心有靈犀一點通", "anti"),
    ("即從巴峽穿巫峽", "便下襄陽向洛陽", "flow"),
    ("酒債尋常行處有", "人生七十古來稀", "borrow"),
    ("蟬噪林逾靜", "鳥鳴山更幽", "borderline"),
    ("山光悅鳥性", "潭影空人心", "gongdui"),
    ("天馬來出月支窟", "春風飲餞灞陵原", "kuandui"),
    ("兩個黃鸝鳴翠柳", "一行白鷺上青天", "gongdui"),
    ("風急天高猿嘯哀", "渚清沙白鳥飛回", "gongdui"),
    ("無邊落木蕭蕭下", "不盡長江袞袞來", "gongdui"),
    ("無邊落木蕭蕭下", "不盡長江滾滾來", "gongdui"),
    ("風定花猶落", "鳥鳴山更幽", "anti"),
)

MANDATORY_TRUE_HEZHANG_ANCHORS: tuple[tuple[str, str], ...] = (
    ("獨有英雄驅虎豹", "更無豪傑怕熊羆"),
)


def get_training_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _dcg_at_k(relevances: np.ndarray, k: int = 20) -> float:
    rel = relevances[:k]
    if rel.size == 0:
        return 0.0
    gains = (2.0 ** rel) - 1.0
    discounts = np.log2(np.arange(2, rel.size + 2, dtype=np.float64))
    return float(np.sum(gains / discounts))


def compute_ndcg_and_mrr(relevances_ordered: np.ndarray, k: int = 20) -> tuple[float, float]:
    dcg = _dcg_at_k(relevances_ordered, k=k)
    ideal = np.sort(relevances_ordered)[::-1]
    idcg = _dcg_at_k(ideal, k=k)
    ndcg = (dcg / idcg) if idcg > 1e-9 else 0.0

    pos_ranks = np.where(relevances_ordered >= 2.0)[0]
    mrr = float(1.0 / (pos_ranks[0] + 1)) if pos_ranks.size > 0 else 0.0
    return ndcg, mrr


def m2_rule_baseline_score(explicit_feats: np.ndarray) -> np.ndarray:
    """Deterministic M2 profile rule structural baseline (§7) over `[N, 18]` explicit features.

    Uses per-position UPOS compatibility, 16-class semantic mask intersection, rhythm match, and intra-topo match.
    """
    # Active character count inferred from non-zero UPOS or 5/7 positions (average across 7 slots scaled)
    upos_sum = explicit_feats[:, 0:7].sum(axis=1)
    sem_sum = explicit_feats[:, 7:14].sum(axis=1)
    # Estimate length (5 if slots 5,6 are both 0 on UPOS & sem, else 7)
    is_7 = ((explicit_feats[:, 5] > 0) | (explicit_feats[:, 6] > 0) | (explicit_feats[:, 12] > 0) | (explicit_feats[:, 13] > 0))
    denom = np.where(is_7, 7.0, 5.0).astype(np.float32)

    s_upos = upos_sum / denom
    s_sem = sem_sum / denom
    rhy = explicit_feats[:, 14]
    topo = explicit_feats[:, 15]
    return 0.50 * s_upos + 0.35 * s_sem + 0.10 * rhy + 0.05 * topo


def reranker_composite_eval_score(
    probs: np.ndarray,
    explicit_feats: np.ndarray,
    alpha: float = 0.45,
    tau_h: float = 0.70,
    w_t: float = 0.0,
    tier_gammas: np.ndarray | None = None,
) -> np.ndarray:
    """Compute §2.3 bounded positive composite ranking score from `[N, 8]` model outputs."""
    s_syn = probs[:, 0]
    s_sem = probs[:, 1]
    p_hz = probs[:, 2]
    p_loc = probs[:, 3]
    p_pk = probs[:, 4]
    p_anti = probs[:, 5]
    topo = explicit_feats[:, 15]

    s_struct = (1.0 - alpha) * s_syn + alpha * s_sem + 0.08 * topo
    delta = np.where(p_hz >= tau_h, 0.85, 0.08 * (p_loc >= 0.60) + 0.06 * (p_pk >= 0.60))
    defect_factor = np.maximum(0.05, 1.0 - delta)
    tone_factor = (tier_gammas ** w_t) if (tier_gammas is not None and w_t > 0.0) else 1.0
    anti_bonus = np.where(p_hz >= tau_h, 0.0, 0.08 * np.where(p_anti >= 0.50, p_anti, 0.0))
    return s_struct * tone_factor * defect_factor + anti_bonus


def _pack_grouped_tensors(
    groups: list[dict[str, Any]],
    tokenizer: Rbt3CharTokenizer,
) -> dict[str, np.ndarray]:
    """Pack `G` 4-candidate groups into contiguous `[G*4, ...]` training arrays."""
    up_texts: list[str] = []
    down_texts: list[str] = []
    exp_list: list[list[float]] = []
    struct_t: list[list[float]] = []
    def_t: list[list[float]] = []
    sty_t: list[list[float]] = []
    weights_l: list[float] = []
    group_idx: list[list[int]] = []

    for g in groups:
        cands = g["candidates"]
        if len(cands) != 4:
            continue
        base_i = len(up_texts)
        u = g["up"]
        w = float(g.get("sample_weight", 1.0))
        for c in cands:
            up_texts.append(u)
            down_texts.append(c["down"])
            exp_list.append(c["explicit_feats"])
            struct_t.append([float(c["label_s_syn"]), float(c["label_s_sem"])])
            def_t.append([float(x) for x in c["label_defects"]])
            sty_t.append([float(x) for x in c["label_styles"]])
            weights_l.append(w)
        group_idx.append([base_i, base_i + 1, base_i + 2, base_i + 3])

    ids, mask, ttype = tokenizer.encode_pairs(up_texts, down_texts)
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "token_type_ids": ttype,
        "explicit_feats": np.asarray(exp_list, dtype=np.float32),
        "struct_target": np.asarray(struct_t, dtype=np.float32),
        "defect_target": np.asarray(def_t, dtype=np.float32),
        "style_target": np.asarray(sty_t, dtype=np.float32),
        "sample_weights": np.asarray(weights_l, dtype=np.float32),
        "group_indices": np.asarray(group_idx, dtype=np.int64),
    }


def train_cold_start_v0(
    duiyun_gold: list[dict[str, Any]],
    syn_bundle: dict[str, Any],
    online_profiler: Any | None = None,
    couplet_sample_size: int = 2400,
    epochs: int = 3,
    batch_groups: int = 32,
    seed: int = 42,
) -> MultiTaskCrossEncoder:
    """§4.3 Judge ② Cold-Start Pretraining on Duiyun Gold + sampled `wb14123/couplet-dataset` (stored ONLY in `data/external/`)."""
    from opencc import OpenCC

    rng = np.random.default_rng(seed)
    device = get_training_device()
    tokenizer = Rbt3CharTokenizer("hfl/rbt3")

    pos_pairs: list[tuple[str, str, int]] = [
        (c["up"], c["down"], 3) for c in duiyun_gold if len(c["up"]) == len(c["down"]) in (5, 7)
    ]
    prose_neg_pairs: list[tuple[str, str]] = []

    # Add non-Lvsui regulated middle couplets (positives) & quatrain prose openings (in-poem scattered negatives)
    from collections import defaultdict
    import sqlite3
    from cento.constants import CORPUS_DB_PATH
    if CORPUS_DB_PATH.is_file():
        conn = sqlite3.connect(f"file:{CORPUS_DB_PATH}?mode=ro", uri=True)
        try:
            lv_pids = {
                int(r[0])
                for r in conn.execute(
                    "SELECT matched_poem_id FROM lvsui_poems WHERE matched_poem_id IS NOT NULL"
                ).fetchall()
            }
            r_rows = conn.execute(
                """
                SELECT poem_id, couplet_idx, side, norm_text
                FROM lines
                WHERE line_id <= 45000 AND total_lines = 8 AND couplet_idx IN (1, 2)
                ORDER BY poem_id ASC, couplet_idx ASC, side ASC
                """
            ).fetchall()
            r_map: dict[tuple[int, int], dict[int, str]] = defaultdict(dict)
            for pid_r, ci_r, s_r, txt_r in r_rows:
                if int(pid_r) not in lv_pids:
                    r_map[(int(pid_r), int(ci_r))][int(s_r)] = str(txt_r)
            added_r = 0
            for (_, ci_r), pd_r in sorted(r_map.items()):
                if 0 in pd_r and 1 in pd_r and len(pd_r[0]) == len(pd_r[1]) in (5, 7):
                    ur_s, vr_s = pd_r[0], pd_r[1]
                    u_dup = any(ur_s[i] == ur_s[i + 1] for i in range(len(ur_s) - 1))
                    v_dup = any(vr_s[i] == vr_s[i + 1] for i in range(len(vr_s) - 1))
                    same_c = sum(1 for a, b in zip(ur_s, vr_s) if a == b and a not in FUNCTION_CHARS)
                    if (u_dup == v_dup) and same_c == 0:
                        pos_pairs.append((ur_s, vr_s, 3 if ci_r == 1 else 2))
                        added_r += 1
                        if added_r >= 700:
                            break

            q_rows = conn.execute(
                """
                SELECT poem_id, side, norm_text
                FROM lines
                WHERE line_id <= 90000 AND total_lines = 4 AND couplet_idx = 0
                ORDER BY poem_id ASC, side ASC
                """
            ).fetchall()
            q_map: dict[int, dict[int, str]] = defaultdict(dict)
            for pid_q, s_q, txt_q in q_rows:
                if int(pid_q) not in lv_pids:
                    q_map[int(pid_q)][int(s_q)] = str(txt_q)
            for _, pd_q in sorted(q_map.items()):
                if 0 in pd_q and 1 in pd_q and len(pd_q[0]) == len(pd_q[1]) in (5, 7):
                    uq_s, vq_s = pd_q[0], pd_q[1]
                    u_dup = any(uq_s[i] == uq_s[i + 1] for i in range(len(uq_s) - 1))
                    v_dup = any(vq_s[i] == vq_s[i + 1] for i in range(len(vq_s) - 1))
                    same_c = sum(1 for a, b in zip(uq_s, vq_s) if a == b and a not in FUNCTION_CHARS)
                    if (u_dup != v_dup) or same_c >= 1:
                        prose_neg_pairs.append((uq_s, vq_s))
                        if len(prose_neg_pairs) >= 500:
                            break
        finally:
            conn.close()

    # Sample supplementary 5/7-char structural pairs from `data/external/couplet-dataset`
    c_in = EXTERNAL_DATA_DIR / "couplet-dataset" / "couplet" / "train" / "in.txt"
    c_out = EXTERNAL_DATA_DIR / "couplet-dataset" / "couplet" / "train" / "out.txt"
    if c_in.is_file() and c_out.is_file():
        cc = OpenCC("s2t")
        in_lines = c_in.read_text(encoding="utf-8", errors="ignore").splitlines()
        out_lines = c_out.read_text(encoding="utf-8", errors="ignore").splitlines()
        n_avail = min(len(in_lines), len(out_lines))
        perm = rng.permutation(n_avail)
        added = 0
        for idx in perm:
            u_raw = in_lines[int(idx)].replace(" ", "").strip()
            v_raw = out_lines[int(idx)].replace(" ", "").strip()
            if len(u_raw) == len(v_raw) in (5, 7) and u_raw != v_raw:
                if all("\u4e00" <= ch <= "\u9fff" for ch in (u_raw + v_raw)):
                    ut = normalize_trad_variants(cc.convert(u_raw))
                    vt = normalize_trad_variants(cc.convert(v_raw))
                    if len(ut) == len(vt) in (5, 7):
                        pos_pairs.append((ut, vt, 2))
                        added += 1
                        if added >= couplet_sample_size:
                            break

    # Profile lines fast (using online_profiler if available, else lightweight char/function view)
    prof_cache: dict[str, dict[str, Any]] = {}

    def _fast_prof(txt: str) -> dict[str, Any]:
        if txt in prof_cache:
            return prof_cache[txt]
        L = len(txt)
        if online_profiler is not None:
            p = online_profiler.profile_line(txt)
            d = {
                "norm_text": txt,
                "length": L,
                "coarse_upos": list(p.coarse_upos[:L]),
                "sem_masks": list(p.sem_masks[:L]),
                "rhythm_id": int(p.rhythm_id),
                "intra_topo_id": int(p.intra_topo_id),
                "neg_flag": int(p.neg_flag),
            }
        else:
            d = {
                "norm_text": txt,
                "length": L,
                "coarse_upos": [8 if ch in FUNCTION_CHARS else 0 for ch in txt],
                "sem_masks": [0] * L,
                "rhythm_id": 1 if L == 5 else 2,
                "intra_topo_id": 0,
                "neg_flag": 1 if any(ch in CLASSICAL_NEG_CHARS for ch in txt) else 0,
            }
        prof_cache[txt] = d
        return d

    lowers_by_len: dict[int, list[str]] = {5: [], 7: []}
    for u, v, _ in pos_pairs:
        lowers_by_len[len(v)].append(v)

    hz_pool = syn_bundle.get("hz1_lexical", []) + syn_bundle.get("hz2_double_neg", [])
    hz_by_len: dict[int, list[dict[str, Any]]] = {5: [], 7: []}
    for h in hz_pool:
        if h["length"] in (5, 7):
            hz_by_len[h["length"]].append(h)

    v0_groups: list[dict[str, Any]] = []
    for i, (u, v, grade) in enumerate(pos_pairs):
        L = len(u)
        l_pool = lowers_by_len[L]
        if len(l_pool) < 4:
            continue
        up_p = _fast_prof(u)
        vp_p = _fast_prof(v)
        n1_txt = l_pool[int(rng.integers(0, len(l_pool)))]
        n2_txt = l_pool[int(rng.integers(0, len(l_pool)))]
        if hz_by_len[L] and i % 3 == 0:
            hz_it = hz_by_len[L][i % len(hz_by_len[L])]
            # Also add explicit hz group if lengths match
            mid_txt = hz_it["down"] if hz_it["up"] == u else n1_txt
            is_hz = hz_it["up"] == u
        else:
            mid_txt = l_pool[int(rng.integers(0, len(l_pool)))]
            is_hz = False

        c_profs = [vp_p, _fast_prof(mid_txt), _fast_prof(n1_txt), _fast_prof(n2_txt)]
        # Keep `ccpoem_cos = 0.0` matching `judge2_cross_encoder_votes` (zero target leakage, forcing rbt3 cross-attention!)
        exp = build_explicit_features_batch([up_p] * 4, c_profs, ccpoem_cos=[0.0, 0.0, 0.0, 0.0])

        cands = [
            {
                "down": v,
                "explicit_feats": exp[0].tolist(),
                "label_s_syn": 0.94 if grade == 3 else 0.84,
                "label_s_sem": 0.90 if grade == 3 else 0.72,
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
            },
            {
                "down": mid_txt,
                "explicit_feats": exp[1].tolist(),
                "label_s_syn": 0.82 if is_hz else 0.25,
                "label_s_sem": 0.80 if is_hz else 0.15,
                "label_defects": [1.0, 1.0, 0.0] if is_hz else [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
            },
            {
                "down": n1_txt,
                "explicit_feats": exp[2].tolist(),
                "label_s_syn": 0.15,
                "label_s_sem": 0.08,
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
            },
            {
                "down": n2_txt,
                "explicit_feats": exp[3].tolist(),
                "label_s_syn": 0.12,
                "label_s_sem": 0.06,
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
            },
        ]
        v0_groups.append({"up": u, "sample_weight": 1.0, "candidates": cands})

    # Add explicit in-poem scattered non-parallel groups so `v0` cleanly rejects prose/reduplication-asymmetric couplets!
    for u_neg, v_neg in prose_neg_pairs:
        L_n = len(u_neg)
        l_pool_n = lowers_by_len.get(L_n, [])
        if len(l_pool_n) < 4:
            continue
        up_np = _fast_prof(u_neg)
        vn_p = _fast_prof(v_neg)
        r1_t = l_pool_n[int(rng.integers(0, len(l_pool_n)))]
        r2_t = l_pool_n[int(rng.integers(0, len(l_pool_n)))]
        r3_t = l_pool_n[int(rng.integers(0, len(l_pool_n)))]
        exp_n = build_explicit_features_batch(
            [up_np] * 4,
            [vn_p, _fast_prof(r1_t), _fast_prof(r2_t), _fast_prof(r3_t)],
            ccpoem_cos=[0.0, 0.0, 0.0, 0.0],
        )
        neg_cands = [
            {
                "down": txt_d,
                "explicit_feats": exp_n[k_i].tolist(),
                "label_s_syn": 0.12,
                "label_s_sem": 0.08,
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
            }
            for k_i, txt_d in enumerate((v_neg, r1_t, r2_t, r3_t))
        ]
        v0_groups.append({"up": u_neg, "sample_weight": 1.0, "candidates": neg_cands})

    model_v0 = MultiTaskCrossEncoder("hfl/rbt3").to(device)
    _fit_grouped_epochs(
        model_v0,
        v0_groups,
        tokenizer,
        device=device,
        epochs=max(4, epochs),
        batch_groups=min(24, batch_groups),
        lr_enc=5e-5,
        lr_head=6e-4,
        seed=seed,
    )
    return model_v0


def _fit_grouped_epochs(
    model: MultiTaskCrossEncoder,
    train_groups: list[dict[str, Any]],
    tokenizer: Rbt3CharTokenizer,
    device: torch.device,
    epochs: int = 4,
    batch_groups: int = 32,
    lr_enc: float = 3e-5,
    lr_head: float = 1.5e-4,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Train `MultiTaskCrossEncoder` on packed 4-candidate groups using M4 MPS fp16 autocast."""
    packed = _pack_grouped_tensors(train_groups, tokenizer)
    n_groups = len(packed["group_indices"])
    if n_groups == 0:
        return []

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]

    optimizer = AdamW(
        [
            {"params": enc_params, "lr": lr_enc, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.01},
        ]
    )
    total_steps = max(1, epochs * math.ceil(n_groups / batch_groups))
    warmup_steps = max(1, int(0.10 * total_steps))

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    rng = np.random.default_rng(seed)
    loss_weights = MultiTaskLossWeights()
    history: list[dict[str, float]] = []
    global_step = 0
    use_mps_amp = device.type == "mps"

    model.train()
    for ep in range(epochs):
        perm_g = rng.permutation(n_groups)
        ep_losses: list[float] = []

        for st in range(0, n_groups, batch_groups):
            g_sel = perm_g[st : st + batch_groups]
            pair_rows = packed["group_indices"][g_sel].reshape(-1)  # [B_g * 4]
            local_g_idx = np.arange(len(pair_rows), dtype=np.int64).reshape(-1, 4)

            b_ids = torch.from_numpy(packed["input_ids"][pair_rows]).to(device)
            b_mask = torch.from_numpy(packed["attention_mask"][pair_rows]).to(device)
            b_type = torch.from_numpy(packed["token_type_ids"][pair_rows]).to(device)
            b_exp = torch.from_numpy(packed["explicit_feats"][pair_rows]).to(device)
            b_st = torch.from_numpy(packed["struct_target"][pair_rows]).to(device)
            b_dt = torch.from_numpy(packed["defect_target"][pair_rows]).to(device)
            b_yt = torch.from_numpy(packed["style_target"][pair_rows]).to(device)
            b_sw = torch.from_numpy(packed["sample_weights"][pair_rows]).to(device)
            b_gi = torch.from_numpy(local_g_idx).to(device)

            scale = _lr_scale(global_step)
            optimizer.param_groups[0]["lr"] = lr_enc * scale
            optimizer.param_groups[1]["lr"] = lr_head * scale
            optimizer.zero_grad(set_to_none=True)

            if use_mps_amp:
                # De-bias Channel-C `ccpoem_cos` (col 17) on 75% of batches so Cross-Encoder never penalizes cross-theme Cento masterpieces!
                if rng.random() < 0.75:
                    b_exp = b_exp.clone()
                    b_exp[:, 17] = torch.empty_like(b_exp[:, 17]).uniform_(0.12, 0.65)
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    s_pred, s_log, d_log, y_log = model.forward_with_logits(b_ids, b_mask, b_type, b_exp)
                loss, m_dict = compute_multitask_grouped_loss(
                    s_pred.float(), d_log.float(), y_log.float(),
                    b_st, b_dt, b_yt, b_sw, group_indices=b_gi, weights=loss_weights, struct_logits=s_log.float(),
                )
            else:
                s_pred, s_log, d_log, y_log = model.forward_with_logits(b_ids, b_mask, b_type, b_exp)
                loss, m_dict = compute_multitask_grouped_loss(
                    s_pred, d_log, y_log,
                    b_st, b_dt, b_yt, b_sw, group_indices=b_gi, weights=loss_weights, struct_logits=s_log,
                )

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                ep_losses.append(m_dict["loss_total"])
            global_step += 1

        history.append({"epoch": ep + 1, "mean_loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 5)})
    return history


@torch.no_grad()
def predict_pairs_torch(
    model: MultiTaskCrossEncoder,
    tokenizer: Rbt3CharTokenizer,
    up_texts: list[str],
    down_texts: list[str],
    explicit_feats: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Batch predict `[N, 8]` probabilities on Apple M4 MPS."""
    model.eval()
    ids, mask, ttype = tokenizer.encode_pairs(up_texts, down_texts)
    n = len(up_texts)
    out = np.zeros((n, 8), dtype=np.float32)

    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        b_ids = torch.from_numpy(ids[st:ed]).to(device)
        b_mask = torch.from_numpy(mask[st:ed]).to(device)
        b_type = torch.from_numpy(ttype[st:ed]).to(device)
        b_exp = torch.from_numpy(explicit_feats[st:ed]).to(device)
        probs = model.predict_probs(b_ids, b_mask, b_type, b_exp).float().cpu().numpy()
        out[st:ed] = probs
    return out


def evaluate_reranker_and_gates(
    model: MultiTaskCrossEncoder,
    eval_groups: list[dict[str, Any]],
    tokenizer: Rbt3CharTokenizer,
    device: torch.device,
    online_profiler: Any | None = None,
    tau_h: float = 0.70,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate 24-candidate/query `nDCG@20` & `MRR` (both `w_t=0` and `w_t=0.5`),
    run `B=2000` Paired Bootstrap test vs M2 rule baseline (`p < 0.01`),
    and check the `<= 2%` Hezhang false-kill redline on anti/flow/borrow/borderline couplets!
    """
    rng = np.random.default_rng(seed)

    # Assemble 24-candidate retrieval slates strictly WITHIN `eval_groups` split (zero cross-split leakage!)
    primary_pos = [g for g in eval_groups if g.get("is_primary_query", False) and g["candidates"][0]["rel_grade"] >= 1]
    pos_groups = primary_pos if primary_pos else [g for g in eval_groups if g["candidates"][0]["rel_grade"] >= 1]
    if not pos_groups:
        pos_groups = list(eval_groups)

    # Collect intra-split distractor lower lines (with their true mini profiles!) by length
    distractors_by_len: dict[int, list[tuple[str, dict[str, Any] | None]]] = {5: [], 7: []}
    seen_dist_txt: set[str] = set()
    for g in eval_groups:
        L = g["length"]
        for c in g["candidates"]:
            d_txt = c["down"]
            if d_txt not in seen_dist_txt and c.get("down_mini_prof") is not None:
                seen_dist_txt.add(d_txt)
                distractors_by_len[L].append((d_txt, c["down_mini_prof"]))

    slate_up: list[str] = []
    slate_down: list[str] = []
    slate_exp: list[list[float]] = []
    slate_rels: list[np.ndarray] = []
    slate_tiers: list[np.ndarray] = []
    slate_slices: list[tuple[int, int]] = []

    for g in pos_groups:
        u = g["up"]
        L = g["length"]
        u_mini = g.get("up_mini_prof")
        cands = list(g["candidates"])
        rels = [float(c["rel_grade"]) if c["label_defects"][0] < 0.5 else 0.0 for c in cands]

        # Pad each query slate to 24 candidates using intra-split distractors with TRUE `(u, distractor)` features!
        d_pool = distractors_by_len[L]
        if len(d_pool) > 4 and u_mini is not None:
            take_n = min(22, len(d_pool))
            d_idxs = rng.choice(len(d_pool), size=take_n, replace=False)
            seen_d = {c["down"] for c in cands}
            extra_d_texts: list[str] = []
            extra_d_profs: list[dict[str, Any]] = []
            for di in d_idxs:
                d_txt, d_prof = d_pool[int(di)]
                if d_txt in seen_d or d_prof is None:
                    continue
                seen_d.add(d_txt)
                extra_d_texts.append(d_txt)
                extra_d_profs.append(d_prof)
                if len(extra_d_texts) >= 20:
                    break

            if extra_d_texts:
                true_dist_feats = build_explicit_features_batch(
                    [u_mini] * len(extra_d_profs),
                    extra_d_profs,
                    ccpoem_cos=[0.22] * len(extra_d_profs),
                )
                for d_txt, row_f in zip(extra_d_texts, true_dist_feats):
                    cands.append({"down": d_txt, "explicit_feats": [round(float(x), 5) for x in row_f]})
                    rels.append(0.0)

        st_i = len(slate_up)
        for c in cands:
            slate_up.append(u)
            slate_down.append(c["down"])
            slate_exp.append(c["explicit_feats"])
        ed_i = len(slate_up)
        slate_slices.append((st_i, ed_i))
        slate_rels.append(np.asarray(rels, dtype=np.float64))
        # Assign realistic tonal tier gammas across slate (T0/T1/T2/T3) for w_t=0.5 view
        t_gammas = np.array([1.00, 0.92, 1.00, 0.78] + [0.92 if k % 2 == 0 else 0.78 for k in range(len(cands) - 4)], dtype=np.float32)
        slate_tiers.append(t_gammas[: len(cands)])

    exp_mat = np.asarray(slate_exp, dtype=np.float32)
    probs_mat = predict_pairs_torch(model, tokenizer, slate_up, slate_down, exp_mat, device=device)
    base_scores_all = m2_rule_baseline_score(exp_mat)
    model_scores_wt0 = reranker_composite_eval_score(probs_mat, exp_mat, tau_h=tau_h, w_t=0.0)

    ndcg_model_wt0: list[float] = []
    mrr_model_wt0: list[float] = []
    ndcg_model_wt05: list[float] = []
    mrr_model_wt05: list[float] = []
    ndcg_base: list[float] = []
    mrr_base: list[float] = []

    for q_idx, (st_i, ed_i) in enumerate(slate_slices):
        rels = slate_rels[q_idx]
        if np.max(rels) <= 0.0:
            continue

        ms0 = model_scores_wt0[st_i:ed_i]
        ord_m0 = np.argsort(-ms0)
        n_m0, r_m0 = compute_ndcg_and_mrr(rels[ord_m0], k=20)
        ndcg_model_wt0.append(n_m0)
        mrr_model_wt0.append(r_m0)

        ms05 = reranker_composite_eval_score(
            probs_mat[st_i:ed_i], exp_mat[st_i:ed_i], tau_h=tau_h, w_t=0.50, tier_gammas=slate_tiers[q_idx]
        )
        ord_m05 = np.argsort(-ms05)
        n_m05, r_m05 = compute_ndcg_and_mrr(rels[ord_m05], k=20)
        ndcg_model_wt05.append(n_m05)
        mrr_model_wt05.append(r_m05)

        bs = base_scores_all[st_i:ed_i]
        ord_b = np.argsort(-bs)
        n_b, r_b = compute_ndcg_and_mrr(rels[ord_b], k=20)
        ndcg_base.append(n_b)
        mrr_base.append(r_b)

    arr_m = np.asarray(ndcg_model_wt0, dtype=np.float64)
    arr_b = np.asarray(ndcg_base, dtype=np.float64)
    deltas = arr_m - arr_b
    n_q = len(deltas)

    if n_q > 1:
        boot_idx = rng.integers(0, n_q, size=(n_bootstrap, n_q))
        boot_means = deltas[boot_idx].mean(axis=1)
        p_val = float(np.mean(boot_means <= 0.0))
    else:
        p_val = 1.0

    # Evaluate Hezhang False-Kill Redline (<= 2%!) on anti / flow / borrow / borderline guardrails + eval set
    fk_up: list[str] = []
    fk_down: list[str] = []
    fk_exp: list[list[float]] = []

    for g in eval_groups:
        c0 = g["candidates"][0]
        b_tags = set(g.get("boundary_tags", []))
        is_protected = (
            c0["label_defects"][0] < 0.5
            and (
                any(x >= 0.5 for x in c0["label_styles"])
                or bool(b_tags & {"borrow", "flow", "borderline_hezhang"})
            )
        )
        if is_protected:
            fk_up.append(g["up"])
            fk_down.append(c0["down"])
            fk_exp.append(c0["explicit_feats"])

    # Always include all 12 Appendix A non-Hezhang poetic anchors
    for u_a, v_a, tag_a in MANDATORY_NON_HEZHANG_ANCHORS:
        fk_up.append(u_a)
        fk_down.append(v_a)
        if online_profiler is not None:
            pu = online_profiler.profile_line(u_a)
            pv = online_profiler.profile_line(v_a)
            ef = build_explicit_features_batch([pu], [pv], ccpoem_cos=[0.82 if tag_a == "borderline" else 0.55])[0].tolist()
        else:
            L_a = len(u_a)
            ef = [1.0 if i < L_a else 0.0 for i in range(7)] + [1.0 if i < L_a else 0.0 for i in range(7)] + [
                1.0,
                1.0 if tag_a == "flow" else 0.0,
                1.0 if tag_a == "anti" else 0.0,
                0.82 if tag_a == "borderline" else 0.55,
            ]
        fk_exp.append(ef)

    fk_probs = predict_pairs_torch(model, tokenizer, fk_up, fk_down, np.asarray(fk_exp, dtype=np.float32), device=device)
    false_kills = int(np.sum(fk_probs[:, 2] >= tau_h))
    false_kill_rate = float(false_kills / max(1, len(fk_up)))

    # Evaluate True Hezhang recall on eval synthetic Hezhang + `"獨有英雄驅虎豹 / 更無豪傑怕熊羆"`
    th_up: list[str] = []
    th_down: list[str] = []
    th_exp: list[list[float]] = []
    for g in eval_groups:
        for c in g["candidates"]:
            if c["label_defects"][0] >= 0.5:
                th_up.append(g["up"])
                th_down.append(c["down"])
                th_exp.append(c["explicit_feats"])
    for u_h, v_h in MANDATORY_TRUE_HEZHANG_ANCHORS:
        th_up.append(u_h)
        th_down.append(v_h)
        if online_profiler is not None:
            pu = online_profiler.profile_line(u_h)
            pv = online_profiler.profile_line(v_h)
            ef = build_explicit_features_batch([pu], [pv], ccpoem_cos=[0.78])[0].tolist()
        else:
            ef = [1.0] * 7 + [1.0] * 7 + [1.0, 0.0, 1.0, 0.78]
        th_exp.append(ef)

    th_probs = predict_pairs_torch(model, tokenizer, th_up, th_down, np.asarray(th_exp, dtype=np.float32), device=device)
    hezhang_recall = float(np.mean(th_probs[:, 2] >= tau_h)) if len(th_up) > 0 else 1.0

    # Anchor spot checks
    duyou_p_hz = float(th_probs[-1, 2]) if len(th_probs) > 0 else 0.0
    chanzao_idx = len(fk_up) - len(MANDATORY_NON_HEZHANG_ANCHORS) + 4  # 蟬噪林逾靜
    shenwu_idx = len(fk_up) - len(MANDATORY_NON_HEZHANG_ANCHORS) + 0   # 身無彩鳳雙飛翼
    chanzao_p_hz = float(fk_probs[chanzao_idx, 2])
    shenwu_p_anti = float(fk_probs[shenwu_idx, 5])
    shenwu_p_hz = float(fk_probs[shenwu_idx, 2])

    return {
        "query_count": n_q,
        "ndcg20_wt0": round(float(arr_m.mean()) if n_q else 0.0, 5),
        "mrr_wt0": round(float(np.mean(mrr_model_wt0)) if n_q else 0.0, 5),
        "ndcg20_wt05": round(float(np.mean(ndcg_model_wt05)) if n_q else 0.0, 5),
        "mrr_wt05": round(float(np.mean(mrr_model_wt05)) if n_q else 0.0, 5),
        "baseline_ndcg20": round(float(arr_b.mean()) if n_q else 0.0, 5),
        "baseline_mrr": round(float(np.mean(mrr_base)) if n_q else 0.0, 5),
        "ndcg20_lift_over_baseline": round(float(deltas.mean()) if n_q else 0.0, 5),
        "bootstrap_p_value": round(p_val, 6),
        "hezhang_false_kill_count": false_kills,
        "hezhang_protected_total": len(fk_up),
        "hezhang_false_kill_rate": round(false_kill_rate, 5),
        "true_hezhang_recall": round(hezhang_recall, 5),
        "anchor_checks": {
            "duyou_p_hezhang": round(duyou_p_hz, 4),
            "chanzao_p_hezhang": round(chanzao_p_hz, 4),
            "shenwu_p_anti": round(shenwu_p_anti, 4),
            "shenwu_p_hezhang": round(shenwu_p_hz, 4),
        },
    }


def _refresh_splits_with_v050_profiles(
    splits: dict[str, list[dict[str, Any]]],
    online_profiler: Any | None = None,
) -> None:
    """Refresh `up_mini_prof`, `down_mini_prof`, and 18-dim `explicit_feats` in-memory using v0.5.0 profiles."""
    import sqlite3
    from cento.constants import CORPUS_DB_PATH, PROFILES_DIR
    from cento.profile.profiler import detect_self_pair

    all_txts: set[str] = set()
    for groups in splits.values():
        for g in groups:
            all_txts.add(str(g["up"]))
            for c in g["candidates"]:
                all_txts.add(str(c["down"]))

    prof_lookup: dict[str, dict[str, Any]] = {}
    if CORPUS_DB_PATH.is_file() and (PROFILES_DIR / "coarse_upos.npy").is_file():
        cu_arr = np.load(PROFILES_DIR / "coarse_upos.npy", mmap_mode="r")
        sm_arr = np.load(PROFILES_DIR / "sem_masks.npy", mmap_mode="r")
        rh_arr = np.load(PROFILES_DIR / "rhythm_id.npy", mmap_mode="r")
        tp_arr = np.load(PROFILES_DIR / "intra_topo_id.npy", mmap_mode="r")
        ng_arr = np.load(PROFILES_DIR / "neg_flag.npy", mmap_mode="r")
        sp_arr = (
            np.load(PROFILES_DIR / "self_pair.npy", mmap_mode="r")
            if (PROFILES_DIR / "self_pair.npy").is_file()
            else None
        )
        txt_list = sorted(all_txts)
        conn = sqlite3.connect(f"file:{CORPUS_DB_PATH}?mode=ro", uri=True)
        try:
            for st in range(0, len(txt_list), 800):
                chunk = txt_list[st : st + 800]
                q_marks = ",".join("?" * len(chunk))
                for lid_r, txt_r in conn.execute(
                    f"SELECT MIN(line_id), norm_text FROM lines WHERE norm_text IN ({q_marks}) GROUP BY norm_text",
                    chunk,
                ):
                    lid = int(lid_r)
                    t_s = str(txt_r)
                    L = len(t_s)
                    if L in (5, 7) and 0 <= lid < cu_arr.shape[0]:
                        prof_lookup[t_s] = {
                            "norm_text": t_s,
                            "length": L,
                            "coarse_upos": [int(x) for x in cu_arr[lid, :L]],
                            "sem_masks": [int(x) for x in sm_arr[lid, :L]],
                            "rhythm_id": int(rh_arr[lid]),
                            "intra_topo_id": int(tp_arr[lid]),
                            "neg_flag": int(ng_arr[lid]),
                            "self_pair_mask": int(sp_arr[lid]) if sp_arr is not None else 0,
                        }
        finally:
            conn.close()

    for txt_m in sorted(all_txts - set(prof_lookup.keys())):
        L_m = len(txt_m)
        if L_m not in (5, 7):
            continue
        if online_profiler is not None:
            p_obj = online_profiler.profile_line(txt_m)
            sp_c, _ = detect_self_pair(txt_m, (), p_obj.coarse_upos[:L_m], p_obj.sem_masks[:L_m], p_obj.func_mask)
            prof_lookup[txt_m] = {
                "norm_text": txt_m,
                "length": L_m,
                "coarse_upos": [int(x) for x in p_obj.coarse_upos[:L_m]],
                "sem_masks": [int(x) for x in p_obj.sem_masks[:L_m]],
                "rhythm_id": int(p_obj.rhythm_id),
                "intra_topo_id": int(p_obj.intra_topo_id),
                "neg_flag": int(p_obj.neg_flag),
                "self_pair_mask": int(sp_c),
            }

    for groups in splits.values():
        for g in groups:
            u_txt = str(g["up"])
            u_mp = prof_lookup.get(u_txt) or g.get("up_mini_prof")
            if u_mp is None:
                continue
            g["up_mini_prof"] = copy.deepcopy(u_mp)
            cands = g["candidates"]
            d_mps: list[dict[str, Any]] = []
            cos_vals: list[float] = []
            ok_all = True
            for c in cands:
                d_mp = prof_lookup.get(str(c["down"])) or c.get("down_mini_prof")
                if d_mp is None:
                    ok_all = False
                    break
                c["down_mini_prof"] = copy.deepcopy(d_mp)
                d_mps.append(d_mp)
                raw_ef = c.get("explicit_feats")
                c_cos = c.get("ccpoem_cos")
                if c_cos is None:
                    c_cos = float(raw_ef[17]) if (isinstance(raw_ef, list) and len(raw_ef) >= 18) else 0.25
                cos_vals.append(float(c_cos))
            if ok_all and d_mps:
                new_ef = build_explicit_features_batch([u_mp] * len(d_mps), d_mps, ccpoem_cos=cos_vals)
                for idx_c, c in enumerate(cands):
                    c["explicit_feats"] = [round(float(x), 5) for x in new_ef[idx_c]]


def _mine_v050_four_class_adversarial_groups(
    *,
    forbidden_pids: set[int],
    forbidden_txts: set[str],
    tr_pool_by_len: dict[int, list[tuple[str, int, dict[str, Any]]]],
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Mine 4 targeted adversarial hard-negative & structural-positive group families (Issue #11 §7.3):
    (a) `2-2-3` 3-char attributive nominal vs `2-2-1-2` transitive lead-verb mismatch (+ VO+VO+3tail Cento);
    (b) Single-line cliché/internal antonym (`是非/古今`) vs true symmetric intra-line `self_pair` (`北將/南官`);
    (c) Isolated single-char cross-domain homophone borrow (`露/豚`, `珠/白`) with orthogonal remaining words;
    (d) Indivisible Lianmian compound (`邂逅/徘徊`) vs `ADV+VERB` (`行看/已凝`) & same-UPOS cross-macro mismatch.
    """
    import sqlite3
    from cento.constants import (
        BUCKETS_DIR,
        CORPUS_DB_PATH,
        PROCESSED_DATA_DIR,
        SEM_BIT_ARCHITECTURE,
        SEM_BIT_ARTIFACT,
        SEM_BIT_ASTRONOMY,
        SEM_BIT_EMOTION_SENSE,
        SEM_BIT_FAUNA,
        SEM_BIT_FLORA,
        SEM_BIT_FOOD_GEM,
        SEM_BIT_GEOGRAPHY,
        SEM_BIT_HUMAN_BODY,
        SEM_BIT_LIT_OFFICE,
        SEM_BIT_SEASON_TIME,
    )
    from cento.profile.upos import CLASSICAL_LIANMIAN_UPOS
    from cento.recall.borrow_dict import CONTROLLED_MC_HOMOPHONE_BORROWS
    from cento.rerank.features import _LEXICAL_CLICHE_COMPOUNDS

    if not CORPUS_DB_PATH.is_file():
        return [], {}

    forb_pids = set(forbidden_pids)
    forb_txts = set(forbidden_txts) | {
        "使君家世舊湖海", "禪老家風古少林", "勾踐舊國古會稽", "人家門戶小樓臺", "白首儒生困路岐",
        "砌下落梅如雪亂", "檻前輕浪帶鷗來", "尋章摘句老鵰蟲", "撥草瞻風尋劍客",
        "何人左手作右字", "無騎北將服南官", "不見前賢畏後生", "莫似北客歌南風", "繫肘方書識是非", "曾讀前書笑古今",
        "邂逅孤豚笑肥牛", "行看勁氣噓長虹", "已凝重露資清氣", "愁聞獨鶴悲寒角", "快逐豐狐搜狡兔",
    }
    eval_1000_p = PROCESSED_DATA_DIR / "eval" / "eval_queries_1000.jsonl"
    if eval_1000_p.is_file():
        for line_s in eval_1000_p.read_text(encoding="utf-8").splitlines():
            if line_s.strip():
                row_j = json.loads(line_s)
                if row_j.get("query"):
                    forb_txts.add(str(row_j["query"]))
                if row_j.get("query_trad"):
                    forb_txts.add(str(row_j["query_trad"]))
                if row_j.get("poem_id") is not None and int(row_j["poem_id"]) >= 0:
                    forb_pids.add(int(row_j["poem_id"]))

    conn = sqlite3.connect(f"file:{CORPUS_DB_PATH}?mode=ro", uri=True)
    try:
        ft_list = sorted(forb_txts)
        for st in range(0, len(ft_list), 800):
            ch = ft_list[st : st + 800]
            for (pid_r,) in conn.execute(
                f"SELECT DISTINCT poem_id FROM lines WHERE norm_text IN ({','.join('?' * len(ch))})",
                ch,
            ):
                forb_pids.add(int(pid_r))

        b_recs: dict[str, np.ndarray] = {}
        for b_n in ("7_Z", "7_P", "5_Z", "5_P"):
            bp = BUCKETS_DIR / f"{b_n}_records.npy"
            if not bp.is_file():
                return [], {}
            b_recs[b_n] = np.load(bp, mmap_mode="r")

        def _sample_indices(b_n: str, mask: np.ndarray, cap: int) -> list[int]:
            idxs = np.flatnonzero(mask)
            if idxs.size == 0:
                return []
            if idxs.size > cap * 4:
                sel_raw = rng.choice(idxs, size=cap * 4, replace=False)
            else:
                sel_raw = idxs.copy()
                rng.shuffle(sel_raw)
            recs_b = b_recs[b_n]
            out_i: list[int] = []
            for idx_v in sel_raw:
                iv = int(idx_v)
                if int(recs_b["poem_id"][iv]) not in forb_pids and int(recs_b["intra_topo_id"][iv]) == 0:
                    out_i.append(iv)
                    if len(out_i) >= cap:
                        break
            return out_i

        zu7 = (b_recs["7_Z"]["char_sig"] >> 2) & 0x0F
        pu7 = (b_recs["7_P"]["char_sig"] >> 2) & 0x0F
        zf7 = (b_recs["7_Z"]["char_sig"] >> 6) & 0x01
        pf7 = (b_recs["7_P"]["char_sig"] >> 6) & 0x01
        zsp7 = (b_recs["7_Z"]["flags"] >> 4) & 0x0F
        psp7 = (b_recs["7_P"]["flags"] >> 4) & 0x0F

        zu5 = (b_recs["5_Z"]["char_sig"][:, :5] >> 2) & 0x0F
        pu5 = (b_recs["5_P"]["char_sig"][:, :5] >> 2) & 0x0F
        zf5 = (b_recs["5_Z"]["char_sig"][:, :5] >> 6) & 0x01
        pf5 = (b_recs["5_P"]["char_sig"][:, :5] >> 6) & 0x01
        zsp5 = (b_recs["5_Z"]["flags"] >> 4) & 0x0F
        psp5 = (b_recs["5_P"]["flags"] >> 4) & 0x0F

        # Candidate index pools across 7-char and 5-char buckets
        pools_idx: dict[str, list[int]] = {
            # (a) 2-2-3 attributive nominal vs 2-2-1-2 lead verb + VO+VO+3tail
            "a7_z_nom": _sample_indices(
                "7_Z",
                np.isin(zu7[:, 0], [0, 1, 3]) & np.isin(zu7[:, 1], [0, 1])
                & np.isin(zu7[:, 2], [0, 1, 3]) & np.isin(zu7[:, 3], [0, 1])
                & (zu7[:, 4] == 3) & (zf7[:, 4] == 0) & np.isin(zu7[:, 5], [0, 1]) & np.isin(zu7[:, 6], [0, 1]),
                450,
            ),
            "a7_p_nom": _sample_indices(
                "7_P",
                np.isin(pu7[:, 0], [0, 1, 3]) & np.isin(pu7[:, 1], [0, 1])
                & np.isin(pu7[:, 2], [0, 1, 3]) & np.isin(pu7[:, 3], [0, 1])
                & np.isin(pu7[:, 4], [0, 3]) & (pf7[:, 4] == 0) & np.isin(pu7[:, 5], [0, 1]) & np.isin(pu7[:, 6], [0, 1]),
                800,
            ),
            "a7_p_lead": _sample_indices(
                "7_P",
                np.isin(pu7[:, 0], [0, 1, 3]) & np.isin(pu7[:, 1], [0, 1])
                & np.isin(pu7[:, 2], [0, 1, 3]) & np.isin(pu7[:, 3], [0, 1])
                & (pu7[:, 4] == 2) & np.isin(pu7[:, 5], [0, 1]) & np.isin(pu7[:, 6], [0, 1]),
                900,
            ),
            "a5_z_nom": _sample_indices(
                "5_Z",
                np.isin(zu5[:, 0], [0, 1, 3]) & np.isin(zu5[:, 1], [0, 1])
                & (zu5[:, 2] == 3) & (zf5[:, 2] == 0) & np.isin(zu5[:, 3], [0, 1]) & np.isin(zu5[:, 4], [0, 1]),
                200,
            ),
            "a5_p_nom": _sample_indices(
                "5_P",
                np.isin(pu5[:, 0], [0, 1, 3]) & np.isin(pu5[:, 1], [0, 1])
                & np.isin(pu5[:, 2], [0, 3]) & (pf5[:, 2] == 0) & np.isin(pu5[:, 3], [0, 1]) & np.isin(pu5[:, 4], [0, 1]),
                400,
            ),
            "a5_p_lead": _sample_indices(
                "5_P",
                np.isin(pu5[:, 0], [0, 1, 3]) & np.isin(pu5[:, 1], [0, 1])
                & (pu5[:, 2] == 2) & np.isin(pu5[:, 3], [0, 1]) & np.isin(pu5[:, 4], [0, 1]),
                400,
            ),
            "vo7_z": _sample_indices(
                "7_Z",
                (zu7[:, 0] == 2) & np.isin(zu7[:, 1], [0, 1]) & (zu7[:, 2] == 2) & np.isin(zu7[:, 3], [0, 1])
                & np.isin(zu7[:, 4], [2, 3]) & np.isin(zu7[:, 5], [0, 1]) & np.isin(zu7[:, 6], [0, 1]),
                320,
            ),
            "vo7_p": _sample_indices(
                "7_P",
                (pu7[:, 0] == 2) & np.isin(pu7[:, 1], [0, 1]) & (pu7[:, 2] == 2) & np.isin(pu7[:, 3], [0, 1])
                & np.isin(pu7[:, 4], [2, 3]) & np.isin(pu7[:, 5], [0, 1]) & np.isin(pu7[:, 6], [0, 1]),
                500,
            ),
            # (b) Symmetric self_pair pools & non-self_pair cliché candidate scan pools
            "sp7_z9": _sample_indices("7_Z", zsp7 == 9, 250),
            "sp7_p9": _sample_indices("7_P", psp7 == 9, 360),
            "sp7_z5": _sample_indices("7_Z", zsp7 == 5, 300),
            "sp7_p5": _sample_indices("7_P", psp7 == 5, 400),
            "sp5_z9": _sample_indices("5_Z", zsp5 == 9, 220),
            "sp5_p9": _sample_indices("5_P", psp5 == 9, 240),
            "nosp7_p": _sample_indices("7_P", (psp7 == 0) & (pu7[:, 4] == 2), 6000),
            "nosp5_p": _sample_indices("5_P", (psp5 == 0) & (pu5[:, 2] == 2), 3500),
            # (c) & (d) Rich content / `[head2] + [mod+N] + V + [mod+N]` pools
            "d7_z_vv": _sample_indices(
                "7_Z",
                np.isin(zu7[:, 0], [2, 3]) & np.isin(zu7[:, 1], [2, 3])
                & np.isin(zu7[:, 2], [0, 3]) & np.isin(zu7[:, 3], [0, 1])
                & (zu7[:, 4] == 2) & np.isin(zu7[:, 5], [0, 3]) & np.isin(zu7[:, 6], [0, 1]),
                1800,
            ),
            "d7_p_vv": _sample_indices(
                "7_P",
                np.isin(pu7[:, 0], [2, 3]) & np.isin(pu7[:, 1], [2, 3])
                & np.isin(pu7[:, 2], [0, 3]) & np.isin(pu7[:, 3], [0, 1])
                & (pu7[:, 4] == 2) & np.isin(pu7[:, 5], [0, 3]) & np.isin(pu7[:, 6], [0, 1]),
                2200,
            ),
            "d7_z_adv": _sample_indices(
                "7_Z",
                np.isin(zu7[:, 0], [4, 7]) & (zu7[:, 1] == 2)
                & np.isin(zu7[:, 2], [0, 3]) & np.isin(zu7[:, 3], [0, 1])
                & (zu7[:, 4] == 2) & np.isin(zu7[:, 5], [0, 3]) & np.isin(zu7[:, 6], [0, 1]),
                1800,
            ),
            "d7_p_adv": _sample_indices(
                "7_P",
                np.isin(pu7[:, 0], [4, 7]) & (pu7[:, 1] == 2)
                & np.isin(pu7[:, 2], [0, 3]) & np.isin(pu7[:, 3], [0, 1])
                & (pu7[:, 4] == 2) & np.isin(pu7[:, 5], [0, 3]) & np.isin(pu7[:, 6], [0, 1]),
                2200,
            ),
        }

        bucket_for_key = {
            k: ("7_Z" if "7_z" in k else ("7_P" if "7_p" in k else ("5_Z" if "5_z" in k else "5_P")))
            for k in pools_idx
        }
        need_lids_set: set[int] = set()
        for k, idxs in pools_idx.items():
            rb = b_recs[bucket_for_key[k]]
            for iv in idxs:
                need_lids_set.add(int(rb["line_id"][iv]))

        need_lids = sorted(need_lids_set)
        txt_map: dict[int, str] = {}
        for st in range(0, len(need_lids), 800):
            ch = need_lids[st : st + 800]
            for lid_r, pid_r, txt_r in conn.execute(
                f"SELECT line_id, poem_id, norm_text FROM lines WHERE line_id IN ({','.join('?' * len(ch))})",
                ch,
            ):
                if int(pid_r) not in forb_pids and str(txt_r) not in forb_txts:
                    txt_map[int(lid_r)] = str(txt_r)
    finally:
        conn.close()

    def _to_entry(b_n: str, iv: int) -> tuple[int, str, dict[str, Any]] | None:
        rec = b_recs[b_n][iv]
        lid = int(rec["line_id"])
        txt = txt_map.get(lid)
        if not txt:
            return None
        L = 5 if b_n.startswith("5_") else 7
        if len(txt) != L:
            return None
        rn = int(rec["rhythm_neg"])
        mp = {
            "norm_text": txt,
            "length": L,
            "tone_bits": [int(rec["char_sig"][j]) & 0x03 for j in range(L)],
            "coarse_upos": [min(11, (int(rec["char_sig"][j]) >> 2) & 0x0F) for j in range(L)],
            "sem_masks": [int(rec["sem_masks"][j]) for j in range(L)],
            "rhythm_id": rn & 0x3F,
            "intra_topo_id": int(rec["intra_topo_id"]),
            "neg_flag": (rn >> 7) & 1,
            "self_pair_mask": (int(rec["flags"]) >> 4) & 0x0F,
        }
        return int(rec["poem_id"]), txt, mp

    pools: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
    for k, idxs in pools_idx.items():
        b_n = bucket_for_key[k]
        items = [e for iv in idxs if (e := _to_entry(b_n, iv)) is not None]
        pools[k] = items

    def _no_char_col(t1: str, t2: str) -> bool:
        return not any((ch in t1 and ch not in FUNCTION_CHARS) for ch in t2)

    def _pivots_opposed(mp1: dict[str, Any], mp2: dict[str, Any]) -> bool:
        L_p = int(mp1["length"])
        tb1 = mp1.get("tone_bits", ())
        tb2 = mp2.get("tone_bits", ())
        if len(tb1) < L_p or len(tb2) < L_p:
            return True
        for pv in ((1, 3) if L_p == 5 else (1, 3, 5)):
            q_t = int(tb1[pv]) & 0x03
            c_t = int(tb2[pv]) & 0x03
            if q_t == 1 and (c_t & 2) == 0:
                return False
            if q_t == 2 and (c_t & 1) == 0:
                return False
        return True

    def _macro_mask(sem_v: int) -> int:
        v = sem_v & 0x7FFF
        m = 0
        if v & (SEM_BIT_ASTRONOMY | SEM_BIT_GEOGRAPHY | SEM_BIT_SEASON_TIME | SEM_BIT_FLORA | SEM_BIT_FAUNA):
            m |= 1
        if v & (SEM_BIT_ARCHITECTURE | SEM_BIT_ARTIFACT | SEM_BIT_FOOD_GEM):
            m |= 2
        if v & (SEM_BIT_HUMAN_BODY | SEM_BIT_LIT_OFFICE | SEM_BIT_EMOTION_SENSE):
            m |= 4
        return m

    def _make_group(
        u_item: tuple[int, str, dict[str, Any]],
        pos_item: tuple[int, str, dict[str, Any]],
        neg1: tuple[int, str, dict[str, Any]],
        neg2: tuple[int, str, dict[str, Any]],
        tier_tag: str,
        *,
        pos_scores: tuple[float, float] = (0.95, 0.91),
        neg_scores: tuple[float, float] = (0.32, 0.20),
        weight: float = 1.30,
    ) -> dict[str, Any] | None:
        L = int(u_item[2]["length"])
        r_pool = tr_pool_by_len.get(L, [])
        if not r_pool:
            return None
        rd = r_pool[int(rng.integers(0, len(r_pool)))]
        rd_item = (rd[1], rd[0], rd[2])
        if len({u_item[0], pos_item[0], neg1[0], neg2[0]}) < 3:
            return None
        ef4 = build_explicit_features_batch(
            [u_item[2]] * 4,
            [pos_item[2], neg1[2], neg2[2], rd_item[2]],
            ccpoem_cos=[0.24, 0.36, 0.34, 0.22],
        )
        cands = [
            {
                "role_in_group": f"v_{tier_tag}_pos",
                "down": pos_item[1],
                "down_poem_id": pos_item[0],
                "explicit_feats": [round(float(v), 5) for v in ef4[0]],
                "label_s_syn": pos_scores[0],
                "label_s_sem": pos_scores[1],
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
                "rel_grade": 3,
            },
            {
                "role_in_group": f"v_{tier_tag}_hard1",
                "down": neg1[1],
                "down_poem_id": neg1[0],
                "explicit_feats": [round(float(v), 5) for v in ef4[1]],
                "label_s_syn": neg_scores[0],
                "label_s_sem": neg_scores[1],
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
                "rel_grade": 0,
            },
            {
                "role_in_group": f"v_{tier_tag}_hard2",
                "down": neg2[1],
                "down_poem_id": neg2[0],
                "explicit_feats": [round(float(v), 5) for v in ef4[2]],
                "label_s_syn": max(0.20, round(neg_scores[0] - 0.03, 3)),
                "label_s_sem": max(0.12, round(neg_scores[1] - 0.02, 3)),
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
                "rel_grade": 0,
            },
            {
                "role_in_group": "v_rand",
                "down": rd_item[1],
                "down_poem_id": rd_item[0],
                "explicit_feats": [round(float(v), 5) for v in ef4[3]],
                "label_s_syn": 0.14,
                "label_s_sem": 0.08,
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
                "rel_grade": 0,
            },
        ]
        return {
            "is_primary_query": False,
            "poem_id": u_item[0],
            "author": "對抗微調",
            "dynasty": "唐宋",
            "length": L,
            "up": u_item[1],
            "sample_weight": weight,
            "consensus_tier": tier_tag,
            "boundary_tags": [],
            "distractor_poem_ids": [c["down_poem_id"] for c in cands],
            "candidates": cands,
        }

    out_groups: list[dict[str, Any]] = []
    counts: dict[str, int] = {"a_tail3_nom": 0, "b_self_pair_cliche": 0, "c_homophone_ortho": 0, "d_lianmian_domain": 0}

    # --- (a) `2-2-3` 3-char attributive nominal vs `2-2-1-2` lead-verb mismatch (+ VO+VO+3tail) ---
    for z_k, p_pos_k, p_neg_k, target_n in (
        ("a7_z_nom", "a7_p_nom", "a7_p_lead", 380),
        ("a5_z_nom", "a5_p_nom", "a5_p_lead", 100),
    ):
        zp, pp, pn = pools[z_k], pools[p_pos_k], pools[p_neg_k]
        if len(zp) >= 10 and len(pp) >= 10 and len(pn) >= 10:
            for gi in range(target_n):
                u_it = zp[gi % len(zp)]
                L_i = int(u_it[2]["length"])
                best_pos = None
                # Allow ~25% of isomorphic structural Cento positives to carry 1 cross/same-pos character
                # so Cross-Encoder scores structural parallelism cleanly (leaving char-repeat delta to M6 rules!)
                want_single_col = (gi % 4 == 3)
                for off in range(min(90, len(pp))):
                    cand = pp[(gi * 7 + off) % len(pp)]
                    if cand[0] == u_it[0]:
                        continue
                    c_cols = sum(1 for ch in cand[1] if (ch in u_it[1] and ch not in FUNCTION_CHARS))
                    if (want_single_col and c_cols > 1) or (not want_single_col and c_cols > 0):
                        continue
                    tone_ok = _pivots_opposed(u_it[2], cand[2])
                    sem_ok = (int(u_it[2]["sem_masks"][L_i - 1]) & int(cand[2]["sem_masks"][L_i - 1]) & 0x7FFF) != 0
                    if tone_ok and sem_ok and (not want_single_col or c_cols == 1):
                        best_pos = cand
                        break
                    if best_pos is None or (tone_ok and c_cols == (1 if want_single_col else 0)):
                        best_pos = cand
                if best_pos is None:
                    continue
                # Select HARDEST `VERB+N+N` lead-verb negatives sharing front/tail nominal domains with `u_it`!
                u_sm_a = u_it[2]["sem_masks"]
                scored_negs: list[tuple[int, tuple[int, str, dict[str, Any]]]] = []
                for off in range(min(120, len(pn))):
                    nc = pn[(gi * 11 + off) % len(pn)]
                    if nc[0] == u_it[0] or not _no_char_col(u_it[1], nc[1]):
                        continue
                    nsm = nc[2]["sem_masks"]
                    ov_a = sum(1 for k_a in range(L_i) if k_a != (L_i - 3) and (int(u_sm_a[k_a]) & int(nsm[k_a]) & 0x7FFF) != 0)
                    scored_negs.append((ov_a, nc))
                if len(scored_negs) >= 2:
                    scored_negs.sort(key=lambda x: -x[0])
                    n1, n2 = scored_negs[0][1], scored_negs[1][1]
                else:
                    n1 = pn[(gi * 5) % len(pn)]
                    n2 = pn[(gi * 5 + 3) % len(pn)]
                g_obj = _make_group(u_it, best_pos, n1, n2, "v050_a_tail3_nom", pos_scores=(0.96, 0.92), neg_scores=(0.26, 0.16), weight=1.60)
                if g_obj is not None:
                    out_groups.append(g_obj)
                    counts["a_tail3_nom"] += 1

    if len(pools["vo7_z"]) >= 10 and len(pools["vo7_p"]) >= 10 and len(pools["a7_p_lead"]) >= 10:
        zp_vo, pp_vo, pn_vo = pools["vo7_z"], pools["vo7_p"], pools["a7_p_lead"]
        for gi in range(220):
            u_it = zp_vo[gi % len(zp_vo)]
            best_pos = None
            want_cross_col = (gi % 3 == 2)
            for off in range(min(80, len(pp_vo))):
                cand = pp_vo[(gi * 5 + off) % len(pp_vo)]
                if cand[0] == u_it[0]:
                    continue
                c_cols = sum(1 for ch in cand[1] if (ch in u_it[1] and ch not in FUNCTION_CHARS))
                same_pos_col = any(u_it[1][k] == cand[1][k] and u_it[1][k] not in FUNCTION_CHARS for k in range(7))
                if same_pos_col or c_cols > (1 if want_cross_col else 0):
                    continue
                tone_ok = _pivots_opposed(u_it[2], cand[2])
                if tone_ok and (not want_cross_col or c_cols == 1):
                    best_pos = cand
                    break
                if best_pos is None:
                    best_pos = cand
            if best_pos is None:
                continue
            n1 = pn_vo[(gi * 3) % len(pn_vo)]
            n2 = pn_vo[(gi * 3 + 2) % len(pn_vo)]
            g_obj = _make_group(u_it, best_pos, n1, n2, "v050_a_vovo_tail3", pos_scores=(0.95, 0.90), neg_scores=(0.28, 0.16), weight=1.45)
            if g_obj is not None:
                out_groups.append(g_obj)
                counts["a_tail3_nom"] += 1

    # --- (b) Single-line cliché (`是非/古今/...`) vs true symmetric intra-line `self_pair` ---
    cliche_7 = [e for e in pools["nosp7_p"] if e[1][5:7] in _LEXICAL_CLICHE_COMPOUNDS or e[1][2:4] in _LEXICAL_CLICHE_COMPOUNDS]
    cliche_5 = [e for e in pools["nosp5_p"] if e[1][3:5] in _LEXICAL_CLICHE_COMPOUNDS or e[1][0:2] in _LEXICAL_CLICHE_COMPOUNDS]
    if len(cliche_7) < 10:
        cliche_7 = pools["nosp7_p"][:200]
    if len(cliche_5) < 10:
        cliche_5 = pools["nosp5_p"][:150]

    for z_k, p_k, cl_pool, target_n in (
        ("sp7_z9", "sp7_p9", cliche_7, 150),
        ("sp7_z5", "sp7_p5", cliche_7, 70),
        ("sp5_z9", "sp5_p9", cliche_5, 60),
    ):
        zp_s, pp_s = pools[z_k], pools[p_k]
        if len(zp_s) >= 8 and len(pp_s) >= 8 and len(cl_pool) >= 8:
            for gi in range(target_n):
                u_it = zp_s[gi % len(zp_s)]
                best_pos = None
                for off in range(min(60, len(pp_s))):
                    cand = pp_s[(gi * 7 + off) % len(pp_s)]
                    if cand[0] != u_it[0] and _no_char_col(u_it[1], cand[1]):
                        if _pivots_opposed(u_it[2], cand[2]):
                            best_pos = cand
                            break
                        if best_pos is None:
                            best_pos = cand
                if best_pos is None:
                    continue
                n1 = cl_pool[(gi * 3) % len(cl_pool)]
                n2 = cl_pool[(gi * 3 + 1) % len(cl_pool)]
                g_obj = _make_group(u_it, best_pos, n1, n2, "v050_b_sym_selfpair", pos_scores=(0.95, 0.92), neg_scores=(0.32, 0.20), weight=1.45)
                if g_obj is not None:
                    out_groups.append(g_obj)
                    counts["b_self_pair_cliche"] += 1

    # --- (c) Isolated single-char cross-domain homophone borrow with orthogonal remaining content words ---
    homo_chars = {ch: ent.borrowed_mask for ch, ent in CONTROLLED_MC_HOMOPHONE_BORROWS.items() if ent.homophone is not None}
    p_with_homo = [
        e for e in (pools["d7_p_vv"] + pools["d7_p_adv"])
        if any(ch in homo_chars for ch in e[1])
    ]
    z_content = pools["d7_z_vv"] + pools["a7_z_nom"]
    p_content = pools["d7_p_vv"] + pools["a7_p_nom"]
    if len(z_content) >= 20 and len(p_content) >= 20 and len(p_with_homo) >= 10:
        for u_it in z_content:
            if counts["c_homophone_ortho"] >= 200:
                break
            u_sm = u_it[2]["sem_masks"]
            # Find an orthogonal homophone-bearing distractor
            ortho_negs: list[tuple[int, str, dict[str, Any]]] = []
            for h_cand in p_with_homo:
                if h_cand[0] == u_it[0] or not _no_char_col(u_it[1], h_cand[1]):
                    continue
                d_sm = h_cand[2]["sem_masks"]
                homo_hit = False
                other_overlap = 0
                for pos_i, ch_d in enumerate(h_cand[1]):
                    b_m = homo_chars.get(ch_d, 0)
                    if b_m and (u_sm[pos_i] & d_sm[pos_i] & 0x7FFF) == 0 and (u_sm[pos_i] & b_m) != 0:
                        homo_hit = True
                    elif (u_sm[pos_i] & d_sm[pos_i] & 0x7FFF) != 0:
                        other_overlap += 1
                if homo_hit and other_overlap == 0:
                    ortho_negs.append(h_cand)
                    if len(ortho_negs) >= 2:
                        break
            if len(ortho_negs) < 2:
                continue
            best_pos = None
            for p_c in p_content:
                if p_c[0] != u_it[0] and _no_char_col(u_it[1], p_c[1]):
                    ov = sum(1 for k_i in (1, 3, 6) if (u_sm[k_i] & p_c[2]["sem_masks"][k_i] & 0x7FFF) != 0)
                    if ov >= 2:
                        best_pos = p_c
                        break
            if best_pos is None:
                continue
            g_obj = _make_group(u_it, best_pos, ortho_negs[0], ortho_negs[1], "v050_c_homo_ortho", pos_scores=(0.94, 0.90), neg_scores=(0.42, 0.17), weight=1.30)
            if g_obj is not None:
                out_groups.append(g_obj)
                counts["c_homophone_ortho"] += 1

    # --- (d) Indivisible Lianmian vs `ADV+VERB` & same-UPOS cross-macro core-noun mismatch (bidirectional!) ---
    z_lm = [e for e in pools["d7_z_vv"] if e[1][:2] in CLASSICAL_LIANMIAN_UPOS]
    p_lm = [e for e in pools["d7_p_vv"] if e[1][:2] in CLASSICAL_LIANMIAN_UPOS]
    z_vv = pools["d7_z_vv"]
    p_vv = pools["d7_p_vv"]
    z_adv = pools["d7_z_adv"]
    p_adv = pools["d7_p_adv"]

    # d1: Upper line has Lianmian / V+V + matched core nouns -> positive V+V/Lianmian + same-macro nouns vs negative ADV+V + cross-macro nouns
    z_d1_src = (z_lm * 3 + z_vv)[:400] if z_lm else z_vv[:400]
    if len(z_d1_src) >= 10 and len(p_vv) >= 10 and len(p_adv) >= 10:
        for gi, u_it in enumerate(z_d1_src):
            if counts["d_lianmian_domain"] >= 150:
                break
            um3 = _macro_mask(u_it[2]["sem_masks"][3])
            um6 = _macro_mask(u_it[2]["sem_masks"][6])
            if um3 == 0 or um6 == 0:
                continue
            best_pos = None
            p_src = (p_lm + p_vv) if p_lm else p_vv
            for off in range(min(80, len(p_src))):
                cand = p_src[(gi * 7 + off) % len(p_src)]
                if cand[0] != u_it[0] and _no_char_col(u_it[1], cand[1]):
                    if (_macro_mask(cand[2]["sem_masks"][3]) & um3) and (_macro_mask(cand[2]["sem_masks"][6]) & um6):
                        best_pos = cand
                        break
            if best_pos is None:
                continue
            ortho_adv: list[tuple[int, str, dict[str, Any]]] = []
            for off in range(min(120, len(p_adv))):
                nc = p_adv[(gi * 11 + off) % len(p_adv)]
                if nc[0] != u_it[0] and _no_char_col(u_it[1], nc[1]):
                    if (_macro_mask(nc[2]["sem_masks"][3]) & um3) == 0 and (_macro_mask(nc[2]["sem_masks"][6]) & um6) == 0:
                        ortho_adv.append(nc)
                        if len(ortho_adv) >= 2:
                            break
            if len(ortho_adv) < 2:
                continue
            g_obj = _make_group(u_it, best_pos, ortho_adv[0], ortho_adv[1], "v050_d_lm_vs_adv", pos_scores=(0.95, 0.91), neg_scores=(0.34, 0.18), weight=1.35)
            if g_obj is not None:
                out_groups.append(g_obj)
                counts["d_lianmian_domain"] += 1

    # d2 (reverse slot symmetry for Ping-tail Lianmian queries like `邂逅孤豚笑肥牛` in slot 2):
    # Upper `ADV+V` (`行看/已凝` pattern) prefers matched `ADV+V + same-domain` over mismatched `Lianmian/V+V + orthogonal fauna/artifact`!
    p_d2_neg_pool = (p_lm * 4 + p_vv) if p_lm else p_vv
    if len(z_adv) >= 10 and len(p_adv) >= 10 and len(p_d2_neg_pool) >= 10:
        added_d2 = 0
        for gi, u_it in enumerate(z_adv):
            if added_d2 >= 140:
                break
            um3 = _macro_mask(u_it[2]["sem_masks"][3])
            um6 = _macro_mask(u_it[2]["sem_masks"][6])
            if um3 == 0 or um6 == 0:
                continue
            best_pos = None
            for off in range(min(80, len(p_adv))):
                cand = p_adv[(gi * 7 + off) % len(p_adv)]
                if cand[0] != u_it[0] and _no_char_col(u_it[1], cand[1]):
                    if (_macro_mask(cand[2]["sem_masks"][3]) & um3) and (_macro_mask(cand[2]["sem_masks"][6]) & um6):
                        best_pos = cand
                        break
            if best_pos is None:
                continue
            ortho_lm: list[tuple[int, str, dict[str, Any]]] = []
            for off in range(min(120, len(p_d2_neg_pool))):
                nc = p_d2_neg_pool[(gi * 9 + off) % len(p_d2_neg_pool)]
                if nc[0] != u_it[0] and _no_char_col(u_it[1], nc[1]):
                    if (_macro_mask(nc[2]["sem_masks"][3]) & um3) == 0 and (_macro_mask(nc[2]["sem_masks"][6]) & um6) == 0:
                        ortho_lm.append(nc)
                        if len(ortho_lm) >= 2:
                            break
            if len(ortho_lm) < 2:
                continue
            g_obj = _make_group(u_it, best_pos, ortho_lm[0], ortho_lm[1], "v050_d_rev_adv_vs_lm", pos_scores=(0.93, 0.89), neg_scores=(0.34, 0.18), weight=1.35)
            if g_obj is not None:
                out_groups.append(g_obj)
                counts["d_lianmian_domain"] += 1
                added_d2 += 1

    return out_groups, counts


def _attach_predictions_to_groups(
    model: MultiTaskCrossEncoder,
    groups: list[dict[str, Any]],
    tokenizer: Rbt3CharTokenizer,
    device: torch.device,
) -> None:
    up_l: list[str] = []
    dn_l: list[str] = []
    exp_l: list[list[float]] = []
    for g in groups:
        for c in g["candidates"]:
            up_l.append(g["up"])
            dn_l.append(c["down"])
            exp_l.append(c["explicit_feats"])
    if not up_l:
        return
    probs = predict_pairs_torch(model, tokenizer, up_l, dn_l, np.asarray(exp_l, dtype=np.float32), device=device)
    ptr = 0
    for g in groups:
        for c in g["candidates"]:
            row = probs[ptr]
            c["pred_s_syn"] = round(float(row[0]), 4)
            c["pred_s_sem"] = round(float(row[1]), 4)
            c["pred_p_hezhang"] = round(float(row[2]), 4)
            c["pred_p_anti"] = round(float(row[5]), 4)
            ptr += 1


def run_full_m3_m5_pipeline(
    rebuild_dataset: bool = False,
    epochs_per_round: int = 4,
    self_train_rounds: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end Stage S4 (M3) + Stage S5 (M5) execution with 2-round self-training rollback guard."""
    from cento.dataset.consensus import run_three_judge_consensus
    from cento.dataset.remote_supervision import mine_lvsui_consensus_pool

    t_start = time.time()
    device = get_training_device()
    tokenizer = Rbt3CharTokenizer("hfl/rbt3")

    online_profiler = None
    try:
        from cento.profile.profiler import LineProfiler

        online_profiler = LineProfiler()
    except Exception:
        online_profiler = None

    # 1. Ensure Duiyun Gold Tables exist
    duiyun_file = DATASETS_DIR / "duiyun_tables.json"
    if rebuild_dataset or not duiyun_file.is_file():
        duiyun_data = build_duiyun_tables(output_path=duiyun_file)
    else:
        duiyun_data = json.loads(duiyun_file.read_text(encoding="utf-8"))

    duiyun_gold = duiyun_data["gold_couplets"]
    antonym_pairs = duiyun_data["antonym_pairs"]

    grouped_train_path = DATASETS_DIR / "grouped_train.json"
    grouped_val_path = DATASETS_DIR / "grouped_val.json"
    grouped_test_path = DATASETS_DIR / "grouped_test.json"
    consensus_report_path = DATASETS_DIR / "consensus_report.json"

    syn_bundle = build_synthetic_defects(duiyun_gold, duiyun_path=duiyun_file, n_hz1=400, n_hz2=200, n_pianku=200, seed=seed)

    if rebuild_dataset or not (grouped_train_path.is_file() and grouped_val_path.is_file() and grouped_test_path.is_file()):
        print("[M3] Mining Yingkui Lvsui 4-couplet consensus pool (>=20% boundary quota)...", flush=True)
        from cento.dataset.synthetic import load_cilin_atomic_synonyms

        _, syn_pair_set = load_cilin_atomic_synonyms(antonym_pairs=antonym_pairs)
        mined = mine_lvsui_consensus_pool(duiyun_path=duiyun_file, synonym_pairs=syn_pair_set, seed=seed)
        pool = mined["pool"]

        print(f"[M3] Training Judge ② Cold-Start Cross-Encoder v0 on {device}...", flush=True)
        model_v0 = train_cold_start_v0(duiyun_gold, syn_bundle, online_profiler=online_profiler, seed=seed)

        print(f"[M3] Running 3-Judge Full-Pool Consensus over {len(pool)} couplets...", flush=True)
        consensus_res = run_three_judge_consensus(
            pool=pool,
            judge2_model=model_v0,
            duiyun_path=duiyun_file,
            synonym_pairs=syn_pair_set,
            mining_stats=mined["stats"],
            output_report_path=consensus_report_path,
        )

        # Build full ~1,500 hz1 + ~500 hz2 + ~500 pianku synthetic defects anchored to adopted positives!
        full_syn = build_synthetic_defects(
            consensus_res["adopted_positives"] + duiyun_gold,
            duiyun_path=duiyun_file,
            n_hz1=1500,
            n_hz2=500,
            n_pianku=500,
            seed=seed,
        )

        print("[M3] Building whole-poem isolated 70/15/15 Query-Grouped 5-tuple splits...", flush=True)
        built = build_query_grouped_dataset(
            adopted_positives=consensus_res["adopted_positives"],
            rejected_negatives=consensus_res["rejected_negatives"],
            duiyun_gold_couplets=duiyun_gold,
            synthetic_bundle=full_syn,
            antonym_pairs=antonym_pairs,
            synonym_set=syn_pair_set,
            online_profiler=online_profiler,
            seed=seed,
        )
        train_groups = built["splits"]["train"]
        val_groups = built["splits"]["val"]
        test_groups = built["splits"]["test"]
        cached_pool = pool
        cached_syn_set = syn_pair_set
        cached_mining_stats = mined["stats"]
    else:
        train_groups = json.loads(grouped_train_path.read_text(encoding="utf-8"))
        val_groups = json.loads(grouped_val_path.read_text(encoding="utf-8"))
        test_groups = json.loads(grouped_test_path.read_text(encoding="utf-8"))
        assert_zero_poem_leakage({"train": train_groups, "val": val_groups, "test": test_groups})
        cached_pool = None
        cached_syn_set = set()
        cached_mining_stats = {}

    _refresh_splits_with_v050_profiles(
        {"train": train_groups, "val": val_groups, "test": test_groups},
        online_profiler=online_profiler,
    )

    # Round 1: Train M5 Cross-Encoder `v1` with intra-split hard-negative slate augmentation (0 cross-split leakage!)
    aug_train_groups = list(train_groups)
    rng_aug = np.random.default_rng(seed)
    tr_pool_by_len: dict[int, list[tuple[str, int, dict[str, Any]]]] = {5: [], 7: []}
    seen_tr_dn: set[str] = set()
    for g in train_groups:
        L_g = int(g["length"])
        for c in g["candidates"]:
            dmp = c.get("down_mini_prof")
            if dmp is not None and c["down"] not in seen_tr_dn and L_g in (5, 7):
                seen_tr_dn.add(c["down"])
                tr_pool_by_len[L_g].append((c["down"], int(c.get("down_poem_id", g["poem_id"])), dmp))

    for g in train_groups:
        if not g.get("is_primary_query", False) or g.get("up_mini_prof") is None:
            continue
        c0 = g["candidates"][0]
        if c0.get("rel_grade", 0) < 2:
            continue
        L_g = int(g["length"])
        pool_l = tr_pool_by_len.get(L_g, [])
        if len(pool_l) < 8:
            continue
        u_mp = g["up_mini_prof"]
        u_txt_g = str(g["up"])
        # Sample intra-split distractors: penalize cross-line content-char collisions & rhythm/UPOS mismatches,
        # NEVER falsely label zero-collision rhythm-matched high-UPOS cross-poem Cento pairs as negatives!
        s_idxs = rng_aug.choice(len(pool_l), size=min(32, len(pool_l)), replace=False)
        neg_rows: list[tuple[str, int, dict[str, Any]]] = []
        cento_pos_row: tuple[str, int, dict[str, Any]] | None = None
        for ix in s_idxs:
            d_txt_cand, d_pid_cand, d_mp_cand = pool_l[int(ix)]
            if d_pid_cand == int(g["poem_id"]) or d_txt_cand == c0["down"]:
                continue
            ef_1 = build_explicit_features_batch([u_mp], [d_mp_cand], ccpoem_cos=[0.20])[0]
            upos_m = float(ef_1[:L_g].mean())
            rhy_ok = float(ef_1[14]) > 0.5
            char_col = sum(1 for ch in d_txt_cand if (ch in u_txt_g and ch not in FUNCTION_CHARS))
            has_propn_pair = any(int(u_mp["coarse_upos"][k]) == 1 or int(d_mp_cand["coarse_upos"][k]) == 1 for k in range(L_g))
            if (
                cento_pos_row is None
                and char_col == 0
                and rhy_ok
                and upos_m >= 0.88
                and has_propn_pair
            ):
                cento_pos_row = (d_txt_cand, d_pid_cand, d_mp_cand)
            elif char_col >= 2 or (not rhy_ok) or upos_m < 0.72 or (char_col == 1 and upos_m < 0.82):
                neg_rows.append((d_txt_cand, d_pid_cand, d_mp_cand))

        if len(neg_rows) < 3:
            continue
        ef_cand = build_explicit_features_batch(
            [u_mp] * len(neg_rows),
            [x[2] for x in neg_rows],
            ccpoem_cos=[0.35] * len(neg_rows),
        )
        # Prioritize hard negatives that have high surface score or content-char collisions (Channel C traps!)
        col_bonus = np.array(
            [0.25 * sum(1 for ch in x[0] if (ch in u_txt_g and ch not in FUNCTION_CHARS)) for x in neg_rows],
            dtype=np.float32,
        )
        base_s = m2_rule_baseline_score(ef_cand) + col_bonus
        top3 = np.argsort(-base_s)[:3]

        if cento_pos_row is not None:
            cp_txt, cp_pid, cp_mp = cento_pos_row
            cp_ef = build_explicit_features_batch([u_mp], [cp_mp], ccpoem_cos=[0.18])[0]
            pos_anchor = {
                "role_in_group": "v_cento_cross_pos",
                "down": cp_txt,
                "down_poem_id": cp_pid,
                "explicit_feats": [round(float(v), 5) for v in cp_ef],
                "label_s_syn": 0.93,
                "label_s_sem": 0.89,
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
                "rel_grade": 3,
            }
        else:
            pos_anchor = copy.deepcopy(c0)

        hard_cands = [pos_anchor]
        for ti in top3:
            d_txt, d_pid, _ = neg_rows[int(ti)]
            c_col = sum(1 for ch in d_txt if (ch in u_txt_g and ch not in FUNCTION_CHARS))
            hard_cands.append(
                {
                    "role_in_group": "v_hard_surface_slate",
                    "down": d_txt,
                    "down_poem_id": d_pid,
                    "explicit_feats": [round(float(v), 5) for v in ef_cand[int(ti)]],
                    "label_s_syn": 0.16 if c_col >= 1 else 0.24,
                    "label_s_sem": 0.08 if c_col >= 1 else 0.10,
                    "label_defects": [0.0, 1.0 if c_col >= 1 else 0.0, 0.0],
                    "label_styles": [0.0, 0.0, 0.0],
                    "rel_grade": 0,
                }
            )
        aug_train_groups.append(
            {
                "is_primary_query": False,
                "poem_id": g["poem_id"],
                "author": g["author"],
                "dynasty": g["dynasty"],
                "length": L_g,
                "up": g["up"],
                "sample_weight": g.get("sample_weight", 1.0),
                "consensus_tier": "hard_slate_aug",
                "boundary_tags": g.get("boundary_tags", []),
                "distractor_poem_ids": [c["down_poem_id"] for c in hard_cands],
                "candidates": hard_cands,
            }
        )

    # Mine ~500 exact `2-2-3` (NOUN+NOUN + VERB+VERB + 3-char Geo) Cento groups from `7_Z/7_P_records.npy`
    # strictly excluding all val/test poem_ids and all CI anchor poems!
    import sqlite3
    from cento.constants import BUCKETS_DIR, CORPUS_DB_PATH
    z_rec_p = BUCKETS_DIR / "7_Z_records.npy"
    p_rec_p = BUCKETS_DIR / "7_P_records.npy"
    if CORPUS_DB_PATH.is_file() and z_rec_p.is_file() and p_rec_p.is_file():
        forbidden_pids: set[int] = set()
        forbidden_txts: set[str] = {"天馬來出月支窟", "春風飲餞灞陵原"}
        for u_a, v_a, _ in MANDATORY_NON_HEZHANG_ANCHORS:
            forbidden_txts.add(u_a)
            forbidden_txts.add(v_a)
        for sp_g in (val_groups, test_groups):
            for gg in sp_g:
                forbidden_pids.add(int(gg["poem_id"]))
                forbidden_txts.add(str(gg["up"]))
                for cc_g in gg["candidates"]:
                    forbidden_pids.add(int(cc_g.get("down_poem_id", -1)))
                    forbidden_txts.add(str(cc_g["down"]))

        conn_c = sqlite3.connect(f"file:{CORPUS_DB_PATH}?mode=ro", uri=True)
        try:
            for ft in list(forbidden_txts):
                for r_f in conn_c.execute("SELECT poem_id FROM lines WHERE norm_text = ?", (ft,)):
                    forbidden_pids.add(int(r_f[0]))

            z_recs = np.load(z_rec_p, mmap_mode="r")
            p_recs = np.load(p_rec_p, mmap_mode="r")
            z_upos = z_recs["char_sig"] >> 2
            z_sems = z_recs["sem_masks"]
            p_upos = p_recs["char_sig"] >> 2
            p_sems = p_recs["sem_masks"]

            # True `NOUN+NOUN + VERB+VERB + 3-char Geo/PROPN` lines
            z_pos_mask = (
                (z_upos[:, 0] == 0) & (z_upos[:, 1] == 0)
                & (z_upos[:, 2] == 2) & (z_upos[:, 3] == 2)
                & (z_upos[:, 4] <= 1) & (z_upos[:, 5] <= 1) & (z_upos[:, 6] <= 1)
                & ((z_sems[:, 6] & 2) != 0)
            )
            p_pos_mask = (
                (p_upos[:, 0] == 0) & (p_upos[:, 1] == 0)
                & (p_upos[:, 2] == 2) & (p_upos[:, 3] == 2)
                & (p_upos[:, 4] <= 1) & (p_upos[:, 5] <= 1) & (p_upos[:, 6] <= 1)
                & ((p_sems[:, 6] & 2) != 0)
            )
            # Hard pseudo-2-2-3 geo distractors (`ADV/ADP/PART+VERB` at slots 2-3 or `NUM/PRON` at slots 0-1;
            # NEVER mislabel genuine `N+N + N+N + ADJ/PROPN+PROPN` 2-2-3 nominals as generic negatives!)
            p_pse_mask = (
                (
                    ((p_upos[:, 0] == 0) & (p_upos[:, 1] == 0) & np.isin(p_upos[:, 2], [4, 7, 8, 9, 10]))
                    | np.isin(p_upos[:, 0], [4, 5, 6, 7, 8, 9, 10])
                )
                & (p_upos[:, 4] <= 1) & (p_upos[:, 5] <= 1) & (p_upos[:, 6] == 1)
                & ((p_sems[:, 6] & 2) != 0)
            )

            z_all = np.where(z_pos_mask)[0]
            p_all = np.where(p_pos_mask)[0]
            pse_all = np.where(p_pse_mask)[0]
            rng_aug.shuffle(z_all)
            rng_aug.shuffle(p_all)
            rng_aug.shuffle(pse_all)
            z_sel = [int(i) for i in z_all[:3000] if int(z_recs["poem_id"][i]) not in forbidden_pids][:900]
            p_sel = [int(i) for i in p_all[:4500] if int(p_recs["poem_id"][i]) not in forbidden_pids][:1500]
            pse_sel = [int(i) for i in pse_all[:3000] if int(p_recs["poem_id"][i]) not in forbidden_pids][:1000]

            need_lids = list({
                *[int(z_recs["line_id"][i]) for i in z_sel],
                *[int(p_recs["line_id"][i]) for i in p_sel],
                *[int(p_recs["line_id"][i]) for i in pse_sel],
            })
            txt_by_lid: dict[int, str] = {}
            for st_l in range(0, len(need_lids), 800):
                ch_l = need_lids[st_l : st_l + 800]
                for lid_db, pid_db, txt_db in conn_c.execute(
                    f"SELECT line_id, poem_id, norm_text FROM lines WHERE line_id IN ({','.join('?'*len(ch_l))}) AND length = 7",
                    ch_l,
                ):
                    if int(pid_db) not in forbidden_pids and str(txt_db) not in forbidden_txts:
                        txt_by_lid[int(lid_db)] = str(txt_db)
        finally:
            conn_c.close()

        def _rec_to_mp(rec_row: Any, txt_s: str) -> dict[str, Any]:
            r_neg = int(rec_row["rhythm_neg"])
            return {
                "norm_text": txt_s,
                "length": 7,
                "coarse_upos": [int(x) >> 2 for x in rec_row["char_sig"]],
                "sem_masks": [int(x) for x in rec_row["sem_masks"]],
                "rhythm_id": r_neg & 0x7F,
                "intra_topo_id": int(rec_row["intra_topo_id"]),
                "neg_flag": (r_neg >> 7) & 1,
            }

        ze_cento = [
            (int(z_recs["poem_id"][i]), txt_by_lid[int(z_recs["line_id"][i])], _rec_to_mp(z_recs[i], txt_by_lid[int(z_recs["line_id"][i])]))
            for i in z_sel if int(z_recs["line_id"][i]) in txt_by_lid
        ]
        ping_cento = [
            (int(p_recs["poem_id"][i]), txt_by_lid[int(p_recs["line_id"][i])], _rec_to_mp(p_recs[i], txt_by_lid[int(p_recs["line_id"][i])]))
            for i in p_sel if int(p_recs["line_id"][i]) in txt_by_lid
        ]
        ping_pseudo = [
            (int(p_recs["poem_id"][i]), txt_by_lid[int(p_recs["line_id"][i])], _rec_to_mp(p_recs[i], txt_by_lid[int(p_recs["line_id"][i])]))
            for i in pse_sel if int(p_recs["line_id"][i]) in txt_by_lid
        ]
        # Partition `ping_cento` into banquet/farewell/human-ceremony verbs vs general non-directional verbs
        banquet_farewell_chars = frozenset("飲餞宴酌送別迎留贈拜謁辭揖觴歌醉遊登臨宿望懷憶訪尋")
        social_ping = [
            x for x in ping_cento
            if any(ch in banquet_farewell_chars for ch in x[1][2:4])
        ]
        if len(social_ping) < 20:
            social_ping = [x for x in ping_cento if not any(ch in "飛下過出入落歸來去走奔流傾倒插噴" for ch in x[1][2:4])] or ping_cento

        if len(ze_cento) >= 20 and len(social_ping) >= 10 and len(ping_pseudo) >= 10 and len(tr_pool_by_len[7]) >= 10:
            n_cento_groups = min(960, max(len(ze_cento) * 2, 600))
            for gi in range(n_cento_groups):
                u_pid_c, u_txt_c, u_mp_c = ze_cento[gi % len(ze_cento)]
                src_pool = social_ping if (gi % 3 != 2) else ping_cento
                best_p = None
                for off_p in range(len(src_pool)):
                    cand_p = src_pool[(gi * 5 + off_p) % len(src_pool)]
                    if cand_p[0] != u_pid_c and not any(ch in u_txt_c and ch not in FUNCTION_CHARS for ch in cand_p[1]):
                        # Prefer cross-domain noun heads (`sem_0 & sem_0 == 0`) so model masters cross-category Cento!
                        if (int(u_mp_c["sem_masks"][0]) & int(cand_p[2]["sem_masks"][0])) == 0:
                            best_p = cand_p
                            break
                        if best_p is None:
                            best_p = cand_p
                if best_p is None:
                    continue
                ps1 = ping_pseudo[(gi * 3) % len(ping_pseudo)]
                ps2 = ping_pseudo[(gi * 3 + 1) % len(ping_pseudo)]
                rd7 = tr_pool_by_len[7][int(rng_aug.integers(0, len(tr_pool_by_len[7])))]
                ef_4c = build_explicit_features_batch(
                    [u_mp_c] * 4,
                    [best_p[2], ps1[2], ps2[2], rd7[2]],
                    ccpoem_cos=[0.16, 0.34, 0.31, 0.25],
                )
                cands_c = [
                    {
                        "role_in_group": "v_cento_223_geo_pos",
                        "down": best_p[1],
                        "down_poem_id": best_p[0],
                        "explicit_feats": [round(float(v), 5) for v in ef_4c[0]],
                        "label_s_syn": 0.97,
                        "label_s_sem": 0.94,
                        "label_defects": [0.0, 0.0, 0.0],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 3,
                    },
                    {
                        "role_in_group": "v_pseudo_nonverb_geo",
                        "down": ps1[1],
                        "down_poem_id": ps1[0],
                        "explicit_feats": [round(float(v), 5) for v in ef_4c[1]],
                        "label_s_syn": 0.30,
                        "label_s_sem": 0.18,
                        "label_defects": [0.0, 0.0, 0.5],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 0,
                    },
                    {
                        "role_in_group": "v_pseudo_nonverb_geo2",
                        "down": ps2[1],
                        "down_poem_id": ps2[0],
                        "explicit_feats": [round(float(v), 5) for v in ef_4c[2]],
                        "label_s_syn": 0.26,
                        "label_s_sem": 0.15,
                        "label_defects": [0.0, 0.0, 0.5],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 0,
                    },
                    {
                        "role_in_group": "v_rand",
                        "down": rd7[0],
                        "down_poem_id": rd7[1],
                        "explicit_feats": [round(float(v), 5) for v in ef_4c[3]],
                        "label_s_syn": 0.14,
                        "label_s_sem": 0.08,
                        "label_defects": [0.0, 0.0, 0.0],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 0,
                    },
                ]
                aug_train_groups.append(
                    {
                        "is_primary_query": False,
                        "poem_id": u_pid_c,
                        "author": "集句對比",
                        "dynasty": "唐宋",
                        "length": 7,
                        "up": u_txt_c,
                        "sample_weight": 1.35,
                        "consensus_tier": "cento_223_geo_aug",
                        "boundary_tags": [],
                        "distractor_poem_ids": [c["down_poem_id"] for c in cands_c],
                        "candidates": cands_c,
                    }
                )

        v050_adv_groups, v050_adv_counts = _mine_v050_four_class_adversarial_groups(
            forbidden_pids=forbidden_pids,
            forbidden_txts=forbidden_txts,
            tr_pool_by_len=tr_pool_by_len,
            rng=rng_aug,
        )
        if v050_adv_groups:
            aug_train_groups.extend(v050_adv_groups)
            print(f"[M5] Injected {len(v050_adv_groups)} v0.5.0 4-class adversarial groups: {v050_adv_counts}", flush=True)

    assert_zero_poem_leakage({"train": aug_train_groups, "val": val_groups, "test": test_groups})
    print(f"[M5] Training Round 1 (`v1`) on {len(aug_train_groups)} groups ({len(aug_train_groups)*4} pairs) using {device}...", flush=True)
    best_model = MultiTaskCrossEncoder("hfl/rbt3").to(device)
    hist_v1 = _fit_grouped_epochs(
        best_model,
        aug_train_groups,
        tokenizer,
        device=device,
        epochs=epochs_per_round,
        batch_groups=32,
        lr_enc=4e-5,
        lr_head=2.5e-4,
        seed=seed,
    )
    val_v1 = evaluate_reranker_and_gates(best_model, val_groups, tokenizer, device=device, online_profiler=online_profiler, seed=seed)
    print(f"[M5] Round `v1` val nDCG@20={val_v1['ndcg20_wt0']} (baseline={val_v1['baseline_ndcg20']}), false-kill={val_v1['hezhang_false_kill_rate']}", flush=True)
    best_state = copy.deepcopy(best_model.state_dict())
    best_val = val_v1
    best_round_name = "v1"

    round_logs: list[dict[str, Any]] = [
        {"round": "v1", "train_history": hist_v1, "val_metrics": val_v1, "accepted": True}
    ]

    # Self-Training Rounds (`v1 -> v2 [-> v3]`) with automatic rollback guard (§4.3, §5.3)
    for r_idx in range(1, self_train_rounds + 1):
        r_name = f"v{r_idx + 1}"
        print(f"[M5] Self-Training Round {r_idx} (`{r_name}`) with rollback guard...", flush=True)

        # Re-weight / refresh training confidence using current `best_model` predictions (and re-run consensus if pool in memory)
        if cached_pool is not None and r_idx == 1:
            consensus_r = run_three_judge_consensus(
                pool=cached_pool,
                judge2_model=best_model,
                duiyun_path=duiyun_file,
                synonym_pairs=cached_syn_set,
                mining_stats=cached_mining_stats,
                output_report_path=consensus_report_path,
            )
            # Refresh sample_weights on existing train_groups by poem_id/up without changing split membership!
            weight_lookup = {x["up"]: float(x["sample_weight"]) for x in consensus_r["adopted_positives"]}
            refreshed_train = copy.deepcopy(aug_train_groups)
            for g in refreshed_train:
                if g["up"] in weight_lookup:
                    g["sample_weight"] = weight_lookup[g["up"]]
        else:
            refreshed_train = copy.deepcopy(aug_train_groups)
            _attach_predictions_to_groups(best_model, refreshed_train, tokenizer, device=device)
            for g in refreshed_train:
                c0 = g["candidates"][0]
                if c0.get("rel_grade", 0) >= 2:
                    # Smooth soft-label distillation blend (80% consensus gold + 20% teacher self-prediction)
                    c0["label_s_syn"] = round(0.80 * c0["label_s_syn"] + 0.20 * c0["pred_s_syn"], 4)
                    c0["label_s_sem"] = round(0.80 * c0["label_s_sem"] + 0.20 * c0["pred_s_sem"], 4)

        cand_model = MultiTaskCrossEncoder("hfl/rbt3").to(device)
        cand_model.load_state_dict(copy.deepcopy(best_state))
        hist_r = _fit_grouped_epochs(
            cand_model,
            refreshed_train,
            tokenizer,
            device=device,
            epochs=2,
            batch_groups=32,
            lr_enc=1.2e-5,
            lr_head=6e-5,
            seed=seed + r_idx * 17,
        )
        val_r = evaluate_reranker_and_gates(cand_model, val_groups, tokenizer, device=device, online_profiler=online_profiler, seed=seed)

        improved_ndcg = val_r["ndcg20_wt0"] >= best_val["ndcg20_wt0"] - 1e-5
        fk_ok = (val_r["hezhang_false_kill_rate"] <= 0.02) and (
            best_val["hezhang_false_kill_rate"] > 0.02
            or val_r["hezhang_false_kill_rate"] <= best_val["hezhang_false_kill_rate"] + 1e-5
        )
        if improved_ndcg and fk_ok:
            best_state = copy.deepcopy(cand_model.state_dict())
            best_model.load_state_dict(best_state)
            best_val = val_r
            best_round_name = r_name
            round_logs.append({"round": r_name, "train_history": hist_r, "val_metrics": val_r, "accepted": True, "rolled_back": False})
        else:
            print(
                f"[M5] Rollback triggered on `{r_name}` (val nDCG@20 {val_r['ndcg20_wt0']} vs {best_val['ndcg20_wt0']}, "
                f"false-kill {val_r['hezhang_false_kill_rate']} vs {best_val['hezhang_false_kill_rate']}); keeping `{best_round_name}`.",
                flush=True,
            )
            best_model.load_state_dict(best_state)
            round_logs.append({"round": r_name, "train_history": hist_r, "val_metrics": val_r, "accepted": False, "rolled_back": True})
            break

    # Final Blind Test Gate Evaluation (Bootstrap p < 0.01 & False-Kill <= 2%)
    best_model.load_state_dict(best_state)
    test_metrics = evaluate_reranker_and_gates(
        best_model, test_groups, tokenizer, device=device, online_profiler=online_profiler, n_bootstrap=2000, seed=seed + 99
    )

    assert test_metrics["ndcg20_wt0"] > test_metrics["baseline_ndcg20"], (
        f"M5 test nDCG@20 ({test_metrics['ndcg20_wt0']}) failed to beat M2 baseline ({test_metrics['baseline_ndcg20']})"
    )
    assert test_metrics["bootstrap_p_value"] < 0.01, (
        f"Bootstrap p-value ({test_metrics['bootstrap_p_value']}) >= 0.01 significance threshold!"
    )
    assert test_metrics["hezhang_false_kill_rate"] <= 0.02, (
        f"Hezhang false-kill rate ({test_metrics['hezhang_false_kill_rate']}) breached <= 2% redline!"
    )

    # Save PyTorch checkpoint & export quantized ONNX INT8 model (`<120ms` for 120 pairs)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / "reranker_best.pt"
    torch.save({"model_state_dict": {k: v.cpu() for k, v in best_state.items()}, "selected_round": best_round_name}, str(ckpt_path))

    onnx_stats = export_reranker_onnx_int8(best_model, output_onnx_path=MODELS_DIR / "reranker_int8.onnx")
    assert onnx_stats["batch_120_median_ms"] < 120.0, (
        f"ONNX INT8 120-pair CPU latency ({onnx_stats['batch_120_median_ms']}ms) exceeded 120ms budget!"
    )

    # Attach validation predictions and export ~2,000 calibration assertions for M6 Optuna
    best_model.to(device)
    _attach_predictions_to_groups(best_model, val_groups, tokenizer, device=device)
    calib_path = export_calibration_pairs_json(val_groups, output_path=DATASETS_DIR / "calibration_pairs.json", target_total=2000, seed=seed)

    report = {
        "selected_round": best_round_name,
        "device": str(device),
        "elapsed_sec": round(time.time() - t_start, 2),
        "self_training_rounds": round_logs,
        "val_metrics": best_val,
        "test_metrics": test_metrics,
        "onnx_export": onnx_stats,
        "calibration_pairs_path": str(calib_path),
    }
    (DATASETS_DIR / "m5_training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"selected_round": best_round_name, "test_metrics": test_metrics, "onnx_export": onnx_stats}, ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train M5 Multi-Task Cross-Encoder & export ONNX INT8.")
    parser.add_argument("--rebuild-dataset", action="store_true", help="Force rebuild M3 consensus & grouped datasets.")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs for initial round v1.")
    parser.add_argument("--self-train-rounds", type=int, default=2, help="Max self-training rounds with rollback guard.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_full_m3_m5_pipeline(
        rebuild_dataset=args.rebuild_dataset,
        epochs_per_round=args.epochs,
        self_train_rounds=args.self_train_rounds,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
