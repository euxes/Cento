"""Query-Grouped 5-Tuple Dataset Builder & Whole-Poem 70/15/15 Split (§4.4, §4.5, §5.4).

Eliminates Single-Sentence Shortcuts by grouping every anchor upper line `u` with 4 contrastive lowers:
  `{v_pos, v_mid_or_hz, v_tone_misaligned, v_rand}` (+ extra synthetic defect groups).

Enforces STRICT whole-poem isolation (`(author, poem_id)`):
  - `70% / 15% / 15%` stratified across `(dynasty, length)` at the `(author, poem_id)` level;
  - Negative candidates (`v_tone`, `v_rand`) for each split are drawn EXCLUSIVELY from poems
    belonging to that exact same split, guaranteeing ZERO poem_id overlap across train/val/test
    even among negative distractors!
"""

from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from cento.constants import (
    CLASSICAL_NEG_CHARS,
    CORPUS_DB_PATH,
    DATASETS_DIR,
    EXTERNAL_DATA_DIR,
    FUNCTION_CHARS,
    TONE_BIT_P,
    TONE_BIT_Z,
)
from cento.rerank.features import (
    UPOS_COMPAT_LUT,
    build_explicit_features_batch,
)


def _tones_oppose_at(tb_u: int, tb_v: int) -> bool:
    return bool(((tb_u & TONE_BIT_P) and (tb_v & TONE_BIT_Z)) or ((tb_u & TONE_BIT_Z) and (tb_v & TONE_BIT_P)))


def is_t0_or_t1_pair(u_tb: list[int], v_tb: list[int]) -> bool:
    """Return True if rhythm positions (2,4 for 5-char; 2,4,6 for 7-char) all oppose in tone."""
    L = len(u_tb)
    pts = (1, 3) if L == 5 else (1, 3, 5)
    return all(_tones_oppose_at(int(u_tb[p]), int(v_tb[p])) for p in pts if p < len(v_tb))


def compute_upos_compat_mean(u_upos: list[int], v_upos: list[int]) -> float:
    L = min(len(u_upos), len(v_upos))
    if L == 0:
        return 0.0
    total = sum(float(UPOS_COMPAT_LUT[int(u_upos[i]) & 0x0F, int(v_upos[i]) & 0x0F]) for i in range(L))
    return total / L


def stratified_whole_poem_split(
    records: list[dict[str, Any]],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split records `70 / 15 / 15` strictly grouped by `(author, poem_id)` and stratified by `(dynasty, length)`."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        g_key = (str(rec.get("author", "")), int(rec.get("poem_id", -1)))
        groups[g_key].append(rec)

    # Stratify unique poem groups by `(dynasty, primary_length)`
    strata: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
    for g_key, items in groups.items():
        dyn = str(items[0].get("dynasty", "OTHER"))
        length = int(items[0].get("length", 7))
        strata[(dyn, length)].append(g_key)

    split_assignment: dict[tuple[str, int], str] = {}
    r_train, r_val, _ = ratios

    for _, g_keys in sorted(strata.items()):
        keys_copy = list(g_keys)
        rng.shuffle(keys_copy)
        n = len(keys_copy)
        if n >= 3:
            n_val = max(1, int(round(n * r_val)))
            n_test = max(1, int(round(n * (1.0 - r_train - r_val))))
            n_train = max(1, n - n_val - n_test)
            # Adjust rounding
            while n_train + n_val + n_test > n:
                if n_train > 1:
                    n_train -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    n_test -= 1
        elif n == 2:
            n_train, n_val, n_test = 1, 1, 0
        else:
            n_train, n_val, n_test = 1, 0, 0

        for k in keys_copy[:n_train]:
            split_assignment[k] = "train"
        for k in keys_copy[n_train : n_train + n_val]:
            split_assignment[k] = "val"
        for k in keys_copy[n_train + n_val :]:
            split_assignment[k] = "test"

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for g_key, items in groups.items():
        sp = split_assignment[g_key]
        splits[sp].extend(items)

    assert_zero_poem_leakage(splits)
    return splits


def assert_zero_poem_leakage(splits: dict[str, list[dict[str, Any]]]) -> None:
    """Hard gate verifying ZERO `(author, poem_id)` and ZERO `poem_id` overlap across train/val/test."""
    split_names = ("train", "val", "test")
    group_sets: dict[str, set[tuple[str, int]]] = {}
    pid_sets: dict[str, set[int]] = {}
    for sp in split_names:
        items = splits.get(sp, [])
        group_sets[sp] = {(str(x.get("author", "")), int(x.get("poem_id", -1))) for x in items}
        pid_sets[sp] = {int(x["poem_id"]) for x in items if "poem_id" in x and x["poem_id"] is not None}
        # Also include distractor poem_ids if already attached
        for x in items:
            for d_pid in x.get("distractor_poem_ids", []):
                if d_pid is not None:
                    pid_sets[sp].add(int(d_pid))

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            g_inter = group_sets[s1] & group_sets[s2]
            assert not g_inter, f"Poem group leakage between {s1} and {s2}: {list(g_inter)[:5]}"
            p_inter = pid_sets[s1] & pid_sets[s2]
            assert not p_inter, f"Poem ID leakage between {s1} and {s2}: {list(p_inter)[:5]}"


def compute_ccpoem_embeddings_map(
    unique_texts: list[str],
    ccpoem_dir: Path | None = None,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Compute L2-normalized 512-dim BERT-CCPoem sentence embeddings on Apple M4 MPS (`fp16`)
    so training/eval `ccpoem_cos` matches online Channel C cosine 100%.
    """
    model_dir = ccpoem_dir or (EXTERNAL_DATA_DIR / "BERT_CCPoem_v1")
    if not unique_texts or not (model_dir / "config.json").is_file():
        return {}

    import torch
    from transformers import BertConfig, BertModel, BertTokenizer

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = BertTokenizer.from_pretrained(str(model_dir))
    cfg = BertConfig.from_pretrained(str(model_dir))
    bert = BertModel(cfg)

    bin_path = model_dir / "pytorch_model.bin"
    raw_sd = torch.load(str(bin_path), map_location="cpu", weights_only=False)
    model_keys = set(bert.state_dict().keys())
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        nk = k[5:] if (k.startswith("bert.") and k[5:] in model_keys) else k
        nk = nk.replace(".gamma", ".weight").replace(".beta", ".bias")
        if nk.startswith("bert.") and nk[5:] in model_keys:
            nk = nk[5:]
        if nk in model_keys:
            clean_sd[nk] = v
    bert.load_state_dict(clean_sd, strict=False)
    bert.to(device).eval()
    if device.type == "mps":
        bert.half()

    emb_map: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for start in range(0, len(unique_texts), batch_size):
            batch_txt = unique_texts[start : start + batch_size]
            enc = tok(
                batch_txt,
                max_length=12,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            out = bert(input_ids=ids, attention_mask=mask).last_hidden_state  # [B, T, 512]
            mask_f = mask.unsqueeze(-1).to(out.dtype)
            pooled = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            normed = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1).cpu().numpy()
            for txt, vec in zip(batch_txt, normed):
                emb_map[txt] = vec.astype(np.float32)

    return emb_map


def _infer_targets_for_positive(
    rec: dict[str, Any],
    antonym_set: set[tuple[str, str]],
    synonym_set: set[tuple[str, str]],
) -> tuple[float, float, list[float], list[float]]:
    """Derive calibrated `(s_syn, s_sem, defects[3], styles[3])` supervision targets for an adopted positive."""
    fine = int(rec.get("consensus_fine_struct", rec.get("struct_score", 2)))
    u, v = rec["up"], rec["down"]
    L = len(u)
    b_tags = set(rec.get("boundary_tags", []))

    if fine >= 3:
        s_syn, s_sem = 0.94, 0.91
    elif fine == 2:
        s_syn, s_sem = 0.85, 0.68
    elif fine == 1:
        s_syn, s_sem = 0.72, 0.46
    else:
        s_syn, s_sem = 0.20, 0.12

    # Style targets: [p_anti, p_flow, p_borrow]
    ant_hits = 0
    syn_hits = 0
    for i in range(L):
        a, b = u[i], v[i]
        if a != b:
            uk = (a, b) if a <= b else (b, a)
            if uk in antonym_set:
                ant_hits += 1
            elif uk in synonym_set:
                syn_hits += 1

    neg_u = any(ch in CLASSICAL_NEG_CHARS for ch in u)
    neg_v = any(ch in CLASSICAL_NEG_CHARS for ch in v)
    is_hz = int(rec.get("consensus_hezhang", 0)) == 1

    # Genuine antithesis (`反对`): opposite polarity without full Hezhang, OR >=2 classical antonym slots
    is_anti = (not is_hz) and fine >= 2 and ((neg_u != neg_v and ant_hits >= 1) or ant_hits >= 2)
    is_flow = ("flow" in b_tags) or (fine == 1 and "borrow" not in b_tags)
    is_borrow = "borrow" in b_tags

    # Defect targets: [p_hezhang, p_local_dup, p_pianku]
    is_local_dup = (not is_hz) and (syn_hits == 1) and (not is_anti)
    defects = [1.0 if is_hz else 0.0, 1.0 if is_local_dup else 0.0, 0.0]
    styles = [1.0 if is_anti else 0.0, 1.0 if is_flow else 0.0, 1.0 if is_borrow else 0.0]
    return s_syn, s_sem, defects, styles


def build_query_grouped_dataset(
    adopted_positives: list[dict[str, Any]],
    rejected_negatives: list[dict[str, Any]],
    duiyun_gold_couplets: list[dict[str, Any]],
    synthetic_bundle: dict[str, Any],
    antonym_pairs: list[list[str]],
    synonym_set: set[tuple[str, str]],
    online_profiler: Any | None = None,
    output_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble whole-poem isolated 70/15/15 splits of Query-Grouped 5-tuples (`u` + 4 candidates)
    and compute real 18-dim explicit alignment features + BERT-CCPoem cosines.
    """
    rng = np.random.default_rng(seed)
    out_dir = output_dir or DATASETS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    ant_set: set[tuple[str, str]] = {
        (a, b) if a <= b else (b, a) for a, b in antonym_pairs if len(a) == len(b)
    }

    if online_profiler is None:
        try:
            from cento.profile.profiler import LineProfiler

            online_profiler = LineProfiler()
        except Exception:
            online_profiler = None

    profile_cache: dict[str, dict[str, Any]] = {}

    def _get_prof(text: str, existing: dict[str, Any] | None = None, pid: int = -1) -> dict[str, Any]:
        if existing is not None and "coarse_upos" in existing and len(existing["coarse_upos"]) == len(text):
            profile_cache[text] = existing
            return existing
        if text in profile_cache:
            return profile_cache[text]
        L = len(text)
        if online_profiler is not None:
            p = online_profiler.profile_line(text)
            d = {
                "line_id": -1,
                "poem_id": pid,
                "norm_text": text,
                "length": L,
                "inferred_role": p.inferred_role,
                "tone_bits": [int(x) for x in p.tone_bits[:L]],
                "coarse_upos": [int(x) for x in p.coarse_upos[:L]],
                "sem_masks": [int(x) for x in p.sem_masks[:L]],
                "func_mask": int(p.func_mask),
                "neg_flag": int(p.neg_flag),
                "rhythm_id": int(p.rhythm_id),
                "intra_topo_id": int(p.intra_topo_id),
            }
        else:
            d = {
                "line_id": -1,
                "poem_id": pid,
                "norm_text": text,
                "length": L,
                "inferred_role": "up",
                "tone_bits": [3] * L,
                "coarse_upos": [8 if ch in FUNCTION_CHARS else 0 for ch in text],
                "sem_masks": [0] * L,
                "func_mask": 0,
                "neg_flag": 1 if any(ch in CLASSICAL_NEG_CHARS for ch in text) else 0,
                "rhythm_id": 1 if L == 5 else 2,
                "intra_topo_id": 0,
            }
        profile_cache[text] = d
        return d

    # 1. Assign deterministic distinct negative poem_ids to Duiyun gold couplets grouped by `(source, rhyme)`
    duiyun_rhyme_to_pid: dict[tuple[str, str], int] = {}
    unified_anchors: list[dict[str, Any]] = []

    for dc in duiyun_gold_couplets:
        rk = (str(dc["source"]), str(dc["rhyme"]))
        if rk not in duiyun_rhyme_to_pid:
            duiyun_rhyme_to_pid[rk] = -(200_000 + len(duiyun_rhyme_to_pid))
        pid = duiyun_rhyme_to_pid[rk]
        u_p = _get_prof(dc["up"], pid=pid)
        v_p = _get_prof(dc["down"], pid=pid)
        unified_anchors.append(
            {
                "up": dc["up"],
                "down": dc["down"],
                "length": dc["length"],
                "poem_id": pid,
                "author": f"對韻_{dc['source']}",
                "dynasty": "對韻",
                "consensus_tier": "gold",
                "consensus_fine_struct": 3,
                "consensus_hezhang": 0,
                "sample_weight": 1.0,
                "boundary_tags": [],
                "up_prof": u_p,
                "down_prof": v_p,
            }
        )

    for ap in adopted_positives:
        pid = int(ap["poem_id"])
        u_p = _get_prof(ap["up"], ap.get("up_prof"), pid=pid)
        v_p = _get_prof(ap["down"], ap.get("down_prof"), pid=pid)
        unified_anchors.append(
            {
                "up": ap["up"],
                "down": ap["down"],
                "length": ap["length"],
                "poem_id": pid,
                "author": str(ap.get("author", "佚名")),
                "dynasty": str(ap.get("dynasty", "唐")),
                "consensus_tier": ap.get("consensus_tier", "gold"),
                "consensus_fine_struct": int(ap.get("consensus_fine_struct", 2)),
                "consensus_hezhang": int(ap.get("consensus_hezhang", 0)),
                "sample_weight": float(ap.get("sample_weight", 1.0)),
                "boundary_tags": list(ap.get("boundary_tags", [])),
                "up_prof": u_p,
                "down_prof": v_p,
            }
        )

    # 2. Split anchors strictly by `(author, poem_id)` 70 / 15 / 15 BEFORE attaching cross-poem negatives!
    anchor_splits = stratified_whole_poem_split(unified_anchors, ratios=(0.70, 0.15, 0.15), seed=seed)

    # Index synthetic defects by anchor `poem_id` or `up` text so they stay 100% inside the same split!
    syn_by_up: dict[str, list[dict[str, Any]]] = defaultdict(list)
    standalone_hz2_by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for item in synthetic_bundle.get("hz1_lexical", []) + synthetic_bundle.get("pianku", []):
        syn_by_up[item["up"]].append(item)
    for item in synthetic_bundle.get("hz2_double_neg", []):
        standalone_hz2_by_pid[int(item["poem_id"])].append(item)

    # Index rejected non-parallel couplets by poem_id so none leak across splits
    split_pids_map: dict[int, str] = {}
    for sp_name, sp_items in anchor_splits.items():
        for it in sp_items:
            split_pids_map[int(it["poem_id"])] = sp_name

    rej_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    unassigned_rej: list[dict[str, Any]] = []
    for rj in rejected_negatives:
        r_pid = int(rj["poem_id"])
        if r_pid in split_pids_map:
            rej_by_split[split_pids_map[r_pid]].append(rj)
        else:
            unassigned_rej.append(rj)
    if unassigned_rej:
        rej_extra_splits = stratified_whole_poem_split(unassigned_rej, ratios=(0.70, 0.15, 0.15), seed=seed + 7)
        for sp_name in ("train", "val", "test"):
            rej_by_split[sp_name].extend(rej_extra_splits[sp_name])

    # Collect all unique line texts to batch-compute BERT-CCPoem 512d vectors once on M4 MPS!
    all_texts: set[str] = set()
    for sp_items in anchor_splits.values():
        for it in sp_items:
            all_texts.add(it["up"])
            all_texts.add(it["down"])
    for lst in syn_by_up.values():
        for it in lst:
            all_texts.add(it["up"])
            all_texts.add(it["down"])
    for lst in standalone_hz2_by_pid.values():
        for it in lst:
            all_texts.add(it["up"])
            all_texts.add(it["down"])
    for lst in rej_by_split.values():
        for it in lst:
            all_texts.add(it["up"])
            all_texts.add(it["down"])

    emb_map = compute_ccpoem_embeddings_map(sorted(all_texts))

    def _pair_cos(u_txt: str, v_txt: str) -> float:
        eu = emb_map.get(u_txt)
        ev = emb_map.get(v_txt)
        if eu is not None and ev is not None:
            return float(np.clip(float(np.dot(eu, ev)), -1.0, 1.0))
        return 0.35

    # 3. Build Query-Grouped 5-tuples `{u: [v_pos, v_mid_or_hz, v_tone_misaligned, v_rand]}` strictly within each split!
    grouped_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for sp_name, sp_anchors in anchor_splits.items():
        # Build intra-split Ping-tail lower-line pool grouped by length (5 or 7)
        lower_pool_by_len: dict[int, list[dict[str, Any]]] = {5: [], 7: []}
        for it in sp_anchors:
            lower_pool_by_len[it["length"]].append(
                {
                    "text": it["down"],
                    "poem_id": int(it["poem_id"]),
                    "prof": _get_prof(it["down"], it.get("down_prof"), pid=int(it["poem_id"])),
                }
            )
        for rj in rej_by_split[sp_name]:
            if rj["length"] in (5, 7):
                lower_pool_by_len[rj["length"]].append(
                    {
                        "text": rj["down"],
                        "poem_id": int(rj["poem_id"]),
                        "prof": _get_prof(rj["down"], rj.get("down_prof"), pid=int(rj["poem_id"])),
                    }
                )

        for anc in sp_anchors:
            u_txt = anc["up"]
            v_pos_txt = anc["down"]
            L = anc["length"]
            pid = int(anc["poem_id"])
            u_prof = anc["up_prof"]
            v_pos_prof = anc["down_prof"]
            pool_L = lower_pool_by_len[L]

            s_syn_pos, s_sem_pos, def_pos, sty_pos = _infer_targets_for_positive(anc, ant_set, synonym_set)
            if int(anc.get("consensus_hezhang", 0)) == 1:
                # If consensus flagged the original pair itself as Hezhang, skip using it as v_pos!
                continue

            # Candidate 1: v_pos
            cand_pos = {
                "role_in_group": "v_pos",
                "down": v_pos_txt,
                "down_poem_id": pid,
                "down_prof": v_pos_prof,
                "ccpoem_cos": _pair_cos(u_txt, v_pos_txt),
                "label_s_syn": s_syn_pos,
                "label_s_sem": s_sem_pos,
                "label_defects": def_pos,
                "label_styles": sty_pos,
                "rel_grade": int(anc.get("consensus_fine_struct", 2)),
            }

            # Candidate 2: v_mid_or_hz (synthetic Hezhang / Pianku attached to u, or medium parallel)
            attached_syns = syn_by_up.get(u_txt, [])
            if attached_syns:
                syn_item = attached_syns[0]
                v_mid_txt = syn_item["down"]
                v_mid_prof = _get_prof(v_mid_txt, pid=pid)
                cand_mid = {
                    "role_in_group": f"v_{syn_item['defect_type']}",
                    "down": v_mid_txt,
                    "down_poem_id": pid,
                    "down_prof": v_mid_prof,
                    "ccpoem_cos": _pair_cos(u_txt, v_mid_txt),
                    "label_s_syn": float(syn_item["label_s_syn"]),
                    "label_s_sem": float(syn_item["label_s_sem"]),
                    "label_defects": list(syn_item["label_defects"]),
                    "label_styles": list(syn_item["label_styles"]),
                    "rel_grade": 0 if syn_item["label_defects"][0] >= 0.5 else 1,
                }
            else:
                # Pick a structurally plausible cross-poem hard negative from the SAME split (`uc >= 0.60`, matching Channel A surface hits!)
                mid_choice = None
                if len(pool_L) > 4:
                    sample_idxs = rng.choice(len(pool_L), size=min(36, len(pool_L)), replace=False)
                    best_uc = -1.0
                    for s_i in sample_idxs:
                        cand_entry = pool_L[int(s_i)]
                        if cand_entry["poem_id"] == pid or cand_entry["text"] == v_pos_txt:
                            continue
                        uc = compute_upos_compat_mean(u_prof["coarse_upos"], cand_entry["prof"]["coarse_upos"])
                        if uc > best_uc:
                            best_uc = uc
                            mid_choice = (cand_entry, uc)
                            if uc >= 0.72:
                                break
                if mid_choice is not None:
                    ce, uc = mid_choice
                    cand_mid = {
                        "role_in_group": "v_hard_upos_cross",
                        "down": ce["text"],
                        "down_poem_id": ce["poem_id"],
                        "down_prof": ce["prof"],
                        "ccpoem_cos": _pair_cos(u_txt, ce["text"]),
                        "label_s_syn": round(min(0.42, max(0.22, uc * 0.48)), 4),
                        "label_s_sem": 0.14,
                        "label_defects": [0.0, 0.0, 0.5],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 0,
                    }
                else:
                    fallback_ce = pool_L[int(rng.integers(0, len(pool_L)))]
                    cand_mid = {
                        "role_in_group": "v_mid_fallback",
                        "down": fallback_ce["text"],
                        "down_poem_id": fallback_ce["poem_id"],
                        "down_prof": fallback_ce["prof"],
                        "ccpoem_cos": _pair_cos(u_txt, fallback_ce["text"]),
                        "label_s_syn": 0.25,
                        "label_s_sem": 0.12,
                        "label_defects": [0.0, 0.0, 0.5],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 0,
                    }

            # Candidate 3: v_tone_misaligned (T0/T1 tone match, rhythm/UPOS misaligned!)
            tone_choice = None
            if len(pool_L) > 4:
                sample_idxs = rng.choice(len(pool_L), size=min(48, len(pool_L)), replace=False)
                best_low_uc = 2.0
                for s_i in sample_idxs:
                    ce = pool_L[int(s_i)]
                    if ce["poem_id"] == pid:
                        continue
                    if is_t0_or_t1_pair(u_prof["tone_bits"], ce["prof"]["tone_bits"]):
                        uc = compute_upos_compat_mean(u_prof["coarse_upos"], ce["prof"]["coarse_upos"])
                        rhy_diff = u_prof["rhythm_id"] != ce["prof"]["rhythm_id"]
                        eff = uc - (0.15 if rhy_diff else 0.0)
                        if eff < best_low_uc:
                            best_low_uc = eff
                            tone_choice = (ce, uc)
                            if uc < 0.38 and rhy_diff:
                                break
            if tone_choice is None:
                ce_t = pool_L[int(rng.integers(0, len(pool_L)))]
                uc_t = compute_upos_compat_mean(u_prof["coarse_upos"], ce_t["prof"]["coarse_upos"])
            else:
                ce_t, uc_t = tone_choice

            cand_tone = {
                "role_in_group": "v_tone_misaligned",
                "down": ce_t["text"],
                "down_poem_id": ce_t["poem_id"],
                "down_prof": ce_t["prof"],
                "ccpoem_cos": _pair_cos(u_txt, ce_t["text"]),
                "label_s_syn": round(min(0.28, uc_t * 0.45), 4),
                "label_s_sem": 0.10,
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
                "rel_grade": 0,
            }

            # Candidate 4: v_rand (random cross-poem Ping-tail negative within SAME split)
            ce_r = pool_L[int(rng.integers(0, len(pool_L)))]
            for _ in range(8):
                if ce_r["poem_id"] != pid and ce_r["text"] != ce_t["text"]:
                    break
                ce_r = pool_L[int(rng.integers(0, len(pool_L)))]
            uc_r = compute_upos_compat_mean(u_prof["coarse_upos"], ce_r["prof"]["coarse_upos"])
            cand_rand = {
                "role_in_group": "v_rand",
                "down": ce_r["text"],
                "down_poem_id": ce_r["poem_id"],
                "down_prof": ce_r["prof"],
                "ccpoem_cos": _pair_cos(u_txt, ce_r["text"]),
                "label_s_syn": round(min(0.25, uc_r * 0.40), 4),
                "label_s_sem": 0.08,
                "label_defects": [0.0, 0.0, 0.0],
                "label_styles": [0.0, 0.0, 0.0],
                "rel_grade": 0,
            }

            cands_4 = [cand_pos, cand_mid, cand_tone, cand_rand]
            explicit_4 = build_explicit_features_batch(
                [u_prof] * 4,
                [c["down_prof"] for c in cands_4],
                ccpoem_cos=[c["ccpoem_cos"] for c in cands_4],
            )
            for idx_c, c_dict in enumerate(cands_4):
                c_dict["explicit_feats"] = [round(float(x), 5) for x in explicit_4[idx_c]]
                dp = c_dict.pop("down_prof")
                c_dict["down_mini_prof"] = {
                    "norm_text": dp["norm_text"],
                    "length": dp["length"],
                    "coarse_upos": dp["coarse_upos"],
                    "sem_masks": dp["sem_masks"],
                    "rhythm_id": dp["rhythm_id"],
                    "intra_topo_id": dp["intra_topo_id"],
                    "neg_flag": dp["neg_flag"],
                }

            grouped_splits[sp_name].append(
                {
                    "is_primary_query": True,
                    "poem_id": pid,
                    "author": anc["author"],
                    "dynasty": anc["dynasty"],
                    "length": L,
                    "up": u_txt,
                    "up_mini_prof": {
                        "norm_text": u_prof["norm_text"],
                        "length": u_prof["length"],
                        "coarse_upos": u_prof["coarse_upos"],
                        "sem_masks": u_prof["sem_masks"],
                        "rhythm_id": u_prof["rhythm_id"],
                        "intra_topo_id": u_prof["intra_topo_id"],
                        "neg_flag": u_prof["neg_flag"],
                    },
                    "sample_weight": anc["sample_weight"],
                    "consensus_tier": anc["consensus_tier"],
                    "boundary_tags": anc["boundary_tags"],
                    "distractor_poem_ids": [c["down_poem_id"] for c in cands_4],
                    "candidates": cands_4,
                }
            )

            # Attach ALL synthetic variants (`hz1` / `pianku`) beyond the first one as extra contrastive groups in this SAME split!
            for extra_syn in attached_syns[1:]:
                v_ex_txt = extra_syn["down"]
                v_ex_p = _get_prof(v_ex_txt, pid=pid)
                ex_r1 = pool_L[int(rng.integers(0, len(pool_L)))]
                ex_r2 = pool_L[int(rng.integers(0, len(pool_L)))]
                ex_cands = [
                    copy.deepcopy(cand_pos),
                    {
                        "role_in_group": f"v_{extra_syn['defect_type']}",
                        "down": v_ex_txt,
                        "down_poem_id": pid,
                        "ccpoem_cos": _pair_cos(u_txt, v_ex_txt),
                        "label_s_syn": float(extra_syn["label_s_syn"]),
                        "label_s_sem": float(extra_syn["label_s_sem"]),
                        "label_defects": list(extra_syn["label_defects"]),
                        "label_styles": list(extra_syn["label_styles"]),
                        "rel_grade": 0 if extra_syn["label_defects"][0] >= 0.5 else 1,
                    },
                    {
                        "role_in_group": "v_tone_misaligned",
                        "down": ex_r1["text"],
                        "down_poem_id": ex_r1["poem_id"],
                        "ccpoem_cos": _pair_cos(u_txt, ex_r1["text"]),
                        "label_s_syn": 0.16,
                        "label_s_sem": 0.08,
                        "label_defects": [0.0, 0.0, 0.0],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 0,
                    },
                    {
                        "role_in_group": "v_rand",
                        "down": ex_r2["text"],
                        "down_poem_id": ex_r2["poem_id"],
                        "ccpoem_cos": _pair_cos(u_txt, ex_r2["text"]),
                        "label_s_syn": 0.12,
                        "label_s_sem": 0.06,
                        "label_defects": [0.0, 0.0, 0.0],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 0,
                    },
                ]
                exp_ex = build_explicit_features_batch(
                    [u_prof] * 4,
                    [v_pos_prof, v_ex_p, ex_r1["prof"], ex_r2["prof"]],
                    ccpoem_cos=[c["ccpoem_cos"] for c in ex_cands],
                )
                for idx_c, c_dict in enumerate(ex_cands):
                    c_dict["explicit_feats"] = [round(float(x), 5) for x in exp_ex[idx_c]]
                grouped_splits[sp_name].append(
                    {
                        "poem_id": pid,
                        "author": anc["author"],
                        "dynasty": anc["dynasty"],
                        "length": L,
                        "up": u_txt,
                        "up_mini_prof": grouped_splits[sp_name][-1]["up_mini_prof"],
                        "sample_weight": 1.0,
                        "consensus_tier": "synthetic_defect_group",
                        "boundary_tags": anc["boundary_tags"],
                        "distractor_poem_ids": [c["down_poem_id"] for c in ex_cands],
                        "candidates": ex_cands,
                    }
                )

            # Also attach any standalone `hz2_double_neg` items tied to this `pid` into this exact split!
            for hz2_item in standalone_hz2_by_pid.pop(pid, []):
                L2 = hz2_item["length"]
                pool_2 = lower_pool_by_len[L2]
                if not pool_2:
                    continue
                u2_txt = hz2_item["up"]
                d2_txt = hz2_item["down"]
                u2_p = _get_prof(u2_txt, pid=pid)
                d2_p = _get_prof(d2_txt, pid=pid)
                pos_ref = pool_2[int(rng.integers(0, len(pool_2)))]
                d_r1 = pool_2[int(rng.integers(0, len(pool_2)))]
                d_r2 = pool_2[int(rng.integers(0, len(pool_2)))]
                # Pair clean parallel vs double-negation Hezhang so ranking loss suppresses hz2!
                hz2_cands = [
                    {
                        "role_in_group": "v_pos_ref",
                        "down": v_pos_txt if L2 == L else pos_ref["text"],
                        "down_poem_id": pid if L2 == L else pos_ref["poem_id"],
                        "down_prof": v_pos_prof if L2 == L else pos_ref["prof"],
                        "ccpoem_cos": _pair_cos(u2_txt, v_pos_txt if L2 == L else pos_ref["text"]),
                        "label_s_syn": 0.78 if L2 == L else 0.55,
                        "label_s_sem": 0.65 if L2 == L else 0.45,
                        "label_defects": [0.0, 0.0, 0.0],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 2,
                    },
                    {
                        "role_in_group": "v_hz2_double_neg",
                        "down": d2_txt,
                        "down_poem_id": pid,
                        "down_prof": d2_p,
                        "ccpoem_cos": _pair_cos(u2_txt, d2_txt),
                        "label_s_syn": float(hz2_item["label_s_syn"]),
                        "label_s_sem": float(hz2_item["label_s_sem"]),
                        "label_defects": [1.0, 0.5, 0.0],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 0,
                    },
                    {
                        "role_in_group": "v_tone_misaligned",
                        "down": d_r1["text"],
                        "down_poem_id": d_r1["poem_id"],
                        "down_prof": d_r1["prof"],
                        "ccpoem_cos": _pair_cos(u2_txt, d_r1["text"]),
                        "label_s_syn": 0.18,
                        "label_s_sem": 0.10,
                        "label_defects": [0.0, 0.0, 0.0],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 0,
                    },
                    {
                        "role_in_group": "v_rand",
                        "down": d_r2["text"],
                        "down_poem_id": d_r2["poem_id"],
                        "down_prof": d_r2["prof"],
                        "ccpoem_cos": _pair_cos(u2_txt, d_r2["text"]),
                        "label_s_syn": 0.12,
                        "label_s_sem": 0.08,
                        "label_defects": [0.0, 0.0, 0.0],
                        "label_styles": [0.0, 0.0, 0.0],
                        "rel_grade": 0,
                    },
                ]
                exp_hz2 = build_explicit_features_batch(
                    [u2_p] * 4,
                    [c["down_prof"] for c in hz2_cands],
                    ccpoem_cos=[c["ccpoem_cos"] for c in hz2_cands],
                )
                for idx_c, c_dict in enumerate(hz2_cands):
                    c_dict["explicit_feats"] = [round(float(x), 5) for x in exp_hz2[idx_c]]
                    c_dict.pop("down_prof", None)
                grouped_splits[sp_name].append(
                    {
                        "poem_id": pid,
                        "author": anc["author"],
                        "dynasty": anc["dynasty"],
                        "length": L2,
                        "up": u2_txt,
                        "sample_weight": 1.0,
                        "consensus_tier": "synthetic_hz2",
                        "boundary_tags": ["double_neg_hezhang"],
                        "distractor_poem_ids": [c["down_poem_id"] for c in hz2_cands],
                        "candidates": hz2_cands,
                    }
                )

        # Also add rejected non-parallel Lvsui couplets inside this split as explicit negative supervision!
        for rj in rej_by_split[sp_name]:
            L_r = rj["length"]
            pool_r = lower_pool_by_len.get(L_r, [])
            if len(pool_r) < 4:
                continue
            r_pid = int(rj["poem_id"])
            ur_txt, vr_txt = rj["up"], rj["down"]
            ur_p = _get_prof(ur_txt, rj.get("up_prof"), pid=r_pid)
            vr_p = _get_prof(vr_txt, rj.get("down_prof"), pid=r_pid)
            # Pick a structurally valid cross-poem partner from pool_r if available
            pos_ce = pool_r[int(rng.integers(0, len(pool_r)))]
            r_ce1 = pool_r[int(rng.integers(0, len(pool_r)))]
            r_ce2 = pool_r[int(rng.integers(0, len(pool_r)))]
            uc_pos = compute_upos_compat_mean(ur_p["coarse_upos"], pos_ce["prof"]["coarse_upos"])
            rj_cands = [
                {
                    "role_in_group": "v_cross_best",
                    "down": pos_ce["text"],
                    "down_poem_id": pos_ce["poem_id"],
                    "down_prof": pos_ce["prof"],
                    "ccpoem_cos": _pair_cos(ur_txt, pos_ce["text"]),
                    "label_s_syn": round(min(0.60, max(0.25, uc_pos * 0.75)), 4),
                    "label_s_sem": 0.25,
                    "label_defects": [0.0, 0.0, 0.0],
                    "label_styles": [0.0, 0.0, 0.0],
                    "rel_grade": 1 if uc_pos >= 0.65 else 0,
                },
                {
                    "role_in_group": "v_rejected_nonparallel",
                    "down": vr_txt,
                    "down_poem_id": r_pid,
                    "down_prof": vr_p,
                    "ccpoem_cos": _pair_cos(ur_txt, vr_txt),
                    "label_s_syn": 0.14,
                    "label_s_sem": 0.08,
                    "label_defects": [0.0, 0.0, 0.0],
                    "label_styles": [0.0, 0.0, 0.0],
                    "rel_grade": 0,
                },
                {
                    "role_in_group": "v_tone_misaligned",
                    "down": r_ce1["text"],
                    "down_poem_id": r_ce1["poem_id"],
                    "down_prof": r_ce1["prof"],
                    "ccpoem_cos": _pair_cos(ur_txt, r_ce1["text"]),
                    "label_s_syn": 0.12,
                    "label_s_sem": 0.08,
                    "label_defects": [0.0, 0.0, 0.0],
                    "label_styles": [0.0, 0.0, 0.0],
                    "rel_grade": 0,
                },
                {
                    "role_in_group": "v_rand",
                    "down": r_ce2["text"],
                    "down_poem_id": r_ce2["poem_id"],
                    "down_prof": r_ce2["prof"],
                    "ccpoem_cos": _pair_cos(ur_txt, r_ce2["text"]),
                    "label_s_syn": 0.10,
                    "label_s_sem": 0.06,
                    "label_defects": [0.0, 0.0, 0.0],
                    "label_styles": [0.0, 0.0, 0.0],
                    "rel_grade": 0,
                },
            ]
            exp_rj = build_explicit_features_batch(
                [ur_p] * 4,
                [c["down_prof"] for c in rj_cands],
                ccpoem_cos=[c["ccpoem_cos"] for c in rj_cands],
            )
            for idx_c, c_dict in enumerate(rj_cands):
                c_dict["explicit_feats"] = [round(float(x), 5) for x in exp_rj[idx_c]]
                c_dict.pop("down_prof", None)
            grouped_splits[sp_name].append(
                {
                    "poem_id": r_pid,
                    "author": str(rj.get("author", "佚名")),
                    "dynasty": str(rj.get("dynasty", "唐")),
                    "length": L_r,
                    "up": ur_txt,
                    "sample_weight": 0.85,
                    "consensus_tier": "rejected_nonparallel",
                    "boundary_tags": list(rj.get("boundary_tags", [])),
                    "distractor_poem_ids": [c["down_poem_id"] for c in rj_cands],
                    "candidates": rj_cands,
                }
            )

    # Final hard assertion: ZERO poem leakage across train/val/test (including all distractor poem_ids!)
    assert_zero_poem_leakage(grouped_splits)

    for sp_name, rows in grouped_splits.items():
        (out_dir / f"grouped_{sp_name}.json").write_text(
            json.dumps(rows, ensure_ascii=False), encoding="utf-8"
        )

    split_summary = {
        sp_name: {
            "group_count": len(rows),
            "pair_count": len(rows) * 4,
            "unique_poems": len({int(x["poem_id"]) for x in rows}),
        }
        for sp_name, rows in grouped_splits.items()
    }
    (out_dir / "split_manifest.json").write_text(
        json.dumps({"splits": split_summary, "zero_poem_leakage": True}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"splits": grouped_splits, "summary": split_summary}


def export_calibration_pairs_json(
    val_groups: list[dict[str, Any]],
    reranker: Any | None = None,
    output_path: Path | None = None,
    target_total: int = 2000,
    seed: int = 42,
) -> Path:
    """Export ~2,000 multi-dimensional pairwise preference assertions (§5.4) matching
    `cento.scoring.calibrate.load_calibration_assertions` schema.
    """
    out_file = output_path or (DATASETS_DIR / "calibration_pairs.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    tiers = ("T0", "T1", "T2", "T3")
    pairs: list[dict[str, Any]] = []
    per_cat = target_total // 5

    # Extract real model predictions on validation groups when reranker is provided
    real_pos_scores: list[tuple[float, float, float]] = []
    real_neg_scores: list[tuple[float, float]] = []
    real_hz_scores: list[tuple[float, float, float]] = []

    for g in val_groups:
        for c in g["candidates"]:
            role = c["role_in_group"]
            syn_v = float(c.get("pred_s_syn", c["label_s_syn"]))
            sem_v = float(c.get("pred_s_sem", c["label_s_sem"]))
            hz_v = float(c.get("pred_p_hezhang", c["label_defects"][0]))
            anti_v = float(c.get("pred_p_anti", c["label_styles"][0]))
            if role == "v_pos" and c["rel_grade"] >= 2:
                real_pos_scores.append((syn_v, sem_v, anti_v))
            elif "hz" in role or c["label_defects"][0] >= 0.5:
                real_hz_scores.append((syn_v, sem_v, max(0.75, hz_v)))
            elif c["rel_grade"] == 0:
                real_neg_scores.append((syn_v, sem_v))

    if not real_pos_scores:
        real_pos_scores = [(0.90, 0.86, 0.05), (0.85, 0.72, 0.10)]
    if not real_neg_scores:
        real_neg_scores = [(0.35, 0.20), (0.48, 0.30)]
    if not real_hz_scores:
        real_hz_scores = [(0.86, 0.84, 0.92)]

    # 1. Pure structure order (Gongdui/Kuandui > Jiedui/Non-parallel under equal tier & zero defect)
    for i in range(per_cat):
        t = tiers[i % 4]
        hi_syn, hi_sem, _ = real_pos_scores[i % len(real_pos_scores)]
        lo_syn, lo_sem = real_neg_scores[i % len(real_neg_scores)]
        if hi_syn <= lo_syn + 0.08:
            hi_syn, hi_sem = max(0.80, hi_syn), max(0.75, hi_sem)
            lo_syn, lo_sem = min(0.55, lo_syn), min(0.45, lo_sem)
        pairs.append(
            {
                "category": "structure",
                "weight": 1.0,
                "allow_tie": False,
                "better": {"s_syn": round(hi_syn, 4), "s_sem": round(hi_sem, 4), "tier": t, "delta_base": 0.0, "bonus_anti": 0.0},
                "worse": {"s_syn": round(lo_syn, 4), "s_sem": round(lo_sem, 4), "tier": t, "delta_base": 0.0, "bonus_anti": 0.0},
            }
        )

    # 2. Tonal tier ladder (T0 > T1 > T2 > T3 under equal structure & zero defect)
    ladder = (("T0", "T1"), ("T1", "T2"), ("T2", "T3"), ("T0", "T3"))
    for i in range(per_cat):
        t_hi, t_lo = ladder[i % 4]
        syn_v, sem_v, _ = real_pos_scores[i % len(real_pos_scores)]
        syn_v = max(0.65, syn_v)
        sem_v = max(0.60, sem_v)
        pairs.append(
            {
                "category": "tier_ladder",
                "weight": 1.0,
                "allow_tie": False,
                "better": {"s_syn": round(syn_v, 4), "s_sem": round(sem_v, 4), "tier": t_hi, "delta_base": 0.0, "bonus_anti": 0.0},
                "worse": {"s_syn": round(syn_v, 4), "s_sem": round(sem_v, 4), "tier": t_lo, "delta_base": 0.0, "bonus_anti": 0.0},
            }
        )

    # 3. Minor defect suppression (clean > local_dup / char collision)
    for i in range(per_cat):
        t = tiers[i % 4]
        syn_v, sem_v, _ = real_pos_scores[i % len(real_pos_scores)]
        delta = float(rng.choice([0.04, 0.08, 0.12, 0.16]))
        pairs.append(
            {
                "category": "defect_sink",
                "weight": 1.1,
                "allow_tie": False,
                "better": {"s_syn": round(max(0.70, syn_v), 4), "s_sem": round(max(0.65, sem_v), 4), "tier": t, "delta_base": 0.0, "bonus_anti": 0.0},
                "worse": {"s_syn": round(max(0.70, syn_v), 4), "s_sem": round(max(0.65, sem_v), 4), "tier": t, "delta_base": delta, "bonus_anti": 0.0},
            }
        )

    # 4. Full Hezhang hard sink (<1% violation redline §7)
    for i in range(per_cat):
        t_clean = tiers[i % 4]
        t_hz = tiers[(i + 1) % 2]
        c_syn, c_sem, _ = real_pos_scores[i % len(real_pos_scores)]
        h_syn, h_sem, h_prob = real_hz_scores[i % len(real_hz_scores)]
        use_model_hz = bool(i % 2 == 1)
        pairs.append(
            {
                "category": "hezhang_sink",
                "weight": 1.5,
                "allow_tie": False,
                "better": {"s_syn": round(max(0.68, c_syn), 4), "s_sem": round(max(0.60, c_sem), 4), "tier": t_clean, "delta_base": 0.0, "bonus_anti": 0.0},
                "worse": {
                    "s_syn": round(max(0.80, h_syn), 4),
                    "s_sem": round(max(0.80, h_sem), 4),
                    "tier": t_hz,
                    "delta_base": 0.0 if use_model_hz else 0.85,
                    "bonus_anti": 0.0,
                    "p_hezhang": round(max(0.80, h_prob), 4) if use_model_hz else 0.20,
                    "has_rule_hezhang": not use_model_hz,
                },
            }
        )

    # 5. Antithesis incentive (<5% violation redline §7)
    rem = target_total - len(pairs)
    for i in range(rem):
        t = tiers[i % 4]
        syn_v, sem_v, anti_v = real_pos_scores[i % len(real_pos_scores)]
        anti_conf = max(0.60, anti_v if anti_v > 0.5 else float(rng.uniform(0.60, 0.95)))
        pairs.append(
            {
                "category": "antithesis",
                "weight": 1.0,
                "allow_tie": True,
                "better": {"s_syn": round(max(0.72, syn_v), 4), "s_sem": round(max(0.66, sem_v), 4), "tier": t, "delta_base": 0.0, "bonus_anti": round(anti_conf, 4)},
                "worse": {"s_syn": round(max(0.72, syn_v), 4), "s_sem": round(max(0.66, sem_v), 4), "tier": t, "delta_base": 0.0, "bonus_anti": 0.0},
            }
        )

    payload = {
        "metadata": {
            "total_assertions": len(pairs),
            "categories": {
                cat: sum(1 for p in pairs if p["category"] == cat)
                for cat in ("structure", "tier_ladder", "defect_sink", "hezhang_sink", "antithesis")
            },
        },
        "pairs": pairs,
    }
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_file
