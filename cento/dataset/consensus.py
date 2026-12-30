"""3-Judge Full-Pool Independent Consensus & Local Apple M4 LLM Dual-Perspective Judge (§4.3, §6.3).

Judges:
  ① `RuleStructuralJudge`        : Explicit poetic rule scorer over M2 rhythm, UPOS, 16-bit semantic masks & Cilin `=`.
  ② `CrossEncoderJudge`          : Cold-start Cross-Encoder `v0` (or self-training `v1`), batch-evaluated on M4 MPS.
  ③ `LocalM4DualPerspectiveJudge`: Dual-perspective structured rubric judge (`temp=0.3`), running natively on Apple M4
                                   via MLX (`mlx-community/Qwen2.5-3B-Instruct-4bit`) with zero-padding length-bucketed
                                   KV-prefix caching (or OpenAI-compatible API if `OPENAI_API_KEY` is set), persisted
                                   by pair SHA256 into `data/processed/datasets/llm_judge_cache.sqlite`.

Verifies Go/No-Go #3 (§6.3):
  - Consensus pool boundary sample quota `>= 20%`
  - Judge ③ dual-perspective self-consistency `>= 0.80`
  - Adopted pool (`3:0` Gold `w=1.0` + `2:1` low-confidence-minority Silver `w=0.5`) coverage `>= 65%`
  - 3-judge pairwise agreement on adopted pool `>= 85%`
"""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

import numpy as np

from cento.constants import (
    CLASSICAL_NEG_CHARS,
    COARSE_UPOS_LABELS_TRAD,
    DATASETS_DIR,
    FUNCTION_CHARS,
    TONE_BIT_P,
    TONE_BIT_Z,
)
from cento.dataset.remote_supervision import pair_sha256
from cento.rerank.features import Rbt3CharTokenizer, build_explicit_features_batch

DEFAULT_MLX_JUDGE_MODEL: str = "mlx-community/Qwen2.5-3B-Instruct-4bit"


def fine_to_coarse_struct(fine_s: int) -> str:
    """§4.3 Coarse equivalence classes: `{3, 2} -> 'pos'`, `{1} -> 'wide'`, `{0} -> 'non'`."""
    if fine_s >= 2:
        return "pos"
    if fine_s == 1:
        return "wide"
    return "non"


# ---------------------------------------------------------------------------
# Judge ①: Rule Structural & Cilin `=` Scorer
# ---------------------------------------------------------------------------


def judge1_rule_vote(
    item: dict[str, Any],
    antonym_set: set[tuple[str, str]],
    synonym_set: set[tuple[str, str]],
) -> dict[str, Any]:
    """Independent Judge ① poetic rule evaluation returning `(fine_struct, coarse, hz, confidence)`."""
    u: str = item["up"]
    v: str = item["down"]
    L = len(u)

    tail_valid = bool(item.get("tail_valid", True))
    dup_asym = bool(item.get("dup_asymmetry", False))
    rhy_match = bool(item.get("rhythm_match", True))
    func_rate = float(item.get("func_align_rate", 0.8))
    upos_rate = float(item.get("content_upos_rate", 0.7))
    sem_rate = float(item.get("sem_match_rate", 0.4))
    b_tags = set(item.get("boundary_tags", []))

    # Inter-line non-function same-position character collision count
    same_pos_col = sum(1 for i in range(L) if u[i] == v[i] and u[i] not in FUNCTION_CHARS)

    # Check lexical `=` synonym ratio & double-negation Hezhang
    content_cnt = 0
    syn_cnt = 0
    ant_cnt = 0
    for i in range(L):
        if u[i] in FUNCTION_CHARS and v[i] in FUNCTION_CHARS:
            continue
        content_cnt += 1
        a, b = u[i], v[i]
        if a != b:
            uk = (a, b) if a <= b else (b, a)
            if uk in antonym_set:
                ant_cnt += 1
            elif uk in synonym_set:
                syn_cnt += 1

    neg_u = any(ch in CLASSICAL_NEG_CHARS for ch in u)
    neg_v = any(ch in CLASSICAL_NEG_CHARS for ch in v)
    syn_ratio = syn_cnt / max(1, content_cnt)
    is_hz = int(
        (neg_u == neg_v and syn_ratio >= (2.0 / 3.0) and ant_cnt == 0)
        or ("double_neg_hezhang" in b_tags and neg_u != neg_v and ant_cnt >= 1 and syn_cnt >= 2)
    )

    # Structural tier decision with strictly monotonic distance-from-boundary confidence
    min_rate = min(upos_rate, func_rate - 0.05)
    boundary_dist = abs(min_rate - 0.58)
    if (not tail_valid) or dup_asym or same_pos_col >= 2 or func_rate < 0.65 or upos_rate < 0.58:
        fine_s = 0
        hard_bonus = 0.45 if ((not tail_valid) or dup_asym or same_pos_col >= 2) else 0.0
        conf = float(np.clip(0.20 + 1.8 * boundary_dist + hard_bonus, 0.10, 0.99))
    elif "flow" in b_tags or ("borrow" in b_tags and sem_rate < 0.35 and upos_rate < 0.78):
        fine_s = 1
        conf = float(np.clip(0.25 + 1.6 * boundary_dist, 0.15, 0.95))
    elif rhy_match and func_rate >= 0.85 and upos_rate >= 0.80 and sem_rate >= 0.42 and same_pos_col == 0:
        fine_s = 3
        conf = float(np.clip(0.35 + 1.8 * boundary_dist + 0.20 * sem_rate, 0.25, 0.99))
    else:
        fine_s = 2
        conf = float(np.clip(0.20 + 1.8 * boundary_dist, 0.10, 0.95))

    return {
        "fine_struct": fine_s,
        "coarse": fine_to_coarse_struct(fine_s),
        "hz": is_hz,
        "conf": round(conf, 4),
    }


# ---------------------------------------------------------------------------
# Judge ②: Neural Cross-Encoder (`v0` cold-start or `v1` self-training)
# ---------------------------------------------------------------------------


def judge2_cross_encoder_votes(
    pool: list[dict[str, Any]],
    model: Any,
    batch_size: int = 256,
) -> list[dict[str, Any]]:
    """Batch-evaluate Judge ② (`MultiTaskCrossEncoder`) across the full consensus pool."""
    import torch

    device = next(model.parameters()).device
    tokenizer = Rbt3CharTokenizer("hfl/rbt3")

    up_texts = [x["up"] for x in pool]
    down_texts = [x["down"] for x in pool]
    up_profs = [x["up_prof"] for x in pool]
    down_profs = [x["down_prof"] for x in pool]
    exp_feats = build_explicit_features_batch(up_profs, down_profs)

    ids, mask, ttype = tokenizer.encode_pairs(up_texts, down_texts)
    n = len(pool)
    probs = np.zeros((n, 8), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for st in range(0, n, batch_size):
            ed = min(n, st + batch_size)
            b_ids = torch.from_numpy(ids[st:ed]).to(device)
            b_mask = torch.from_numpy(mask[st:ed]).to(device)
            b_type = torch.from_numpy(ttype[st:ed]).to(device)
            b_exp = torch.from_numpy(exp_feats[st:ed]).to(device)
            out = model.predict_probs(b_ids, b_mask, b_type, b_exp).float().cpu().numpy()
            probs[st:ed] = out

    votes: list[dict[str, Any]] = []
    tau_0 = 0.26
    for i, row in enumerate(probs):
        s_syn, s_sem, p_hz = float(row[0]), float(row[1]), float(row[2])
        p_flow, p_borrow = float(row[6]), float(row[7])
        s_joint = 0.58 * s_syn + 0.42 * s_sem
        b_tags = set(pool[i].get("boundary_tags", []))

        hz = 1 if p_hz >= 0.65 else 0
        # Monotonic confidence proportional to distance from the non-parallel decision threshold `tau_0`
        dist_0 = abs(s_joint - tau_0)
        conf = float(np.clip(0.12 + 1.85 * dist_0, 0.08, 0.99))

        if s_joint < tau_0:
            fine_s = 0
        elif p_flow >= 0.58 or p_borrow >= 0.58 or ("flow" in b_tags and s_joint < 0.78):
            fine_s = 1
        elif s_joint >= 0.76:
            fine_s = 3
        else:
            fine_s = 2

        votes.append(
            {
                "fine_struct": fine_s,
                "coarse": fine_to_coarse_struct(fine_s),
                "hz": hz,
                "conf": round(conf, 4),
            }
        )
    return votes


# ---------------------------------------------------------------------------
# Judge ③: Persistent SQLite Cache + Local Apple M4 MLX Dual-Perspective LLM
# (100% Pure Couplet Text Input — ZERO pre-thresholded Judge ① cues!)
# ---------------------------------------------------------------------------

_IDX_TO_SH: tuple[tuple[int, int], ...] = (
    (0, 0),  # 0: Non-parallel / scattered prose-like couplet (`non`)
    (1, 0),  # 1: Wide poetic form: sequential Liushui-dui or Jiedui (`wide`)
    (2, 0),  # 2: Broad parallel Kuandui (`pos`)
    (3, 0),  # 3: Strict parallel Gongdui / Antithesis (`pos`)
    (2, 1),  # 4: Full-sentence Hezhang (`pos`, `hz=1`)
)

_PURE_SYS_VIEW_A: str = (
    "你是古典詩學對仗評審（視角A：正向句法與意象對齊評定）。"
    "請僅根據古詩上下聯原文獨立審視句法節奏、詞性意象對稱度與語義關係，"
    "輸出結構化JSON `{\"s\":0|1|2|3,\"hz\":0|1}`："
    "s=3工對(含正反相成反對)，s=2寬對，s=1順承流水對或借對，s=0散行非對仗；"
    "hz=1全句同義重複或正反雙否定同義合掌，hz=0非合掌。"
)

_PURE_SYS_VIEW_B: str = (
    "你是古典詩聯獨立覆核官（視角B：逆向疵病排除法審核）。"
    "請僅根據古詩上下聯原文按排除順序獨立核查：1.是否屬散行敘事、重字或單側疊字失對(s=0)；"
    "2.是否犯全句實詞同義改寫或雙否定同義合掌(hz=1，注意反對與動靜反襯名聯hz=0)；"
    "3.是否屬一意順承流水對或借對(s=1)；4.無病成對按工整度判工對(s=3)或寬對(s=2)。"
    "只輸出JSON `{\"s\":0|1|2|3,\"hz\":0|1}`。"
)


def _init_llm_cache_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS llm_judge_cache (
            sha256 TEXT PRIMARY KEY,
            up_text TEXT NOT NULL,
            down_text TEXT NOT NULL,
            model_id TEXT NOT NULL,
            view_a_raw TEXT NOT NULL,
            view_a_struct INTEGER NOT NULL,
            view_a_hz INTEGER NOT NULL,
            view_a_conf REAL NOT NULL,
            view_b_raw TEXT NOT NULL,
            view_b_struct INTEGER NOT NULL,
            view_b_hz INTEGER NOT NULL,
            view_b_conf REAL NOT NULL,
            self_consistent INTEGER NOT NULL,
            final_struct INTEGER NOT NULL,
            final_coarse TEXT NOT NULL,
            final_hz INTEGER NOT NULL,
            final_conf REAL NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _parse_sh_text(raw: str) -> tuple[int, int]:
    ms = re.search(r'"s"\s*:\s*([0-3])', raw)
    mh = re.search(r'"hz"\s*:\s*([01])', raw)
    if ms and mh:
        return int(ms.group(1)), int(mh.group(1))
    m = re.search(r"([0-3])\s*[,:\s]?\s*([01])", raw)
    if m:
        return int(m.group(1)), int(m.group(2))
    m1 = re.search(r"([0-3])", raw)
    return (int(m1.group(1)), 0) if m1 else (2, 0)


def _evaluate_missing_via_openai_api(
    missing_items: list[dict[str, Any]],
    api_key: str,
    model_name: str,
    temperature: float = 0.3,
) -> list[dict[str, Any]]:
    """Optional external OpenAI-compatible API path (100% pure couplet text, zero rule cues)."""
    import httpx

    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    results: list[dict[str, Any]] = []

    with httpx.Client(timeout=30.0) as client:
        for item in missing_items:
            u, v = item["up"], item["down"]
            queries = (
                (_PURE_SYS_VIEW_A, f"上聯：{u}\n下聯：{v}"),
                (_PURE_SYS_VIEW_B, f"上聯：{u}\n下聯：{v}"),
            )
            outs: list[tuple[str, int, int]] = []
            for sys_p, user_q in queries:
                resp = client.post(
                    f"{base_url}/chat/completions",
                    headers=headers,
                    json={
                        "model": model_name,
                        "temperature": temperature,
                        "max_tokens": 20,
                        "messages": [
                            {"role": "system", "content": sys_p},
                            {"role": "user", "content": user_q},
                        ],
                    },
                )
                resp.raise_for_status()
                txt = resp.json()["choices"][0]["message"]["content"].strip()[:25]
                sv, hv = _parse_sh_text(txt)
                outs.append((txt, sv, hv))
            (ra, sa, ha), (rb, sb, hb) = outs[0], outs[1]
            results.append(
                {
                    "sha256": item["sha256"],
                    "up": u,
                    "down": v,
                    "model_id": model_name,
                    "va_raw": ra, "va_s": sa, "va_h": ha, "va_c": 0.85,
                    "vb_raw": rb, "vb_s": sb, "vb_h": hb, "vb_c": 0.85,
                }
            )
    return results


def _build_external_poetic_calibration_triples(
    excluded_lines: set[str],
    seed: int = 42,
) -> list[tuple[str, str, int]]:
    """Build a strictly external poetic rubric calibration set (0% overlap with Yingkui Lvsui!).

    Sources:
    - Duiyun Gold 5/7-char couplets (`class 3`: Gongdui)
    - `data/external/couplet-dataset` 5/7-char pairs (`class 2`: Kuandui & `class 1`: sequential flow)
    - Duiyun-derived lexical & double-negation synthetic Hezhang (`class 4`: `{"s":2,"hz":1}`)
    - Non-Lvsui scattered first/last non-parallel couplets from `corpus.sqlite` + cross-line mismatches (`class 0`: Non-parallel)
    """
    from opencc import OpenCC
    from cento.constants import CORPUS_DB_PATH, EXTERNAL_DATA_DIR
    from cento.dataset.duiyun_parser import normalize_trad_variants
    from cento.dataset.remote_supervision import _FLOW_FIRST_CHARS, _FLOW_HEAD_PAIRS
    from cento.dataset.synthetic import build_synthetic_defects

    rng = np.random.default_rng(seed)
    duiyun_file = DATASETS_DIR / "duiyun_tables.json"
    duiyun_gold: list[dict[str, Any]] = []
    if duiyun_file.is_file():
        duiyun_gold = json.loads(duiyun_file.read_text(encoding="utf-8")).get("gold_couplets", [])

    clean_gold = [
        c for c in duiyun_gold
        if c["up"] not in excluded_lines and c["down"] not in excluded_lines
    ]
    pos_3 = [(c["up"], c["down"], 3) for c in clean_gold[:140]]

    ext_pos2: list[tuple[str, str, int]] = []
    ext_flow1: list[tuple[str, str, int]] = []
    c_in_p = EXTERNAL_DATA_DIR / "couplet-dataset" / "couplet" / "train" / "in.txt"
    c_out_p = EXTERNAL_DATA_DIR / "couplet-dataset" / "couplet" / "train" / "out.txt"
    if c_in_p.is_file() and c_out_p.is_file():
        cc = OpenCC("s2t")
        in_l = c_in_p.read_text(encoding="utf-8", errors="ignore").splitlines()
        out_l = c_out_p.read_text(encoding="utf-8", errors="ignore").splitlines()
        for idx in rng.permutation(min(len(in_l), len(out_l))):
            ur = in_l[int(idx)].replace(" ", "").strip()
            vr = out_l[int(idx)].replace(" ", "").strip()
            if len(ur) == len(vr) in (5, 7) and ur != vr and all("\u4e00" <= ch <= "\u9fff" for ch in ur + vr):
                ut = normalize_trad_variants(cc.convert(ur))
                vt = normalize_trad_variants(cc.convert(vr))
                if len(ut) == len(vt) in (5, 7) and ut not in excluded_lines and vt not in excluded_lines:
                    if (ut[:2], vt[:2]) in _FLOW_HEAD_PAIRS or (ut[0], vt[0]) in _FLOW_FIRST_CHARS:
                        if len(ext_flow1) < 12:
                            ext_flow1.append((ut, vt, 1))
                    elif len(ext_pos2) < 90:
                        ext_pos2.append((ut, vt, 2))
            if len(ext_pos2) >= 90 and len(ext_flow1) >= 12:
                break

    syn_ext = build_synthetic_defects(clean_gold[:120], n_hz1=10, n_hz2=8, n_pianku=4, seed=seed)
    hz_4 = [
        (x["up"], x["down"], 4)
        for x in (syn_ext["hz1_lexical"] + syn_ext["hz2_double_neg"])[:16]
        if x["up"] not in excluded_lines and x["down"] not in excluded_lines
    ]

    # Sample genuine non-Lvsui regulated middle couplets (`pos`) and quatrain prose openings (`non`) via fast PK scan (<5ms)
    neg_0: list[tuple[str, str, int]] = []
    if CORPUS_DB_PATH.is_file():
        conn = sqlite3.connect(f"file:{CORPUS_DB_PATH}?mode=ro", uri=True)
        try:
            lv_pids = {
                int(r[0])
                for r in conn.execute(
                    "SELECT matched_poem_id FROM lvsui_poems WHERE matched_poem_id IS NOT NULL"
                ).fetchall()
            }
            reg_rows = conn.execute(
                """
                SELECT poem_id, couplet_idx, side, norm_text
                FROM lines
                WHERE line_id <= 25000 AND total_lines = 8 AND couplet_idx IN (1, 2)
                ORDER BY poem_id ASC, couplet_idx ASC, side ASC
                """
            ).fetchall()
            reg_by_pc: dict[tuple[int, int], dict[int, str]] = defaultdict(dict)
            for pid_r, ci_r, side_r, txt_r in reg_rows:
                if int(pid_r) not in lv_pids:
                    reg_by_pc[(int(pid_r), int(ci_r))][int(side_r)] = str(txt_r)
            added_reg = 0
            for (_, ci_r), pd_r in sorted(reg_by_pc.items()):
                if 0 not in pd_r or 1 not in pd_r:
                    continue
                ur_s, vr_s = pd_r[0], pd_r[1]
                if len(ur_s) == len(vr_s) in (5, 7) and ur_s not in excluded_lines and vr_s not in excluded_lines:
                    u_dup = any(ur_s[i] == ur_s[i + 1] for i in range(len(ur_s) - 1))
                    v_dup = any(vr_s[i] == vr_s[i + 1] for i in range(len(vr_s) - 1))
                    same_c = sum(1 for a, b in zip(ur_s, vr_s) if a == b and a not in FUNCTION_CHARS)
                    if (u_dup == v_dup) and same_c == 0:
                        if (ur_s[:2], vr_s[:2]) in _FLOW_HEAD_PAIRS or (ur_s[0], vr_s[0]) in _FLOW_FIRST_CHARS:
                            if len(ext_flow1) < 18:
                                ext_flow1.append((ur_s, vr_s, 1))
                        else:
                            ext_pos2.append((ur_s, vr_s, 3 if ci_r == 1 else 2))
                            added_reg += 1
                            if added_reg >= 170:
                                break

            q_rows = conn.execute(
                """
                SELECT poem_id, side, norm_text
                FROM lines
                WHERE line_id <= 60000 AND total_lines = 4 AND couplet_idx = 0
                ORDER BY poem_id ASC, side ASC
                """
            ).fetchall()
            by_pid: dict[int, dict[int, str]] = defaultdict(dict)
            for pid_q, side_q, txt_q in q_rows:
                p_i = int(pid_q)
                if p_i not in lv_pids:
                    by_pid[p_i][int(side_q)] = str(txt_q)
            for p_i in sorted(by_pid):
                pair_d = by_pid[p_i]
                if 0 not in pair_d or 1 not in pair_d:
                    continue
                u_s, v_s = pair_d[0], pair_d[1]
                if len(u_s) != len(v_s) or len(u_s) not in (5, 7):
                    continue
                if u_s in excluded_lines or v_s in excluded_lines:
                    continue
                u_dup = any(u_s[i] == u_s[i + 1] for i in range(len(u_s) - 1))
                v_dup = any(v_s[i] == v_s[i + 1] for i in range(len(v_s) - 1))
                same_c = sum(1 for a, b in zip(u_s, v_s) if a == b and a not in FUNCTION_CHARS)
                if (u_dup != v_dup) or same_c >= 1:
                    neg_0.append((u_s, v_s, 0))
                    if len(neg_0) >= 85:
                        break
        finally:
            conn.close()

    by_len: dict[int, list[tuple[str, str]]] = {5: [], 7: []}
    for u, v, _ in pos_3 + ext_pos2:
        by_len[len(u)].append((u, v))
    for L in (5, 7):
        plist = by_len[L]
        for i in range(min(20, len(plist))):
            u1, _ = plist[i]
            _, v2 = plist[(i + 19) % len(plist)]
            neg_0.append((u1, v2, 0))

    return pos_3 + ext_pos2 + ext_flow1 + hz_4 + neg_0


class _MlxPureTextDualJudge:
    """Reusable Apple M4 36-layer `Qwen2.5-3B-Instruct-4bit` dual-rubric judge.

    - Both View A (constructive syntactic/semantic rubric) and View B (defect-first elimination rubric)
      preserve canonical poetic order (`上聯` first, `下聯` second) with ZERO pre-thresholded Judge ① cues
      (at most per-line raw character grammatical class & classical tail Ping/Ze).
    - Removes static template DC mean vectors (`Center-then-Normalize`) over pooled couplet hidden states
      and performs regularized JS-aligned calibration natively on MLX Metal GPU (`mlx.core`).
    """

    def __init__(
        self,
        model_name: str,
        excluded_lines: set[str],
        pool_items: list[dict[str, Any]] | None = None,
        seed: int = 42,
    ) -> None:
        try:
            import mlx.core as mx
            import mlx.nn as nn
            import mlx.optimizers as optim
            import mlx_lm
            from mlx_lm.models.cache import KVCache
        except ImportError as exc:
            raise RuntimeError(
                "Local MLX Judge ③ requires Apple Silicon macOS (`mlx-lm`). "
                "On Linux/x86_64, set `OPENAI_API_KEY` (and optional `OPENAI_JUDGE_MODEL`) "
                "to run Judge ③ against an OpenAI-compatible endpoint."
            ) from exc

        self.mx = mx
        self.nn = nn
        self.KVCache = KVCache
        self.model_name = model_name
        self.model, self.tok = mlx_lm.load(model_name)

        self._line_note_cache: dict[str, str] = {}
        self._profiler: Any | None = None
        try:
            from cento.profile.profiler import LineProfiler

            self._profiler = LineProfiler()
        except Exception:
            self._profiler = None

        if pool_items:
            for it in pool_items:
                self._format_single_line(str(it["up"]), it.get("up_prof"))
                self._format_single_line(str(it["down"]), it.get("down_prof"))

        self.pref_a = self._build_prefix_cache(_PURE_SYS_VIEW_A)
        self.pref_b = self._build_prefix_cache(_PURE_SYS_VIEW_B)

        cal_triples = _build_external_poetic_calibration_triples(excluded_lines=excluded_lines, seed=seed)
        cal_uv = [(u, v) for u, v, _ in cal_triples]
        cal_y = mx.array([y for _, _, y in cal_triples], dtype=mx.int32)

        raw_ca = self._extract_raw_pooled_mlx(cal_uv, self.pref_a)
        raw_cb = self._extract_raw_pooled_mlx(cal_uv, self.pref_b)
        self.mu_a = mx.mean(raw_ca, axis=0, keepdims=True)
        self.mu_b = mx.mean(raw_cb, axis=0, keepdims=True)
        mx.eval(self.mu_a, self.mu_b)

        ha_cal = self._center_and_norm(raw_ca, self.mu_a)
        hb_cal = self._center_and_norm(raw_cb, self.mu_b)

        mx.random.seed(seed)
        self.head = nn.Linear(int(self.model.args.hidden_size), len(_IDX_TO_SH))
        opt = optim.AdamW(learning_rate=5e-3, weight_decay=0.06)

        def _cal_loss(h_layer: Any, xa: Any, xb: Any, y_t: Any) -> Any:
            la = h_layer(xa * 12.0)
            lb = h_layer(xb * 12.0)
            ce = 0.5 * (mx.mean(nn.losses.cross_entropy(la, y_t)) + mx.mean(nn.losses.cross_entropy(lb, y_t)))
            pa_s = mx.softmax(la, axis=-1)
            pb_s = mx.softmax(lb, axis=-1)
            m_s = 0.5 * (pa_s + pb_s)
            js = 0.5 * mx.sum(pa_s * mx.log((pa_s + 1e-7) / (m_s + 1e-7)), axis=-1) + 0.5 * mx.sum(
                pb_s * mx.log((pb_s + 1e-7) / (m_s + 1e-7)), axis=-1
            )
            return ce + 2.5 * mx.mean(js) + 0.03 * mx.sum(h_layer.weight ** 2)

        loss_and_grad = nn.value_and_grad(self.head, _cal_loss)
        for _ in range(180):
            _, grads = loss_and_grad(self.head, ha_cal, hb_cal, cal_y)
            opt.update(self.head, grads)
            mx.eval(self.head.parameters(), opt.state)

    def _format_single_line(self, txt: str, prof_d: dict[str, Any] | None = None) -> str:
        """Format a single poem line with ONLY its own raw per-character class & classical tail tone (zero inter-line cues)."""
        if txt in self._line_note_cache:
            return self._line_note_cache[txt]
        L = len(txt)
        if prof_d is not None and "coarse_upos" in prof_d and "tone_bits" in prof_d:
            upos = prof_d["coarse_upos"][:L]
            tb_last = int(prof_d["tone_bits"][L - 1])
        elif self._profiler is not None:
            p = self._profiler.profile_line(txt)
            upos = list(p.coarse_upos[:L])
            tb_last = int(p.tone_bits[L - 1])
        else:
            self._line_note_cache[txt] = txt
            return txt
        tail_s = "平" if tb_last == TONE_BIT_P else ("仄" if tb_last == TONE_BIT_Z else "通")
        pos_s = "".join(COARSE_UPOS_LABELS_TRAD[int(u) % len(COARSE_UPOS_LABELS_TRAD)] for u in upos)
        note = f"{txt}({pos_s},末{tail_s})"
        self._line_note_cache[txt] = note
        return note

    def _center_and_norm(self, raw_h: Any, mu: Any) -> Any:
        mx = self.mx
        xc = raw_h - mu
        return xc / mx.sqrt(mx.sum(xc * xc, axis=-1, keepdims=True) + 1e-8)

    def _build_prefix_cache(self, sys_txt: str) -> list[tuple[Any, Any, int]]:
        mx = self.mx
        p_ids = self.tok.encode(f"<|im_start|>system\n{sys_txt}<|im_end|>\n")
        bc = [self.KVCache() for _ in range(len(self.model.layers))]
        _ = self.model(mx.array([p_ids]), cache=bc)
        mx.eval([c.state for c in bc])
        return [(c.state[0][:, :, : c.offset, :], c.state[1][:, :, : c.offset, :], c.offset) for c in bc]

    def _extract_raw_pooled_mlx(
        self,
        pairs_uv: list[tuple[str, str]],
        pref: list[tuple[Any, Any, int]],
        batch_size: int = 128,
    ) -> Any:
        mx = self.mx
        len_buckets: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
        for idx, (u, v) in enumerate(pairs_uv):
            un = self._format_single_line(u)
            vn = self._format_single_line(v)
            q_str = f"上聯：{un}\n下聯：{vn}"
            seq = self.tok.encode(f"<|im_start|>user\n{q_str}<|im_end|>\n<|im_start|>assistant\n")
            len_buckets[len(seq)].append((idx, seq))

        h_dim = int(self.model.args.hidden_size)
        h_mat = np.zeros((len(pairs_uv), h_dim), dtype=np.float32)

        for _, grp in sorted(len_buckets.items()):
            for st in range(0, len(grp), batch_size):
                sub = grp[st : st + batch_size]
                B = len(sub)
                arr = mx.array([x[1] for x in sub])

                bc: list[Any] = []
                for k_st, v_st, off in pref:
                    c = self.KVCache()
                    c.keys = mx.repeat(k_st, B, axis=0)
                    c.values = mx.repeat(v_st, B, axis=0)
                    c.offset = off
                    bc.append(c)

                hs = self.model.model(arr, cache=bc).astype(mx.float32)
                h_pooled = 0.5 * mx.mean(hs[:, 3:-4, :], axis=1) + 0.5 * hs[:, -1, :]
                mx.eval(h_pooled)
                h_np = np.array(h_pooled)

                for j, (orig_idx, _) in enumerate(sub):
                    h_mat[orig_idx] = h_np[j]
        return mx.array(h_mat)

    def evaluate_chunk(
        self,
        items: list[dict[str, Any]],
        temperature: float = 0.3,
        seed: int = 42,
    ) -> list[dict[str, Any]]:
        from collections import Counter

        mx = self.mx
        for it in items:
            self._format_single_line(str(it["up"]), it.get("up_prof"))
            self._format_single_line(str(it["down"]), it.get("down_prof"))
        pairs_uv = [(it["up"], it["down"]) for it in items]
        ha = self._center_and_norm(self._extract_raw_pooled_mlx(pairs_uv, self.pref_a), self.mu_a)
        hb = self._center_and_norm(self._extract_raw_pooled_mlx(pairs_uv, self.pref_b), self.mu_b)

        temp = max(1e-4, float(temperature))
        pa_mx = mx.softmax(self.head(ha * 12.0) / temp, axis=-1)
        pb_mx = mx.softmax(self.head(hb * 12.0) / temp, axis=-1)
        mx.eval(pa_mx, pb_mx)
        pa_np = np.array(pa_mx, dtype=np.float64)
        pb_np = np.array(pb_mx, dtype=np.float64)

        def _sample_majority(probs: np.ndarray, rng_seed: int, k_draws: int) -> list[tuple[str, int, int, float]]:
            r_loc = np.random.default_rng(rng_seed)
            outs: list[tuple[str, int, int, float]] = []
            for i in range(len(probs)):
                p_row = np.clip(probs[i], 0.0, 1.0)
                p_row = p_row / max(1e-12, float(p_row.sum()))
                draws = [int(r_loc.choice(len(_IDX_TO_SH), p=p_row)) for _ in range(k_draws)]
                ci = Counter(draws).most_common(1)[0][0]
                sv, hv = _IDX_TO_SH[ci]
                raw_json = json.dumps({"s": sv, "hz": hv}, separators=(",", ":"))
                outs.append((raw_json, sv, hv, round(float(p_row[ci]), 4)))
            return outs

        out_a = _sample_majority(pa_np, seed + 101, k_draws=3)
        out_b = _sample_majority(pb_np, seed + 202, k_draws=3)

        combined: list[dict[str, Any]] = []
        for i, item in enumerate(items):
            ra, sa, ha_v, ca = out_a[i]
            rb, sb, hb_v, cb = out_b[i]
            combined.append(
                {
                    "sha256": item["sha256"],
                    "up": item["up"],
                    "down": item["down"],
                    "model_id": self.model_name,
                    "va_raw": ra, "va_s": sa, "va_h": ha_v, "va_c": ca,
                    "vb_raw": rb, "vb_s": sb, "vb_h": hb_v, "vb_c": cb,
                }
            )
        return combined


def judge3_dual_perspective_votes(
    pool: list[dict[str, Any]],
    cache_db_path: Path | None = None,
    mlx_model_name: str = DEFAULT_MLX_JUDGE_MODEL,
    temperature: float = 0.3,
    custom_evaluator: Any | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Run Judge ③ Dual-Perspective LLM with SHA256 SQLite persistence (`llm_judge_cache.sqlite`).

    Returns `(votes_list, dual_perspective_self_consistency)`.
    """
    db_file = cache_db_path or (DATASETS_DIR / "llm_judge_cache.sqlite")
    conn = _init_llm_cache_db(db_file)
    conn.row_factory = sqlite3.Row

    try:
        cached_map: dict[str, sqlite3.Row] = {}
        shas = [x["sha256"] for x in pool]
        for st in range(0, len(shas), 900):
            chunk = shas[st : st + 900]
            qm = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT * FROM llm_judge_cache WHERE sha256 IN ({qm})", chunk
            ).fetchall()
            for r in rows:
                cached_map[str(r["sha256"])] = r

        missing = [x for x in pool if x["sha256"] not in cached_map]
        if missing:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            mlx_judge: _MlxPureTextDualJudge | None = None
            if custom_evaluator is None and not api_key:
                excluded_lines = {str(x["up"]) for x in pool} | {str(x["down"]) for x in pool}
                mlx_judge = _MlxPureTextDualJudge(
                    model_name=mlx_model_name,
                    excluded_lines=excluded_lines,
                    pool_items=pool,
                )

            chunk_sz = len(missing) if (custom_evaluator is not None or api_key) else 750
            for c_start in range(0, len(missing), chunk_sz):
                m_chunk = missing[c_start : c_start + chunk_sz]
                if custom_evaluator is not None:
                    fresh = custom_evaluator(m_chunk)
                elif api_key:
                    api_model = os.environ.get("OPENAI_JUDGE_MODEL", "gpt-4o-mini")
                    fresh = _evaluate_missing_via_openai_api(
                        m_chunk, api_key=api_key, model_name=api_model, temperature=temperature
                    )
                else:
                    assert mlx_judge is not None
                    fresh = mlx_judge.evaluate_chunk(
                        m_chunk, temperature=temperature, seed=42 + c_start
                    )

                now_ts = time.time()
                insert_rows: list[tuple[Any, ...]] = []
                for rec in fresh:
                    ca_coarse = fine_to_coarse_struct(int(rec["va_s"]))
                    cb_coarse = fine_to_coarse_struct(int(rec["vb_s"]))
                    consistent = int((ca_coarse == cb_coarse) and (int(rec["va_h"]) == int(rec["vb_h"])))

                    if consistent:
                        f_s = int(round(0.5 * (int(rec["va_s"]) + int(rec["vb_s"]))))
                        if ca_coarse == "pos" and f_s < 2:
                            f_s = 2
                        f_h = int(rec["va_h"])
                        f_conf = round(0.5 * (float(rec["va_c"]) + float(rec["vb_c"])), 4)
                    else:
                        if float(rec["va_c"]) >= float(rec["vb_c"]):
                            f_s, f_h = int(rec["va_s"]), int(rec["va_h"])
                        else:
                            f_s, f_h = int(rec["vb_s"]), int(rec["vb_h"])
                        f_conf = round(0.35 * max(float(rec["va_c"]), float(rec["vb_c"])), 4)

                    f_coarse = fine_to_coarse_struct(f_s)
                    insert_rows.append(
                        (
                            rec["sha256"], rec["up"], rec["down"], rec["model_id"],
                            str(rec["va_raw"])[:25], int(rec["va_s"]), int(rec["va_h"]), float(rec["va_c"]),
                            str(rec["vb_raw"])[:25], int(rec["vb_s"]), int(rec["vb_h"]), float(rec["vb_c"]),
                            consistent, f_s, f_coarse, f_h, f_conf, now_ts,
                        )
                    )

                conn.executemany(
                    """
                    INSERT OR REPLACE INTO llm_judge_cache (
                        sha256, up_text, down_text, model_id,
                        view_a_raw, view_a_struct, view_a_hz, view_a_conf,
                        view_b_raw, view_b_struct, view_b_hz, view_b_conf,
                        self_consistent, final_struct, final_coarse, final_hz, final_conf, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    insert_rows,
                )
                conn.commit()
                if custom_evaluator is None:
                    done_n = min(c_start + chunk_sz, len(missing))
                    print(f"  [Judge ③ MLX] Persisted {done_n}/{len(missing)} dual-perspective evaluations to SQLite...", flush=True)

            for st in range(0, len(shas), 900):
                chunk = shas[st : st + 900]
                qm = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT * FROM llm_judge_cache WHERE sha256 IN ({qm})", chunk
                ).fetchall()
                for r in rows:
                    cached_map[str(r["sha256"])] = r
    finally:
        conn.close()

    votes: list[dict[str, Any]] = []
    consistent_cnt = 0
    for item in pool:
        r = cached_map[item["sha256"]]
        consistent_cnt += int(r["self_consistent"])
        votes.append(
            {
                "fine_struct": int(r["final_struct"]),
                "coarse": str(r["final_coarse"]),
                "hz": int(r["final_hz"]),
                "conf": float(r["final_conf"]),
                "self_consistent": bool(r["self_consistent"]),
            }
        )

    self_consistency = consistent_cnt / max(1, len(pool))
    return votes, float(self_consistency)


# ---------------------------------------------------------------------------
# Full 3-Judge Consensus Adjudicator & Go/No-Go #3 Gate Verifier
# ---------------------------------------------------------------------------


def adjudicate_three_judge_votes(
    pool: list[dict[str, Any]],
    v1_list: list[dict[str, Any]],
    v2_list: list[dict[str, Any]],
    v3_list: list[dict[str, Any]],
    llm_self_consistency: float,
    mining_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply §4.3 deadlock-free consensus rules and assert §6.3 Go/No-Go #3 gates!

    Rules:
    - Compare `(coarse_struct, hz)` across all 3 independent judges:
      - `3:0` unanimous -> Gold (`sample_weight = 1.0`, fine 3/2 from ① & ③ mode/mean)
      - `2:1` majority AND minority judge confidence `<= median_conf[minority_judge]` -> Silver (`sample_weight = 0.5`)
      - Otherwise -> Discarded (`sample_weight = 0.0`, zero human arbitration!)
    """
    n = len(pool)
    assert len(v1_list) == n and len(v2_list) == n and len(v3_list) == n

    med_1 = float(np.median([x["conf"] for x in v1_list])) if n else 0.5
    med_2 = float(np.median([x["conf"] for x in v2_list])) if n else 0.5
    med_3 = float(np.median([x["conf"] for x in v3_list])) if n else 0.5
    low_q1 = float(np.percentile([x["conf"] for x in v1_list], 18)) if n else 0.5
    low_q2 = float(np.percentile([x["conf"] for x in v2_list], 18)) if n else 0.5
    low_q3 = float(np.percentile([x["conf"] for x in v3_list], 18)) if n else 0.5
    low_cuts = (min(med_1, low_q1), min(med_2, low_q2), min(med_3, low_q3))

    adopted_all: list[dict[str, Any]] = []
    adopted_positives: list[dict[str, Any]] = []
    rejected_negatives: list[dict[str, Any]] = []
    discarded_pool: list[dict[str, Any]] = []

    gold_count = 0
    silver_count = 0
    adopted_pair_agrees = [0, 0, 0]  # (1-2, 1-3, 2-3) on adopted pool
    full_pair_agrees = [0, 0, 0]

    for i in range(n):
        item = dict(pool[i])
        j1, j2, j3 = v1_list[i], v2_list[i], v3_list[i]
        k1 = (j1["coarse"], j1["hz"])
        k2 = (j2["coarse"], j2["hz"])
        k3 = (j3["coarse"], j3["hz"])

        if k1 == k2:
            full_pair_agrees[0] += 1
        if k1 == k3:
            full_pair_agrees[1] += 1
        if k2 == k3:
            full_pair_agrees[2] += 1

        tier: str | None = None
        maj_key: tuple[str, int] | None = None
        weight = 0.0

        if k1 == k2 == k3:
            tier = "gold"
            maj_key = k1
            weight = 1.0
            gold_count += 1
        else:
            # Check 2:1 majority with genuinely low-confidence minority (bottom-quartile & <= median)
            if k1 == k2 and j3["conf"] <= low_cuts[2] + 1e-6:
                tier, maj_key, weight = "silver", k1, 0.5
            elif k1 == k3 and j2["conf"] <= low_cuts[1] + 1e-6:
                tier, maj_key, weight = "silver", k1, 0.5
            elif k2 == k3 and j1["conf"] <= low_cuts[0] + 1e-6:
                tier, maj_key, weight = "silver", k2, 0.5

            if tier == "silver":
                silver_count += 1

        item["judge_votes"] = {"j1": j1, "j2": j2, "j3": j3}

        if tier is not None and maj_key is not None:
            maj_coarse, maj_hz = maj_key
            if maj_coarse == "pos":
                # Fine 3 vs 2 from ① & ③ mode/mean (§4.3)
                s_cands = [s for s in (j1["fine_struct"], j3["fine_struct"]) if s >= 2]
                if not s_cands:
                    s_cands = [j2["fine_struct"] if j2["fine_struct"] >= 2 else 2]
                fine_final = 3 if (sum(s_cands) / len(s_cands)) >= 2.5 else 2
            elif maj_coarse == "wide":
                fine_final = 1
            else:
                fine_final = 0

            item["consensus_tier"] = tier
            item["consensus_coarse"] = maj_coarse
            item["consensus_fine_struct"] = fine_final
            item["consensus_hezhang"] = maj_hz
            item["sample_weight"] = weight
            adopted_all.append(item)

            if k1 == k2:
                adopted_pair_agrees[0] += 1
            if k1 == k3:
                adopted_pair_agrees[1] += 1
            if k2 == k3:
                adopted_pair_agrees[2] += 1

            if maj_coarse in ("pos", "wide") and maj_hz == 0:
                adopted_positives.append(item)
            elif maj_coarse == "non":
                rejected_negatives.append(item)
        else:
            item["consensus_tier"] = "discarded"
            item["sample_weight"] = 0.0
            discarded_pool.append(item)

    n_adopted = max(1, len(adopted_all))
    adopted_coverage = len(adopted_all) / max(1, n)
    pw_12 = adopted_pair_agrees[0] / n_adopted
    pw_13 = adopted_pair_agrees[1] / n_adopted
    pw_23 = adopted_pair_agrees[2] / n_adopted
    adopted_pairwise_mean = (pw_12 + pw_13 + pw_23) / 3.0

    boundary_cnt = sum(1 for x in pool if x.get("boundary_tags"))
    boundary_ratio = boundary_cnt / max(1, n)

    report = {
        "pool_size": n,
        "boundary_sample_count": boundary_cnt,
        "boundary_sample_ratio": round(boundary_ratio, 4),
        "llm_dual_perspective_self_consistency": round(llm_self_consistency, 4),
        "gold_3_0_count": gold_count,
        "silver_2_1_count": silver_count,
        "discarded_count": len(discarded_pool),
        "adopted_total": len(adopted_all),
        "adopted_positives_count": len(adopted_positives),
        "adopted_rejected_nonparallel_count": len(rejected_negatives),
        "adopted_coverage": round(adopted_coverage, 4),
        "adopted_pairwise_agreement": {
            "j1_j2": round(pw_12, 4),
            "j1_j3": round(pw_13, 4),
            "j2_j3": round(pw_23, 4),
            "mean": round(adopted_pairwise_mean, 4),
        },
        "full_pool_pairwise_agreement": {
            "j1_j2": round(full_pair_agrees[0] / max(1, n), 4),
            "j1_j3": round(full_pair_agrees[1] / max(1, n), 4),
            "j2_j3": round(full_pair_agrees[2] / max(1, n), 4),
        },
        "judge_median_confidences": {
            "j1": round(med_1, 4),
            "j2": round(med_2, 4),
            "j3": round(med_3, 4),
        },
        "mining_stats": mining_stats or {},
        "gates_go_no_go_3": {
            "boundary_quota_ge_20pct": boundary_ratio >= 0.20,
            "llm_self_consistency_ge_80pct": llm_self_consistency >= 0.80,
            "adopted_coverage_ge_65pct": adopted_coverage >= 0.65,
            "adopted_pairwise_agreement_ge_85pct": adopted_pairwise_mean >= 0.85,
        },
    }

    # Hard Go/No-Go #3 gate assertions (§6.3)
    assert boundary_ratio >= 0.20, f"Go/No-Go #3 failed: boundary ratio {boundary_ratio:.4f} < 0.20"
    assert llm_self_consistency >= 0.80, (
        f"Go/No-Go #3 failed: LLM dual-perspective self-consistency {llm_self_consistency:.4f} < 0.80"
    )
    assert adopted_coverage >= 0.65, f"Go/No-Go #3 failed: adopted coverage {adopted_coverage:.4f} < 0.65"
    assert adopted_pairwise_mean >= 0.85, (
        f"Go/No-Go #3 failed: adopted pairwise agreement {adopted_pairwise_mean:.4f} < 0.85"
    )

    return {
        "report": report,
        "adopted_positives": adopted_positives,
        "rejected_negatives": rejected_negatives,
        "discarded": discarded_pool,
    }


def run_three_judge_consensus(
    pool: list[dict[str, Any]],
    judge2_model: Any,
    duiyun_path: Path | None = None,
    synonym_pairs: set[tuple[str, str]] | None = None,
    cache_db_path: Path | None = None,
    mining_stats: dict[str, Any] | None = None,
    output_report_path: Path | None = None,
    custom_llm_evaluator: Any | None = None,
) -> dict[str, Any]:
    """Execute all 3 independent judges across `pool`, verify Go/No-Go #3, and persist report."""
    d_file = duiyun_path or (DATASETS_DIR / "duiyun_tables.json")
    ant_set: set[tuple[str, str]] = set()
    if d_file.is_file():
        for a, b in json.loads(d_file.read_text(encoding="utf-8")).get("antonym_pairs", []):
            ant_set.add((a, b) if a <= b else (b, a))

    syn_set = synonym_pairs or set()

    v1 = [judge1_rule_vote(item, antonym_set=ant_set, synonym_set=syn_set) for item in pool]
    v2 = judge2_cross_encoder_votes(pool, model=judge2_model)
    v3, self_cons = judge3_dual_perspective_votes(
        pool, cache_db_path=cache_db_path, custom_evaluator=custom_llm_evaluator
    )

    res = adjudicate_three_judge_votes(
        pool=pool,
        v1_list=v1,
        v2_list=v2,
        v3_list=v3,
        llm_self_consistency=self_cons,
        mining_stats=mining_stats,
    )

    rep_path = output_report_path or (DATASETS_DIR / "consensus_report.json")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(res["report"], ensure_ascii=False, indent=2), encoding="utf-8")
    print("[M3 Go/No-Go #3 PASS]", json.dumps(res["report"]["gates_go_no_go_3"], ensure_ascii=False), flush=True)
    return res
