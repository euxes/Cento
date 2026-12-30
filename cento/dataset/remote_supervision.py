"""Remote Supervision Couplet Mining & >=20% Boundary Sample Quota (§4.2, §6.3).

Extracts all 4 couplets (couplet_idx 0..3: 首/颔/颈/尾) from `lvsui_poems` in `corpus.sqlite`:
- Couplet position is strictly a weak prior (NEVER used directly as a positive/negative label!):
  - Discards non-parallel middle couplets such as Cui Hao's `"黃鶴一去不復返 / 白雲千載空悠悠"` from positive prefilter (routing them into the ~1,500 rejected middle-couplet negative/boundary audit slice);
  - Recovers genuinely parallel first/last couplets such as Du Fu's `"風急天高猿嘯哀 / 渚清沙白鳥飛回"` and `"即從巴峽穿巫峽 / 便下襄陽向洛陽"`.
- Explicitly tags and enforces **>= 20% boundary sample quota** across 7 poetic boundary categories:
  1. `7_ping_or_ao`       : 7-Ping / all-Ping or extreme Ao-ge lines
  2. `rusheng_tail`       : High-frequency / Pingshui Ru-sheng upper-line tails
  3. `borrow`             : Polysemous or homophonic Jiedui (借对) triggers
  4. `flow`               : Sequential / causal Liushui-dui (流水对) connective pairs
  5. `touchun_ge`         : Tou-Chun-Ge (偷春格: parallel 1st couplet + non-parallel 2nd couplet)
  6. `double_neg_hezhang` : Polarity-flipped complementary-predicate Hezhang candidates
  7. `borderline_hezhang` : High semantic similarity / single-span overlap borderline couplets (疑似合掌)
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from cento.constants import (
    CLASSICAL_NEG_CHARS,
    CONTENT_UPOS_IDS,
    CORPUS_DB_PATH,
    DATASETS_DIR,
    FUNCTION_CHARS,
    FUNCTION_UPOS_IDS,
    HIGH_FREQ_RU_TAILS,
    PROFILES_DIR,
    TONE_BIT_P,
    TONE_BIT_Z,
)
from cento.rerank.features import UPOS_COMPAT_LUT

# Sequential / causal connective markers characteristic of 流水對 (§1.1, Appendix A)
_FLOW_HEAD_PAIRS: tuple[tuple[str, str], ...] = (
    ("即從", "便下"), ("欲窮", "更上"), ("即今", "何處"), ("但使", "不教"),
    ("縱使", "那堪"), ("直須", "莫待"), ("不知", "何處"), ("借問", "遙指"),
    ("若非", "會向"), ("莫道", "須知"), ("才見", "又聞"), ("纔見", "又聞"),
    ("已見", "更聞"), ("未及", "先聞"), ("行到", "坐看"), ("試問", "何如"),
    ("一自", "幾回"), ("自從", "不覺"), ("待到", "便是"), ("若問", "但看"),
)
_FLOW_FIRST_CHARS: tuple[tuple[str, str], ...] = (
    ("即", "便"), ("欲", "更"), ("但", "不"), ("縱", "那"),
    ("已", "更"), ("未", "先"), ("才", "又"), ("纔", "又"),
    ("若", "須"), ("既", "還"), ("方", "便"), ("直", "莫"),
)

# Polysemous & homophonic 借對 triggers (§1.1, §5.2 Channel B)
_BORROW_WORDS: tuple[str, ...] = (
    "尋常", "青春", "白頭", "白首", "滄海", "黃菊", "青山", "紅塵",
    "紫宸", "青雲", "白衣", "黃泉", "碧落", "丹心", "素書", "清風",
    "苦心", "算來", "數聲", "幾度", "千金", "萬里", "五湖", "四海",
)
_BORROW_HOMOPHONE_CHARS: frozenset[str] = frozenset("清青滄蒼紅虹子紫苦菊梨離思絲棋期")

# Extended high-frequency Pingshui Ru-sheng characters for accurate Ru-sheng tail detection
_COMMON_RUSHENG_CHARS: frozenset[str] = frozenset(
    "窟出月雪竹發客白石日一七八十百尺赤碧色國北得德黑墨力職識食息極"
    "木屋獨讀谷菊足曲玉綠錄俗續燭觸束辱屬局促毒宿福幅伏服牧熟肉育"
    "覺角岳樂捉桌朔數濁濯學確殼樸邈握渥藥薄落閣鶴爵雀弱若約腳卻略"
    "虐掠削作索錯各託博郭寞絡幕鐸壑昨作惡閣踏颯合塔答納榻雜臘匝衲"
    "急及泣邑吸習入立集拾笠揖濕襲給級澀粒汁室實疾失吉漆筆密蜜必畢"
    "匹悉戌律率質秩逸溢瑟膝匹述術物佛拂屈鬱乞迄沒骨忽勃卒歿闕髮歇"
    "竭碣越鉞穴血決訣缺切竊鐵頁結潔節絕滅裂烈哲徹設舌折熱別列說悅"
    "拙輟雪血接捷妾蝶疊葉帖貼獵涉業脅怯劫匣鴨壓押甲夾狹峽洽恰法乏"
    "札拔察殺剎達滑轄刮刷闊活奪脫末沫抹括筈渴葛割喝褐歇謁遏發伐罰"
    "襪越曰撮掇鉢潑撮立急入泣濕集邑習拾襲及級澀粒吸揖笠汁"
)


def pair_sha256(up_text: str, down_text: str) -> str:
    return hashlib.sha256(f"{up_text.strip()}|{down_text.strip()}".encode("utf-8")).hexdigest()


def _has_adjacent_reduplication(text: str) -> tuple[bool, list[int]]:
    """Detect adjacent reduplicated characters (e.g. `悠悠` at pos 5,6)."""
    positions = [i for i in range(len(text) - 1) if text[i] == text[i + 1]]
    return bool(positions), positions


def _load_profile_arrays(profiles_dir: Path) -> dict[str, np.ndarray] | None:
    npz_path = profiles_dir / "corpus_profiles.npz"
    keys = ("tone_bits", "coarse_upos", "func_mask", "neg_flag", "rhythm_id", "intra_topo_id", "sem_masks", "lengths")
    if all((profiles_dir / f"{k}.npy").is_file() for k in keys):
        return {k: np.load(profiles_dir / f"{k}.npy", mmap_mode="r") for k in keys}
    if npz_path.is_file():
        data = np.load(npz_path)
        return {k: data[k] for k in keys if k in data}
    return None


def _build_line_profile_dict(
    line_id: int,
    text: str,
    poem_id: int,
    prof_arrays: dict[str, np.ndarray] | None,
    online_profiler: Any | None,
) -> dict[str, Any]:
    """Fetch precomputed profile from `corpus_profiles` or fall back to `LineProfiler`."""
    L = len(text)
    if prof_arrays is not None and 0 <= line_id < len(prof_arrays["lengths"]):
        tb = [int(x) for x in prof_arrays["tone_bits"][line_id, :L]]
        upos = [int(x) for x in prof_arrays["coarse_upos"][line_id, :L]]
        sem = [int(x) for x in prof_arrays["sem_masks"][line_id, :L]]
        fmask = int(prof_arrays["func_mask"][line_id])
        neg = int(prof_arrays["neg_flag"][line_id])
        rhy = int(prof_arrays["rhythm_id"][line_id])
        topo = int(prof_arrays["intra_topo_id"][line_id])
    elif online_profiler is not None:
        p = online_profiler.profile_line(text)
        tb = [int(x) for x in p.tone_bits[:L]]
        upos = [int(x) for x in p.coarse_upos[:L]]
        sem = [int(x) for x in p.sem_masks[:L]]
        fmask = int(p.func_mask)
        neg = int(p.neg_flag)
        rhy = int(p.rhythm_id)
        topo = int(p.intra_topo_id)
    else:
        # Lightweight deterministic fallback only when run in unit tests without full ONNX
        tb = [2 if ch in _COMMON_RUSHENG_CHARS else 3 for ch in text]
        upos = [8 if ch in FUNCTION_CHARS else 0 for ch in text]
        sem = [0] * L
        fmask = sum((1 << i) for i, ch in enumerate(text) if ch in FUNCTION_CHARS)
        neg = 1 if any(ch in CLASSICAL_NEG_CHARS for ch in text) else 0
        rhy = 1 if L == 5 else 2
        topo = 0

    tail_tb = tb[L - 1] if L > 0 else 3
    role = "down" if tail_tb == TONE_BIT_P else "up"
    return {
        "line_id": int(line_id),
        "poem_id": int(poem_id),
        "norm_text": text,
        "length": L,
        "inferred_role": role,
        "tone_bits": tb,
        "coarse_upos": upos,
        "sem_masks": sem,
        "func_mask": fmask,
        "neg_flag": neg,
        "rhythm_id": rhy,
        "intra_topo_id": topo,
    }


def evaluate_prefilter_and_boundaries(
    up_prof: dict[str, Any],
    down_prof: dict[str, Any],
    couplet_idx: int,
    antonym_set: set[tuple[str, str]] | None = None,
    synonym_set: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Compute §4.2 prefilter metrics and §6.3 fine-grained boundary tags for a couplet."""
    u_text: str = up_prof["norm_text"]
    v_text: str = down_prof["norm_text"]
    L = len(u_text)

    u_tb = up_prof["tone_bits"]
    v_tb = down_prof["tone_bits"]
    u_upos = up_prof["coarse_upos"]
    v_upos = down_prof["coarse_upos"]
    u_sem = up_prof["sem_masks"]
    v_sem = down_prof["sem_masks"]

    # 1. Tail tone validity:
    # Standard regulated couplets have upper Ze & lower Ping; in 1st couplets (`couplet_idx == 0`),
    # first-line-rhyming regulated verse (`首句入韻`, e.g. Du Fu's `風急天高猿嘯哀 / 渚清沙白鳥飛回`) has Ping + Ping!
    standard_tail = bool((u_tb[L - 1] & TONE_BIT_Z) and (v_tb[L - 1] & TONE_BIT_P))
    first_couplet_rhyme_tail = bool(
        couplet_idx == 0 and (u_tb[L - 1] & TONE_BIT_P) and (v_tb[L - 1] & TONE_BIT_P)
    )
    tail_valid = standard_tail or first_couplet_rhyme_tail

    # 2. Adjacent reduplication symmetry check (catches `不復返` vs `空悠悠`!)
    u_has_dup, u_dup_pos = _has_adjacent_reduplication(u_text)
    v_has_dup, v_dup_pos = _has_adjacent_reduplication(v_text)
    dup_asymmetry = u_dup_pos != v_dup_pos

    # 3. Function-word positional symmetry & content UPOS compatibility
    func_matches = 0
    content_positions = 0
    content_upos_score_sum = 0.0
    sem_intersections = 0

    for i in range(L):
        u_is_func = (u_upos[i] in FUNCTION_UPOS_IDS) or (u_text[i] in FUNCTION_CHARS)
        v_is_func = (v_upos[i] in FUNCTION_UPOS_IDS) or (v_text[i] in FUNCTION_CHARS)
        if u_is_func == v_is_func:
            func_matches += 1
        if not u_is_func and not v_is_func:
            content_positions += 1
            compat = float(UPOS_COMPAT_LUT[u_upos[i] & 0x0F, v_upos[i] & 0x0F])
            content_upos_score_sum += compat
        elif u_upos[i] in CONTENT_UPOS_IDS or v_upos[i] in CONTENT_UPOS_IDS:
            content_positions += 1
            compat = float(UPOS_COMPAT_LUT[u_upos[i] & 0x0F, v_upos[i] & 0x0F])
            content_upos_score_sum += compat
        if (u_sem[i] & v_sem[i]) != 0:
            sem_intersections += 1

    func_align_rate = func_matches / max(1, L)
    content_upos_rate = content_upos_score_sum / max(1, content_positions)
    sem_match_rate = sem_intersections / max(1, L)
    rhythm_match = bool(up_prof["rhythm_id"] == down_prof["rhythm_id"])

    # Flow / Borrow / Boundary signal detection
    _NUM_CHARS = frozenset("一二三四五六七八九十百千萬億半雙兩幾")
    _COLOR_CHARS = frozenset("紅綠青白黃紫翠朱丹碧蒼素玄藍皓緋")
    is_flow = (
        (u_text[:2], v_text[:2]) in _FLOW_HEAD_PAIRS
        or ((u_text[0], v_text[0]) in _FLOW_FIRST_CHARS and func_align_rate >= 0.70)
    )
    # Genuine borrow requires cross-side target semantic anchor (e.g. `尋常` vs number, or homophone vs color)
    has_word_borrow = (
        ("尋常" in u_text and any(c in _NUM_CHARS for c in v_text))
        or ("尋常" in v_text and any(c in _NUM_CHARS for c in u_text))
        or any(
            w in u_text and any(c in _COLOR_CHARS or c in _NUM_CHARS for c in v_text)
            for w in ("青春", "白頭", "白首", "滄海", "黃菊", "青山", "紅塵", "青雲", "白衣", "黃泉", "碧落", "丹心", "千金", "萬里")
        )
        or any(
            w in v_text and any(c in _COLOR_CHARS or c in _NUM_CHARS for c in u_text)
            for w in ("青春", "白頭", "白首", "滄海", "黃菊", "青山", "紅塵", "青雲", "白衣", "黃泉", "碧落", "丹心", "千金", "萬里")
        )
    )
    has_homophone_color_borrow = any(
        (
            (u_text[i] in "清滄虹子" and v_text[i] in _COLOR_CHARS)
            or (v_text[i] in "清滄虹子" and u_text[i] in _COLOR_CHARS)
        )
        and (u_sem[i] == 0 or v_sem[i] == 0 or (u_sem[i] & v_sem[i]) == 0)
        for i in range(L)
    )
    is_borrow = bool(has_word_borrow or has_homophone_color_borrow)

    # All-Ping / 7-Ping (e.g. `中巴之東巴東山`) or extreme Ao-ge detection (pure Ping `tb == TONE_BIT_P` at rhythm points)
    rhythm_pts = (1, 3) if L == 5 else (1, 3, 5)
    u_pure_ping_cnt = sum(1 for tb in u_tb if tb == TONE_BIT_P)
    v_pure_ping_cnt = sum(1 for tb in v_tb if tb == TONE_BIT_P)
    u_rhy_all_pure_p = all(u_tb[p] == TONE_BIT_P for p in rhythm_pts)
    v_rhy_all_pure_p = all(v_tb[p] == TONE_BIT_P for p in rhythm_pts)
    same_rhythm_tone = all(u_tb[p] == v_tb[p] and u_tb[p] in (TONE_BIT_P, TONE_BIT_Z) for p in rhythm_pts)
    is_7ping_or_ao = (
        u_pure_ping_cnt >= L - 1
        or v_pure_ping_cnt >= L - 1
        or u_rhy_all_pure_p
        or v_rhy_all_pure_p
        or same_rhythm_tone
    )

    is_rusheng_tail = (u_text[-1] in HIGH_FREQ_RU_TAILS) or (u_text[-1] in _COMMON_RUSHENG_CHARS)

    # Polarity flip + antonymous/synonymous span check
    neg_flip = bool(up_prof["neg_flag"]) != bool(down_prof["neg_flag"])
    ant_hits = 0
    syn_hits = 0
    if antonym_set:
        for i in range(L):
            a, b = u_text[i], v_text[i]
            uk = (a, b) if a <= b else (b, a)
            if uk in antonym_set:
                ant_hits += 1
    if synonym_set:
        for i in range(L):
            a, b = u_text[i], v_text[i]
            if a != b:
                uk = (a, b) if a <= b else (b, a)
                if uk in synonym_set and (not antonym_set or uk not in antonym_set):
                    syn_hits += 1

    is_double_neg_cand = neg_flip and ant_hits >= 1 and syn_hits >= 1
    # §1.2 Rule 1: Semantic class overlap alone is Gongdui, NEVER Hezhang!
    # Borderline Hezhang requires partial (1-span, <2/3) atomic `=` synonym overlap + high semantic alignment (e.g. `逾/更` in `蟬噪林逾靜/鳥鳴山更幽`).
    is_borderline_hz = (not is_double_neg_cand) and (
        1 <= syn_hits < max(2, int(np.ceil((L - 1) * 2.0 / 3.0))) and sem_match_rate >= 0.45 and ant_hits == 0
    )

    boundary_tags: list[str] = []
    if is_7ping_or_ao:
        boundary_tags.append("7_ping_or_ao")
    if is_rusheng_tail:
        boundary_tags.append("rusheng_tail")
    if is_borrow:
        boundary_tags.append("borrow")
    if is_flow:
        boundary_tags.append("flow")
    if is_double_neg_cand:
        boundary_tags.append("double_neg_hezhang")
    if is_borderline_hz:
        boundary_tags.append("borderline_hezhang")

    # §4.2 Prefilter decision:
    # Parallelism requires tail validity, symmetric reduplication, function-word alignment,
    # and >= 0.60 content coarse-UPOS compatibility (supported by rhythm match, strong UPOS, semantic class alignment, or flow).
    prefilter_pass = bool(
        tail_valid
        and (not dup_asymmetry)
        and func_align_rate >= 0.70 - 1e-6
        and content_upos_rate >= 0.58 - 1e-6
        and (rhythm_match or content_upos_rate >= 0.70 or sem_match_rate >= 0.40 or is_flow)
    )

    return {
        "prefilter_pass": prefilter_pass,
        "tail_valid": tail_valid,
        "dup_asymmetry": dup_asymmetry,
        "rhythm_match": rhythm_match,
        "func_align_rate": round(func_align_rate, 4),
        "content_upos_rate": round(content_upos_rate, 4),
        "sem_match_rate": round(sem_match_rate, 4),
        "ant_hits": ant_hits,
        "syn_hits": syn_hits,
        "boundary_tags": boundary_tags,
        "couplet_idx": couplet_idx,
    }


def mine_lvsui_consensus_pool(
    db_path: Path = CORPUS_DB_PATH,
    profiles_dir: Path = PROFILES_DIR,
    duiyun_path: Path | None = None,
    synonym_pairs: set[tuple[str, str]] | None = None,
    target_pos_quota: int = 2400,
    target_rejected_mid_quota: int = 600,
    min_boundary_ratio: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract all 4 couplets per Yingkui Lvsui poem and assemble the ~7,500-pair consensus pool
    with strictly >= 20% (target >= 25%) boundary sample quota (§4.2, §6.3).
    """
    rng = np.random.default_rng(seed)
    duiyun_file = duiyun_path or (DATASETS_DIR / "duiyun_tables.json")
    antonym_set: set[tuple[str, str]] = set()
    if duiyun_file.is_file():
        d_obj = json.loads(duiyun_file.read_text(encoding="utf-8"))
        for a, b in d_obj.get("antonym_pairs", []):
            antonym_set.add((a, b) if a <= b else (b, a))

    prof_arrays = _load_profile_arrays(profiles_dir)
    online_profiler = None
    if prof_arrays is None:
        try:
            from cento.profile.profiler import LineProfiler

            online_profiler = LineProfiler()
        except Exception:
            online_profiler = None

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        lvsui_rows = conn.execute(
            """
            SELECT lv.lvsui_id, lv.volume, lv.category, lv.meter, lv.title AS lv_title,
                   lv.author AS lv_author, lv.raw_text, lv.matched_poem_id,
                   p.dynasty, p.author AS p_author, p.title AS p_title
            FROM lvsui_poems lv
            LEFT JOIN poems p ON p.poem_id = lv.matched_poem_id
            ORDER BY lv.lvsui_id ASC
            """
        ).fetchall()

        matched_pids = [int(r["matched_poem_id"]) for r in lvsui_rows if r["matched_poem_id"] is not None]
        lines_by_poem: dict[int, list[sqlite3.Row]] = {}
        if matched_pids:
            # Batch fetch lines for all matched Lvsui poems
            chunk_sz = 900
            for start in range(0, len(matched_pids), chunk_sz):
                chunk = matched_pids[start : start + chunk_sz]
                q_marks = ",".join("?" for _ in chunk)
                lrows = conn.execute(
                    f"""
                    SELECT line_id, poem_id, couplet_idx, side, length, norm_text
                    FROM lines
                    WHERE poem_id IN ({q_marks})
                    ORDER BY poem_id ASC, couplet_idx ASC, side ASC, line_id ASC
                    """,
                    chunk,
                ).fetchall()
                for lr in lrows:
                    lines_by_poem.setdefault(int(lr["poem_id"]), []).append(lr)
    finally:
        conn.close()

    all_couplets: list[dict[str, Any]] = []
    seen_sha: set[str] = set()

    for r in lvsui_rows:
        lv_id = int(r["lvsui_id"])
        pid = int(r["matched_poem_id"]) if r["matched_poem_id"] is not None else -(100_000 + lv_id)
        author = str(r["p_author"] or r["lv_author"] or "佚名")
        title = str(r["p_title"] or r["lv_title"] or "")
        dynasty = str(r["dynasty"] or "")
        meter = int(r["meter"] or 7)

        poem_couplets_raw: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        if pid >= 0 and pid in lines_by_poem and len(lines_by_poem[pid]) >= 8:
            p_lines = lines_by_poem[pid][:8]
            for c_idx in range(4):
                u_row = p_lines[2 * c_idx]
                v_row = p_lines[2 * c_idx + 1]
                if len(u_row["norm_text"]) == len(v_row["norm_text"]) in (5, 7):
                    u_prof = _build_line_profile_dict(
                        int(u_row["line_id"]), str(u_row["norm_text"]), pid, prof_arrays, online_profiler
                    )
                    v_prof = _build_line_profile_dict(
                        int(v_row["line_id"]), str(v_row["norm_text"]), pid, prof_arrays, online_profiler
                    )
                    poem_couplets_raw.append((c_idx, u_prof, v_prof))
        else:
            raw_body = str(r["raw_text"] or "")
            if meter in (5, 7) and len(raw_body) == meter * 8:
                for c_idx in range(4):
                    u_txt = raw_body[(2 * c_idx) * meter : (2 * c_idx + 1) * meter]
                    v_txt = raw_body[(2 * c_idx + 1) * meter : (2 * c_idx + 2) * meter]
                    if not (
                        all("\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf" for ch in u_txt)
                        and all("\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf" for ch in v_txt)
                    ):
                        continue
                    u_prof = _build_line_profile_dict(-1, u_txt, pid, None, online_profiler)
                    v_prof = _build_line_profile_dict(-1, v_txt, pid, None, online_profiler)
                    poem_couplets_raw.append((c_idx, u_prof, v_prof))

        if not poem_couplets_raw:
            continue

        evaluated_poem_couplets: list[dict[str, Any]] = []
        for c_idx, u_prof, v_prof in poem_couplets_raw:
            sha = pair_sha256(u_prof["norm_text"], v_prof["norm_text"])
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            ev = evaluate_prefilter_and_boundaries(
                u_prof, v_prof, couplet_idx=c_idx, antonym_set=antonym_set, synonym_set=synonym_pairs
            )
            evaluated_poem_couplets.append(
                {
                    "sha256": sha,
                    "poem_id": pid,
                    "lvsui_id": lv_id,
                    "author": author,
                    "title": title,
                    "dynasty": dynasty,
                    "couplet_idx": c_idx,
                    "length": u_prof["length"],
                    "up_line_id": u_prof["line_id"],
                    "down_line_id": v_prof["line_id"],
                    "up": u_prof["norm_text"],
                    "down": v_prof["norm_text"],
                    "up_prof": u_prof,
                    "down_prof": v_prof,
                    **ev,
                }
            )

        # Detect Tou-Chun-Ge (偷春格): 1st couplet parallel (prefilter_pass) while 2nd couplet is non-parallel!
        by_cidx = {item["couplet_idx"]: item for item in evaluated_poem_couplets}
        if 0 in by_cidx and 1 in by_cidx:
            if by_cidx[0]["prefilter_pass"] and (not by_cidx[1]["prefilter_pass"]):
                for idx_tc in (0, 1):
                    if "touchun_ge" not in by_cidx[idx_tc]["boundary_tags"]:
                        by_cidx[idx_tc]["boundary_tags"].append("touchun_ge")

        all_couplets.extend(evaluated_poem_couplets)

    # Partition into passed positive candidates & rejected middle/outer boundary candidates (§4.2)
    passed_pool = [c for c in all_couplets if c["prefilter_pass"]]
    rejected_mid_pool = [c for c in all_couplets if (not c["prefilter_pass"]) and c["couplet_idx"] in (1, 2)]
    rejected_outer_boundary = [
        c for c in all_couplets if (not c["prefilter_pass"]) and c["couplet_idx"] in (0, 3) and c["boundary_tags"]
    ]

    # Prioritize boundary-tagged items first so boundary quota >= 25% is strictly satisfied
    def _select_with_boundary_priority(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        if len(items) <= limit:
            return list(items)
        b_items = [x for x in items if x["boundary_tags"]]
        nb_items = [x for x in items if not x["boundary_tags"]]
        rng.shuffle(b_items)
        rng.shuffle(nb_items)
        take_b = min(len(b_items), max(int(limit * 0.45), limit - len(nb_items)))
        selected = b_items[:take_b] + nb_items[: limit - take_b]
        return selected

    selected_pos = _select_with_boundary_priority(passed_pool, target_pos_quota)
    rej_candidates = rejected_mid_pool + rejected_outer_boundary
    selected_rej = _select_with_boundary_priority(rej_candidates, target_rejected_mid_quota)

    consensus_pool = selected_pos + selected_rej
    boundary_count = sum(1 for x in consensus_pool if x["boundary_tags"])
    boundary_ratio = boundary_count / max(1, len(consensus_pool))

    # Enforce hard floor >= min_boundary_ratio
    if boundary_ratio < min_boundary_ratio:
        chosen_shas = {x["sha256"] for x in consensus_pool}
        extra_b = [x for x in all_couplets if x["boundary_tags"] and x["sha256"] not in chosen_shas]
        non_b_indices = [i for i, x in enumerate(consensus_pool) if not x["boundary_tags"]]
        rng.shuffle(non_b_indices)
        for rep_idx, eb in zip(non_b_indices, extra_b):
            consensus_pool[rep_idx] = eb
            boundary_count += 1
            if boundary_count / len(consensus_pool) >= min_boundary_ratio:
                break
        boundary_ratio = boundary_count / max(1, len(consensus_pool))

    tag_breakdown: dict[str, int] = {}
    for item in consensus_pool:
        for t in item["boundary_tags"]:
            tag_breakdown[t] = tag_breakdown.get(t, 0) + 1

    couplet_idx_counts = {
        str(k): sum(1 for x in consensus_pool if x["couplet_idx"] == k)
        for k in (0, 1, 2, 3)
    }

    return {
        "pool": consensus_pool,
        "stats": {
            "total_lvsui_couplets_extracted": len(all_couplets),
            "prefilter_passed_total": len(passed_pool),
            "rejected_middle_total": len(rejected_mid_pool),
            "consensus_pool_size": len(consensus_pool),
            "selected_positive_candidates": len(selected_pos),
            "selected_rejected_boundary": len(selected_rej),
            "boundary_sample_count": boundary_count,
            "boundary_sample_ratio": round(boundary_ratio, 4),
            "boundary_tag_breakdown": tag_breakdown,
            "couplet_idx_distribution": couplet_idx_counts,
            "recovered_first_last_parallel_count": sum(
                1 for x in selected_pos if x["couplet_idx"] in (0, 3)
            ),
        },
    }
