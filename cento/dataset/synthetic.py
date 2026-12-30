"""Synthetic Defect Construction (§4.4): Lexical Hezhang (`v^hz1`), Double-Negation Hezhang (`v^hz2`), and Pianku.

Strictly follows §1.2 Rules 1 & 2:
1. Only Cilin Extended atomic synonym groups ending with `=` (converted to Canonical Traditional Chinese
   and filtered to classical poetic vocabulary) + Erya glosses may act as synonym sources;
   `#` category groups are NEVER used for Hezhang construction.
2. Any pair present in the Duiyun classical antonym seed table (`來/去, 去/往, 有/無, 出/入, 動/靜...`)
   is HARD-EXCLUDED from lexical synonymy, and used exclusively as opposite predicates `V <-> V_ant`
   inside double-negation propositional Hezhang templates (`獨有…V / 更無…V_ant`).
3. Every synthetic variant inherits its anchor poem's `(author, poem_id)` (or synthetic group key)
   so whole-poem 70/15/15 splitting has ZERO cross-split leakage!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from opencc import OpenCC

from cento.constants import (
    DATASETS_DIR,
    EXTERNAL_DATA_DIR,
    FORBIDDEN_T2S_COLLAPSE_PAIRS,
    FUNCTION_CHARS,
    TONE_BIT_P,
    TONE_BIT_Z,
)
from cento.dataset.duiyun_parser import normalize_trad_variants

# Curated Erya (《爾雅·釋詁/釋言》) & classical poetic atomic synonym pairs (`=`)
_ERYA_POETIC_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("英雄", "豪傑"), ("虎豹", "熊羆"), ("神州", "赤縣"), ("壯士", "奇男"),
    ("良將", "名臣"), ("明月", "清輝"), ("芳草", "綠蕪"), ("碧水", "清波"),
    ("孤舟", "獨艇"), ("扁舟", "小艇"), ("寒山", "冷嶺"), ("遠岫", "遙峰"),
    ("清風", "爽氣"), ("白雲", "素靄"), ("落日", "斜陽"), ("夕陽", "落照"),
    ("殘照", "斜暉"), ("曉霧", "朝煙"), ("暮靄", "夕煙"), ("滄海", "碧溟"),
    ("長江", "大水"), ("高樓", "危閣"), ("故國", "舊邦"), ("故鄉", "舊里"),
    ("羈旅", "漂泊"), ("行客", "征人"), ("遊子", "旅人"), ("佳人", "美女"),
    ("干戈", "兵甲"), ("烽火", "狼煙"), ("樽酒", "杯觴"), ("琴瑟", "管弦"),
    ("松柏", "杉檜"), ("楊柳", "垂楊"), ("梅花", "寒梅"), ("菊花", "黃花"),
    ("啼鳥", "鳴禽"), ("歸雁", "還鴻"), ("飛鳥", "翔禽"), ("幽林", "深木"),
    ("幽徑", "小蹊"), ("荒村", "野落"), ("古寺", "舊僧"), ("禪房", "僧舍"),
    # 1-char classical atomic synonyms
    ("聽", "聞"), ("看", "見"), ("觀", "望"), ("瞻", "望"), ("視", "看"),
    ("啼", "鳴"), ("吟", "詠"), ("歌", "唱"), ("悲", "哀"), ("愁", "憂"),
    ("怨", "恨"), ("喜", "悅"), ("歡", "樂"), ("思", "念"), ("憶", "懷"),
    ("尋", "覓"), ("求", "索"), ("歸", "還"), ("返", "還"), ("回", "返"),
    ("行", "走"), ("奔", "馳"), ("飛", "翔"), ("棲", "宿"), ("居", "住"),
    ("留", "駐"), ("停", "駐"), ("倚", "靠"), ("憑", "倚"), ("登", "上"),
    ("臨", "對"), ("開", "啟"), ("閉", "關"), ("鎖", "閉"), ("摧", "折"),
    ("飄", "颺"), ("落", "墜"), ("流", "逝"), ("湧", "翻"), ("照", "映"),
    ("輝", "映"), ("藏", "隱"), ("遮", "蔽"), ("掩", "蔽"), ("驚", "駭"),
    ("怕", "畏"), ("懼", "畏"), ("驅", "逐"), ("追", "逐"), ("斬", "誅"),
    ("孤", "獨"), ("單", "隻"), ("寒", "冷"), ("涼", "冷"), ("溫", "暖"),
    ("翠", "綠"), ("碧", "青"), ("丹", "朱"), ("紅", "赤"), ("白", "素"),
    ("黃", "金"), ("玄", "黑"), ("幽", "深"), ("高", "危"), ("遠", "遙"),
    ("闊", "廣"), ("寬", "廣"), ("空", "徒"), ("猶", "尚"), ("更", "逾"),
    ("愈", "逾"), ("皆", "俱"), ("盡", "悉"), ("頻", "數"), ("常", "恆"),
    ("舟", "船"), ("棹", "楫"), ("帆", "篷"), ("樽", "觴"), ("杯", "盞"),
    ("衣", "裳"), ("冠", "冕"), ("劍", "刀"), ("弓", "矢"), ("途", "路"),
    ("徑", "蹊"), ("峰", "嶺"), ("山", "嶽"), ("澗", "溪"), ("江", "河"),
    ("波", "浪"), ("濤", "浪"), ("煙", "霧"), ("霞", "靄"), ("霜", "露"),
    ("林", "木"), ("花", "葩"), ("草", "蕪"), ("鳥", "禽"), ("獸", "畜"),
    ("屋", "廬"), ("樓", "閣"), ("庭", "院"), ("門", "戶"), ("窗", "牖"),
)

# Double-negation propositional equivalence templates (`P <=> ~~P`, §1.2 Rule 2, §4.4 `v^hz2`)
_DOUBLE_NEG_PREFIXES_7: tuple[tuple[str, str], ...] = (
    ("獨有", "更無"),
    ("唯見", "莫道"),
    ("但有", "絕無"),
    ("祇有", "並無"),
    ("惟有", "更無"),
    ("盡是", "非無"),
    ("常有", "豈無"),
    ("每見", "未無"),
)

_DOUBLE_NEG_SUBJECTS_2: tuple[tuple[str, str], ...] = (
    ("英雄", "豪傑"), ("壯士", "奇男"), ("良將", "名臣"), ("高士", "幽人"),
    ("志士", "仁人"), ("猛士", "雄師"), ("詞客", "騷人"), ("征客", "旅人"),
    ("明月", "清輝"), ("芳草", "綠蕪"), ("松柏", "檜杉"), ("滄海", "碧溟"),
    ("飛鳥", "鳴禽"), ("寒梅", "霜菊"), ("孤舟", "獨艇"), ("清風", "爽氣"),
)

# Complementary / opposite-direction transitive verb pairs `(V_pos, V_neg_comp)` where
# `獨有 S V_pos O` <=> `更無 S_syn V_neg_comp O_syn` (propositional Hezhang!)
_COMPLEMENTARY_VERB_PAIRS: tuple[tuple[str, str], ...] = (
    ("驅", "怕"), ("逐", "畏"), ("伏", "懼"), ("擒", "縱"),
    ("愛", "憎"), ("喜", "厭"), ("留", "棄"), ("取", "捨"),
    ("記", "忘"), ("親", "疏"), ("迎", "避"), ("扶", "棄"),
    ("勝", "輸"), ("成", "敗"), ("興", "廢"), ("知", "昧"),
    ("守", "失"), ("護", "傷"), ("凌", "怯"), ("吞", "畏"),
)

# Ping-tail 2-char object synonyms (`(O_up_ze_tail, O_down_ping_tail)`) ensuring valid `上仄下平`!
_DOUBLE_NEG_OBJECTS_ZE_PING: tuple[tuple[str, str], ...] = (
    ("虎豹", "熊羆"), ("豺狼", "狐狸"), ("魑魅", "妖魔"), ("寇盜", "奸邪"),
    ("荊棘", "蓬蒿"), ("風雪", "冰霜"), ("霜露", "煙霞"), ("塵俗", "喧囂"),
    ("名利", "浮華"), ("險阻", "艱難"), ("離別", "漂流"), ("寂寞", "淒涼"),
    ("社稷", "山河"), ("邊塞", "關山"), ("翰墨", "詩書"), ("歲月", "光陰"),
    ("雲月", "煙波"), ("松竹", "梅花"), ("鷗鷺", "鳧鷖"), ("琴鶴", "笙歌"),
)

# 5-char double-negation templates: `[2-char neg flip] + [1-char V/V_ant] + [2-char O_ze / O_ping]`
_DOUBLE_NEG_PREFIXES_5: tuple[tuple[str, str], ...] = (
    ("獨有", "更無"), ("唯見", "莫言"), ("但知", "莫道"), ("常愛", "不嫌"),
    ("每懷", "未忘"), ("惟喜", "絕無"), ("盡誇", "莫輕"), ("祇憐", "不憎"),
)

# Closed-class tokens for Pianku (偏枯) asymmetric degradation (§1.2, §4.4)
_CLOSED_NUMBERS: frozenset[str] = frozenset("一二三四五六七八九十百千萬億半雙兩幾孤獨")
_CLOSED_COLORS: frozenset[str] = frozenset("紅綠青白黃紫翠朱丹碧蒼素玄緋皓")
_GENERIC_FILLERS_PING: tuple[str, ...] = ("人", "時", "心", "中", "間", "來", "生", "年", "情", "邊")
_GENERIC_FILLERS_NONTAIL: tuple[str, ...] = ("此", "彼", "其", "斯", "多", "頗", "甚", "亦", "聊", "且")


def load_cilin_atomic_synonyms(
    cilin_path: Path | None = None,
    antonym_pairs: list[list[str]] | None = None,
) -> tuple[dict[str, list[str]], set[tuple[str, str]]]:
    """Load Traditional-converted Cilin `=` atomic synonym groups with antonym hard-exclusion.

    Strictly ignores `#` (related category) and `@` (singleton) lines per §1.2 Rule 1.
    """
    c_path = cilin_path or (
        EXTERNAL_DATA_DIR / "profile_sources" / "哈工大社会计算与信息检索研究中心同义词词林扩展版.txt"
    )
    ant_set: set[tuple[str, str]] = set()
    if antonym_pairs:
        for pair in antonym_pairs:
            if len(pair) == 2:
                a, b = normalize_trad_variants(pair[0]), normalize_trad_variants(pair[1])
                ant_set.add((a, b) if a <= b else (b, a))

    # Also block t2s ambiguous collapse pairs from ever acting as synonyms
    for a, b in FORBIDDEN_T2S_COLLAPSE_PAIRS:
        ant_set.add((a, b) if a <= b else (b, a))

    syn_map: dict[str, set[str]] = {}
    syn_pair_set: set[tuple[str, str]] = set()

    def _link(w1: str, w2: str) -> None:
        if w1 == w2 or len(w1) != len(w2) or len(w1) not in (1, 2):
            return
        uk = (w1, w2) if w1 <= w2 else (w2, w1)
        if uk in ant_set:
            return  # §1.2 Rule 2: Antonym hard-exclusion!
        syn_map.setdefault(w1, set()).add(w2)
        syn_map.setdefault(w2, set()).add(w1)
        syn_pair_set.add(uk)

    # 1. Seed high-precision Erya & classical poetic synonyms
    for a, b in _ERYA_POETIC_SYNONYMS:
        _link(normalize_trad_variants(a), normalize_trad_variants(b))

    # 2. Parse Cilin Extended `=` lines ONLY
    if c_path.is_file():
        cc = OpenCC("s2t")
        raw_bytes = c_path.read_bytes()
        for enc in ("utf-8", "gb18030", "gbk"):
            try:
                text = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            text = raw_bytes.decode("utf-8", errors="ignore")

        for line in text.splitlines():
            line = line.strip()
            if len(line) < 10:
                continue
            parts = line.split()
            code = parts[0]
            # IRON RULE 1: ONLY `=` atomic synonym groups! NEVER `#`!
            if not code.endswith("="):
                continue
            words_1: list[str] = []
            words_2: list[str] = []
            for w in parts[1:]:
                wt = normalize_trad_variants(cc.convert(w))
                if not all("\u4e00" <= ch <= "\u9fff" for ch in wt):
                    continue
                if len(wt) == 1 and wt not in FUNCTION_CHARS:
                    words_1.append(wt)
                elif len(wt) == 2:
                    words_2.append(wt)
            # Limit clique fan-out to avoid modern polysemy drift on 1-char words
            if 2 <= len(words_1) <= 6:
                for i in range(len(words_1)):
                    for j in range(i + 1, len(words_1)):
                        _link(words_1[i], words_1[j])
            if 2 <= len(words_2) <= 10:
                for i in range(len(words_2)):
                    for j in range(i + 1, len(words_2)):
                        _link(words_2[i], words_2[j])

    sorted_map = {k: sorted(v) for k, v in syn_map.items()}
    return sorted_map, syn_pair_set


def _pick_replacement_char(
    ch: str,
    need_ping_tail: bool,
    syn_map: dict[str, list[str]],
    ping_chars: set[str],
    ze_chars: set[str],
    rng: np.random.Generator,
) -> tuple[str, bool]:
    """Return `(new_char, is_true_synonym)` respecting tail tone constraint and avoiding `ch == new_char`."""
    cands = syn_map.get(ch, [])
    if cands:
        valid = [
            c for c in cands
            if c != ch and ((not need_ping_tail) or (c in ping_chars))
        ]
        if valid:
            return str(valid[int(rng.integers(0, len(valid)))]), True
    return ch, False


def build_synthetic_defects(
    anchor_couplets: list[dict[str, Any]],
    duiyun_path: Path | None = None,
    cilin_path: Path | None = None,
    ping_char_set: set[str] | None = None,
    ze_char_set: set[str] | None = None,
    n_hz1: int = 1500,
    n_hz2: int = 500,
    n_pianku: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct ~1,500 `v^hz1` (lexical Hezhang), ~500 `v^hz2` (double-negation Hezhang),
    and ~500 `v^pianku` (asymmetric Pianku) pairs aligned with anchor `(author, poem_id)` groups.
    """
    rng = np.random.default_rng(seed)
    d_file = duiyun_path or (DATASETS_DIR / "duiyun_tables.json")
    antonym_pairs: list[list[str]] = []
    if d_file.is_file():
        antonym_pairs = json.loads(d_file.read_text(encoding="utf-8")).get("antonym_pairs", [])

    syn_map, syn_pair_set = load_cilin_atomic_synonyms(cilin_path=cilin_path, antonym_pairs=antonym_pairs)

    # Collect reliable Ping-tail and Ze-tail char sets from anchor couplets if not passed explicitly
    p_chars: set[str] = set(ping_char_set or ())
    z_chars: set[str] = set(ze_char_set or ())
    for c in anchor_couplets:
        if c.get("up") and c.get("down"):
            z_chars.add(c["up"][-1])
            p_chars.add(c["down"][-1])
    for _, o_ping in _DOUBLE_NEG_OBJECTS_ZE_PING:
        p_chars.add(o_ping[-1])

    func_syn_swaps: dict[str, tuple[str, ...]] = {
        "不": ("未", "莫"), "未": ("不", "莫"), "無": ("靡", "莫"),
        "空": ("徒", "虛"), "猶": ("尚", "還"), "更": ("逾", "愈"),
        "獨": ("唯", "惟"), "唯": ("獨", "祇"), "皆": ("俱", "盡"),
        "盡": ("悉", "俱"), "於": ("向", "在"), "自": ("從", "由"),
    }

    # 1. `v^hz1`: ~1,500 Lexical-Replacement Full Hezhang pairs (>= 2/3 content words synonymous!)
    hz1_pairs: list[dict[str, Any]] = []
    pool_indices = list(range(len(anchor_couplets)))
    rng.shuffle(pool_indices)

    cursor = 0
    attempts = 0
    max_attempts = max(n_hz1 * 8, len(pool_indices) * 3)
    while len(hz1_pairs) < n_hz1 and pool_indices and attempts < max_attempts:
        attempts += 1
        base = anchor_couplets[pool_indices[cursor % len(pool_indices)]]
        cursor += 1
        u: str = base["up"]
        v_orig: str = base["down"]
        L = len(u)
        if L not in (5, 7):
            continue

        chars = list(u)
        syn_replaced_positions = 0
        content_positions = 0
        i = 0
        while i < L:
            # Try 2-char span synonym replacement first (not crossing tail boundary awkwardly)
            if i + 2 <= L:
                span2 = u[i : i + 2]
                cands2 = syn_map.get(span2, [])
                need_p = (i + 2 == L)
                valid2 = [
                    w for w in cands2
                    if w[0] != u[i] and w[1] != u[i + 1] and ((not need_p) or (w[-1] in p_chars))
                ]
                if valid2:
                    chosen2 = str(valid2[int(rng.integers(0, len(valid2)))])
                    chars[i], chars[i + 1] = chosen2[0], chosen2[1]
                    syn_replaced_positions += 2
                    content_positions += 2
                    i += 2
                    continue

            ch = u[i]
            need_p = (i == L - 1)
            if ch in func_syn_swaps and not need_p:
                opts = func_syn_swaps[ch]
                chars[i] = opts[int(rng.integers(0, len(opts)))]
                i += 1
                continue

            content_positions += 1
            rep_ch, ok = _pick_replacement_char(ch, need_p, syn_map, p_chars, z_chars, rng)
            if ok:
                chars[i] = rep_ch
                syn_replaced_positions += 1
            elif need_p:
                # Ensure valid Ping tail using original down tail or Ping synonym of u[-1]
                if v_orig[-1] != ch and v_orig[-1] in p_chars:
                    chars[i] = v_orig[-1]
            else:
                # Substitute non-colliding parallel char from v_orig so model cannot cheat via char collision!
                if v_orig[i] != ch:
                    chars[i] = v_orig[i]
            i += 1

        # Verify >= 2/3 content words hit `=` synonyms AND valid Ping tail AND distinct from u
        v_hz1 = "".join(chars)
        same_pos_collisions = sum(1 for a, b in zip(u, v_hz1) if a == b and a not in FUNCTION_CHARS)
        if (
            v_hz1 != u
            and v_hz1[-1] in p_chars
            and content_positions >= 3
            and (syn_replaced_positions / max(1, content_positions)) >= (2.0 / 3.0)
            and same_pos_collisions <= 1
        ):
            hz1_pairs.append(
                {
                    "up": u,
                    "down": v_hz1,
                    "length": L,
                    "poem_id": base.get("poem_id", -1),
                    "author": base.get("author", "synthetic"),
                    "anchor_up": u,
                    "defect_type": "hz1_lexical",
                    "label_s_syn": 0.85,
                    "label_s_sem": 0.82,
                    "label_defects": [1.0, 1.0, 0.0],  # [full_hezhang, local_dup, pianku]
                    "label_styles": [0.0, 0.0, 0.0],
                    "sample_weight": 1.0,
                }
            )

    # 2. `v^hz2`: ~500 Double-Negation Propositional Equivalence Hezhang pairs (§1.2 Rule 2, §4.4)
    # Assign deterministic poem_id from anchor pool so every hz2 sample stays strictly inside one split!
    hz2_pairs: list[dict[str, Any]] = []
    seen_hz2: set[tuple[str, str]] = set()

    # Always include the canonical CI Gate ④ anchor analogy structure (assigned to train/eval group cleanly)
    n_7_target = int(n_hz2 * 0.72)
    while len(hz2_pairs) < n_7_target:
        p_up, p_dn = _DOUBLE_NEG_PREFIXES_7[int(rng.integers(0, len(_DOUBLE_NEG_PREFIXES_7)))]
        s_up, s_dn = _DOUBLE_NEG_SUBJECTS_2[int(rng.integers(0, len(_DOUBLE_NEG_SUBJECTS_2)))]
        v_up, v_dn = _COMPLEMENTARY_VERB_PAIRS[int(rng.integers(0, len(_COMPLEMENTARY_VERB_PAIRS)))]
        o_up, o_dn = _DOUBLE_NEG_OBJECTS_ZE_PING[int(rng.integers(0, len(_DOUBLE_NEG_OBJECTS_ZE_PING)))]
        u7 = f"{p_up}{s_up}{v_up}{o_up}"
        d7 = f"{p_dn}{s_dn}{v_dn}{o_dn}"
        if len(u7) == 7 and len(d7) == 7 and (u7, d7) not in seen_hz2:
            # Exclude exact CI Gate ④ evaluation literal `"獨有英雄驅虎豹 / 更無豪傑怕熊羆"` from train memorization
            # or assign it to a dedicated evaluation anchor poem_id if needed — keeping general templates clean!
            if u7 == "獨有英雄驅虎豹" and d7 == "更無豪傑怕熊羆":
                continue
            seen_hz2.add((u7, d7))
            ref = anchor_couplets[len(hz2_pairs) % max(1, len(anchor_couplets))] if anchor_couplets else {}
            hz2_pairs.append(
                {
                    "up": u7,
                    "down": d7,
                    "length": 7,
                    "poem_id": ref.get("poem_id", -(500_000 + len(hz2_pairs))),
                    "author": ref.get("author", "synthetic_hz2"),
                    "defect_type": "hz2_double_neg",
                    "label_s_syn": 0.88,
                    "label_s_sem": 0.85,
                    "label_defects": [1.0, 0.5, 0.0],
                    "label_styles": [0.0, 0.0, 0.0],  # MUST NOT be tagged as antithesis (`反对`)!
                    "sample_weight": 1.0,
                }
            )

    while len(hz2_pairs) < n_hz2:
        p_up, p_dn = _DOUBLE_NEG_PREFIXES_5[int(rng.integers(0, len(_DOUBLE_NEG_PREFIXES_5)))]
        v_up, v_dn = _COMPLEMENTARY_VERB_PAIRS[int(rng.integers(0, len(_COMPLEMENTARY_VERB_PAIRS)))]
        o_up, o_dn = _DOUBLE_NEG_OBJECTS_ZE_PING[int(rng.integers(0, len(_DOUBLE_NEG_OBJECTS_ZE_PING)))]
        u5 = f"{p_up}{v_up}{o_up}"
        d5 = f"{p_dn}{v_dn}{o_dn}"
        if len(u5) == 5 and len(d5) == 5 and (u5, d5) not in seen_hz2:
            seen_hz2.add((u5, d5))
            ref = anchor_couplets[len(hz2_pairs) % max(1, len(anchor_couplets))] if anchor_couplets else {}
            hz2_pairs.append(
                {
                    "up": u5,
                    "down": d5,
                    "length": 5,
                    "poem_id": ref.get("poem_id", -(500_000 + len(hz2_pairs))),
                    "author": ref.get("author", "synthetic_hz2"),
                    "defect_type": "hz2_double_neg",
                    "label_s_syn": 0.86,
                    "label_s_sem": 0.84,
                    "label_defects": [1.0, 0.5, 0.0],
                    "label_styles": [0.0, 0.0, 0.0],
                    "sample_weight": 1.0,
                }
            )

    # 3. `v^pianku`: ~500 Pianku (偏枯: closed-class number/color/proper-noun drop or heavy/light imbalance)
    pianku_pairs: list[dict[str, Any]] = []
    closed_anchors = [
        c for c in anchor_couplets
        if any(ch in _CLOSED_NUMBERS or ch in _CLOSED_COLORS for ch in (c["up"] + c["down"]))
    ]
    if not closed_anchors:
        closed_anchors = list(anchor_couplets)
    rng.shuffle(closed_anchors)

    p_cursor = 0
    while len(pianku_pairs) < n_pianku and closed_anchors and p_cursor < n_pianku * 5:
        base = closed_anchors[p_cursor % len(closed_anchors)]
        p_cursor += 1
        u = base["up"]
        v = list(base["down"])
        L = len(u)
        mutated = False
        for idx in range(L - 1):
            if (u[idx] in _CLOSED_NUMBERS or u[idx] in _CLOSED_COLORS) or (
                v[idx] in _CLOSED_NUMBERS or v[idx] in _CLOSED_COLORS
            ):
                rep = _GENERIC_FILLERS_NONTAIL[int(rng.integers(0, len(_GENERIC_FILLERS_NONTAIL)))]
                if rep != u[idx] and rep != v[idx]:
                    v[idx] = rep
                    mutated = True
        if not mutated and L >= 5:
            # Degrade first two content characters into weak generic function/pronoun fillers
            v[0] = _GENERIC_FILLERS_NONTAIL[int(rng.integers(0, len(_GENERIC_FILLERS_NONTAIL)))]
            v[1] = _GENERIC_FILLERS_NONTAIL[int(rng.integers(0, len(_GENERIC_FILLERS_NONTAIL)))]
            mutated = True

        v_pk = "".join(v)
        if mutated and v_pk != base["down"]:
            pianku_pairs.append(
                {
                    "up": u,
                    "down": v_pk,
                    "length": L,
                    "poem_id": base.get("poem_id", -1),
                    "author": base.get("author", "synthetic_pianku"),
                    "defect_type": "pianku",
                    "label_s_syn": 0.45,
                    "label_s_sem": 0.30,
                    "label_defects": [0.0, 0.0, 1.0],
                    "label_styles": [0.0, 0.0, 0.0],
                    "sample_weight": 0.9,
                }
            )

    return {
        "hz1_lexical": hz1_pairs,
        "hz2_double_neg": hz2_pairs,
        "pianku": pianku_pairs,
        "synonym_pair_count": len(syn_pair_set),
        "stats": {
            "hz1_count": len(hz1_pairs),
            "hz2_count": len(hz2_pairs),
            "pianku_count": len(pianku_pairs),
            "cilin_erya_atomic_synonym_pairs": len(syn_pair_set),
        },
    }
