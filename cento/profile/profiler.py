"""Online Single-Line Linguistic Profiler (`LineProfiler`, `LineProfile`, `CharProfile`) (§2.1, §5.1).

Integrates:
1. Context-aware Simplified/Traditional script normalization (`normalize_query_to_trad`)
2. Pingshui 106-rhyme classical 3-state tones & 4-template regulated meter tail disambiguation
3. ONNX INT8 classical Chinese dynamic UPOS, function mask, negation polarity & poetic rhythm
4. 16-bit `uint16` classical semantic bitmasks with dynamic in-context UPOS pruning
5. Bijective `uint8` (`0..255`) intra-line character repetition equivalence class (`intra_topo_id`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from pathlib import Path
import time
from typing import Any, Literal, Sequence

from cento.constants import (
    COARSE_UPOS,
    COARSE_UPOS_LABELS_SIMP,
    COARSE_UPOS_LABELS_TRAD,
    CORPUS_DB_PATH,
    FUNCTION_CHARS,
    FUNCTION_UPOS_IDS,
    MODELS_DIR,
    NOMINAL_SEM_MASK,
    PROFILES_DIR,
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
    TONE_AMBIG,
    TONE_PING,
    TONE_SYMBOLS,
    TONE_ZE,
    VALID_LENGTHS,
)
from cento.profile.rhyme import (
    DEFAULT_PINGSHUI_PATH,
    DEFAULT_PRIORS_PATH,
    PingshuiRhymeTable,
    normalize_query_to_trad,
    to_simplified_display,
)
from cento.profile.semantics import (
    ClassicalSemantics,
    decode_sem_mask_labels,
)
from cento.profile.upos import (
    _CLASSICAL_NUMERAL_CHARS,
    _COORDINATE_TAIL2_NOUNS,
    _FIXED_CLASSICAL_NOUN_COMPOUNDS,
    ClassicalUposTagger,
    derive_poetic_segments,
    detect_prepositional_frame_slots,
)


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2EBEF
        or 0x30000 <= cp <= 0x323AF
        or 0xF900 <= cp <= 0xFAFF
    )


def _build_canonical_topo_tables() -> tuple[dict[tuple[int, ...], int], dict[tuple[int, ...], int]]:
    """Precompute collision-free `uint8` (`0..255`) IDs for 5-char and 7-char repetition patterns.

    - 5-char verse has Bell number `B_5 = 52` total equivalence patterns (`0` = all distinct,
      `1..51` = exact bijection over all 51 non-trivial patterns).
    - 7-char verse (`0` = all distinct):
      - `1..21`: all C(7,2) = 21 single-pair repetitions (e.g. `即從巴峽穿巫峽` -> `(0,1,2,3,4,5,3)`)
      - `22..126`: all 3*C(7,4) = 105 double-pair repetitions (e.g. `中巴之東巴東山` -> `(0,1,2,3,1,3,4)`)
      - `127..161`: all C(7,3) = 35 triple repetitions
      - Any remaining 4+ char repetition patterns map deterministically into `162..255`.
    """

    def _canonicalize(seq: tuple[int, ...]) -> tuple[int, ...]:
        mapping: dict[int, int] = {}
        out: list[int] = []
        for x in seq:
            if x not in mapping:
                mapping[x] = len(mapping)
            out.append(mapping[x])
        return tuple(out)

    # Enumerate all 52 canonical partitions of length 5 recursively
    pats_5: list[tuple[int, ...]] = []

    def _enum(prefix: list[int], max_id: int, target_len: int, acc: list[tuple[int, ...]]) -> None:
        if len(prefix) == target_len:
            acc.append(tuple(prefix))
            return
        for nxt in range(max_id + 2):
            prefix.append(nxt)
            _enum(prefix, max(max_id, nxt), target_len, acc)
            prefix.pop()

    _enum([], -1, 5, pats_5)
    distinct_5 = (0, 1, 2, 3, 4)
    table_5: dict[tuple[int, ...], int] = {distinct_5: 0}
    next_id = 1
    for p in sorted(pats_5):
        if p != distinct_5:
            table_5[p] = next_id
            next_id += 1

    distinct_7 = (0, 1, 2, 3, 4, 5, 6)
    table_7: dict[tuple[int, ...], int] = {distinct_7: 0}
    nid7 = 1

    # 1) All 21 single-pair repetitions in 7-char verse
    for i, j in itertools.combinations(range(7), 2):
        arr = list(range(7))
        arr[j] = arr[i]
        pat = _canonicalize(tuple(arr))
        if pat not in table_7:
            table_7[pat] = nid7
            nid7 += 1

    # 2) All 105 double-pair repetitions in 7-char verse (includes 中巴之東巴東山!)
    for four in itertools.combinations(range(7), 4):
        a, b, c, d = four
        for (p1, p2), (q1, q2) in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
            arr = list(range(7))
            arr[p2] = arr[p1]
            arr[q2] = arr[q1]
            pat = _canonicalize(tuple(arr))
            if pat not in table_7:
                table_7[pat] = nid7
                nid7 += 1

    # 3) All 35 triple-char repetitions in 7-char verse
    for i, j, k in itertools.combinations(range(7), 3):
        arr = list(range(7))
        arr[j] = arr[i]
        arr[k] = arr[i]
        pat = _canonicalize(tuple(arr))
        if pat not in table_7:
            table_7[pat] = nid7
            nid7 += 1

    assert nid7 <= 162
    return table_5, table_7


_TOPO_TABLE_5, _TOPO_TABLE_7 = _build_canonical_topo_tables()


def compute_intra_topo(norm_text: str) -> tuple[tuple[int, ...], int]:
    """Compute canonical intra-line character repetition pattern and compact `uint8` `intra_topo_id`.

    Examples:
      - `"天馬來出月支窟"` -> `((0, 1, 2, 3, 4, 5, 6), 0)`
      - `"中巴之東巴東山"` -> `((0, 1, 2, 3, 1, 3, 4), <non-zero uint8>)`
      - `"即從巴峽穿巫峽"` -> `((0, 1, 2, 3, 4, 5, 3), <non-zero uint8>)`
    """
    seen: dict[str, int] = {}
    pat_list: list[int] = []
    for ch in norm_text:
        idx = seen.get(ch)
        if idx is None:
            idx = len(seen)
            seen[ch] = idx
        pat_list.append(idx)
    pat = tuple(pat_list)
    L = len(pat)
    if len(seen) == L:
        return pat, 0
    if L == 5:
        return pat, _TOPO_TABLE_5[pat]
    if L == 7:
        tid = _TOPO_TABLE_7.get(pat)
        if tid is not None:
            return pat, tid
        # Deterministic fallback into 162..255 for 4+ multi-repeat lines
        h = 0
        for v in pat:
            h = (h * 13 + v + 1) & 0xFFFFFFFF
        return pat, 162 + (h % (256 - 162))

    # Generic fallback for arbitrary length in helper diagnostics
    h = 0
    for v in pat:
        h = (h * 13 + v + 1) & 0xFFFFFFFF
    return pat, 1 + (h % 255)


# ---------------------------------------------------------------------------
# Lexical Phrase Structures (`words`) & Intra-Line Self-Parallelism (`self_pair`)
# ---------------------------------------------------------------------------

# `uint8` bit encoding for `self_pair.npy` (`0..15`):
#   bits 0..1 : primary kind (`0=none`, `1=antonym`, `2=parallel`)
#   bit  2    : `0x04` = head 4-char `[0:2] <-> [2:4]` symmetric self-parallelism
#   bit  3    : `0x08` = cross-slot (`[2:4] <-> [5:7]`) or disyllabic compound antonym self-pair
SELF_PAIR_NONE: int = 0
SELF_PAIR_ANTONYM: int = 1
SELF_PAIR_PARALLEL: int = 2
SELF_PAIR_SLOT_HEAD4: int = 1 << 2
SELF_PAIR_SLOT_CROSS_TAIL: int = 1 << 3

_STRUCTURE_TRAD_TO_SIMP: dict[str, str] = {
    "偏正": "偏正",
    "主謂": "主谓",
    "動賓": "动宾",
    "並列": "并列",
    "動補": "动补",
    "數名": "数名",
    "介賓": "介宾",
    "領字": "领字",
    "虛詞": "虚词",
    "單字": "单字",
}

_LOCATIVE_OR_PART_HEADS: frozenset[str] = frozenset(
    "上下中內外裏間前後左右東西南北旁畔邊頭底心面目手足眉口舌耳髮鬢骨血魂魄影聲色光氣力性情意態跡蹤"
)

_STATIVE_ADVERBIAL_MODS: frozenset[str] = frozenset(
    "頻屢早晚晏遲速急緩獨孤空徒漫新初乍漸微半常暫永久遠近深淺高下輕強弱暗明"
)

_SYNONYM_PARALLEL_PREDICATES: frozenset[str] = frozenset(
    {
        "重疊", "飄零", "流落", "徘徊", "惆悵", "思量", "尋覓",
        "奔走", "飛騰", "搖落", "凋零", "淒涼", "蕭條", "寂寞",
    }
)

_RAW_INTRA_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("左", "右"), ("東", "西"), ("南", "北"), ("上", "下"), ("前", "後"),
    ("內", "外"), ("裏", "表"), ("裏", "外"), ("高", "低"), ("高", "下"),
    ("深", "淺"), ("遠", "近"), ("長", "短"), ("闊", "狹"), ("寬", "窄"),
    ("廣", "狹"), ("縱", "橫"), ("俯", "仰"), ("向", "背"), ("順", "逆"),
    ("古", "今"), ("新", "舊"), ("新", "故"), ("先", "後"), ("始", "終"),
    ("本", "末"), ("初", "終"), ("早", "晚"), ("朝", "暮"), ("朝", "夕"),
    ("晨", "夕"), ("旦", "夕"), ("晝", "夜"), ("日", "夜"), ("昏", "曉"),
    ("寒", "暑"), ("冷", "暖"), ("涼", "熱"), ("炎", "涼"), ("生", "死"),
    ("存", "亡"), ("興", "亡"), ("興", "廢"), ("盛", "衰"), ("榮", "枯"),
    ("榮", "辱"), ("開", "落"), ("起", "落"), ("浮", "沉"), ("升", "降"),
    ("進", "退"), ("來", "去"), ("來", "往"), ("去", "留"), ("出", "入"),
    ("行", "止"), ("動", "靜"), ("聚", "散"), ("離", "合"), ("別", "會"),
    ("分", "合"), ("迎", "送"), ("明", "暗"), ("清", "濁"), ("濃", "淡"),
    ("厚", "薄"), ("輕", "重"), ("緩", "急"), ("遲", "速"), ("快", "慢"),
    ("難", "易"), ("危", "安"), ("險", "夷"), ("治", "亂"), ("大", "小"),
    ("多", "少"), ("眾", "寡"), ("繁", "簡"), ("真", "假"), ("真", "偽"),
    ("虛", "實"), ("是", "非"), ("同", "異"), ("貧", "富"), ("貴", "賤"),
    ("尊", "卑"), ("賢", "愚"), ("智", "愚"), ("巧", "拙"), ("妍", "媸"),
    ("美", "醜"), ("善", "惡"), ("正", "邪"), ("公", "私"), ("主", "客"),
    ("賓", "主"), ("勝", "負"), ("勝", "敗"), ("得", "失"), ("成", "敗"),
    ("損", "益"), ("盈", "虧"), ("增", "減"), ("褒", "貶"), ("賞", "罰"),
    ("恩", "怨"), ("愛", "憎"), ("親", "疏"), ("悲", "歡"), ("苦", "樂"),
    ("憂", "喜"), ("愁", "喜"), ("笑", "啼"), ("哭", "笑"), ("甘", "苦"),
    ("甜", "苦"), ("香", "臭"), ("剛", "柔"), ("強", "弱"), ("雌", "雄"),
    ("陰", "陽"), ("乾", "坤"), ("天", "地"), ("醉", "醒"), ("睡", "醒"),
    ("夢", "醒"), ("雙", "單"), ("奇", "偶"), ("屈", "伸"), ("舒", "卷"),
    ("張", "弛"), ("藏", "露"), ("隱", "顯"), ("曲", "直"), ("方", "圓"),
    ("呼", "吸"), ("吞", "吐"),
)

_INTRA_ANTONYM_SET: frozenset[tuple[str, str]] = frozenset(
    pair
    for a, b in _RAW_INTRA_ANTONYM_PAIRS
    for pair in ((a, b), (b, a))
)

_MACRO_NATURE: int = (
    SEM_BIT_ASTRONOMY | SEM_BIT_GEOGRAPHY | SEM_BIT_SEASON_TIME | SEM_BIT_FLORA | SEM_BIT_FAUNA
)
_MACRO_MATERIAL: int = SEM_BIT_ARCHITECTURE | SEM_BIT_ARTIFACT | SEM_BIT_FOOD_GEM
_MACRO_HUMAN: int = SEM_BIT_HUMAN_BODY | SEM_BIT_LIT_OFFICE | SEM_BIT_EMOTION_SENSE


def _empty_self_pair_dict() -> dict[str, Any]:
    return {
        "active": False,
        "kind": "none",
        "label_trad": "",
        "label_simp": "",
        "positions": [],
    }


def _macro_sem(mask: int) -> int:
    out = int(mask)
    if mask & _MACRO_NATURE:
        out |= _MACRO_NATURE
    if mask & _MACRO_MATERIAL:
        out |= _MACRO_MATERIAL
    if mask & _MACRO_HUMAN:
        out |= _MACRO_HUMAN
    return out


def _classify_2char_span(
    norm_text: str,
    s: int,
    coarse_upos: Sequence[int],
    sem_masks: Sequence[int],
    frame_markers: set[int],
    nominalized_slots: set[int],
) -> tuple[int, str]:
    """Return `(head_upos_id, structure_trad)` for a 2-character poetic word/phrase `[s, s+2)`."""
    w = norm_text[s : s + 2]
    ch0, ch1 = norm_text[s], norm_text[s + 1]
    c0 = min(11, max(0, int(coarse_upos[s])))
    c1 = min(11, max(0, int(coarse_upos[s + 1])))
    sem0 = int(sem_masks[s]) if s < len(sem_masks) else 0
    sem1 = int(sem_masks[s + 1]) if (s + 1) < len(sem_masks) else 0

    if w in _FIXED_CLASSICAL_NOUN_COMPOUNDS:
        return 0, "偏正"
    if c0 in FUNCTION_UPOS_IDS and c1 in FUNCTION_UPOS_IDS:
        return c1, "虛詞"
    if s in frame_markers and (s + 1) in nominalized_slots:
        return 8 if c0 == 8 else c0, "介賓"
    if (c0 == 5 or ch0 in _CLASSICAL_NUMERAL_CHARS) and c1 in (0, 1, 5):
        return (0 if c1 == 0 else c1), "數名"
    if c0 == 8 and c1 in (0, 1, 2, 5, 6):
        return 8, "介賓"
    if c0 in (0, 1, 6) and c1 in (2, 3):
        return c1, "主謂"
    if c0 == 2 and c1 in (0, 1, 5, 6):
        return (8, "介賓") if ch0 in "如似若" else (2, "動賓")
    if c0 in (2, 3, 4, 5, 7) and c1 in (2, 3, 7):
        if ch0 == ch1 or (ch0, ch1) in _INTRA_ANTONYM_SET or w in _SYNONYM_PARALLEL_PREDICATES:
            return c1, "並列"
        if c0 in (4, 5, 7) or (c0 == 3 and c1 == 2 and ch0 in _STATIVE_ADVERBIAL_MODS):
            return c1, "偏正"
        if c0 == 2 and c1 == 3:
            return 3, "動補"
        if c0 == c1:
            return c1, "並列"
        return c1, "偏正"
    if c0 in (0, 1, 3, 6) and c1 in (0, 1):
        if (
            w in _COORDINATE_TAIL2_NOUNS
            or (ch0, ch1) in _INTRA_ANTONYM_SET
            or (
                c0 == 0
                and c1 == 0
                and ch0 != "人"
                and ch1 not in _LOCATIVE_OR_PART_HEADS
                and (sem0 & sem1 & NOMINAL_SEM_MASK) != 0
            )
        ):
            return c1, "並列"
        return c1, "偏正"
    return c1, "偏正"


def build_word_profiles(
    norm_text: str,
    word_spans: Sequence[tuple[int, int]],
    coarse_upos: Sequence[int],
    sem_masks: Sequence[int] = (),
    func_mask: int = 0,
) -> tuple[dict[str, Any], ...]:
    """Build lexical phrase/word capsules decoupled from metrical cadence `segments`.

    Each item satisfies `{span: [s, e], text_trad, text_simp, upos, upos_label_trad,
    upos_label_simp, structure_trad, structure_simp}` where `structure_trad` is in
    `{偏正, 主謂, 動賓, 並列, 動補, 數名, 介賓, 領字, 虛詞, 單字}`.
    """
    L = len(norm_text)
    if L == 0 or not word_spans:
        return ()

    spans = list(word_spans)
    # Decouple nominal 3-char modifier-head phrase (`[ADJ] + [NOUN+NOUN]`, e.g. `舊` + `湖海` -> `舊湖海 (偏正)`)
    # while keeping verbal/adverbial lead words (`籠 + 輕霧`, `見 + 春羞`, `寧 + 長策`) split as `領字 + phrase`.
    if (
        len(spans) >= 2
        and spans[-2] == (L - 3, L - 2)
        and spans[-1] == (L - 2, L)
        and int(coarse_upos[L - 3]) == 3
        and int(coarse_upos[L - 2]) in (0, 1)
        and int(coarse_upos[L - 1]) in (0, 1)
    ):
        spans = [*spans[:-2], (L - 3, L)]

    frame_markers, nominalized_slots = detect_prepositional_frame_slots(norm_text)
    out: list[dict[str, Any]] = []
    n_spans = len(spans)

    for idx, (s, e) in enumerate(spans):
        w_trad = norm_text[s:e]
        w_simp = to_simplified_display(w_trad)
        slen = e - s
        if slen == 1:
            c_id = min(11, max(0, int(coarse_upos[s])))
            is_f = bool((int(func_mask) >> s) & 1) or (c_id in FUNCTION_UPOS_IDS)
            is_tail_lead = (
                ((L == 7 and s == 4) or (L == 5 and s == 2))
                and idx + 1 < n_spans
                and spans[idx + 1] == (s + 1, L)
                and c_id in (2, 4, 7, 8, 9)
            )
            is_head_lead = (
                s == 0
                and idx + 1 < n_spans
                and (spans[idx + 1][1] - spans[idx + 1][0]) == 2
                and c_id in (2, 4, 7, 8, 9)
                and L in (5, 7)
                and (L == 5 and spans[-1] == (3, 5) or L == 7 and len(spans) >= 3 and spans[1] == (1, 3))
            )
            if is_tail_lead or is_head_lead:
                head_id, struct_trad = c_id, "領字"
            elif is_f:
                head_id, struct_trad = c_id, "虛詞"
            else:
                head_id, struct_trad = c_id, "單字"
        elif slen == 2:
            head_id, struct_trad = _classify_2char_span(
                norm_text, s, coarse_upos, sem_masks, frame_markers, nominalized_slots
            )
        else:
            head_id = min(11, max(0, int(coarse_upos[e - 1])))
            struct_trad = "偏正"

        out.append(
            {
                "span": [int(s), int(e)],
                "text_trad": w_trad,
                "text_simp": w_simp,
                "upos": COARSE_UPOS[head_id],
                "upos_label_trad": COARSE_UPOS_LABELS_TRAD[head_id],
                "upos_label_simp": COARSE_UPOS_LABELS_SIMP[head_id],
                "structure_trad": struct_trad,
                "structure_simp": _STRUCTURE_TRAD_TO_SIMP[struct_trad],
            }
        )
    return tuple(out)


def detect_self_pair(
    norm_text: str,
    word_spans: Sequence[tuple[int, int]],
    coarse_upos: Sequence[int],
    sem_masks: Sequence[int] = (),
    func_mask: int = 0,
) -> tuple[int, dict[str, Any]]:
    """Detect distinct-character intra-line self-parallelism (`當句自對`) and encode `uint8` `self_pair_kind`.

    Detects:
      1. Head 4-char `[0:2] <-> [2:4]` symmetric antonym or parallel pair (with 4 distinct chars,
         rejecting character-repetition patterns like `烟淡烟濃` so `未應重字` never regresses):
         - Antonym (`花明/月暗`, `別易/會難`) -> `kind="antonym"`, `bit0 | bit2` (`0x05`)
         - Parallel (`雲黯/天低`, `鴉啼/影亂`, `流水/落花`, `履堅/抱節`) -> `kind="parallel"`, `bit1 | bit2` (`0x06`)
      2. Cross-slot 2-char antonym pair (`何人【左手】作【右字】` `左<->右`) or disyllabic compound antonym
         (`一溪寒水【淺深】清` `淺<->深`) -> `kind="antonym"`, `bit0 | bit3` (`0x09`).
    """
    L = len(norm_text)
    if L not in (5, 7) or len(coarse_upos) < L:
        return SELF_PAIR_NONE, _empty_self_pair_dict()

    frame_markers, nominalized_slots = detect_prepositional_frame_slots(norm_text)
    cuts = {e for _, e in word_spans[:-1]} if word_spans else set()

    slot_bits = 0
    primary_kind = SELF_PAIR_NONE
    label_trad = ""
    positions: list[int] = []

    # 1. Head 4-char `[0:2] <-> [2:4]` distinct-character self-parallelism
    head4_aligned = (2 in cuts and 4 in cuts) if L == 7 else (2 in cuts and (4 in cuts or L == 5))
    if (
        head4_aligned
        and (L == 7 or 4 in cuts)
        and len(set(norm_text[:4])) == 4
        and (int(func_mask) & 0x0F) == 0
        and all(norm_text[i] not in FUNCTION_CHARS and int(coarse_upos[i]) not in FUNCTION_UPOS_IDS for i in range(4))
    ):
        _, st_a = _classify_2char_span(norm_text, 0, coarse_upos, sem_masks, frame_markers, nominalized_slots)
        _, st_b = _classify_2char_span(norm_text, 2, coarse_upos, sem_masks, frame_markers, nominalized_slots)
        c0, c1, c2, c3 = (int(coarse_upos[i]) for i in range(4))
        ant_02 = (norm_text[0], norm_text[2]) in _INTRA_ANTONYM_SET
        ant_13 = (norm_text[1], norm_text[3]) in _INTRA_ANTONYM_SET

        struct_compat = (st_a == st_b) or ({st_a, st_b} <= {"主謂", "動補"})
        if struct_compat and (ant_02 or ant_13):
            slot_bits |= SELF_PAIR_SLOT_HEAD4
            primary_kind = SELF_PAIR_ANTONYM
            w_a, w_b = norm_text[0:2], norm_text[2:4]
            label_trad = f"當句自對（{w_a}↔{w_b}）"
            positions = [0, 1, 2, 3]
        elif st_a == st_b:
            is_parallel_pair = False
            if st_a == "主謂":
                # Dual Subject-Predicate juxtaposition (`雲黯/天低`, `鴉啼/影亂`, `風急/天高`)
                is_parallel_pair = True
            elif st_a in ("動賓", "動補"):
                # Dual Verb-Object / Verb-Complement juxtaposition (`履堅/抱節`, `尋章/摘句`, `繞樹/藏身`)
                if norm_text[0] not in "為爲以除將有在如" and norm_text[2] not in "為爲以除將有在如":
                    is_parallel_pair = True
            elif st_a == "數名":
                is_parallel_pair = True
            elif st_a == "偏正" and c0 in (2, 3) and c2 == c0 and c1 in (0, 1) and c3 in (0, 1):
                # Dual Attributive-Noun parallel imagery (`流水/落花`, `清風/明月`, `斜風/細雨`),
                # excluding locative/genitive chains (`砌下/落梅`, `使君/家世`)
                if norm_text[1] not in _LOCATIVE_OR_PART_HEADS and norm_text[3] not in _LOCATIVE_OR_PART_HEADS:
                    if not sem_masks or len(sem_masks) < 4:
                        is_parallel_pair = True
                    else:
                        m1 = _macro_sem(int(sem_masks[1]) & NOMINAL_SEM_MASK)
                        m3 = _macro_sem(int(sem_masks[3]) & NOMINAL_SEM_MASK)
                        is_parallel_pair = (m1 & m3) != 0

            if is_parallel_pair:
                slot_bits |= SELF_PAIR_SLOT_HEAD4
                primary_kind = SELF_PAIR_PARALLEL
                w_a, w_b = norm_text[0:2], norm_text[2:4]
                label_trad = f"當句自對（{w_a}·{w_b}）"
                positions = [0, 1, 2, 3]

    # 2a. Cross-slot 2-char symmetric antonym pair (e.g. `何人【左手】作【右字】` `[2:4] <-> [5:7]`)
    two_spans = [(s, e) for s, e in word_spans if (e - s) == 2]
    for i_sp in range(len(two_spans)):
        s1, e1 = two_spans[i_sp]
        for j_sp in range(i_sp + 1, len(two_spans)):
            s2, e2 = two_spans[j_sp]
            if (s1, s2) == (0, 2):
                continue
            chars_4 = norm_text[s1:e1] + norm_text[s2:e2]
            if len(set(chars_4)) < 4:
                continue
            ant_head = (norm_text[s1], norm_text[s2]) in _INTRA_ANTONYM_SET
            ant_tail = (norm_text[s1 + 1], norm_text[s2 + 1]) in _INTRA_ANTONYM_SET
            if not (ant_head or ant_tail):
                continue
            u1_tail, u2_tail = int(coarse_upos[s1 + 1]), int(coarse_upos[s2 + 1])
            tail_compat = (
                u1_tail == u2_tail
                or ({u1_tail, u2_tail} <= {0, 1})
                or ({u1_tail, u2_tail} <= {2, 3})
            )
            if tail_compat:
                slot_bits |= SELF_PAIR_SLOT_CROSS_TAIL
                primary_kind = SELF_PAIR_ANTONYM
                if not label_trad:
                    label_trad = f"當句自對（{norm_text[s1:e1]}↔{norm_text[s2:e2]}）"
                    positions = [s1, s1 + 1, s2, s2 + 1]
                break

    # 2b. Adjacent disyllabic antonym compound within a word span (e.g. `淺深` in `一溪寒水淺深清`)
    for s, e in word_spans:
        if e - s == 2:
            a_ch, b_ch = norm_text[s], norm_text[s + 1]
            if a_ch != b_ch and (a_ch, b_ch) in _INTRA_ANTONYM_SET:
                slot_bits |= SELF_PAIR_SLOT_CROSS_TAIL
                if primary_kind == SELF_PAIR_NONE:
                    primary_kind = SELF_PAIR_ANTONYM
                if not label_trad:
                    label_trad = f"當句自對（{a_ch}↔{b_ch}）"
                    positions = [s, s + 1]
                break

    if primary_kind == SELF_PAIR_NONE:
        return SELF_PAIR_NONE, _empty_self_pair_dict()

    code_u8 = int((primary_kind & 0x03) | slot_bits)
    kind_str: Literal["antonym", "parallel"] = (
        "antonym" if primary_kind == SELF_PAIR_ANTONYM else "parallel"
    )
    return code_u8, {
        "active": True,
        "kind": kind_str,
        "label_trad": label_trad,
        "label_simp": to_simplified_display(label_trad),
        "positions": positions,
    }


@dataclass(frozen=True, slots=True)
class CharProfile:
    """Character-level linguistic profile within a classical verse line."""

    index: int
    char_trad: str
    char_simp: str
    tone: Literal["P", "Z", "A"]
    tone_bits: int
    tone_symbol: Literal["○", "●", "◎"]
    low_confidence_tone: bool
    fine_upos: str
    upos: str
    upos_id: int
    upos_label_trad: str
    upos_label_simp: str
    is_function: bool
    sem_mask: int
    sem_classes: list[str]
    sem_classes_simp: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "char_trad": self.char_trad,
            "char_simp": self.char_simp,
            "tone": self.tone,
            "tone_symbol": self.tone_symbol,
            "upos": self.upos,
            "upos_label_trad": self.upos_label_trad,
            "upos_label_simp": self.upos_label_simp,
            "sem_classes": list(self.sem_classes),
            "sem_classes_simp": list(self.sem_classes_simp),
        }


@dataclass(frozen=True, slots=True)
class LineProfile:
    """Complete Stage S2 linguistic profile for a 5-char or 7-char verse line."""

    query_raw: str
    norm_text: str
    text_simp: str
    length: int
    inferred_role: Literal["up", "down"]
    target_bucket: Literal["5_P", "5_Z", "7_P", "7_Z"]
    can_flip_role: bool
    role_flipped: bool
    resolved_tail_tone: Literal["P", "Z"]
    tail_confidence: float
    ambiguous_simp_notes: list[str]
    rhythm_str: str
    rhythm_id: int
    intra_topo_id: int
    intra_topo_pattern: tuple[int, ...]
    tone_bits: tuple[int, ...]
    coarse_upos: tuple[int, ...]
    sem_masks: tuple[int, ...]
    func_mask: int
    has_neg_polarity: bool
    word_spans: tuple[tuple[int, int], ...]
    chars: tuple[CharProfile, ...]
    latency_ms: float = 0.0
    segments: tuple[str, ...] = ()
    words: tuple[dict[str, Any], ...] = ()
    self_pair_kind: int = 0
    self_pair: dict[str, Any] = field(default_factory=_empty_self_pair_dict)

    @property
    def text_trad(self) -> str:
        return self.norm_text

    @property
    def neg_flag(self) -> int:
        return 1 if self.has_neg_polarity else 0

    @property
    def tone_bits_7(self) -> tuple[int, ...]:
        if self.length == 7:
            return self.tone_bits
        return self.tone_bits + (0,) * (7 - self.length)

    @property
    def coarse_upos_7(self) -> tuple[int, ...]:
        if self.length == 7:
            return self.coarse_upos
        return self.coarse_upos + (11,) * (7 - self.length)

    @property
    def sem_masks_7(self) -> tuple[int, ...]:
        if self.length == 7:
            return self.sem_masks
        return self.sem_masks + (0,) * (7 - self.length)

    def to_sse_dict(self) -> dict[str, Any]:
        """Serialize directly to SSE `event: profile` JSON contract (`cento/server/schemas.py`)."""
        if self.inferred_role == "up":
            role_label_trad = "仄尾 → 求下聯"
            role_label_simp = "仄尾 → 求下联"
        else:
            role_label_trad = "平尾 → 求上聯"
            role_label_simp = "平尾 → 求上联"
        resolved_segments = (
            list(self.segments)
            if self.segments
            else list(derive_poetic_segments(self.length, self.word_spans, self.rhythm_str))
        )
        resolved_words = (
            [dict(w) for w in self.words]
            if self.words
            else [
                dict(w)
                for w in build_word_profiles(
                    self.norm_text,
                    self.word_spans,
                    self.coarse_upos,
                    self.sem_masks,
                    self.func_mask,
                )
            ]
        )
        resolved_self_pair = (
            dict(self.self_pair)
            if (self.self_pair and ("active" in self.self_pair) and (self.self_pair.get("active") or self.self_pair_kind == 0))
            else detect_self_pair(
                self.norm_text,
                self.word_spans,
                self.coarse_upos,
                self.sem_masks,
                self.func_mask,
            )[1]
        )
        return {
            "query_raw": self.query_raw,
            "norm_text": self.norm_text,
            "text_trad": self.norm_text,
            "text_simp": self.text_simp,
            "length": self.length,
            "inferred_role": self.inferred_role,
            "role_flipped": self.role_flipped,
            "role_label_trad": role_label_trad,
            "role_label_simp": role_label_simp,
            "target_bucket": self.target_bucket,
            "can_flip_role": self.can_flip_role,
            "ambiguous_simp_notes": list(self.ambiguous_simp_notes),
            "rhythm_str": self.rhythm_str,
            "intra_topo_id": self.intra_topo_id,
            "latency_ms": round(self.latency_ms, 2),
            "chars": [c.to_dict() for c in self.chars],
            "words": resolved_words,
            "segments": resolved_segments,
            "self_pair": resolved_self_pair,
        }


class LineProfiler:
    """Online single-line linguistic profiler (`<5ms` end-to-end CPU budget)."""

    def __init__(
        self,
        onnx_path: Path | str = MODELS_DIR / "upos_int8.onnx",
        *,
        pingshui_path: Path | str = DEFAULT_PINGSHUI_PATH,
        priors_path: Path | str = DEFAULT_PRIORS_PATH,
        corpus_db_path: Path | str | None = CORPUS_DB_PATH,
        intra_op_num_threads: int | None = None,
        rhyme_table: PingshuiRhymeTable | None = None,
        upos_tagger: ClassicalUposTagger | None = None,
        semantics: ClassicalSemantics | None = None,
    ) -> None:
        self.rhyme_table = rhyme_table or PingshuiRhymeTable(
            wikitext_path=pingshui_path,
            priors_path=priors_path,
            corpus_db_path=corpus_db_path,
        )
        self.upos_tagger = upos_tagger or ClassicalUposTagger(
            onnx_path=onnx_path,
            intra_op_num_threads=intra_op_num_threads,
        )
        self.semantics = semantics or ClassicalSemantics()

    def profile_line(
        self,
        raw_query: str,
        force_tail_tone: Literal["P", "Z"] | None = None,
        *,
        flip_role: bool = False,
    ) -> LineProfile:
        """Profile a 5-char or 7-char Simplified/Traditional poetic line into `LineProfile`."""
        t0 = time.perf_counter()
        if not isinstance(raw_query, str):
            raise ValueError("Input verse query must be a string.")
        cleaned = raw_query.strip()
        if not cleaned:
            raise ValueError("Input verse query must not be empty.")
        if any(not _is_cjk_char(ch) for ch in cleaned):
            raise ValueError(f"Input must contain pure CJK characters only: {raw_query!r}")
        if len(cleaned) not in VALID_LENGTHS:
            raise ValueError(f"Input verse length must be 5 or 7 characters, got {len(cleaned)}: {raw_query!r}")
        if force_tail_tone is not None and force_tail_tone not in ("P", "Z"):
            raise ValueError(f"force_tail_tone must be 'P', 'Z', or None, got {force_tail_tone!r}")

        norm_text, simp_notes = normalize_query_to_trad(cleaned)
        L = len(norm_text)
        text_simp = to_simplified_display(norm_text)

        # 1. Classical Pingshui tones & tail disambiguation
        raw_tones, tone_bits, resolved_tail, tail_conf, low_confs = self.rhyme_table.disambiguate_line_tones(norm_text)
        tail_is_ambig = raw_tones[-1] == TONE_AMBIG
        can_flip = bool(tail_is_ambig and tail_conf < 0.90)

        effective_tail: Literal["P", "Z"] = resolved_tail
        role_flipped = False
        if force_tail_tone is not None:
            role_flipped = force_tail_tone != resolved_tail
            effective_tail = force_tail_tone
        elif flip_role:
            role_flipped = True
            effective_tail = "Z" if resolved_tail == "P" else "P"

        # Ze tail -> upper line seeking Ping-tail bucket; Ping tail -> lower line seeking Ze-tail bucket (§2.1)
        if effective_tail == "Z":
            inferred_role: Literal["up", "down"] = "up"
            target_bucket: Any = f"{L}_P"
        else:
            inferred_role = "down"
            target_bucket = f"{L}_Z"

        # 2. Dynamic UPOS, rhythm, function mask, negation polarity
        upos_res = self.upos_tagger.tag_line(norm_text)

        # 3. 16-class classical semantic bitmasks with dynamic in-context UPOS pruning
        sem_masks = self.semantics.compute_line_sem_masks(norm_text, upos_res)

        # 4. Canonical intra-line repetition topology, lexical words & intra-line self-parallelism
        topo_pat, topo_id = compute_intra_topo(norm_text)
        segments = upos_res.segments or derive_poetic_segments(L, upos_res.word_spans, upos_res.rhythm_str)
        words = build_word_profiles(
            norm_text,
            upos_res.word_spans,
            upos_res.coarse_upos,
            sem_masks,
            upos_res.func_mask,
        )
        sp_kind, sp_info = detect_self_pair(
            norm_text,
            upos_res.word_spans,
            upos_res.coarse_upos,
            sem_masks,
            upos_res.func_mask,
        )

        # 5. Build per-character profile objects
        chars_list: list[CharProfile] = []
        for i in range(L):
            ch_t = norm_text[i]
            ch_s = to_simplified_display(ch_t)
            t_code: Any = raw_tones[i]
            t_sym: Any = TONE_SYMBOLS[t_code]
            c_id = upos_res.coarse_upos[i]
            u_name = COARSE_UPOS[c_id]
            s_mask = sem_masks[i]
            chars_list.append(
                CharProfile(
                    index=i,
                    char_trad=ch_t,
                    char_simp=ch_s,
                    tone=t_code,
                    tone_bits=tone_bits[i],
                    tone_symbol=t_sym,
                    low_confidence_tone=low_confs[i],
                    fine_upos=upos_res.fine_tags[i],
                    upos=u_name,
                    upos_id=c_id,
                    upos_label_trad=COARSE_UPOS_LABELS_TRAD[c_id],
                    upos_label_simp=COARSE_UPOS_LABELS_SIMP[c_id],
                    is_function=bool((upos_res.func_mask >> i) & 1),
                    sem_mask=s_mask,
                    sem_classes=decode_sem_mask_labels(s_mask, simplified=False),
                    sem_classes_simp=decode_sem_mask_labels(s_mask, simplified=True),
                )
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return LineProfile(
            query_raw=raw_query,
            norm_text=norm_text,
            text_simp=text_simp,
            length=L,
            inferred_role=inferred_role,
            target_bucket=target_bucket,
            can_flip_role=can_flip,
            role_flipped=role_flipped,
            resolved_tail_tone=effective_tail,
            tail_confidence=tail_conf,
            ambiguous_simp_notes=simp_notes,
            rhythm_str=upos_res.rhythm_str,
            rhythm_id=upos_res.rhythm_id,
            intra_topo_id=topo_id,
            intra_topo_pattern=topo_pat,
            tone_bits=tone_bits,
            coarse_upos=upos_res.coarse_upos,
            sem_masks=sem_masks,
            func_mask=upos_res.func_mask,
            has_neg_polarity=upos_res.has_neg_polarity,
            word_spans=upos_res.word_spans,
            chars=tuple(chars_list),
            latency_ms=dt_ms,
            segments=segments,
            words=words,
            self_pair_kind=sp_kind,
            self_pair=sp_info,
        )
