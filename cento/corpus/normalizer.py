"""Canonical Traditional Chinese variant normalization & classical poem line segmentation (§3.1).

IRON RULE (§0, §3.1):
- Variant normalization ONLY (1-to-1 orthographic/glyph variants -> Canonical Traditional).
- NEVER apply `t2s` simplified conversion or merge semantically/phonologically distinct
  Traditional characters (preserving 雲≠云, 隻≠只, 乾≠幹≠干, 餘≠余, 穀≠谷, 蘋≠苹, 發≠髮, 裏≠里, 歷≠曆, 后≠後).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from cento.constants import FORBIDDEN_T2S_COLLAPSE_PAIRS, VALID_LENGTHS

# 1-to-1 pure orthographic / Siku woodblock / Kangxi taboo glyph variants -> Canonical Traditional.
# Strictly excludes semantic/lexical alternates (e.g. 閒/閑, 游/遊, 惟/唯, 煙/烟, 沉/沈, 樽/尊, 巳/已)
# so true textual variants between editions are preserved for `line_variants`.
ORTHOGRAPHIC_VARIANT_MAP: dict[str, str] = {
    # §3.1 explicitly specified canonical mappings
    "峯": "峰",
    "疎": "疏",
    "踈": "疏",
    "裡": "裏",
    "迴": "回",
    "囘": "回",
    "箇": "個",
    "麪": "麵",
    "麫": "麵",
    # Kangxi / Qing woodblock taboo & Siku Quanshu specific glyph forms
    "𤣥": "玄",
    "𢎞": "弘",
    "𤋮": "熙",
    "熈": "熙",
    "𥘉": "初",
    "𣗳": "樹",
    # Pure glyph / CJK orthographic variants verified across Tang/Song & Siku Quanshu
    "爲": "為",
    "别": "別",
    "㸔": "看",
    "宫": "宮",
    "横": "橫",
    "絶": "絕",
    "虚": "虛",
    "虗": "虛",
    "隣": "鄰",
    "带": "帶",
    "遥": "遙",
    "髪": "髮",  # pure variant of 髮 (hair); 發 (emit/depart) is untouched!
    "曽": "曾",
    "乗": "乘",
    "歳": "歲",
    "嵗": "歲",
    "僊": "仙",
    "䇿": "策",
    "内": "內",
    "縁": "緣",
    "㣲": "微",
    "揺": "搖",
    "摇": "搖",
    "鼔": "鼓",
    "㟁": "岸",
    "隠": "隱",
    "寳": "寶",
    "䕶": "護",
    "抛": "拋",
    "寛": "寬",
    "脱": "脫",
    "髙": "高",
    "栁": "柳",
    "徃": "往",
    "聴": "聽",
    "聼": "聽",
    "徳": "德",
    "惪": "德",
    "説": "說",
    "黄": "黃",
    "録": "錄",
    "㑹": "會",
    "逺": "遠",
    "夀": "壽",
    "隂": "陰",
    "劒": "劍",
    "劔": "劍",
    "釼": "劍",
    "㝠": "冥",
    "堦": "階",
    "覔": "覓",
    "争": "爭",
    "巻": "卷",
    "户": "戶",
    "戸": "戶",
    "㫖": "旨",
    "徤": "健",
    "刋": "刊",
    "叙": "敘",
    "夲": "本",
    "苐": "第",
    "㡬": "幾",
    "羡": "羨",
    "䑓": "臺",
    "聫": "聯",
    "宻": "密",
    "緑": "綠",
    "闗": "關",
    "挿": "插",
    "眀": "明",
    "㸃": "點",
    "畵": "畫",
    "圗": "圖",
    "啚": "圖",
    "専": "專",
    "廹": "迫",
    "卧": "臥",
    "穏": "穩",
    "凉": "涼",
    "頼": "賴",
    "静": "靜",
    "冦": "寇",
    "懐": "懷",
    "吕": "呂",
    "鈎": "鉤",
    "纎": "纖",
    "葢": "蓋",
    "閲": "閱",
    "竒": "奇",
    "捜": "搜",
    "邨": "村",
    "牕": "窗",
    "䆫": "窗",
    "窻": "窗",
    "氷": "冰",
    "淸": "清",
    "溼": "濕",
    "濶": "闊",
    "慙": "慚",
    "憇": "憩",
    "戱": "戲",
    "棊": "棋",
    "碁": "棋",
    "槩": "概",
    "槪": "概",
    "欵": "款",
    "蕚": "萼",
    "衮": "袞",
    "懽": "歡",
    "嵒": "巖",
    "嵓": "巖",
    "巌": "巖",
    "巗": "巖",
    "崕": "崖",
    "嬾": "懶",
    "寕": "寧",
    "寜": "寧",
    "揔": "總",
    "摠": "總",
    "緫": "總",
    "縂": "總",
    "鎻": "鎖",
    "鏁": "鎖",
    "挂": "掛",
    "羣": "群",
    "粧": "妝",
    "携": "攜",
    "况": "況",
    "乆": "久",
    "强": "強",
    "塲": "場",
    "趂": "趁",
    "黒": "黑",
    "慿": "憑",
    "凴": "憑",
    "遶": "繞",
    "叠": "疊",
    "疉": "疊",
    "䝉": "蒙",
    "賖": "賒",
    "㡌": "帽",
    "温": "溫",
    "顔": "顏",
    "鳯": "鳳",
    "墻": "牆",
    "歴": "歷",
    "厯": "歷",  # pure variant of 歷; 曆 (calendar) is untouched!
    "㕦": "吳",
    "㝡": "最",
    "冣": "最",
    "㫺": "昔",
    "㬰": "臾",
    "㳂": "沿",
    "㴠": "涵",
    "㸑": "爨",
    "㺯": "弄",
    "㻞": "班",
    "乕": "虎",
    "亱": "夜",
    "兎": "兔",
    "冐": "冒",
    "冡": "冢",
    "凄": "淒",
    "凛": "凜",
    "刼": "劫",
    "剏": "創",
    "剙": "創",
    "匊": "掬",
    "叅": "參",
    "呌": "叫",
    "唘": "啟",
    "啓": "啟",
    "嘨": "嘯",
    "噐": "器",
    "囙": "因",
    "圎": "圓",
    "埀": "垂",
    "堽": "岡",
    "塟": "葬",
    "夣": "夢",
    "媿": "愧",
    "尒": "爾",
    "峕": "時",
    "旹": "時",
    "帋": "紙",
    "庻": "庶",
    "廐": "廄",
    "廵": "巡",
    "彛": "彝",
    "徚": "煉",
    "恠": "怪",
    "愽": "博",
    "懴": "懺",
    "扄": "扃",
    "挐": "拿",
    "撦": "扯",
    "敂": "叩",
    "敇": "敕",
    "敓": "奪",
    "昬": "昏",
    "曁": "暨",
    "朢": "望",
    "柟": "楠",
    "椶": "棕",
    "樷": "叢",
    "毉": "醫",
    "涖": "蒞",
    "湼": "涅",
    "灋": "法",
    "烖": "災",
    "煑": "煮",
    "牋": "箋",
    "猨": "猿",
    "珎": "珍",
    "畱": "留",
    "畧": "略",
    "盋": "鉢",
    "缽": "鉢",
    "眞": "真",
    "眎": "視",
    "磵": "澗",
    "笻": "筇",
    "筭": "算",
    "簑": "蓑",
    "籘": "藤",
    "粃": "秕",
    "糓": "穀",  # pure variant of 穀 (grain); 谷 (valley) is untouched!
    "繿": "襤",
    "缾": "瓶",
    "羗": "羌",
    "耼": "聃",
    "肎": "肯",
    "胷": "胸",
    "脉": "脈",
    "膓": "腸",
    "臯": "皋",
    "芲": "花",
    "茐": "蔥",
    "荅": "答",
    "萟": "藝",
    "蕋": "蕊",
    "蘂": "蕊",
    "藴": "蘊",
    "蘓": "蘇",
    "虵": "蛇",
    "衆": "眾",
    "衞": "衛",
    "衘": "銜",
    "覊": "羈",
    "覉": "羈",
    "覩": "睹",
    "觧": "解",
    "謌": "歌",
    "譍": "應",
    "贒": "賢",
    "赱": "走",
    "蹟": "跡",
    "蹔": "暫",
    "躭": "耽",
    "躰": "體",
    "輭": "軟",
    "逈": "迥",
    "逰": "遊",
    "遰": "遞",
    "銕": "鐵",
    "鍳": "鑒",
    "鑑": "鑒",
    "閙": "鬧",
    "闚": "窺",
    "隄": "堤",
    "隷": "隸",
    "靣": "面",  # pure variant of 面 (face); 麪/麵 (flour) maps to 麵!
    "鞾": "靴",
    "頽": "頹",
    "飜": "翻",
    "飰": "飯",
    "餠": "餅",
    "馿": "驢",
    "駞": "駝",
    "騐": "驗",
    "髩": "鬢",
    "鬭": "鬥",
    "鬬": "鬥",
    "鳬": "鳧",
    "鴈": "雁",
    "鵶": "鴉",
    "鶑": "鶯",
    "麤": "粗",
    "鼇": "鰲",
}

_VARIANT_TRANSLATION_TABLE = str.maketrans(ORTHOGRAPHIC_VARIANT_MAP)

_EXTENDED_FORBIDDEN_PAIRS: tuple[tuple[str, str], ...] = (
    *FORBIDDEN_T2S_COLLAPSE_PAIRS,
    ("后", "後"),
    ("歷", "曆"),
    ("復", "複"),
    ("徵", "征"),
    ("舍", "捨"),
    ("幾", "几"),
    ("麵", "面"),
    ("鬱", "郁"),
    ("鍾", "鐘"),
    ("繫", "系"),
    ("繫", "係"),
)

_INLINE_NOTE_RE = re.compile(
    r"\([^()]*\)"
    r"|（[^（）]*）"
    r"|〔[^〔〕]*〕"
    r"|【[^【】]*】"
    r"|\[[^\[\]]*\]"
    r"|［[^［］]*］"
    r"|〖[^〖〗]*〗"
)
_DECORATIVE_QUOTES_RE = re.compile(r"[「」『』“”‘’《》〈〉]")
_CLAUSE_SPLIT_RE = re.compile(r"[，。？！；、,.;?!:：\r\n\s\u3000]+")


def normalize_traditional(text: str) -> str:
    """Apply 1-to-1 orthographic variant normalization into Canonical Traditional Chinese."""
    if not text:
        return ""
    return text.translate(_VARIANT_TRANSLATION_TABLE)


def verify_no_t2s_collapse() -> None:
    """Assert that zero forbidden t2s / polysemous Traditional pairs collapse."""
    for char_a, char_b in _EXTENDED_FORBIDDEN_PAIRS:
        norm_a = normalize_traditional(char_a)
        norm_b = normalize_traditional(char_b)
        if norm_a != char_a:
            raise AssertionError(f"Canonical Traditional character {char_a!r} mutated into {norm_a!r}")
        if norm_b != char_b:
            raise AssertionError(f"Canonical Traditional character {char_b!r} mutated into {norm_b!r}")
        if norm_a == norm_b:
            raise AssertionError(f"Forbidden t2s character collapse detected: {char_a!r} == {char_b!r}")


# Enforce invariant immediately at import time
verify_no_t2s_collapse()


def is_cjk_ideograph(ch: str) -> bool:
    """Check whether a single character is a valid CJK ideograph (excluding □/○/PUA/IDS)."""
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF      # CJK Unified Ideographs
        or 0x3400 <= cp <= 0x4DBF   # Extension A
        or 0x20000 <= cp <= 0x2CEAF # Extensions B-F
        or 0x2CEB0 <= cp <= 0x2EBE0 # Extension F
        or 0x30000 <= cp <= 0x323AF # Extensions G-H
        or 0xF900 <= cp <= 0xFAFF   # CJK Compatibility Ideographs
    )


def is_pure_cjk_hanzi(text: str) -> bool:
    """Return True iff `text` is non-empty and consists exclusively of CJK ideographs."""
    return bool(text) and all(is_cjk_ideograph(ch) for ch in text)


def strip_inline_notes(text: str) -> str:
    """Iteratively remove nested editorial brackets/notes and decorative quote marks."""
    if not text:
        return ""
    prev: str | None = None
    cur = text
    while prev != cur:
        prev = cur
        cur = _INLINE_NOTE_RE.sub("", cur)
    return _DECORATIVE_QUOTES_RE.sub("", cur)


@dataclass(slots=True, frozen=True)
class SegmentedLine:
    """A single valid 5-char or 7-char line extracted from a poem."""

    couplet_idx: int
    side: int
    length: int
    raw_text: str
    norm_text: str


@dataclass(slots=True, frozen=True)
class SegmentedPoem:
    """Cleaned poem representation ready for deduplication and SQLite insertion."""

    full_text: str
    canonical_body: str
    total_lines: int
    lines: tuple[SegmentedLine, ...]


def segment_poem_paragraphs(paragraphs: list[str] | tuple[str, ...]) -> SegmentedPoem | None:
    """Clean inline notes across paragraphs, split clauses, preserve original couplet slots,
    and filter to valid 5/7-char pure Hanzi lines (§3.1).
    """
    if not paragraphs:
        return None

    joined_raw = "\n".join(p.strip() for p in paragraphs if p and p.strip())
    if not joined_raw:
        return None

    # Strip editorial notes across paragraph boundaries before splitting punctuation
    stripped_raw = strip_inline_notes(joined_raw).strip()
    if not stripped_raw:
        return None

    full_text_norm = normalize_traditional(stripped_raw)

    raw_clauses = [cl for cl in _CLAUSE_SPLIT_RE.split(stripped_raw) if cl]
    if not raw_clauses:
        return None

    total_lines = len(raw_clauses)
    canonical_clauses: list[str] = []
    valid_lines: list[SegmentedLine] = []

    for idx, orig_clause in enumerate(raw_clauses):
        norm_clause = normalize_traditional(orig_clause)
        canonical_clauses.append(norm_clause)
        length = len(norm_clause)
        if length in VALID_LENGTHS and len(orig_clause) == length and is_pure_cjk_hanzi(norm_clause):
            valid_lines.append(
                SegmentedLine(
                    couplet_idx=idx // 2,
                    side=idx % 2,
                    length=length,
                    raw_text=orig_clause,
                    norm_text=norm_clause,
                )
            )

    if not valid_lines:
        return None

    return SegmentedPoem(
        full_text=full_text_norm,
        canonical_body="\n".join(canonical_clauses),
        total_lines=total_lines,
        lines=tuple(valid_lines),
    )
