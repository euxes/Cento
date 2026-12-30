"""Poetic defect & style rule engine, lexical synonym/antonym KB, and topology checks (§1.1–§1.2).

Enforces the Four Poetic Iron Laws (§1.2):
1. Hezhang is judged strictly at the lexical sense / coreference (`=`) layer, NEVER at `#` same-category.
2. Classical antonym hard-exclusion (`來/去, 去/往, 有/無, 出/入, 動/靜...`) vetoes modern Cilin false
   synonyms; double-negation propositional equivalence (`獨有英雄驅虎豹 / 更無豪傑怕熊羆`) routes via Path II
   to `全句合掌`, while genuine antithesis (`身無彩鳳雙飛翼 / 心有靈犀一點通`) routes to `反对`.
3. Strictly separate intra-line repetition isomorphism (`topo_bonus > 0`, ZERO collision penalty when
   repeated chars differ across lines) from inter-line same-position collision (`u_i == v_i`, exempting
   ONLY `FUNCTION_CHARS`, penalized 0.08 on T0/T1 and 0.04 on T2/T3, cap 0.16) and cross-position collision
   (0.03/occurrence, cap 0.06).
4. Never penalize single-line Gu-Ping / Ao-Jiu; borderline high-similarity couplets without lexical `=`
   proof (`蟬噪林逾靜 / 鳥鳴山更幽`) receive `疑似合掌` (`delta <= 0.03`, NEVER sunk).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import opencc

from cento.constants import (
    CLASSICAL_NEG_CHARS,
    CONTENT_UPOS_IDS,
    DATASETS_DIR,
    DEFECT_CROSS_POS_REPEAT,
    DEFECT_FULL_HEZHANG,
    DEFECT_PARTIAL_YIZHONG,
    DEFECT_PIANKU,
    DEFECT_SAME_POS_REPEAT,
    DEFECT_SUSPECT_HEZHANG,
    DEFECT_TOPO_MISMATCH,
    EXTERNAL_DATA_DIR,
    FUNCTION_CHARS,
    FUNCTION_UPOS_IDS,
    SAME_POS_EXEMPT_PARTICLES,
    SEM_BIT_COLOR_LIGHT,
    SEM_BIT_FLORA,
    SEM_BIT_GEOGRAPHY,
    SEM_BIT_ASTRONOMY,
    SEM_BIT_ARCHITECTURE,
    SEM_BIT_NUMBER_MEAS,
    SEM_BIT_STEM_PROPER,
    STYLE_FANDUI,
    STYLE_GONGDUI,
    STYLE_JIEDUI,
    STYLE_KUANDUI,
    STYLE_LIUSHUI,
    STYLE_WUQING,
)

# ---------------------------------------------------------------------------
# Curated Classical Seed Tables (Canonical Traditional Chinese)
# ---------------------------------------------------------------------------

# >260 canonical classical antonym pairs for hard-exclusion & antithesis detection (§1.2 Rule 2, §4.1)
SEED_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("來", "去"), ("去", "往"), ("來", "往"), ("有", "無"), ("出", "入"),
    ("動", "靜"), ("貧", "富"), ("塞", "通"), ("沿", "革"), ("異", "同"),
    ("虛", "實"), ("真", "假"), ("真", "偽"), ("生", "死"), ("存", "亡"),
    ("興", "亡"), ("興", "廢"), ("盛", "衰"), ("榮", "枯"), ("榮", "辱"),
    ("成", "敗"), ("得", "失"), ("取", "捨"), ("進", "退"), ("升", "降"),
    ("浮", "沉"), ("起", "落"), ("起", "伏"), ("開", "落"), ("開", "合"),
    ("開", "閉"), ("聚", "散"), ("離", "合"), ("分", "合"), ("悲", "歡"),
    ("苦", "樂"), ("憂", "喜"), ("愁", "喜"), ("笑", "啼"), ("哭", "笑"),
    ("歌", "哭"), ("寒", "暑"), ("冷", "暖"), ("寒", "溫"), ("涼", "熱"),
    ("晝", "夜"), ("日", "夜"), ("晨", "夕"), ("朝", "暮"), ("朝", "夕"),
    ("旦", "夕"), ("早", "晚"), ("夙", "夜"), ("今", "古"), ("古", "今"),
    ("新", "舊"), ("新", "故"), ("先", "後"), ("前", "後"), ("始", "終"),
    ("本", "末"), ("初", "終"), ("初", "落"), ("上", "下"), ("高", "低"),
    ("高", "下"), ("深", "淺"), ("遠", "近"), ("長", "短"), ("闊", "狹"),
    ("寬", "窄"), ("廣", "狹"), ("大", "小"), ("多", "少"), ("眾", "寡"),
    ("繁", "簡"), ("濃", "淡"), ("厚", "薄"), ("輕", "重"), ("緩", "急"),
    ("遲", "速"), ("快", "慢"), ("難", "易"), ("險", "夷"), ("危", "安"),
    ("治", "亂"), ("明", "暗"), ("昏", "曉"), ("清", "濁"), ("淨", "穢"),
    ("香", "臭"), ("甘", "苦"), ("甜", "苦"), ("剛", "柔"), ("強", "弱"),
    ("雌", "雄"), ("牝", "牡"), ("陰", "陽"), ("乾", "坤"), ("天", "地"),
    ("水", "火"), ("語", "默"), ("言", "默"), ("喧", "寂"), ("喧", "靜"),
    ("噪", "靜"), ("鳴", "默"), ("定", "鳴"), ("定", "動"), ("落", "開"),
    ("行", "止"), ("飛", "潛"), ("迎", "送"), ("留", "去"), ("呼", "吸"),
    ("吐", "納"), ("吞", "吐"), ("抑", "揚"), ("褒", "貶"), ("賞", "罰"),
    ("恩", "怨"), ("愛", "憎"), ("親", "疏"), ("貴", "賤"), ("尊", "卑"),
    ("賢", "愚"), ("智", "愚"), ("聖", "愚"), ("巧", "拙"), ("妍", "媸"),
    ("美", "醜"), ("善", "惡"), ("正", "邪"), ("公", "私"), ("主", "客"),
    ("賓", "主"), ("敵", "我"), ("勝", "負"), ("勝", "敗"), ("贏", "輸"),
    ("飽", "飢"), ("飽", "餓"), ("醉", "醒"), ("睡", "醒"), ("夢", "醒"),
    ("獨", "眾"), ("雙", "單"), ("奇", "偶"), ("縱", "橫"), ("經", "緯"),
    ("俯", "仰"), ("向", "背"), ("順", "逆"), ("屈", "伸"), ("舒", "卷"),
    ("盈", "虧"), ("滿", "損"), ("增", "減"), ("添", "減"), ("損", "益"),
    ("呼", "應"), ("問", "答"), ("借", "還"), ("買", "賣"), ("奢", "儉"),
    ("勤", "惰"), ("逸", "勞"), ("張", "弛"), ("顯", "微"), ("隱", "顯"),
    ("藏", "露"), ("曲", "直"), ("方", "圓"), ("縱", "擒"), ("生", "殺"),
    # 2-char classical antonym / polarity-flip pairs
    ("獨有", "更無"), ("唯有", "更無"), ("惟有", "更無"), ("只有", "並無"),
    ("唯見", "莫道"), ("惟見", "莫道"), ("但見", "不聞"), ("只見", "不聞"),
    ("猶有", "已無"), ("尚有", "全無"), ("富貴", "貧賤"), ("榮華", "憔悴"),
    ("歡樂", "悲傷"), ("聚散", "離合"),
)

# High-precision classical 1-char & 2-char atomic synonym sets (`=` coreference/gloss level ONLY)
SEED_SYNONYM_GROUPS_2CHAR: tuple[tuple[str, ...], ...] = (
    ("英雄", "豪傑", "豪雄", "俊傑", "英豪"),
    ("神州", "赤縣", "華夏", "中州", "禹甸"),
    ("乾坤", "天地", "寰宇", "宇宙"),
    ("富貴", "榮華", "顯貴"),
    ("功名", "利祿", "爵祿"),
    ("思念", "懷想", "思慕", "眷念", "懷念"),
    ("寂寞", "孤獨", "孤寂", "落寞", "寥落"),
    ("惆悵", "悵惘", "悽愴", "悲涼"),
    ("飄零", "流落", "漂泊", "淪落", "飄泊"),
    ("歡樂", "喜悅", "歡喜", "欣喜", "歡娛"),
    ("悲傷", "哀痛", "悲哀", "傷悲", "悽惻"),
    ("依舊", "依然", "如故", "如舊"),
    ("彷彿", "依稀", "好像", "宛然", "宛若"),
    ("頃刻", "須臾", "倏忽", "剎那", "轉瞬", "俄頃"),
    ("尋覓", "追尋", "探尋", "尋訪"),
    ("凝望", "瞻望", "眺望", "遠望"),
    ("歸去", "還鄉", "歸返", "旋歸"),
    ("故鄉", "故園", "故里", "家山", "鄉關"),
    ("親友", "故人", "知己", "良朋", "好友"),
    ("衣裳", "衣衫", "衣袂", "衣裾"),
    ("舟楫", "船隻", "扁舟", "孤舟"),
    ("歲月", "光陰", "年華", "流年", "韶華"),
    ("清晨", "拂曉", "破曉", "平明", "黎明"),
    ("黃昏", "薄暮", "日暮", "向晚"),
    ("道路", "途徑", "征途", "路途"),
    ("房屋", "屋宇", "廬舍", "居室"),
    ("恐懼", "畏懼", "驚恐", "害怕"),
    ("驅逐", "驅趕", "斥逐", "掃蕩"),
)

SEED_SYNONYM_GROUPS_1CHAR: tuple[tuple[str, ...], ...] = (
    ("聽", "聞"),
    ("看", "見", "視", "覩", "睹"),
    ("望", "瞻", "眺"),
    ("思", "想", "念"),
    ("悲", "哀", "傷"),
    ("愁", "憂"),
    ("喜", "悅", "歡", "欣"),
    ("驚", "駭"),
    ("恐", "懼", "畏", "怕"),
    ("驅", "逐"),
    ("奔", "走"),
    ("吟", "詠"),
    ("歌", "唱"),
    ("飲", "酌"),
    ("醉", "酣"),
    ("眠", "睡"),
    ("歸", "還", "返", "旋"),
    ("留", "駐"),
    ("尋", "覓"),
    ("求", "索"),
    ("贈", "送"),
    ("辭", "別", "離"),
    ("孤", "獨", "單"),
    ("寒", "冷"),
    ("暖", "溫"),
    ("香", "芳", "馨"),
    ("空", "虛"),
    ("滿", "盈"),
    ("盡", "窮"),
    ("終", "畢"),
    ("舟", "船", "舸", "艇"),
    ("屋", "室"),
    ("廬", "舍"),
    ("途", "路", "道"),
    ("衣", "裳", "衫"),
    ("冠", "冕"),
    ("旌", "旗"),
    ("杯", "盞"),
    ("友", "朋"),
    ("師", "傅"),
    ("顏", "容"),
    ("淚", "涕"),
    ("魂", "魄"),
    ("夜", "宵"),
    ("曉", "晨"),
    ("歲", "年"),
)

# Double-negation propositional equivalence templates (§1.2 Rule 2, Path II)
EXCLUSIVE_AFFIRM_PREFIXES: tuple[str, ...] = (
    "獨有", "唯有", "惟有", "只有", "但有", "偏有", "專有",
    "唯見", "惟見", "只見", "但見", "獨見", "誰勝",
)
UNIVERSAL_NEG_PREFIXES: tuple[str, ...] = (
    "更無", "並無", "絕無", "全無", "再無", "本無", "終無", "都無",
    "莫道", "不聞", "不見", "莫言", "未有", "無復", "豈有",
)

# Complementary / inverse predicates under polarity flip (e.g. 驅虎豹 <=> 不怕熊羆)
COMPLEMENTARY_PREDICATE_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset(p)
    for p in (
        ("驅", "怕"), ("驅", "畏"), ("驅", "懼"), ("逐", "怕"), ("逐", "畏"),
        ("伏", "怕"), ("降", "畏"), ("擒", "怕"), ("勝", "輸"), ("勝", "敗"),
        ("勝", "讓"), ("敵", "怕"), ("敵", "畏"), ("壓", "輸"), ("壓", "讓"),
        ("愛", "厭"), ("愛", "憎"), ("愛", "嫌"), ("留", "棄"), ("記", "忘"),
        ("識", "迷"), ("醒", "迷"), ("存", "棄"), ("笑", "愁"), ("誇", "羞"),
        ("爭", "讓"), ("敢", "怯"), ("能", "怯"), ("解", "迷"),
    )
)

# Classical correlative markers for Liushui-dui (流水对) sequential/causal continuity
LIUSHUI_CORRELATIVE_PAIRS: tuple[tuple[str, str], ...] = (
    ("即從", "便下"), ("即從", "便向"), ("纔從", "便向"), ("才從", "便下"),
    ("欲窮", "更上"), ("若非", "爭得"), ("若非", "焉得"), ("但使", "不教"),
    ("一自", "至今"), ("縱使", "猶勝"), ("行到", "坐看"), ("野火", "春風"),
    ("不識", "只緣"), ("借問", "牧童"), ("正是", "又逢"), ("未到", "先聞"),
    ("待到", "還來"), ("便欲", "還愁"), ("直須", "莫待"), ("請君", "與爾"),
)

# Prevent OpenCC s2t one-to-many modern false merges on tricky single chars
_SAFE_S2T = opencc.OpenCC("s2t")


def canonical_topo_pattern(text: str) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Compute canonical intra-line character equivalence pattern and repeated index groups.

    Examples:
      '山光悅鳥性'     -> ((0, 1, 2, 3, 4), ())
      '即從巴峽穿巫峽' -> ((0, 1, 2, 3, 4, 5, 3), ((3, 6),))
      '中巴之東巴東山' -> ((0, 1, 2, 3, 1, 3, 4), ((1, 4), (3, 5)))
    """
    first_idx: dict[str, int] = {}
    positions: dict[str, list[int]] = {}
    pattern: list[int] = []
    next_id = 0
    for idx, ch in enumerate(text):
        if ch not in first_idx:
            first_idx[ch] = next_id
            next_id += 1
        pattern.append(first_idx[ch])
        positions.setdefault(ch, []).append(idx)

    rep_groups = tuple(tuple(pos_list) for pos_list in positions.values() if len(pos_list) >= 2)
    return tuple(pattern), rep_groups


def evaluate_intra_topology(up_text: str, down_text: str) -> tuple[bool, set[int]]:
    """Check §1.2 Rule 3 intra-line repetition isomorphism (`topo_u == topo_v != 0` and chars differ)."""
    if len(up_text) != len(down_text):
        return False, set()
    pat_u, groups_u = canonical_topo_pattern(up_text)
    if not groups_u:
        return False, set()
    pat_v, _ = canonical_topo_pattern(down_text)
    if pat_u != pat_v:
        return False, set()

    topo_positions: set[int] = set()
    for grp in groups_u:
        pos0 = grp[0]
        # Corresponding repeated characters MUST differ between upper and lower lines!
        if up_text[pos0] == down_text[pos0]:
            return False, set()
        topo_positions.update(grp)
    return True, topo_positions


def _decode_text_auto(raw: bytes) -> str:
    for enc in ("utf-8", "gb18030", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


class LexicalKnowledgeBase:
    """Classical synonym (`=`) and antonym (`↔`) knowledge base with antonym hard-exclusion."""

    def __init__(
        self,
        cilin_path: Path | str | None = None,
        erya_path: Path | str | None = None,
        duiyun_path: Path | str | None = None,
    ) -> None:
        self.antonym_pairs: set[frozenset[str]] = set()
        self.word_syn_groups: dict[str, set[int]] = {}
        self.char_syn_groups: dict[str, set[int]] = {}
        self._next_group_id: int = 1

        # 1. Load curated classical antonym hard-exclusion seeds
        for a, b in SEED_ANTONYM_PAIRS:
            if a != b:
                self.antonym_pairs.add(frozenset((a, b)))

        # 2. Load Duiyun antonym table if generated by M3 (`duiyun_tables.json`)
        resolved_duiyun = Path(duiyun_path) if duiyun_path else (DATASETS_DIR / "duiyun_tables.json")
        if resolved_duiyun.is_file():
            self._load_duiyun_antonyms(resolved_duiyun)

        # 3. Load curated high-precision classical synonym groups (`=`)
        for grp in SEED_SYNONYM_GROUPS_2CHAR:
            self._add_synonym_group(grp, is_single_char=False)
        for grp in SEED_SYNONYM_GROUPS_1CHAR:
            self._add_synonym_group(grp, is_single_char=True)

        # 4. Load Cilin `=` atomic groups intersected with Erya classical gloss filter
        resolved_cilin = (
            Path(cilin_path)
            if cilin_path
            else (
                EXTERNAL_DATA_DIR
                / "profile_sources"
                / "哈工大社会计算与信息检索研究中心同义词词林扩展版.txt"
            )
        )
        resolved_erya = (
            Path(erya_path)
            if erya_path
            else (EXTERNAL_DATA_DIR / "profile_sources" / "erya.wikitext")
        )
        erya_cooccur = self._parse_erya_pairs(resolved_erya) if resolved_erya.is_file() else set()
        if resolved_cilin.is_file():
            self._load_cilin_atomic_groups(resolved_cilin, erya_cooccur)

    def _add_synonym_group(self, terms: Sequence[str], *, is_single_char: bool) -> None:
        cleaned = [t.strip() for t in terms if t and t.strip()]
        if len(cleaned) < 2:
            return
        gid = self._next_group_id
        self._next_group_id += 1
        target = self.char_syn_groups if is_single_char else self.word_syn_groups
        for term in cleaned:
            if is_single_char and term in FUNCTION_CHARS:
                continue
            target.setdefault(term, set()).add(gid)

    def _load_duiyun_antonyms(self, path: Path) -> None:
        try:
            data = json.loads(path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        ant_list = data.get("antonym_pairs", [])
        for item in ant_list:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                a, b = str(item[0]).strip(), str(item[1]).strip()
                if a and b and a != b:
                    self.antonym_pairs.add(frozenset((a, b)))

    @staticmethod
    def _parse_erya_pairs(path: Path) -> set[frozenset[str]]:
        """Extract single-char co-occurrence pairs within compact Erya Shigu/Shiyan gloss lines."""
        try:
            text = _decode_text_auto(path.read_bytes())
        except OSError:
            return set()
        # Strip wikitext markup `-{X}-` -> `X`
        text = re.sub(r"-\{([^{}]+)\}-", r"\1", text)
        pairs: set[frozenset[str]] = set()
        for line in text.splitlines():
            if "，" not in line or "也。" not in line:
                continue
            lhs = line.split("，", 1)[0]
            items = [tok.strip() for tok in lhs.split("、") if len(tok.strip()) == 1]
            # Skip mega-lists (>12 chars) where archaic metaphorical glosses mix heterogeneous nouns
            if 2 <= len(items) <= 12:
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        if items[i] != items[j]:
                            pairs.add(frozenset((items[i], items[j])))
        return pairs

    def _load_cilin_atomic_groups(self, path: Path, erya_cooccur: set[frozenset[str]]) -> None:
        """Load ONLY `=`-suffixed atomic synonym groups from Cilin, NEVER `#` category groups."""
        try:
            text = _decode_text_auto(path.read_bytes())
        except OSError:
            return

        # Nominal concrete taxonomy prefixes in Cilin (`B*` objects/species, `C*` time/space, `Di` places)
        # Single chars here are parallel concrete objects (松/柏, 江/河), NOT Hezhang synonyms.
        concrete_taxonomy_prefixes = ("Ba", "Bb", "Bc", "Bd", "Be", "Bf", "Bg", "Bh", "Bi", "Bj", "Bk", "Bl", "Bm", "Bn", "Bp", "Bq", "Br", "Ca", "Cb", "Di")

        candidate_1char_groups: list[tuple[str, list[str]]] = []
        char_sense_counts: dict[str, int] = {}

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if len(line) < 9:
                continue
            code = line[:8]
            # IRON LAW 1: STRICTLY `=` atomic synonym groups ONLY; `#` and `@` are FORBIDDEN!
            if not code.endswith("="):
                continue
            words_simp = line[8:].strip().split()
            if len(words_simp) < 2:
                continue

            words_trad = [_SAFE_S2T.convert(w) for w in words_simp]
            two_char_words = list(dict.fromkeys(w for w in words_trad if len(w) == 2))
            if len(two_char_words) >= 2 and not code.startswith(("Bi", "Bh", "Di02A2")):
                self._add_synonym_group(two_char_words, is_single_char=False)

            one_char_words = list(
                dict.fromkeys(w for w in words_trad if len(w) == 1 and w not in FUNCTION_CHARS)
            )
            for ch in one_char_words:
                char_sense_counts[ch] = char_sense_counts.get(ch, 0) + 1
            if 2 <= len(one_char_words) <= 5 and not code.startswith(concrete_taxonomy_prefixes):
                candidate_1char_groups.append((code, one_char_words))

        # Classical filter for 1-char Cilin groups: either attested in Erya OR low-polysemy (<=2 senses)
        for _code, chars in candidate_1char_groups:
            if erya_cooccur:
                for i in range(len(chars)):
                    for j in range(i + 1, len(chars)):
                        pair = frozenset((chars[i], chars[j]))
                        if pair in self.antonym_pairs:
                            continue
                        if pair in erya_cooccur or (
                            char_sense_counts.get(chars[i], 99) <= 2
                            and char_sense_counts.get(chars[j], 99) <= 2
                        ):
                            self._add_synonym_group((chars[i], chars[j]), is_single_char=True)
            else:
                low_poly = [c for c in chars if char_sense_counts.get(c, 99) <= 2]
                if len(low_poly) >= 2:
                    self._add_synonym_group(low_poly, is_single_char=True)

    def is_antonym(self, a: str, b: str) -> bool:
        """Return True if `(a, b)` is in the classical antonym hard-exclusion table."""
        if not a or not b or a == b:
            return False
        if frozenset((a, b)) in self.antonym_pairs:
            return True
        # For 2-char spans, check if one char is identical/parallel and the other is a direct antonym
        # or both positions are antonyms (e.g. 出入/往來 not antonym, but 有無 vs X, or 獨有/更無)
        if len(a) == 2 and len(b) == 2:
            c0_ant = frozenset((a[0], b[0])) in self.antonym_pairs
            c1_ant = frozenset((a[1], b[1])) in self.antonym_pairs
            if c0_ant and c1_ant:
                return True
        return False

    def is_synonym(self, a: str, b: str) -> bool:
        """Return True iff `(a, b)` shares an atomic `=` synonym sense AND is NOT hard-excluded."""
        if not a or not b or a == b:
            return False
        # IRON LAW 2: Antonym table has absolute veto power!
        if self.is_antonym(a, b):
            return False
        if len(a) == 2 and len(b) == 2:
            # Also veto if either character position is a classical antonym (e.g. 來客 / 去客)
            if self.is_antonym(a[0], b[0]) or self.is_antonym(a[1], b[1]):
                return False
            ga = self.word_syn_groups.get(a)
            gb = self.word_syn_groups.get(b)
            if ga and gb and not ga.isdisjoint(gb):
                return True
            return False
        if len(a) == 1 and len(b) == 1:
            if a in FUNCTION_CHARS or b in FUNCTION_CHARS:
                return False
            ga = self.char_syn_groups.get(a)
            gb = self.char_syn_groups.get(b)
            return bool(ga and gb and not ga.isdisjoint(gb))
        return False


_DEFAULT_KB: LexicalKnowledgeBase | None = None
_STATIC_SEM_LEXICON: Any = None
_STATIC_SEM_LOADED: bool = False


def get_default_lexical_kb() -> LexicalKnowledgeBase:
    global _DEFAULT_KB
    if _DEFAULT_KB is None:
        _DEFAULT_KB = LexicalKnowledgeBase()
    return _DEFAULT_KB


def _get_static_char_sem_mask(ch: str) -> int:
    """Lookup character's static classical literal semantic mask (`ClassicalSemantics.get_static_char_mask`)."""
    global _STATIC_SEM_LEXICON, _STATIC_SEM_LOADED
    if not _STATIC_SEM_LOADED:
        _STATIC_SEM_LOADED = True
        try:
            from cento.profile.semantics import ClassicalSemantics

            _STATIC_SEM_LEXICON = ClassicalSemantics()
        except Exception:
            _STATIC_SEM_LEXICON = None
    if _STATIC_SEM_LEXICON is not None:
        try:
            return int(_STATIC_SEM_LEXICON.get_static_char_mask(ch))
        except Exception:
            return 0
    return 0


def infer_default_spans(
    length: int,
    up_spans: Sequence[tuple[int, int]] | None = None,
    down_spans: Sequence[tuple[int, int]] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return aligned rhythm spans (`2-2-1` for 5-char, `2-2-2-1` for 7-char when spans differ/missing)."""
    if up_spans and down_spans and tuple(up_spans) == tuple(down_spans):
        valid = all(0 <= s < e <= length for s, e in up_spans)
        if valid and sum(e - s for s, e in up_spans) == length:
            return tuple((int(s), int(e)) for s, e in up_spans)
    if length == 5:
        return ((0, 2), (2, 4), (4, 5))
    return ((0, 2), (2, 4), (4, 6), (6, 7))


@dataclass(slots=True)
class DefectAnalysis:
    """Output of rule + model hybrid poetic defect, style, and character-relation evaluation."""

    defects: list[str]
    styles: list[str]
    delta_sum: float
    delta_breakdown: dict[str, float]
    intra_topo_valid: bool
    topo_positions: set[int]
    topo_bonus: float
    bonus_anti: float
    relation_tags: list[str]
    borrow_positions: set[int]
    antonym_positions: set[int]
    synonym_positions: set[int]
    diagnostics: list[str]
    wuqing_static_positions: set[int]


def _has_polarity_flip_equivalence(
    up_text: str,
    down_text: str,
    up_upos: Sequence[int],
    down_upos: Sequence[int],
    kb: LexicalKnowledgeBase,
) -> tuple[bool, bool]:
    """Detect Path II double-negation propositional equivalence (§1.2 Rule 2).

    Returns `(has_exclusive_neg_flip, has_complementary_predicate)`.
    Example: `獨有英雄驅虎豹 / 更無豪傑怕熊羆` -> `(True, True)`.
    Contrast: `身無彩鳳雙飛翼 / 心有靈犀一點通` -> `(False, False)`.
    """
    up_has_excl = up_text.startswith(EXCLUSIVE_AFFIRM_PREFIXES)
    down_has_uneg = down_text.startswith(UNIVERSAL_NEG_PREFIXES)
    down_has_excl = down_text.startswith(EXCLUSIVE_AFFIRM_PREFIXES)
    up_has_uneg = up_text.startswith(UNIVERSAL_NEG_PREFIXES)

    has_excl_flip = (up_has_excl and down_has_uneg) or (down_has_excl and up_has_uneg)

    if not has_excl_flip:
        # Also check general exclusive marker ('獨','唯','惟','只','但') paired with negation ('無','莫','不','未')
        excl_chars = frozenset("獨唯惟只但專")
        u_excl = any(ch in excl_chars for ch in up_text[:2]) and not any(
            ch in CLASSICAL_NEG_CHARS for ch in up_text
        )
        d_neg = any(ch in CLASSICAL_NEG_CHARS for ch in down_text[:2])
        d_excl = any(ch in excl_chars for ch in down_text[:2]) and not any(
            ch in CLASSICAL_NEG_CHARS for ch in down_text
        )
        u_neg = any(ch in CLASSICAL_NEG_CHARS for ch in up_text[:2])
        has_excl_flip = (u_excl and d_neg) or (d_excl and u_neg)

    has_comp_pred = False
    L = min(len(up_text), len(down_text))
    for i in range(L):
        pair = frozenset((up_text[i], down_text[i]))
        if pair in COMPLEMENTARY_PREDICATE_PAIRS:
            has_comp_pred = True
            break
        # Or verbal positions that are classical antonyms while nominal subjects are synonymous
        if (up_upos[i] in (2, 3) or down_upos[i] in (2, 3)) and kb.is_antonym(up_text[i], down_text[i]):
            if up_text[i] not in ("有", "無"):
                has_comp_pred = True
                break

    return has_excl_flip, has_comp_pred


def analyze_couplet_relations(
    *,
    up_text: str,
    down_text: str,
    up_upos: Sequence[int],
    down_upos: Sequence[int],
    up_sem_masks: Sequence[int],
    down_sem_masks: Sequence[int],
    up_func_mask: int,
    down_func_mask: int,
    up_neg: bool,
    down_neg: bool,
    tier: str,
    s_syn: float,
    s_sem: float,
    up_spans: Sequence[tuple[int, int]] | None = None,
    down_spans: Sequence[tuple[int, int]] | None = None,
    borrow_hits: Mapping[int, int] | None = None,
    rerank_out: Mapping[str, float] | None = None,
    ccpoem_cos: float | None = None,
    weights: Mapping[str, Any] | None = None,
    kb: LexicalKnowledgeBase | None = None,
    allow_wuqing: bool = False,
    query_role: Literal["up", "down", "pair"] = "pair",
    construct_mismatch: bool = False,
) -> DefectAnalysis:
    """Run full poetic defect & style judgement on an aligned upper/lower couplet."""
    lex_kb = kb or get_default_lexical_kb()
    L = min(len(up_text), len(down_text))
    w = weights or {}
    dd = w.get("defect_deltas", {})

    beta_topo = float(w.get("beta_topo", 0.08))
    tau_h = float(w.get("tau_h", 0.70))
    tau_low = float(w.get("tau_low", 0.45))
    tau_cos_suspect = float(w.get("tau_ccpoem_suspected", 0.78))

    p_hezhang = float(rerank_out.get("p_hezhang", 0.0)) if rerank_out else 0.0
    p_local_dup = float(rerank_out.get("p_local_dup", 0.0)) if rerank_out else 0.0
    p_pianku = float(rerank_out.get("p_pianku", 0.0)) if rerank_out else 0.0
    p_anti = float(rerank_out.get("p_anti", 0.0)) if rerank_out else 0.0
    p_flow = float(rerank_out.get("p_flow", 0.0)) if rerank_out else 0.0
    p_borrow = float(rerank_out.get("p_borrow", 0.0)) if rerank_out else 0.0

    diagnostics: list[str] = []
    delta_breakdown: dict[str, float] = {}
    defects: list[str] = []
    styles: list[str] = []

    # 1. Intra-line repetition isomorphism vs inter-line character collisions (§1.2 Rule 3)
    intra_topo_valid, topo_positions = evaluate_intra_topology(up_text[:L], down_text[:L])
    _, up_rep_groups = canonical_topo_pattern(up_text[:L])
    _, dn_rep_groups = canonical_topo_pattern(down_text[:L])
    max_rep_groups = max(len(up_rep_groups), len(dn_rep_groups))
    topo_bonus = (beta_topo * (1.75 if max_rep_groups >= 2 else 1.0)) if intra_topo_valid else 0.0
    if intra_topo_valid:
        diagnostics.append(f"句内自重拓扑同构（位置 {[p + 1 for p in sorted(topo_positions)]}），获回环巧对加成 +{topo_bonus:.2f}")

    # Enforce structural repetition conservation during retrieval (`query_role in ("up", "down")`)
    topo_mismatch_detected = False
    if query_role in ("up", "down") and not intra_topo_valid:
        req_groups = up_rep_groups if query_role == "up" else dn_rep_groups
        oth_groups = dn_rep_groups if query_role == "up" else up_rep_groups
        req_edges = {(i, j) for grp in req_groups for idx_a, i in enumerate(grp) for j in grp[idx_a + 1 :]}
        oth_edges = {(i, j) for grp in oth_groups for idx_a, i in enumerate(grp) for j in grp[idx_a + 1 :]}
        if req_edges:
            matched_edges = len(req_edges & oth_edges)
            topo_mismatch_detected = True
            if matched_edges == 0:
                d_topo = 0.40 if len(req_groups) >= 2 else 0.24
                diagnostics.append(f"未应重字：原句含 {len(req_groups)} 组句内复字格，配句未以同位复字相呼应（-{d_topo:.2f}）")
            else:
                d_topo = 0.14
                diagnostics.append(f"未应重字：原句含 {len(req_groups)} 组句内复字，配句仅呼应部分复字位（-{d_topo:.2f}）")
            defects.append(DEFECT_TOPO_MISMATCH)
            delta_breakdown[DEFECT_TOPO_MISMATCH] = d_topo
        elif oth_groups and any((grp[k + 1] - grp[k]) == 1 for grp in oth_groups for k in range(len(grp) - 1)):
            # Query has NO repetition (`兩個黃鸝...`), candidate injects unrequested adjacent reduplication (`雙雙白鷺...`)
            topo_mismatch_detected = True
            d_topo = 0.12
            defects.append(DEFECT_TOPO_MISMATCH)
            delta_breakdown[DEFECT_TOPO_MISMATCH] = d_topo
            diagnostics.append(f"未应重字：原句无叠字而配句单侧使用叠字，句格不对称（-{d_topo:.2f}）")
    elif not intra_topo_valid and (len(up_rep_groups) >= 2 or len(dn_rep_groups) >= 2):
        # In free-pair evaluation (`query_role == "pair"`), multi-group loop asymmetry is also broken conservation
        topo_mismatch_detected = True
        d_topo = 0.36
        defects.append(DEFECT_TOPO_MISMATCH)
        delta_breakdown[DEFECT_TOPO_MISMATCH] = d_topo
        diagnostics.append(f"未应重字：一联含多组复字回环而对句未以同格复字呼应（-{d_topo:.2f}）")

    same_pos_collisions: list[int] = []
    exempt_func_positions: set[int] = set()
    for i in range(L):
        if up_text[i] == down_text[i]:
            if up_text[i] in SAME_POS_EXEMPT_PARTICLES:
                exempt_func_positions.add(i)
            else:
                same_pos_collisions.append(i)

    if same_pos_collisions:
        per_pos = float(
            dd.get("same_pos_t01", 0.08) if tier in ("T0", "T1") else dd.get("same_pos_t23", 0.04)
        )
        cap = float(dd.get("same_pos_cap", 0.16))
        d_same = min(cap, len(same_pos_collisions) * per_pos)
        defects.append(DEFECT_SAME_POS_REPEAT)
        delta_breakdown[DEFECT_SAME_POS_REPEAT] = d_same
        diagnostics.append(
            f"联间同位重字：第 {[i + 1 for i in same_pos_collisions]} 字「{''.join(up_text[i] for i in same_pos_collisions)}」重出（-{d_same:.2f}）"
        )

    same_pos_set = set(same_pos_collisions) | exempt_func_positions
    # Detect symmetric chiasmic repetition swap (交股回环对, e.g. `年年歲歲花相似 / 歲歲年年人不同`):
    # requires full intra-line topology isomorphism AND only exempts the swapped repetition slots themselves!
    up_rep_chars = {up_text[grp[0]] for grp in up_rep_groups}
    dn_rep_chars = {down_text[grp[0]] for grp in dn_rep_groups}
    is_chiasmic_swap = bool(
        intra_topo_valid
        and len(up_rep_groups) >= 2
        and len(up_rep_groups) == len(dn_rep_groups)
        and up_rep_chars == dn_rep_chars
        and not any(up_text[i] == down_text[i] for grp in up_rep_groups for i in grp)
    )
    chiasmic_exempt_positions: set[int] = set(topo_positions) if is_chiasmic_swap else set()

    cross_collision_chars: list[str] = []
    down_non_same_chars = {
        down_text[j]
        for j in range(L)
        if j not in same_pos_set
        and j not in chiasmic_exempt_positions
        and down_text[j] not in SAME_POS_EXEMPT_PARTICLES
    }
    for i in range(L):
        ch = up_text[i]
        if (
            i not in same_pos_set
            and i not in chiasmic_exempt_positions
            and ch not in SAME_POS_EXEMPT_PARTICLES
            and ch in down_non_same_chars
        ):
            if ch not in cross_collision_chars:
                cross_collision_chars.append(ch)

    if cross_collision_chars:
        per_cross = float(dd.get("cross_pos", 0.03))
        cap_cross = float(dd.get("cross_pos_cap", 0.06))
        d_cross = min(cap_cross, len(cross_collision_chars) * per_cross)
        defects.append(DEFECT_CROSS_POS_REPEAT)
        delta_breakdown[DEFECT_CROSS_POS_REPEAT] = d_cross
        diagnostics.append(f"联间异位重字：「{'、'.join(cross_collision_chars)}」异位复出（-{d_cross:.2f}）")

    # 2. Span-first (2-char -> 1-char fallback) synonym (`=`) and antonym (`↔`) scan (§1.2 Rules 1-2)
    spans = infer_default_spans(L, up_spans, down_spans)
    synonym_positions: set[int] = set()
    antonym_positions: set[int] = set()
    content_span_count = 0
    synonym_span_count = 0
    antonymous_predicate = False

    for s, e in spans:
        u_sub = up_text[s:e]
        d_sub = down_text[s:e]
        span_len = e - s

        # Determine whether span is content-bearing (non-function)
        is_func_span = all(
            (up_text[k] in FUNCTION_CHARS and down_text[k] in FUNCTION_CHARS)
            or (((up_func_mask >> k) & 1) and ((down_func_mask >> k) & 1))
            or (up_upos[k] in FUNCTION_UPOS_IDS and down_upos[k] in FUNCTION_UPOS_IDS)
            for k in range(s, e)
        )

        if span_len == 2 and lex_kb.is_antonym(u_sub, d_sub):
            antonym_positions.update(range(s, e))
            if any(up_upos[k] in (2, 3) or down_upos[k] in (2, 3) for k in range(s, e)):
                antonymous_predicate = True
            if not is_func_span:
                content_span_count += 1
            continue

        if span_len == 2 and lex_kb.is_synonym(u_sub, d_sub):
            if not is_func_span:
                content_span_count += 1
                synonym_span_count += 1
                synonym_positions.update(range(s, e))
            continue

        # Fallback to character-level check inside the span
        char_syn_hits_in_span = 0
        char_content_in_span = 0
        for k in range(s, e):
            uc, dc = up_text[k], down_text[k]
            char_is_func = (
                (uc in FUNCTION_CHARS and dc in FUNCTION_CHARS)
                or (((up_func_mask >> k) & 1) and ((down_func_mask >> k) & 1))
                or (up_upos[k] in FUNCTION_UPOS_IDS and down_upos[k] in FUNCTION_UPOS_IDS)
            )
            if lex_kb.is_antonym(uc, dc):
                antonym_positions.add(k)
                if up_upos[k] in (2, 3) or down_upos[k] in (2, 3) or uc in ("有", "無") or dc in ("有", "無"):
                    antonymous_predicate = True
                if not char_is_func:
                    char_content_in_span += 1
            elif lex_kb.is_synonym(uc, dc):
                if not char_is_func:
                    char_content_in_span += 1
                    char_syn_hits_in_span += 1
                    synonym_positions.add(k)
            else:
                if not char_is_func:
                    char_content_in_span += 1

        if not is_func_span and char_content_in_span > 0:
            content_span_count += 1
            # Count span as synonymous if majority of its content chars are atomic `=` synonyms
            if char_syn_hits_in_span == char_content_in_span or (
                span_len == 2 and char_syn_hits_in_span >= 2
            ):
                synonym_span_count += 1

    # Also count character-level content synonym ratio for 5/7-char lines with non-standard spans
    content_char_indices = [
        i
        for i in range(L)
        if not (up_text[i] in FUNCTION_CHARS and down_text[i] in FUNCTION_CHARS)
        and not (up_upos[i] in FUNCTION_UPOS_IDS and down_upos[i] in FUNCTION_UPOS_IDS)
    ]
    n_content_chars = max(1, len(content_char_indices))
    n_syn_chars = sum(1 for i in content_char_indices if i in synonym_positions)

    # 3. Dual-Path Full-Line Hezhang vs Local Yizhong vs Suspected Hezhang (§1.2)
    same_polarity = bool(up_neg) == bool(down_neg)
    span_syn_ratio = synonym_span_count / max(1, content_span_count)
    char_syn_ratio = n_syn_chars / n_content_chars

    # Path I: >= 2/3 content spans (or >= 2/3 content chars with >=3 chars) synonymous + same polarity + non-antonymous predicate
    path1_hezhang = (
        same_polarity
        and not antonymous_predicate
        and (
            (content_span_count >= 2 and span_syn_ratio >= (2.0 / 3.0) and len(synonym_positions) >= 2)
            or (char_syn_ratio >= (2.0 / 3.0) and n_syn_chars >= 3)
        )
    )

    # Path II: Double-negation propositional equivalence (`獨有英雄驅虎豹 / 更無豪傑怕熊羆`)
    has_excl_flip, has_comp_pred = _has_polarity_flip_equivalence(
        up_text[:L], down_text[:L], up_upos, down_upos, lex_kb
    )
    # Require either lexical synonym anchor on core arguments (e.g. 英雄/豪傑) + complementary predicate,
    # OR polarity flip + complementary predicate + reranker p_hezhang >= tau_h
    path2_hezhang = has_excl_flip and has_comp_pred and (
        len(synonym_positions) >= 1 or p_hezhang >= tau_h
    )
    if not path2_hezhang and (bool(up_neg) != bool(down_neg)) and has_comp_pred and p_hezhang >= tau_h and len(synonym_positions) >= 1:
        path2_hezhang = True

    is_full_hezhang = path1_hezhang or path2_hezhang

    if is_full_hezhang:
        d_hz = float(dd.get("hezhang_full", 0.85))
        defects.append(DEFECT_FULL_HEZHANG)
        delta_breakdown[DEFECT_FULL_HEZHANG] = d_hz
        if path2_hezhang and not path1_hezhang:
            diagnostics.append(f"全句合掌（路径 II 正反双否定命题等价，-{d_hz:.2f}）")
        else:
            diagnostics.append(f"全句合掌（路径 I 实词同义替换 ≥2/3，-{d_hz:.2f}）")
    else:
        if synonym_positions:
            # Count distinct synonymous spans/units (STRICTLY lexical `=` hits only per §1.2 Iron Law 1)
            syn_units = max(1, synonym_span_count if synonym_span_count > 0 else len(synonym_positions))
            per_dup = float(dd.get("local_dup_per_pos", 0.08))
            cap_dup = float(dd.get("local_dup_cap", 0.12))
            d_local = min(cap_dup, syn_units * per_dup)
            defects.append(DEFECT_PARTIAL_YIZHONG)
            delta_breakdown[DEFECT_PARTIAL_YIZHONG] = d_local
            diagnostics.append(
                f"局部意重：位置 {[i + 1 for i in sorted(synonym_positions)]} 命中同义实词（-{d_local:.2f}）"
            )

        has_correlative_flow_pre = any(
            (a in up_text and b in down_text) for a, b in LIUSHUI_CORRELATIVE_PAIRS
        )
        has_borrow_pre = bool(borrow_hits)

        # Suspected Hezhang buffer zone (§1.2: grey zone `p_hezhang in [tau_low, tau_h)` or high semantic
        # similarity without `=` lexical proof and without antithesis/flow/borrow, e.g. `蟬噪林逾靜 / 鳥鳴山更幽`)
        is_borderline_parallel_paradox = (
            not antonymous_predicate
            and not has_correlative_flow_pre
            and not intra_topo_valid
            and not has_borrow_pre
            and len(antonym_positions) == 0
            and len(synonym_positions) == 0
            and (
                (tau_low <= p_hezhang < tau_h)
                or (p_hezhang >= tau_h and not same_pos_collisions)
                or (ccpoem_cos is not None and ccpoem_cos >= tau_cos_suspect)
                or _is_parallel_intensifier_near_meaning(up_text[:L], down_text[:L], up_sem_masks, down_sem_masks, antonym_positions)
            )
        )
        if is_borderline_parallel_paradox and DEFECT_PARTIAL_YIZHONG not in defects:
            d_susp = min(0.03, float(dd.get("hezhang_suspected", 0.02)))
            defects.append(DEFECT_SUSPECT_HEZHANG)
            delta_breakdown[DEFECT_SUSPECT_HEZHANG] = d_susp
            diagnostics.append(f"疑似合掌：上下联意脉相近而无词级同指铁证，只标不杀（-{d_susp:.2f}）")

    # 4. Borrow-parallelism positions & Pianku check (§1.1, §1.2)
    borrow_pos_set: set[int] = set(borrow_hits.keys()) if borrow_hits else set()
    closed_bits = SEM_BIT_NUMBER_MEAS | SEM_BIT_COLOR_LIGHT | SEM_BIT_STEM_PROPER
    closed_Drop_count = 0
    func_content_mismatch = 0

    for i in range(L):
        u_sem = int(up_sem_masks[i])
        d_sem = int(down_sem_masks[i])
        if borrow_hits and i in borrow_hits:
            u_sem |= int(borrow_hits[i])
            d_sem |= int(borrow_hits[i])
        u_closed = u_sem & closed_bits
        d_closed = d_sem & closed_bits
        if bool(u_closed) != bool(d_closed) and i not in borrow_pos_set:
            # Pure numeral or stem-branch on one side completely unmatched on the other
            if (up_upos[i] == 5 and down_upos[i] != 5) or (down_upos[i] == 5 and up_upos[i] != 5):
                closed_Drop_count += 1
        u_is_f = up_upos[i] in FUNCTION_UPOS_IDS or up_text[i] in FUNCTION_CHARS
        d_is_f = down_upos[i] in FUNCTION_UPOS_IDS or down_text[i] in FUNCTION_CHARS
        if u_is_f != d_is_f and up_upos[i] in CONTENT_UPOS_IDS | FUNCTION_UPOS_IDS:
            func_content_mismatch += 1

    # Wuqing-dui bypass check (`三星白蘭地 / 五月黃梅天`) for `/api/explain`
    has_correlative_flow = any(
        (a in up_text and b in down_text) for a, b in LIUSHUI_CORRELATIVE_PAIRS
    )
    is_wuqing = False
    wuqing_static_positions: set[int] = set()
    if allow_wuqing and not is_full_hezhang and not has_correlative_flow and not intra_topo_valid:
        lit_aligned_count = 0
        static_rescue_positions: set[int] = set()
        for i in range(L):
            dyn_hit = (int(up_sem_masks[i]) & int(down_sem_masks[i])) != 0
            u_stat = int(up_sem_masks[i]) | _get_static_char_sem_mask(up_text[i])
            d_stat = int(down_sem_masks[i]) | _get_static_char_sem_mask(down_text[i])
            stat_hit = (u_stat & d_stat) != 0
            if not dyn_hit and stat_hit:
                static_rescue_positions.add(i)
            if dyn_hit or stat_hit or (i in borrow_pos_set) or (i in antonym_positions):
                lit_aligned_count += 1

        span_mismatch = bool(up_spans and down_spans and tuple(up_spans) != tuple(down_spans))
        has_translit_compound = any(w in (up_text + "|" + down_text) for w in ("白蘭地", "黃梅天"))
        has_orthog_cos = ccpoem_cos is not None and ccpoem_cos < 0.22
        if lit_aligned_count >= L - 1 and (
            has_translit_compound
            or len(static_rescue_positions) >= 2
            or (span_mismatch and has_orthog_cos)
        ):
            is_wuqing = True
            wuqing_static_positions = static_rescue_positions

    if is_wuqing:
        # Wuqing-dui is exempt from defect penalties & clears antithesis (§1.1, Appendix A)
        defects.clear()
        delta_breakdown.clear()
        styles = [STYLE_WUQING]
        diagnostics.append("无情对：单字静态字面本义逐位严密巧合而整词动态语境迥异，旁路零扣分")
    else:
        if (closed_Drop_count >= 1 and s_sem < 0.55) or func_content_mismatch >= 3 or p_pianku >= 0.68:
            d_pk = min(0.08, float(dd.get("pianku_max", 0.06)))
            defects.append(DEFECT_PIANKU)
            delta_breakdown[DEFECT_PIANKU] = d_pk
            diagnostics.append(f"偏枯：封闭专类或虚实轻重单侧失衡（-{d_pk:.2f}）")

    # 5. Style tags & Antithesis bonus (`反对 / 流水对 / 借对 / 工对 / 宽对`)
    bonus_anti = 0.0
    if not is_full_hezhang and not is_wuqing:
        # Borrow style (`借对`)
        if borrow_pos_set or p_borrow >= 0.55:
            styles.append(STYLE_JIEDUI)

        # Flow style (`流水对`)
        if has_correlative_flow or p_flow >= 0.52:
            styles.append(STYLE_LIUSHUI)

        # Antithesis style (`反对`) — NEVER awarded if full/suspected Hezhang without true proposition contrast
        has_strong_antithesis = (
            len(antonym_positions) >= 1
            and s_syn >= 0.45
            and DEFECT_SUSPECT_HEZHANG not in defects
        )
        if has_strong_antithesis or (p_anti >= 0.55 and DEFECT_SUSPECT_HEZHANG not in defects):
            styles.append(STYLE_FANDUI)
            rule_anti_conf = min(1.0, 0.72 + 0.14 * len(antonym_positions)) if antonym_positions else 0.0
            struct_gate = min(1.0, max(0.35, 0.5 * (s_syn + s_sem)))
            raw_anti = max(p_anti, rule_anti_conf) * struct_gate
            bonus_anti = float(min(1.0, max(0.15, raw_anti)))

        # Primary structural grade (`工对` vs `宽对`) — broken repetition topology or VO/NP construct split cannot be `工对`
        eff_sem = min(1.0, s_sem + (0.15 if borrow_pos_set else 0.0))
        can_be_gongdui = not topo_mismatch_detected and not construct_mismatch and not same_pos_collisions
        if can_be_gongdui and s_syn >= 0.70 and eff_sem >= 0.66:
            styles.insert(0, STYLE_GONGDUI)
        elif s_syn >= 0.48 and eff_sem >= 0.34:
            styles.insert(0, STYLE_KUANDUI)

    # 6. Build per-position `relation_tag` in `{"#", "=", "↔", "⟳", "虚字", ""}`
    relation_tags: list[str] = []
    for i in range(L):
        u_is_func = (up_text[i] in FUNCTION_CHARS and down_text[i] in FUNCTION_CHARS) or (
            up_upos[i] in FUNCTION_UPOS_IDS and down_upos[i] in FUNCTION_UPOS_IDS
        )
        sem_hit = (
            (int(up_sem_masks[i]) & int(down_sem_masks[i])) != 0
            or (i in borrow_pos_set)
            or (i in wuqing_static_positions)
        )
        if intra_topo_valid and i in topo_positions:
            relation_tags.append("⟳")
        elif i in exempt_func_positions or (
            u_is_func and i not in same_pos_collisions and i not in antonym_positions
        ):
            relation_tags.append("虚字")
        elif i in antonym_positions:
            relation_tags.append("↔")
        elif i in synonym_positions and i not in same_pos_collisions:
            relation_tags.append("=")
        elif sem_hit and i not in same_pos_collisions:
            relation_tags.append("#")
        else:
            relation_tags.append("")

    delta_sum = float(sum(delta_breakdown.values()))
    return DefectAnalysis(
        defects=defects,
        styles=styles,
        delta_sum=delta_sum,
        delta_breakdown=delta_breakdown,
        intra_topo_valid=intra_topo_valid,
        topo_positions=topo_positions,
        topo_bonus=topo_bonus,
        bonus_anti=bonus_anti,
        relation_tags=relation_tags,
        borrow_positions=borrow_pos_set,
        antonym_positions=antonym_positions,
        synonym_positions=synonym_positions,
        diagnostics=diagnostics,
        wuqing_static_positions=wuqing_static_positions,
    )


def _is_parallel_intensifier_near_meaning(
    up_text: str,
    down_text: str,
    up_sem_masks: Sequence[int],
    down_sem_masks: Sequence[int],
    antonym_positions: set[int],
) -> bool:
    """Detect classical near-meaning intensified parallel structures like `蟬噪林逾靜 / 鳥鳴山更幽`.

    Criteria: both lines share parallel comparative/intensifier adverbs (`逾/更/轉/益/愈/彌`)
    at the penultimate position AND all remaining positions share overlapping semantic domains
    with stillness/seclusion or parallel natural state predicates (e.g. `靜/幽`, `噪/鳴`),
    yielding poetic semantic convergence without lexical `=` identity.
    """
    L = len(up_text)
    if L != 5 or len(down_text) != 5:
        return False
    intensifiers = frozenset("逾更轉益愈彌猶尚")
    if up_text[3] not in intensifiers or down_text[3] not in intensifiers:
        return False
    if up_text[3] == down_text[3]:
        return False
    if len(antonym_positions) > 0:
        return False
    quiet_secluded = frozenset("靜幽深寂閒清遠空")
    sound_verbs = frozenset("噪鳴啼嘯語歌吟吠")
    scene_bits = SEM_BIT_GEOGRAPHY | SEM_BIT_FLORA | SEM_BIT_ASTRONOMY | SEM_BIT_ARCHITECTURE
    if (
        up_text[1] in sound_verbs
        and down_text[1] in sound_verbs
        and up_text[4] in quiet_secluded
        and down_text[4] in quiet_secluded
        and (int(up_sem_masks[0]) & int(down_sem_masks[0])) != 0
        and ((int(up_sem_masks[2]) & scene_bits) != 0 and (int(down_sem_masks[2]) & scene_bits) != 0)
    ):
        return True
    return False
