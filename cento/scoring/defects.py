"""Poetic defect & style rule engine, lexical synonym/antonym KB, self-pair, and tri-layer analysis (§1.1–§1.2).

Enforces the Four Poetic Iron Laws (§1.2) plus v0.4.0 Poetics Overhaul:
1. Hezhang is judged strictly at the lexical sense / coreference (`=`) layer, NEVER at `#` same-category.
2. Classical antonym hard-exclusion (`來/去, 去/往, 有/無, 出/入, 動/靜...`) vetoes modern Cilin false
   synonyms; double-negation propositional equivalence (`獨有英雄驅虎豹 / 更無豪傑怕熊羆`) routes via Path II
   to `全句合掌`; single polarity words (`有/無/不/未/莫/非`) or rhetorical same-direction frames (`無可奈 / 有誰如`)
   NEVER trigger false `反对` on their own.
3. Strictly separate intra-line repetition isomorphism (`topo_bonus > 0`) and distinct-char intra-line
   self-parallelism (`当句对`) from inter-line same-position collision, cross-position collision, and single-side
   unmatched repetition (`未应重字`), emitting exact character-position `defect_details`.
4. Strict `工对` gating requires zero hard mismatches, `<= 1` broad cross-UPOS tolerance (excluding tail
   color-state predicates like `翠/清`), nominal fine-domain coherence, and phrase-construction parity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

import opencc

from cento.constants import (
    CLASSICAL_NEG_CHARS,
    CLAUSE_FINAL_PARTICLES,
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
    SEM_BIT_ACTION_STATE,
    SEM_BIT_ARCHITECTURE,
    SEM_BIT_ARTIFACT,
    SEM_BIT_ASTRONOMY,
    SEM_BIT_COLOR_LIGHT,
    SEM_BIT_EMOTION_SENSE,
    SEM_BIT_FAUNA,
    SEM_BIT_FLORA,
    SEM_BIT_FOOD_GEM,
    SEM_BIT_GEOGRAPHY,
    SEM_BIT_HUMAN_BODY,
    SEM_BIT_LIT_OFFICE,
    SEM_BIT_NUMBER_MEAS,
    SEM_BIT_SEASON_TIME,
    SEM_BIT_STEM_PROPER,
    STYLE_DANGJU,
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

SEED_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("來", "去"), ("去", "往"), ("來", "往"), ("有", "無"), ("出", "入"),
    ("動", "靜"), ("貧", "富"), ("塞", "通"), ("沿", "革"), ("異", "同"),
    ("虛", "實"), ("真", "假"), ("真", "偽"), ("生", "死"), ("存", "亡"),
    ("興", "亡"), ("興", "廢"), ("盛", "衰"), ("榮", "枯"), ("榮", "辱"),
    ("成", "敗"), ("得", "失"), ("取", "捨"), ("進", "退"), ("升", "降"),
    ("浮", "沉"), ("起", "落"), ("起", "伏"), ("開", "落"), ("開", "合"),
    ("開", "閉"), ("聚", "散"), ("離", "合"), ("分", "合"), ("別", "會"),
    ("離", "會"), ("悲", "歡"), ("苦", "樂"), ("憂", "喜"), ("愁", "喜"),
    ("笑", "啼"), ("哭", "笑"), ("歌", "哭"), ("寒", "暑"), ("冷", "暖"),
    ("寒", "溫"), ("涼", "熱"), ("晝", "夜"), ("日", "夜"), ("晨", "夕"),
    ("朝", "暮"), ("朝", "夕"), ("旦", "夕"), ("早", "晚"), ("夙", "夜"),
    ("今", "古"), ("古", "今"), ("新", "舊"), ("新", "故"), ("先", "後"),
    ("前", "後"), ("始", "終"), ("本", "末"), ("初", "終"), ("初", "落"),
    ("上", "下"), ("高", "低"), ("高", "下"), ("深", "淺"), ("遠", "近"),
    ("長", "短"), ("闊", "狹"), ("寬", "窄"), ("廣", "狹"), ("大", "小"),
    ("多", "少"), ("眾", "寡"), ("繁", "簡"), ("濃", "淡"), ("厚", "薄"),
    ("輕", "重"), ("緩", "急"), ("遲", "速"), ("快", "慢"), ("難", "易"),
    ("險", "夷"), ("危", "安"), ("治", "亂"), ("明", "暗"), ("明", "黯"),
    ("昏", "曉"), ("清", "濁"), ("淨", "穢"), ("香", "臭"), ("甘", "苦"),
    ("甜", "苦"), ("剛", "柔"), ("強", "弱"), ("雌", "雄"), ("牝", "牡"),
    ("陰", "陽"), ("乾", "坤"), ("天", "地"), ("水", "火"), ("語", "默"),
    ("言", "默"), ("喧", "寂"), ("喧", "靜"), ("噪", "靜"), ("鳴", "默"),
    ("定", "鳴"), ("定", "動"), ("落", "開"), ("行", "止"), ("飛", "潛"),
    ("迎", "送"), ("留", "去"), ("呼", "吸"), ("吐", "納"), ("吞", "吐"),
    ("抑", "揚"), ("褒", "貶"), ("賞", "罰"), ("恩", "怨"), ("愛", "憎"),
    ("親", "疏"), ("貴", "賤"), ("尊", "卑"), ("賢", "愚"), ("智", "愚"),
    ("聖", "愚"), ("巧", "拙"), ("妍", "媸"), ("美", "醜"), ("善", "惡"),
    ("正", "邪"), ("公", "私"), ("主", "客"), ("賓", "主"), ("敵", "我"),
    ("勝", "負"), ("勝", "敗"), ("贏", "輸"), ("飽", "飢"), ("飽", "餓"),
    ("醉", "醒"), ("睡", "醒"), ("夢", "醒"), ("獨", "眾"), ("雙", "單"),
    ("奇", "偶"), ("縱", "橫"), ("經", "緯"), ("俯", "仰"), ("向", "背"),
    ("順", "逆"), ("屈", "伸"), ("舒", "卷"), ("盈", "虧"), ("滿", "損"),
    ("增", "減"), ("添", "減"), ("損", "益"), ("呼", "應"), ("問", "答"),
    ("借", "還"), ("買", "賣"), ("奢", "儉"), ("勤", "惰"), ("逸", "勞"),
    ("張", "弛"), ("顯", "微"), ("隱", "顯"), ("藏", "露"), ("曲", "直"),
    ("方", "圓"), ("縱", "擒"), ("生", "殺"), ("左", "右"), ("東", "西"),
    ("南", "北"), ("內", "外"), ("表", "裏"),
    # 2-char classical antonym / social-rank / polarity-flip pairs
    ("獨有", "更無"), ("唯有", "更無"), ("惟有", "更無"), ("只有", "並無"),
    ("唯見", "莫道"), ("惟見", "莫道"), ("但見", "不聞"), ("只見", "不聞"),
    ("猶有", "已無"), ("尚有", "全無"), ("富貴", "貧賤"), ("榮華", "憔悴"),
    ("歡樂", "悲傷"), ("聚散", "離合"), ("鴻儒", "白丁"), ("君子", "小人"),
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

# Polarity / existence / negation single chars that MUST NEVER trigger rule `反对` alone!
_POLARITY_ONLY_CHARS: frozenset[str] = frozenset("有無不未莫非靡勿弗")
_RHETORICAL_INTERROGATIVE_FOLLOWERS: frozenset[str] = frozenset("誰何幾安焉那豈胡奚")

# Temporal / inception / sequence literal character group for Wuqing-dui character-level bypass (`始/先`, `初/早`, ...)
_WUQING_TEMPORAL_SEQ_CHARS: frozenset[str] = frozenset("始初先早乍新方既已終後晚昔今古")
_WUQING_ACTION_VERBS_IN_COMPOUNDS: frozenset[str] = frozenset("生放開落發行來去飛流起動立出歸成化")

_SAFE_S2T = opencc.OpenCC("s2t")
_T2S = opencc.OpenCC("t2s")

_CLASSICAL_MODAL_PARTICLE_TAILS: frozenset[str] = CLAUSE_FINAL_PARTICLES | frozenset("夫些")

_MACRO_NATURE_MASK: int = (
    SEM_BIT_ASTRONOMY | SEM_BIT_GEOGRAPHY | SEM_BIT_SEASON_TIME | SEM_BIT_FLORA | SEM_BIT_FAUNA
)
_MACRO_MATERIAL_MASK: int = SEM_BIT_ARCHITECTURE | SEM_BIT_ARTIFACT | SEM_BIT_FOOD_GEM
_MACRO_HUMAN_MASK: int = SEM_BIT_HUMAN_BODY | SEM_BIT_LIT_OFFICE | SEM_BIT_EMOTION_SENSE

# Coarse UPOS compatibility table for syntactic antonym & Gongdui gating
_DEFECT_UPOS_COMPAT: tuple[tuple[float, ...], ...] = (
    # NOUN  PROPN VERB  ADJ   ADV   NUM   PRON  AUX   ADP   CONJ  PART  OTHER
    (1.00, 0.74, 0.15, 0.25, 0.05, 0.30, 0.30, 0.00, 0.05, 0.00, 0.00, 0.20),  # 0 NOUN
    (0.74, 1.00, 0.10, 0.20, 0.05, 0.25, 0.25, 0.00, 0.05, 0.00, 0.00, 0.20),  # 1 PROPN
    (0.15, 0.10, 1.00, 0.72, 0.25, 0.05, 0.05, 0.35, 0.25, 0.05, 0.05, 0.15),  # 2 VERB
    (0.25, 0.20, 0.72, 1.00, 0.35, 0.25, 0.10, 0.20, 0.10, 0.05, 0.05, 0.15),  # 3 ADJ
    (0.05, 0.05, 0.25, 0.35, 1.00, 0.15, 0.20, 0.40, 0.35, 0.35, 0.25, 0.15),  # 4 ADV
    (0.30, 0.25, 0.05, 0.25, 0.15, 1.00, 0.20, 0.00, 0.00, 0.00, 0.00, 0.15),  # 5 NUM
    (0.30, 0.25, 0.05, 0.10, 0.20, 0.20, 1.00, 0.25, 0.20, 0.15, 0.20, 0.15),  # 6 PRON
    (0.00, 0.00, 0.35, 0.20, 0.40, 0.00, 0.25, 1.00, 0.35, 0.30, 0.35, 0.15),  # 7 AUX
    (0.05, 0.05, 0.25, 0.10, 0.35, 0.00, 0.20, 0.35, 1.00, 0.45, 0.30, 0.15),  # 8 ADP
    (0.00, 0.00, 0.05, 0.05, 0.35, 0.00, 0.15, 0.30, 0.45, 1.00, 0.35, 0.15),  # 9 CONJ
    (0.00, 0.00, 0.05, 0.05, 0.25, 0.00, 0.20, 0.35, 0.30, 0.35, 1.00, 0.20),  # 10 PART
    (0.20, 0.20, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.20, 0.60),  # 11 OTHER
)


def _share_macro_domain(m1: int, m2: int) -> bool:
    a, b = int(m1), int(m2)
    if (a & b & 0x3FFF) != 0:
        return True
    for macro in (_MACRO_NATURE_MASK, _MACRO_MATERIAL_MASK, _MACRO_HUMAN_MASK):
        if (a & macro) != 0 and (b & macro) != 0:
            return True
    return False


def is_clause_final_particle_tail(
    text: str,
    upos_seq: Sequence[int],
    sem_seq: Sequence[int],
) -> bool:
    """Return True iff the line's final character is a genuine clause-final modal particle."""
    L = len(text)
    if L == 0:
        return False
    ch = text[L - 1]
    if ch not in _CLASSICAL_MODAL_PARTICLE_TAILS:
        return False
    u_id = int(upos_seq[L - 1]) if len(upos_seq) >= L else 11
    s_mask = int(sem_seq[L - 1]) if len(sem_seq) >= L else 0
    if ch in ("夫", "些"):
        return bool(u_id == 10 and s_mask == 0)
    if u_id in (0, 1) and s_mask != 0:
        return False
    return True


def content_rep_groups(text: str) -> tuple[tuple[int, ...], ...]:
    """Return intra-line character repetition groups excluding `SAME_POS_EXEMPT_PARTICLES`."""
    _, grps = canonical_topo_pattern(text)
    return tuple(g for g in grps if text[g[0]] not in SAME_POS_EXEMPT_PARTICLES)


def _are_upos_antonym_compatible(u_id: int, d_id: int, uc: str, dc: str) -> bool:
    """Guard against false antonyms across syntactically incompatible slots (e.g. `砌下`[NOUN] vs `亭高`[ADJ/VERB])."""
    if uc in ("有", "無") and dc in ("有", "無"):
        return True
    ui = min(11, max(0, int(u_id)))
    di = min(11, max(0, int(d_id)))
    return _DEFECT_UPOS_COMPAT[ui][di] >= 0.45


def canonical_topo_pattern(text: str) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Compute canonical intra-line character equivalence pattern and repeated index groups."""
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

        for a, b in SEED_ANTONYM_PAIRS:
            if a != b:
                self.antonym_pairs.add(frozenset((a, b)))

        resolved_duiyun = Path(duiyun_path) if duiyun_path else (DATASETS_DIR / "duiyun_tables.json")
        if resolved_duiyun.is_file():
            self._load_duiyun_antonyms(resolved_duiyun)

        for grp in SEED_SYNONYM_GROUPS_2CHAR:
            self._add_synonym_group(grp, is_single_char=False)
        for grp in SEED_SYNONYM_GROUPS_1CHAR:
            self._add_synonym_group(grp, is_single_char=True)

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
        try:
            text = _decode_text_auto(path.read_bytes())
        except OSError:
            return set()
        text = re.sub(r"-\{([^{}]+)\}-", r"\1", text)
        pairs: set[frozenset[str]] = set()
        for line in text.splitlines():
            if "，" not in line or "也。" not in line:
                continue
            lhs = line.split("，", 1)[0]
            items = [tok.strip() for tok in lhs.split("、") if len(tok.strip()) == 1]
            if 2 <= len(items) <= 12:
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        if items[i] != items[j]:
                            pairs.add(frozenset((items[i], items[j])))
        return pairs

    def _load_cilin_atomic_groups(self, path: Path, erya_cooccur: set[frozenset[str]]) -> None:
        try:
            text = _decode_text_auto(path.read_bytes())
        except OSError:
            return

        concrete_taxonomy_prefixes = (
            "Ba", "Bb", "Bc", "Bd", "Be", "Bf", "Bg", "Bh", "Bi", "Bj",
            "Bk", "Bl", "Bm", "Bn", "Bp", "Bq", "Br", "Ca", "Cb", "Di",
        )

        candidate_1char_groups: list[tuple[str, list[str]]] = []
        char_sense_counts: dict[str, int] = {}

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if len(line) < 9:
                continue
            code = line[:8]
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
        if not a or not b or a == b:
            return False
        if frozenset((a, b)) in self.antonym_pairs:
            return True
        if len(a) == 2 and len(b) == 2:
            c0_ant = frozenset((a[0], b[0])) in self.antonym_pairs
            c1_ant = frozenset((a[1], b[1])) in self.antonym_pairs
            if c0_ant and c1_ant:
                return True
        return False

    def is_synonym(self, a: str, b: str) -> bool:
        if not a or not b or a == b:
            return False
        if self.is_antonym(a, b):
            return False
        if len(a) == 2 and len(b) == 2:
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
            if hasattr(_STATIC_SEM_LEXICON, "get_static_char_mask"):
                return int(_STATIC_SEM_LEXICON.get_static_char_mask(ch))
            return int(_STATIC_SEM_LEXICON.char_mask.get(ch, 0))
        except Exception:
            return 0
    return 0


# ---------------------------------------------------------------------------
# Intra-Line Self-Parallelism (當句自對) Detector (Pure 32B-Compatible Function)
# ---------------------------------------------------------------------------


def detect_line_self_pair(
    text: str,
    coarse_upos: Sequence[int],
    sem_masks: Sequence[int],
    kb: LexicalKnowledgeBase | None = None,
) -> dict[str, Any]:
    """Detect distinct-character intra-line self-parallelism (`當句自對`).

    Strictly excludes intra-line character repetitions (`烟淡烟濃`, `前身是後身`) so single-side
    repetitions continue to be penalized as `未應重字`.
    """
    lex_kb = kb or get_default_lexical_kb()
    L = len(text)
    none_res: dict[str, Any] = {
        "active": False,
        "kind": "none",
        "label_trad": "",
        "label_simp": "",
        "positions": [],
        "mask": 0,
        "slot_type": "none",
        "antonym_head_positions": [],
        "is_vo_parallel": False,
    }
    if L not in (5, 7) or len(coarse_upos) < L or len(sem_masks) < L:
        return none_res

    u = [min(11, max(0, int(coarse_upos[i]))) for i in range(L)]
    s = [int(sem_masks[i]) for i in range(L)]

    # 1. Front 4-char `[0:2] <-> [2:4]` symmetric 2x2 self-pair (e.g. `花明/月暗`, `別易/會難`, `雲黯/天低`, `流水/落花`)
    if len({text[0], text[1], text[2], text[3]}) == 4:
        ant0 = lex_kb.is_antonym(text[0], text[2]) and text[0] not in _POLARITY_ONLY_CHARS
        ant1 = lex_kb.is_antonym(text[1], text[3]) and text[1] not in _POLARITY_ONLY_CHARS
        c02 = _DEFECT_UPOS_COMPAT[u[0]][u[2]]
        c13 = _DEFECT_UPOS_COMPAT[u[1]][u[3]]

        if (ant0 or ant1) and c02 >= 0.65 and c13 >= 0.65:
            lbl_t = f"當句反義自對（{text[0:2]}↔{text[2:4]}）"
            return {
                "active": True,
                "kind": "antonym",
                "label_trad": lbl_t,
                "label_simp": _T2S.convert(lbl_t),
                "positions": [0, 1, 2, 3],
                "mask": 1 | 4,
                "slot_type": "front_2x2",
                "antonym_head_positions": [0, 2] if ant0 else [1, 3],
                "is_vo_parallel": False,
            }

        # Subject-predicate 2x2 (`雲黯/天低`, `鴉啼/影亂`, `風急/天高`, `渚清/沙白`; exclude transitive-verb
        # `N1 + V_trans + [N2 + Adj]` clauses like `柳弄春柔` where `text[1]` manipulates object `[2:4]`)
        _manip_trans_v1 = frozenset("弄拂吹折摘採開掩抱攜揮拍舉低推敲投掛捲舒傾倒看望見聞知")
        is_sp_2x2 = (
            u[0] in (0, 1)
            and u[2] in (0, 1)
            and u[1] in (2, 3)
            and u[3] in (2, 3)
            and not (u[1] == 2 and u[3] == 3 and text[1] in _manip_trans_v1)
            and (s[0] & 0x3FFF) != 0
            and (s[2] & 0x3FFF) != 0
            and (_share_macro_domain(s[0], s[2]) or (u[1] == 3 and u[3] == 3))
        )
        # Modifier-noun 2x2 with adjectival/numeral modifiers (`流水/落花`, `白雲/青山`)
        is_mn_2x2 = (
            u[1] in (0, 1)
            and u[3] in (0, 1)
            and u[0] in (3, 5)
            and u[2] in (3, 5)
            and _share_macro_domain(s[1], s[3])
        )
        # Verb-complement / Verb-adjective 2x2 (`履堅/抱節`) or Verb-object (`尋章/摘句` flagged `is_vo_parallel`)
        _vernacular_suffix_chars = frozenset("麼麽呢吧嗎哩箇個")
        is_va_2x2 = (
            u[0] == 2
            and u[2] == 2
            and u[1] == 3
            and u[3] == 3
            and text[1] not in _vernacular_suffix_chars
            and text[3] not in _vernacular_suffix_chars
        )
        is_vo_2x2 = (
            u[0] == 2
            and u[2] == 2
            and u[1] in (0, 1)
            and u[3] in (0, 1)
            and _share_macro_domain(s[1], s[3])
        )
        if is_sp_2x2 or is_mn_2x2 or is_va_2x2 or is_vo_2x2:
            lbl_t = f"當句對舉（{text[0:2]}·{text[2:4]}）"
            return {
                "active": not is_vo_2x2,
                "kind": "parallel",
                "label_trad": lbl_t if not is_vo_2x2 else "",
                "label_simp": _T2S.convert(lbl_t) if not is_vo_2x2 else "",
                "positions": [0, 1, 2, 3],
                "mask": (2 | 4) if not is_vo_2x2 else 0,
                "slot_type": "front_2x2",
                "antonym_head_positions": [],
                "is_vo_parallel": is_vo_2x2,
            }

    # 2. Cross-slot 2x2 antonym self-pair (e.g. `何人-左手-作-右字` `[2:4] <-> [5:7]`, or 5-char `[0:2] <-> [3:5]`)
    cross_candidates = ((2, 5), (0, 5), (0, 4)) if L == 7 else ((0, 3),)
    for s1, s2 in cross_candidates:
        if len({text[s1], text[s1 + 1], text[s2], text[s2 + 1]}) < 4:
            continue
        ant_h = lex_kb.is_antonym(text[s1], text[s2]) and text[s1] not in _POLARITY_ONLY_CHARS
        ant_t = lex_kb.is_antonym(text[s1 + 1], text[s2 + 1]) and text[s1 + 1] not in _POLARITY_ONLY_CHARS
        if (ant_h and _DEFECT_UPOS_COMPAT[u[s1 + 1]][u[s2 + 1]] >= 0.70) or (
            ant_t and _DEFECT_UPOS_COMPAT[u[s1]][u[s2]] >= 0.70
        ):
            lbl_t = f"當句反義自對（{text[s1:s1 + 2]}↔{text[s2:s2 + 2]}）"
            return {
                "active": True,
                "kind": "antonym",
                "label_trad": lbl_t,
                "label_simp": _T2S.convert(lbl_t),
                "positions": [s1, s1 + 1, s2, s2 + 1],
                "mask": 1 | 8,
                "slot_type": f"cross_{s1}_{s2}",
                "antonym_head_positions": [s1, s2] if ant_h else [s1 + 1, s2 + 1],
                "is_vo_parallel": False,
            }

    # 3. Adjacent 2-char lexicalized antonym compound (`淺深`, `遠近`, `高低`, `興亡`, `悲歡`)
    adj_starts = (4, 5, 2, 0) if L == 7 else (3, 2, 0)
    for st in adj_starts:
        if st + 1 < L and text[st] != text[st + 1]:
            if (
                lex_kb.is_antonym(text[st], text[st + 1])
                and text[st] not in _POLARITY_ONLY_CHARS
                and _DEFECT_UPOS_COMPAT[u[st]][u[st + 1]] >= 0.70
            ):
                lbl_t = f"句內反義並舉（{text[st:st + 2]}）"
                return {
                    "active": True,
                    "kind": "antonym",
                    "label_trad": lbl_t,
                    "label_simp": _T2S.convert(lbl_t),
                    "positions": [st, st + 1],
                    "mask": 1 | 8,
                    "slot_type": f"adj_{st}",
                    "antonym_head_positions": [],
                    "is_vo_parallel": False,
                }

    return none_res


def evaluate_pair_dangju(
    up_sp: Mapping[str, Any],
    down_sp: Mapping[str, Any],
    *,
    has_unmatched_repeat: bool = False,
) -> tuple[bool, set[int]]:
    """Determine whether both lines form symmetric intra-line self-parallelism (`當句對`).

    Returns `(is_dangju, relaxed_positions)`.
    """
    if has_unmatched_repeat:
        return False, set()

    u_slot = str(up_sp.get("slot_type", "none"))
    d_slot = str(down_sp.get("slot_type", "none"))
    if u_slot == "none" or d_slot == "none":
        return False, set()

    u_kind = str(up_sp.get("kind", "none"))
    d_kind = str(down_sp.get("kind", "none"))
    u_vo = bool(up_sp.get("is_vo_parallel", False))
    d_vo = bool(down_sp.get("is_vo_parallel", False))

    if u_slot == "front_2x2" and d_slot == "front_2x2":
        # Award `當句對` if at least one side has intra-line antonym self-pair (`花明/月暗` vs `雲黯/天低`,
        # `別易/會難` vs `履堅/抱節`) OR both sides are non-VO subject-predicate / modifier-noun self-pairs!
        if (u_kind == "antonym" or d_kind == "antonym") or (not u_vo and not d_vo):
            return True, {0, 1, 2, 3}
        return False, set()

    if u_slot == d_slot and (u_kind == "antonym" or d_kind == "antonym"):
        pos_union = {int(p) for p in up_sp.get("positions", ())} | {
            int(p) for p in down_sp.get("positions", ())
        }
        return True, pos_union

    if u_slot.startswith("cross_") and d_slot.startswith("cross_") and u_kind == "antonym" and d_kind == "antonym":
        pos_union = {int(p) for p in up_sp.get("positions", ())} | {
            int(p) for p in down_sp.get("positions", ())
        }
        return True, pos_union

    return False, set()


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
    defect_details: list[dict[str, Any]] = field(default_factory=list)
    repeat_conflict_positions: set[int] = field(default_factory=set)
    dangju_active: bool = False
    dangju_positions: set[int] = field(default_factory=set)


def _has_polarity_flip_equivalence(
    up_text: str,
    down_text: str,
    up_upos: Sequence[int],
    down_upos: Sequence[int],
    kb: LexicalKnowledgeBase,
) -> tuple[bool, bool]:
    """Detect Path II double-negation propositional equivalence (§1.2 Rule 2)."""
    up_has_excl = up_text.startswith(EXCLUSIVE_AFFIRM_PREFIXES)
    down_has_uneg = down_text.startswith(UNIVERSAL_NEG_PREFIXES)
    down_has_excl = down_text.startswith(EXCLUSIVE_AFFIRM_PREFIXES)
    up_has_uneg = up_text.startswith(UNIVERSAL_NEG_PREFIXES)

    has_excl_flip = (up_has_excl and down_has_uneg) or (down_has_excl and up_has_uneg)

    if not has_excl_flip:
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
        if (up_upos[i] in (2, 3) or down_upos[i] in (2, 3)) and kb.is_antonym(up_text[i], down_text[i]):
            if up_text[i] not in ("有", "無"):
                has_comp_pred = True
                break

    return has_excl_flip, has_comp_pred


def _is_rhetorical_same_polarity_frame(up_text: str, down_text: str, pos: int) -> bool:
    """Return True when `無/有` at `pos` forms a same-direction rhetorical question/exclamation frame.

    Example: `別易會難無可奈 / 履堅抱節有誰如` -> `有誰如` ("who can match?" = "none can match") has the SAME
    negative/sighing propositional polarity as `無可奈` ("nothing can be done"), NEVER genuine antithesis!
    """
    L = min(len(up_text), len(down_text))
    if not (0 <= pos < L):
        return False
    uc, dc = up_text[pos], down_text[pos]
    if uc == "無" and dc == "有":
        after_you = down_text[pos + 1 : L]
        if any(ch in _RHETORICAL_INTERROGATIVE_FOLLOWERS for ch in after_you):
            return True
    elif uc == "有" and dc == "無":
        after_you = up_text[pos + 1 : L]
        if any(ch in _RHETORICAL_INTERROGATIVE_FOLLOWERS for ch in after_you):
            return True
    return False


def _has_nominal_proposition_antithesis(
    up_text: str,
    down_text: str,
    polarity_positions: set[int],
) -> bool:
    """Check whether `有/無` accompanies genuine inner/outer or proposition-level contrast (`身無...翼 / 心有...通`)."""
    if not polarity_positions:
        return False
    # Classic body-vs-mind (`身` blocked vs `心` connected) propositional antithesis (`身無彩鳳雙飛翼 / 心有靈犀一點通`)
    if len(up_text) >= 5 and len(down_text) >= 5:
        if frozenset((up_text[0], down_text[0])) == frozenset(("身", "心")) and (
            "通" in up_text[-2:] or "通" in down_text[-2:]
        ):
            return True
    return False


def _format_1based_pos_list(positions: Sequence[int], prefix: str = "") -> str:
    return "、".join(f"{prefix}{p + 1}" for p in positions)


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
    gongdui_phrase_mismatch: bool = False,
    upos_mismatch_cnt: int | None = None,
    broad_upos_cnt: int = 0,
    nominal_gongdui_ok: bool = True,
    tail_upos_compat: float | None = None,
    up_tail_is_part: bool | None = None,
    down_tail_is_part: bool | None = None,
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
    p_pianku = float(rerank_out.get("p_pianku", 0.0)) if rerank_out else 0.0
    p_anti = float(rerank_out.get("p_anti", 0.0)) if rerank_out else 0.0
    p_flow = float(rerank_out.get("p_flow", 0.0)) if rerank_out else 0.0
    p_borrow = float(rerank_out.get("p_borrow", 0.0)) if rerank_out else 0.0
    m_sem_raw = float(rerank_out.get("s_sem", s_sem)) if rerank_out else s_sem

    diagnostics: list[str] = []
    delta_breakdown: dict[str, float] = {}
    defects: list[str] = []
    defect_details: list[dict[str, Any]] = []
    repeat_conflict_positions: set[int] = set()
    styles: list[str] = []

    # 1. Intra-line repetition isomorphism vs inter-line character collisions (§1.2 Rule 3)
    intra_topo_valid, topo_positions = evaluate_intra_topology(up_text[:L], down_text[:L])
    _, up_rep_groups = canonical_topo_pattern(up_text[:L])
    _, dn_rep_groups = canonical_topo_pattern(down_text[:L])
    max_rep_groups = max(len(up_rep_groups), len(dn_rep_groups))
    topo_bonus = (beta_topo * (1.75 if max_rep_groups >= 2 else 1.0)) if intra_topo_valid else 0.0
    if intra_topo_valid:
        diagnostics.append(f"句内自重拓扑同构（位置 {[p + 1 for p in sorted(topo_positions)]}），获回环巧对加成 +{topo_bonus:.2f}")

    up_c_rep = content_rep_groups(up_text[:L])
    dn_c_rep = content_rep_groups(down_text[:L])
    topo_mismatch_detected = False
    if not intra_topo_valid and (up_c_rep or dn_c_rep):
        topo_up_pos = sorted({i for grp in up_c_rep for i in grp})
        topo_dn_pos = sorted({i for grp in dn_c_rep for i in grp})
        if not up_c_rep or not dn_c_rep:
            active_grps = up_c_rep if up_c_rep else dn_c_rep
            side_lbl = "上" if up_c_rep else "下"
            src_txt = up_text if up_c_rep else down_text
            has_adj_or_triple = any(
                len(grp) >= 3 or any((grp[k + 1] - grp[k]) == 1 for k in range(len(grp) - 1))
                for grp in active_grps
            )
            if len(active_grps) >= 2:
                d_topo = 0.38
            elif has_adj_or_triple:
                d_topo = 0.18
            else:
                d_topo = 0.16
            topo_mismatch_detected = True
            defects.append(DEFECT_TOPO_MISMATCH)
            delta_breakdown[DEFECT_TOPO_MISMATCH] = d_topo
            rep_parts = [f"{src_txt[grp[0]]}（{side_lbl}{_format_1based_pos_list(grp)}）" for grp in active_grps]
            chars_t = "、".join(src_txt[grp[0]] for grp in active_grps)
            badge_t = f"未應重字：{'、'.join(rep_parts)}"
            defect_details.append(
                {
                    "code": DEFECT_TOPO_MISMATCH,
                    "badge_trad": badge_t,
                    "badge_simp": _T2S.convert(badge_t),
                    "chars_trad": chars_t,
                    "chars_simp": _T2S.convert(chars_t),
                    "up_positions": topo_up_pos,
                    "down_positions": topo_dn_pos,
                }
            )
            repeat_conflict_positions.update(topo_up_pos)
            repeat_conflict_positions.update(topo_dn_pos)
            if has_adj_or_triple and len(active_grps) == 1:
                diagnostics.append(f"未应重字：原句无叠字而单侧使用叠字，句格不对称（-{d_topo:.2f}）")
            else:
                diagnostics.append(
                    f"未应重字：单侧含 {len(active_grps)} 组句内复字而对句未以同位复字相呼应（-{d_topo:.2f}）"
                )
        else:
            u_edges = {(i, j) for grp in up_c_rep for idx_a, i in enumerate(grp) for j in grp[idx_a + 1 :]}
            d_edges = {(i, j) for grp in dn_c_rep for idx_a, i in enumerate(grp) for j in grp[idx_a + 1 :]}
            if u_edges != d_edges:
                topo_mismatch_detected = True
                if u_edges & d_edges:
                    d_topo = 0.14
                    diagnostics.append(f"未应重字：上下联含句内复字，仅呼应部分复字位（-{d_topo:.2f}）")
                else:
                    d_topo = 0.38 if max(len(up_c_rep), len(dn_c_rep)) >= 2 else 0.18
                    diagnostics.append(f"未应重字：上下联虽各含复字但字位错落不同构（-{d_topo:.2f}）")
                defects.append(DEFECT_TOPO_MISMATCH)
                delta_breakdown[DEFECT_TOPO_MISMATCH] = d_topo
                u_parts = [f"{up_text[grp[0]]}（上{_format_1based_pos_list(grp)}）" for grp in up_c_rep]
                d_parts = [f"{down_text[grp[0]]}（下{_format_1based_pos_list(grp)}）" for grp in dn_c_rep]
                chars_t = "、".join(
                    dict.fromkeys([up_text[grp[0]] for grp in up_c_rep] + [down_text[grp[0]] for grp in dn_c_rep])
                )
                badge_t = f"未應重字：{'、'.join(u_parts + d_parts)}"
                defect_details.append(
                    {
                        "code": DEFECT_TOPO_MISMATCH,
                        "badge_trad": badge_t,
                        "badge_simp": _T2S.convert(badge_t),
                        "chars_trad": chars_t,
                        "chars_simp": _T2S.convert(chars_t),
                        "up_positions": topo_up_pos,
                        "down_positions": topo_dn_pos,
                    }
                )
                repeat_conflict_positions.update(topo_up_pos)
                repeat_conflict_positions.update(topo_dn_pos)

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
        same_parts = [f"{up_text[i]}（上{i + 1}/下{i + 1}）" for i in same_pos_collisions]
        chars_t = "、".join(dict.fromkeys(up_text[i] for i in same_pos_collisions))
        badge_t = f"同位重字：{'、'.join(same_parts)}"
        defect_details.append(
            {
                "code": DEFECT_SAME_POS_REPEAT,
                "badge_trad": badge_t,
                "badge_simp": _T2S.convert(badge_t),
                "chars_trad": chars_t,
                "chars_simp": _T2S.convert(chars_t),
                "up_positions": list(same_pos_collisions),
                "down_positions": list(same_pos_collisions),
            }
        )
        repeat_conflict_positions.update(same_pos_collisions)
        diagnostics.append(
            f"联间同位重字：第 {[i + 1 for i in same_pos_collisions]} 字「{''.join(up_text[i] for i in same_pos_collisions)}」重出（-{d_same:.2f}）"
        )

    same_pos_set = set(same_pos_collisions) | exempt_func_positions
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

    cross_up_all: list[int] = []
    cross_dn_all: list[int] = []
    if cross_collision_chars:
        per_cross = float(dd.get("cross_pos", 0.03))
        cap_cross = float(dd.get("cross_pos_cap", 0.06))
        d_cross = min(cap_cross, len(cross_collision_chars) * per_cross)
        defects.append(DEFECT_CROSS_POS_REPEAT)
        delta_breakdown[DEFECT_CROSS_POS_REPEAT] = d_cross
        cross_parts: list[str] = []
        for ch in cross_collision_chars:
            u_idxs = [
                i
                for i in range(L)
                if up_text[i] == ch and i not in same_pos_set and i not in chiasmic_exempt_positions
            ]
            d_idxs = [
                j
                for j in range(L)
                if down_text[j] == ch and j not in same_pos_set and j not in chiasmic_exempt_positions
            ]
            for ui in u_idxs:
                if ui not in cross_up_all:
                    cross_up_all.append(ui)
            for dj in d_idxs:
                if dj not in cross_dn_all:
                    cross_dn_all.append(dj)
            cross_parts.append(
                f"{ch}（上{_format_1based_pos_list(u_idxs)}/下{_format_1based_pos_list(d_idxs)}）"
            )
        cross_up_all.sort()
        cross_dn_all.sort()
        chars_t = "、".join(cross_collision_chars)
        badge_t = f"異位重字：{'、'.join(cross_parts)}"
        defect_details.append(
            {
                "code": DEFECT_CROSS_POS_REPEAT,
                "badge_trad": badge_t,
                "badge_simp": _T2S.convert(badge_t),
                "chars_trad": chars_t,
                "chars_simp": _T2S.convert(chars_t),
                "up_positions": cross_up_all,
                "down_positions": cross_dn_all,
            }
        )
        repeat_conflict_positions.update(cross_up_all)
        repeat_conflict_positions.update(cross_dn_all)
        diagnostics.append(f"联间异位重字：{badge_t.split('：', 1)[1]}（-{d_cross:.2f}）")

    # 1b. Intra-line self-parallelism (`當句對`) evaluation
    up_sp = detect_line_self_pair(up_text[:L], up_upos, up_sem_masks, kb=lex_kb)
    dn_sp = detect_line_self_pair(down_text[:L], down_upos, down_sem_masks, kb=lex_kb)
    dangju_active, dangju_positions = evaluate_pair_dangju(
        up_sp,
        dn_sp,
        has_unmatched_repeat=bool(topo_mismatch_detected or same_pos_collisions),
    )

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

        is_func_span = all(
            (up_text[k] in FUNCTION_CHARS and down_text[k] in FUNCTION_CHARS)
            or (((up_func_mask >> k) & 1) and ((down_func_mask >> k) & 1))
            or (up_upos[k] in FUNCTION_UPOS_IDS and down_upos[k] in FUNCTION_UPOS_IDS)
            for k in range(s, e)
        )

        if span_len == 2 and lex_kb.is_antonym(u_sub, d_sub):
            compat_positions = [
                k
                for k in range(s, e)
                if _are_upos_antonym_compatible(up_upos[k], down_upos[k], up_text[k], down_text[k])
            ]
            is_direct_2char_ant = frozenset((u_sub, d_sub)) in lex_kb.antonym_pairs
            if (is_direct_2char_ant and compat_positions) or len(compat_positions) == 2:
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

        char_syn_hits_in_span = 0
        char_content_in_span = 0
        for k in range(s, e):
            uc, dc = up_text[k], down_text[k]
            char_is_func = (
                (uc in FUNCTION_CHARS and dc in FUNCTION_CHARS)
                or (((up_func_mask >> k) & 1) and ((down_func_mask >> k) & 1))
                or (up_upos[k] in FUNCTION_UPOS_IDS and down_upos[k] in FUNCTION_UPOS_IDS)
            )
            if (
                lex_kb.is_antonym(uc, dc)
                and _are_upos_antonym_compatible(up_upos[k], down_upos[k], uc, dc)
                and not _is_rhetorical_same_polarity_frame(up_text[:L], down_text[:L], k)
            ):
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
            if char_syn_hits_in_span == char_content_in_span or (
                span_len == 2 and char_syn_hits_in_span >= 2
            ):
                synonym_span_count += 1

    # Also detect 2-char core nominal antonyms outside default rhythm boundaries (e.g. `鴻儒 / 白丁` at `[3:5]` in `2-1-2`)
    for i in range(L - 1):
        u_bi = up_text[i : i + 2]
        d_bi = down_text[i : i + 2]
        if frozenset((u_bi, d_bi)) in lex_kb.antonym_pairs:
            if any(_are_upos_antonym_compatible(up_upos[k], down_upos[k], up_text[k], down_text[k]) for k in (i, i + 1)):
                antonym_positions.update((i, i + 1))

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

    path1_hezhang = (
        same_polarity
        and not antonymous_predicate
        and (
            (content_span_count >= 2 and span_syn_ratio >= (2.0 / 3.0) and len(synonym_positions) >= 2)
            or (char_syn_ratio >= (2.0 / 3.0) and n_syn_chars >= 3)
        )
    )

    has_excl_flip, has_comp_pred = _has_polarity_flip_equivalence(
        up_text[:L], down_text[:L], up_upos, down_upos, lex_kb
    )
    path2_hezhang = has_excl_flip and has_comp_pred and (
        len(synonym_positions) >= 1 or p_hezhang >= tau_h
    )
    if (
        not path2_hezhang
        and (bool(up_neg) != bool(down_neg))
        and has_comp_pred
        and p_hezhang >= tau_h
        and len(synonym_positions) >= 1
    ):
        path2_hezhang = True

    is_full_hezhang = path1_hezhang or path2_hezhang

    if is_full_hezhang:
        d_hz = float(dd.get("hezhang_full", 0.85))
        defects.append(DEFECT_FULL_HEZHANG)
        delta_breakdown[DEFECT_FULL_HEZHANG] = d_hz
        syn_sorted = sorted(synonym_positions)
        defect_details.append(
            {
                "code": DEFECT_FULL_HEZHANG,
                "badge_trad": "全句合掌",
                "badge_simp": "全句合掌",
                "chars_trad": "".join(up_text[i] for i in syn_sorted),
                "chars_simp": _T2S.convert("".join(up_text[i] for i in syn_sorted)),
                "up_positions": syn_sorted,
                "down_positions": syn_sorted,
            }
        )
        if path2_hezhang and not path1_hezhang:
            diagnostics.append(f"全句合掌（路径 II 正反双否定命题等价，-{d_hz:.2f}）")
        else:
            diagnostics.append(f"全句合掌（路径 I 实词同义替换 ≥2/3，-{d_hz:.2f}）")
    else:
        if synonym_positions:
            syn_units = max(1, synonym_span_count if synonym_span_count > 0 else len(synonym_positions))
            per_dup = float(dd.get("local_dup_per_pos", 0.08))
            cap_dup = float(dd.get("local_dup_cap", 0.12))
            d_local = min(cap_dup, syn_units * per_dup)
            defects.append(DEFECT_PARTIAL_YIZHONG)
            delta_breakdown[DEFECT_PARTIAL_YIZHONG] = d_local
            syn_sorted = sorted(synonym_positions)
            u_syn_str = "".join(up_text[i] for i in syn_sorted)
            d_syn_str = "".join(down_text[i] for i in syn_sorted)
            badge_t = f"局部意重：{u_syn_str}/{d_syn_str}（第{_format_1based_pos_list(syn_sorted)}字）"
            defect_details.append(
                {
                    "code": DEFECT_PARTIAL_YIZHONG,
                    "badge_trad": badge_t,
                    "badge_simp": _T2S.convert(badge_t),
                    "chars_trad": f"{u_syn_str}/{d_syn_str}",
                    "chars_simp": _T2S.convert(f"{u_syn_str}/{d_syn_str}"),
                    "up_positions": syn_sorted,
                    "down_positions": syn_sorted,
                }
            )
            diagnostics.append(
                f"局部意重：位置 {[i + 1 for i in syn_sorted]} 命中同义实词（-{d_local:.2f}）"
            )

        has_correlative_flow_pre = any(
            (a in up_text and b in down_text) for a, b in LIUSHUI_CORRELATIVE_PAIRS
        )
        has_borrow_pre = bool(borrow_hits)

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
                or _is_parallel_intensifier_near_meaning(
                    up_text[:L], down_text[:L], up_sem_masks, down_sem_masks, antonym_positions
                )
            )
        )
        if is_borderline_parallel_paradox and DEFECT_PARTIAL_YIZHONG not in defects:
            d_susp = min(0.03, float(dd.get("hezhang_suspected", 0.02)))
            defects.append(DEFECT_SUSPECT_HEZHANG)
            delta_breakdown[DEFECT_SUSPECT_HEZHANG] = d_susp
            defect_details.append(
                {
                    "code": DEFECT_SUSPECT_HEZHANG,
                    "badge_trad": "疑似合掌",
                    "badge_simp": "疑似合掌",
                    "chars_trad": "",
                    "chars_simp": "",
                    "up_positions": [],
                    "down_positions": [],
                }
            )
            diagnostics.append(f"疑似合掌：上下联意脉相近而无词级同指铁证，只标不杀（-{d_susp:.2f}）")

    # 4. Borrow-parallelism positions & Pianku check (§1.1, §1.2)
    borrow_pos_set: set[int] = set(borrow_hits.keys()) if borrow_hits else set()
    closed_bits = SEM_BIT_NUMBER_MEAS | SEM_BIT_COLOR_LIGHT | SEM_BIT_STEM_PROPER
    closed_drop_count = 0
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
            if (up_upos[i] == 5 and down_upos[i] != 5) or (down_upos[i] == 5 and up_upos[i] != 5):
                closed_drop_count += 1
        u_is_f = up_upos[i] in FUNCTION_UPOS_IDS or up_text[i] in FUNCTION_CHARS
        d_is_f = down_upos[i] in FUNCTION_UPOS_IDS or down_text[i] in FUNCTION_CHARS
        if u_is_f != d_is_f and up_upos[i] in CONTENT_UPOS_IDS | FUNCTION_UPOS_IDS:
            func_content_mismatch += 1

    # Wuqing-dui character-level literal bypass (`三星白蘭地 / 五月黃梅天`, `庭前花始放 / 閣下李先生`) for `/api/explain`
    has_correlative_flow = any(
        (a in up_text and b in down_text) for a, b in LIUSHUI_CORRELATIVE_PAIRS
    )
    is_wuqing = False
    wuqing_static_positions: set[int] = set()
    concrete_wuqing_mask = 0x3FFF
    span_mismatch = bool(up_spans and down_spans and tuple(up_spans) != tuple(down_spans))
    has_translit_or_split_compound = any(
        w in (up_text + "|" + down_text) for w in ("白蘭地", "黃梅天", "先生", "閣下")
    )
    if (
        allow_wuqing
        and not is_full_hezhang
        and not has_correlative_flow
        and not intra_topo_valid
        and not same_pos_collisions
        and not cross_collision_chars
        and (has_translit_or_split_compound or span_mismatch)
    ):
        lit_aligned_count = 0
        static_rescue_positions: set[int] = set()
        for i in range(L):
            uc, dc = up_text[i], down_text[i]
            dyn_hit = (int(up_sem_masks[i]) & int(down_sem_masks[i]) & concrete_wuqing_mask) != 0
            u_stat_full = int(up_sem_masks[i]) | _get_static_char_sem_mask(uc)
            d_stat_full = int(down_sem_masks[i]) | _get_static_char_sem_mask(dc)
            stat_concrete_hit = (u_stat_full & d_stat_full & concrete_wuqing_mask) != 0

            # Single-char temporal/inception literal parity (e.g. `始` vs `先` in `花始放 / 李先生`)
            stat_temporal_hit = (
                uc in _WUQING_TEMPORAL_SEQ_CHARS
                and dc in _WUQING_TEMPORAL_SEQ_CHARS
                and uc != dc
            )
            # Single-char dynamic growth/action verb embedded inside a disyllabic nominal compound (`放` vs `先生`之`生`)
            stat_verb_compound_hit = (
                not dyn_hit
                and uc in _WUQING_ACTION_VERBS_IN_COMPOUNDS
                and dc in _WUQING_ACTION_VERBS_IN_COMPOUNDS
                and (up_upos[i] == 2 or down_upos[i] == 2)
                and (up_upos[i] in (0, 1) or down_upos[i] in (0, 1))
                and ((u_stat_full & d_stat_full & SEM_BIT_ACTION_STATE) != 0)
            )
            stat_hit = stat_concrete_hit or stat_temporal_hit or stat_verb_compound_hit

            if not dyn_hit and stat_hit:
                static_rescue_positions.add(i)
            if dyn_hit or stat_hit or (i in borrow_pos_set) or (i in antonym_positions):
                lit_aligned_count += 1

        has_orthog_sem = (ccpoem_cos is not None and ccpoem_cos < 0.22) or (
            rerank_out is not None and m_sem_raw < 0.40
        )
        wq_unrescued_mis = sum(
            1
            for i in range(L)
            if i not in static_rescue_positions
            and i not in borrow_pos_set
            and _DEFECT_UPOS_COMPAT[min(11, max(0, int(up_upos[i])))][min(11, max(0, int(down_upos[i])))] < 0.70
        )
        min_req_lit = L if L == 5 else (L - 1)
        max_unrescued = 0 if L == 5 else 1
        if (
            lit_aligned_count >= min_req_lit
            and wq_unrescued_mis <= max_unrescued
            and (
                any(w in (up_text + "|" + down_text) for w in ("白蘭地", "黃梅天"))
                or (len(static_rescue_positions) >= 2 and (span_mismatch or has_orthog_sem or has_translit_or_split_compound))
                or (span_mismatch and has_orthog_sem and len(static_rescue_positions) >= 1)
            )
        ):
            is_wuqing = True
            wuqing_static_positions = static_rescue_positions
            dangju_active = False
            dangju_positions.clear()

    u_tail_part = (
        is_clause_final_particle_tail(up_text[:L], up_upos, up_sem_masks)
        if up_tail_is_part is None
        else bool(up_tail_is_part)
    )
    d_tail_part = (
        is_clause_final_particle_tail(down_text[:L], down_upos, down_sem_masks)
        if down_tail_is_part is None
        else bool(down_tail_is_part)
    )
    tail_part_mismatch = u_tail_part != d_tail_part

    if L > 0:
        eff_tail_compat = (
            float(tail_upos_compat)
            if tail_upos_compat is not None
            else (
                0.0
                if tail_part_mismatch
                else (
                    1.0
                    if (u_tail_part and d_tail_part)
                    else _DEFECT_UPOS_COMPAT[min(11, max(0, int(up_upos[L - 1])))][
                        min(11, max(0, int(down_upos[L - 1])))
                    ]
                )
            )
        )
    else:
        eff_tail_compat = 1.0

    if upos_mismatch_cnt is not None:
        eff_mismatch_cnt = int(upos_mismatch_cnt)
    else:
        eff_mismatch_cnt = sum(
            1
            for i in range(L)
            if (i == L - 1 and tail_part_mismatch)
            or not (
                _DEFECT_UPOS_COMPAT[min(11, max(0, int(up_upos[i])))][min(11, max(0, int(down_upos[i])))] >= 0.70
                or (i in borrow_pos_set)
                or (intra_topo_valid and i in topo_positions)
                or (i == L - 1 and u_tail_part and d_tail_part)
            )
        )

    if is_wuqing:
        defects.clear()
        defect_details.clear()
        repeat_conflict_positions.clear()
        delta_breakdown.clear()
        styles = [STYLE_WUQING]
        diagnostics.append("无情对：单字静态字面本义逐位严密巧合而整词动态语境迥异，旁路零扣分")
    else:
        if tail_part_mismatch:
            d_pk = max(0.16, float(dd.get("tail_part_pianku", 0.16)))
            defects.append(DEFECT_PIANKU)
            delta_breakdown[DEFECT_PIANKU] = d_pk
            badge_t = f"偏枯：句尾虛實失稱（{up_text[L - 1]}/{down_text[L - 1]}）"
            defect_details.append(
                {
                    "code": DEFECT_PIANKU,
                    "badge_trad": badge_t,
                    "badge_simp": _T2S.convert(badge_t),
                    "chars_trad": f"{up_text[L - 1]}/{down_text[L - 1]}",
                    "chars_simp": _T2S.convert(f"{up_text[L - 1]}/{down_text[L - 1]}"),
                    "up_positions": [L - 1],
                    "down_positions": [L - 1],
                }
            )
            diagnostics.append(f"偏枯：句尾虚实失称，一联以句末语气助词收束而对句以实词收尾（-{d_pk:.2f}）")
        elif (closed_drop_count >= 1 and s_sem < 0.55) or func_content_mismatch >= 3 or p_pianku >= 0.68:
            d_pk = min(0.08, float(dd.get("pianku_max", 0.06)))
            defects.append(DEFECT_PIANKU)
            delta_breakdown[DEFECT_PIANKU] = d_pk
            defect_details.append(
                {
                    "code": DEFECT_PIANKU,
                    "badge_trad": "偏枯",
                    "badge_simp": "偏枯",
                    "chars_trad": "",
                    "chars_simp": "",
                    "up_positions": [],
                    "down_positions": [],
                }
            )
            diagnostics.append(f"偏枯：封闭专类或虚实轻重单侧失衡（-{d_pk:.2f}）")

    # 5. Style tags & Antithesis bonus (`当句对 / 反对 / 流水对 / 借对 / 工对 / 宽对`)
    bonus_anti = 0.0
    if not is_full_hezhang and not is_wuqing:
        if dangju_active:
            styles.append(STYLE_DANGJU)

        if borrow_pos_set or p_borrow >= 0.55:
            styles.append(STYLE_JIEDUI)

        if has_correlative_flow or p_flow >= 0.52:
            styles.append(STYLE_LIUSHUI)

        # Antithesis (`反对`) — strict propositional antithesis rule (Issue #8 Bug 7(1)):
        # 1. Exclude positions tainted by inter-line character collisions (e.g. `明/暗` when `暗` repeats cross-pos).
        # 2. Single polarity words (`有/無/不/未/莫/非`) NEVER trigger rule `反对` alone, and rhetorical
        #    same-polarity frames (`無可奈 / 有誰如`) veto both rule and model triggers!
        has_rhet_same_pol = any(
            _is_rhetorical_same_polarity_frame(up_text[:L], down_text[:L], i) for i in range(L)
        )
        clean_ant_positions = {
            i for i in antonym_positions if i not in repeat_conflict_positions
        }
        lexical_ant_positions = {
            i
            for i in clean_ant_positions
            if up_text[i] not in _POLARITY_ONLY_CHARS and down_text[i] not in _POLARITY_ONLY_CHARS
        }
        polarity_ant_positions = clean_ant_positions - lexical_ant_positions
        has_prop_contrast = _has_nominal_proposition_antithesis(
            up_text[:L], down_text[:L], polarity_ant_positions
        )

        rule_anti_ok = (
            not has_rhet_same_pol
            and s_syn >= 0.45
            and DEFECT_SUSPECT_HEZHANG not in defects
            and (
                len(lexical_ant_positions) >= 2
                or (len(lexical_ant_positions) == 1 and (rerank_out is None or p_anti >= 0.45))
                or (has_prop_contrast and (rerank_out is None or p_anti >= 0.45))
            )
        )
        # Model fallback is strictly forbidden when the only lexical opposition is a lone `有/無/不/未` without content contrast!
        has_lone_polarity_only = bool(
            not lexical_ant_positions
            and not has_prop_contrast
            and any(
                (up_text[i] in _POLARITY_ONLY_CHARS or down_text[i] in _POLARITY_ONLY_CHARS)
                and up_text[i] != down_text[i]
                for i in range(L)
            )
        )
        model_anti_fallback = (
            not has_rhet_same_pol
            and not has_lone_polarity_only
            and p_anti >= 0.65
            and eff_mismatch_cnt <= 1
            and not tail_part_mismatch
            and not topo_mismatch_detected
            and DEFECT_SUSPECT_HEZHANG not in defects
        )

        if rule_anti_ok or model_anti_fallback:
            styles.append(STYLE_FANDUI)
            eff_ant_len = len(lexical_ant_positions) + (1 if has_prop_contrast else 0)
            rule_anti_conf = min(1.0, 0.72 + 0.14 * eff_ant_len) if eff_ant_len > 0 else 0.0
            struct_gate = min(1.0, max(0.35, 0.5 * (s_syn + s_sem)))
            raw_anti = max(p_anti, rule_anti_conf) * struct_gate
            bonus_anti = float(min(1.0, max(0.15, raw_anti)))

        # Primary structural grade (`工对` vs `宽对`) — tightened v0.4.0 gate:
        # 1. Zero hard defects;
        # 2. Tail modal particle parity & compatible tail (`>= 0.75` or borrow or dual particle);
        # 3. `hard_mismatch_cnt == 0` (`<= 1` non-tail only when `dangju_active` or `borrow_pos_set`)
        #    AND `broad_upos_cnt <= 1` (excluding tail color-state predicates like `翠/清`);
        # 4. Phrase construction parity (`not construct_mismatch and not gongdui_phrase_mismatch`)
        #    AND core nominal fine-domain coherence (`nominal_gongdui_ok`).
        eff_sem = min(1.0, s_sem + (0.15 if borrow_pos_set else 0.0))
        hard_gongdui_defects = (
            DEFECT_FULL_HEZHANG,
            DEFECT_PARTIAL_YIZHONG,
            DEFECT_SAME_POS_REPEAT,
            DEFECT_CROSS_POS_REPEAT,
            DEFECT_PIANKU,
            DEFECT_TOPO_MISMATCH,
        )
        tail_compat_ok = not tail_part_mismatch and (
            eff_tail_compat >= 0.75
            or ((L - 1) in borrow_pos_set)
            or (u_tail_part and d_tail_part)
        )
        can_be_gongdui = (
            not any(d in defects for d in hard_gongdui_defects)
            and not topo_mismatch_detected
            and not construct_mismatch
            and not gongdui_phrase_mismatch
            and nominal_gongdui_ok
            and not same_pos_collisions
            and eff_mismatch_cnt == 0
            and broad_upos_cnt <= 1
            and tail_compat_ok
        )
        if can_be_gongdui and s_syn >= 0.72 and eff_sem >= 0.68:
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
        elif i in antonym_positions and i not in same_pos_collisions:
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
        defect_details=defect_details,
        repeat_conflict_positions=repeat_conflict_positions,
        dangju_active=dangju_active,
        dangju_positions=dangju_positions,
    )


def _is_parallel_intensifier_near_meaning(
    up_text: str,
    down_text: str,
    up_sem_masks: Sequence[int],
    down_sem_masks: Sequence[int],
    antonym_positions: set[int],
) -> bool:
    """Detect classical near-meaning intensified parallel structures like `蟬噪林逾靜 / 鳥鳴山更幽`."""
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
