"""Classical Pingshui 106-Rhyme Engine & Context-Aware Script Normalization (§5.1.1, §6.1).

Responsibilities:
1. Parse Wang Wenyu's 106-rhyme《平水韻》Wikitext (30 Ping sections + 76 Ze sections:
   29 Shang + 30 Qu + 17 Ru) into a deterministic 3-state classical tone table
   (`P` pure Ping, `Z` pure Ze including all Ru-sheng, `A` Ping/Ze dual-reading),
   strictly isolating `【辭】` Chuci archaic readings and `【詞】` Ci-rhyme appendices
   from polluting main regulated-verse entries, with `pypinyin` low-confidence fallback
   for rare characters outside the rhyme book.
2. Context-aware Simplified-to-Traditional poetic normalization for 1-to-many characters
   (`云→雲/云`, `干→乾/幹/干`, `发→發/髮`, `谷→穀/谷`, `只→隻/只`, `余→餘/余`, `里→裏/里`,
   plus `后→後/后`, `叶→葉/叶`), preserving already-Traditional inputs without `t2s`
   or reverse corruption and recording human-readable `ambiguous_simp_notes`.
3. Regulated 8-line poem dual-reading prior refinement over `corpus.sqlite`
   (holding out `poem_id % 5 == 0` strictly for Go/No-Go #1 blind evaluation)
   and intra-line 4-template regulated meter disambiguation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3
from typing import Literal

import opencc
from pypinyin import Style, pinyin

from cento.constants import (
    CORPUS_DB_PATH,
    EXTERNAL_DATA_DIR,
    FORBIDDEN_T2S_COLLAPSE_PAIRS,
    HIGH_FREQ_RU_TAILS,
    PROFILES_DIR,
    TONE_AMBIG,
    TONE_BIT_BOTH,
    TONE_BIT_P,
    TONE_BIT_Z,
    TONE_PING,
    TONE_TO_BITS,
    TONE_ZE,
)

from cento.corpus.normalizer import ORTHOGRAPHIC_VARIANT_MAP

PROFILE_SOURCES_DIR: Path = EXTERNAL_DATA_DIR / "profile_sources"
DEFAULT_PINGSHUI_PATH: Path = PROFILE_SOURCES_DIR / "pingshuiyun.wikitext"
DEFAULT_PRIORS_PATH: Path = PROFILES_DIR / "dual_reading_priors.json"

# Unified single-source-of-truth orthographic variant normalization matching `corpus.sqlite` `norm_text`
# (especially OpenCC `s2t` outputs like `爲->為`, `説->說`, `黄->黃`, `緑->綠`, `静->靜`, `眞->真`).
_VARIANT_CHAR_MAP: dict[str, str] = dict(ORTHOGRAPHIC_VARIANT_MAP)
_VARIANT_TRANS = str.maketrans(_VARIANT_CHAR_MAP)

_S2T = opencc.OpenCC("s2t")
_T2S = opencc.OpenCC("t2s")

# Characters that genuinely appear in Canonical Traditional / classical editions (`corpus.sqlite` > 0 hits)
# AND are also the Simplified form of distinct Traditional characters. Pure Simplified-only forms
# (`发/历/复/尽`, 0 occurrences in Canonical Traditional corpus) MUST NOT be listed here!
AMBIGUOUS_SIMP_CHARS: frozenset[str] = frozenset(
    "云干谷只余里后叶征系几"
    "斗采游烟台床并栖于占岩唇却迹脚岳笋葱厨兹洒夸耻尸厦皂咏泪辟吁范秘熏凶朴肴恒咸"
)

# Standard four regulated 5-char meter templates: (pos1, pos2, pos3) -> tail pos4
# Derived from classical near-style rules (anti-Sanpingwei & anti-Sanzewei):
#   1) [Z] Z P P Z   2) [Z] Z Z P P   3) [P] P P Z Z   4) [P] P Z Z P
REGULATED_TEMPLATES_5: tuple[tuple[str, str, str, str], ...] = (
    ("Z", "P", "P", "Z"),
    ("Z", "Z", "P", "P"),
    ("P", "P", "Z", "Z"),
    ("P", "Z", "Z", "P"),
)

# Standard four regulated 7-char meter templates: (pos1, pos3, pos4, pos5) -> tail pos6
#   1) [P] P [Z] Z P P Z   2) [P] P [Z] Z Z P P   3) [Z] Z [P] P P Z Z   4) [Z] Z [P] P Z Z P
REGULATED_TEMPLATES_7: tuple[tuple[str, str, str, str, str], ...] = (
    ("P", "Z", "P", "P", "Z"),
    ("P", "Z", "Z", "P", "P"),
    ("Z", "P", "P", "Z", "Z"),
    ("Z", "P", "Z", "Z", "P"),
)

_NUMERAL_PREFIX_CHARS: frozenset[str] = frozenset("一二三四五六七八九十百千萬億半雙兩幾數孤單片")
_HAIR_CONTEXT_CHARS: frozenset[str] = frozenset(
    "白華鶴綠青黑素皓蒼玄黃散披落削束結握怒毛鬢髮梳洗簪搔斑短長垂亂蓬霜雪鏡愁老衰童鬚眉膚肌首頭冠帽"
)
_GRAIN_CONTEXT_CHARS: frozenset[str] = frozenset(
    "五百嘉禾稻粟米麥黍稷豆桑麻農田耕稼穡熟登豐荒飢饑辟積賣新陳倉廩食糧糠"
)
_CLOUD_SAY_BIGRAMS: frozenset[str] = frozenset(
    {
        "人云", "自云", "誰云", "或云", "古云", "詩云", "書云", "子云", "君云", "客云", "師云",
        "云何", "云胡", "云爾", "云亡", "云暮", "云徂", "云誰", "云是", "云非", "不云", "莫云", "何云",
    }
)
_GAN_QIAN_CONTEXT: frozenset[str] = frozenset("坤元象道天卦爻清陽")
_GAN_DRY_CONTEXT: frozenset[str] = frozenset("枯裂渴燥濕淚血汗墨酒泉池江河海井苔泥露霜衣袖口唇腸骨")
_GAN_TRUNK_CONTEXT: frozenset[str] = frozenset("才濟略楨樹枝軀精公能事蠱旋")
_GAN_SHIELD_BIGRAMS: frozenset[str] = frozenset(
    {
        "干戈", "干城", "干祿", "干求", "干謁", "干犯", "干時", "干名", "干氣象",
        "相干", "何干", "無干", "闌干", "欄干", "江干", "河干", "山干", "水干", "天干", "十干", "若干", "舞干",
    }
)
_ZHI_SINGLE_FOLLOWERS: frozenset[str] = frozenset("影身手眼字履輪雁鳥鶴鷗鷺燕鶯雞鴨船舟楫劍騎馬孤單雙對")
_ZHI_ADV_FOLLOWERS: frozenset[str] = frozenset(
    "今恐應見道疑緣為合在自待看聞把將知恨愁得有是如似好向從教留餘生求取堪宜解向"
)
_YU_FIRST_PERSON_CONTEXT: frozenset[str] = frozenset("亦本幼懷心孤獨吾爾汝君子誰欺笑贈與起愁悲愛思問訪從隨")
_LI_MILE_NEIGHBOR_CONTEXT: frozenset[str] = frozenset("故鄉鄰閭梓歸田道海北平康長干烏衣宅村社居人行途路程遠近遙")
_HOU_MONARCH_BIGRAMS: frozenset[str] = frozenset({"皇后", "太后", "后土", "夏后", "君后", "王后", "后妃", "后稷", "后皇"})


def normalize_trad_variants(text: str) -> str:
    """Normalize variant glyph forms to Canonical Traditional Chinese (strictly NO t2s)."""
    return text.translate(_VARIANT_TRANS)


def _has_exclusive_traditional_char(text: str) -> bool:
    """Return True if `text` already contains characters exclusive to Traditional Chinese.

    A character `ch` is exclusively Traditional if converting it via `t2s` changes it
    AND it is not itself a Simplified-only character.
    """
    for ch in text:
        simp = _T2S.convert(ch)
        if simp != ch and _S2T.convert(ch) == ch:
            return True
    return False


def _disambiguate_one_char(
    ch: str,
    idx: int,
    raw_line: str,
    prelim_trad: str,
) -> tuple[str, str | None]:
    """Context-aware disambiguation for a 1-to-many Simplified character in classical verse."""
    L = len(prelim_trad)
    prev_c = prelim_trad[idx - 1] if idx > 0 else ""
    next_c = prelim_trad[idx + 1] if idx + 1 < L else ""
    bi_prev = prev_c + ch if prev_c else ""
    bi_next = ch + next_c if next_c else ""

    if ch == "发":
        # 發 (depart/emit/bloom) vs 髮 (hair)
        is_hair = False
        if prev_c in _HAIR_CONTEXT_CHARS or next_c in ("白", "短", "長", "如", "似", "垂", "亂", "斑", "蒼", "華"):
            # Guard against "朝發白帝" ("發白" where prev is 朝/早/夜/初/新/春)
            if not (prev_c in "朝早夜初新春花曉晚連並"):
                is_hair = True
        if prev_c in ("一", "千", "萬") and next_c not in ("兵", "矢", "箭", "言", "語", "聲"):
            is_hair = True
        chosen = "髮" if is_hair else "發"
        return chosen, f"「发」依語境轉為「{chosen}」（候選：發/髮）"

    if ch == "云":
        # 雲 (cloud) vs 云 (say / classical particle)
        bi_prev_raw = (prelim_trad[idx - 1] + "云") if idx > 0 else ""
        bi_next_raw = ("云" + prelim_trad[idx + 1]) if idx + 1 < L else ""
        if bi_prev_raw in _CLOUD_SAY_BIGRAMS or bi_next_raw in _CLOUD_SAY_BIGRAMS:
            chosen = "云"
        else:
            chosen = "雲"
        return chosen, f"「云」依語境轉為「{chosen}」（候選：雲/云）"

    if ch == "干":
        # 乾 (heaven/dry) vs 幹 (trunk/talent) vs 干 (shield/bank/seek/railing)
        bi_p = (prelim_trad[idx - 1] + "干") if idx > 0 else ""
        bi_n = ("干" + prelim_trad[idx + 1]) if idx + 1 < L else ""
        if bi_p in _GAN_SHIELD_BIGRAMS or bi_n in _GAN_SHIELD_BIGRAMS:
            chosen = "干"
        elif next_c in _GAN_QIAN_CONTEXT or prev_c == "乾":
            chosen = "乾"
        elif prev_c in _GAN_TRUNK_CONTEXT or next_c in _GAN_TRUNK_CONTEXT:
            chosen = "幹"
        elif prev_c in _GAN_DRY_CONTEXT or next_c in _GAN_DRY_CONTEXT:
            chosen = "乾"
        else:
            chosen = "干"
        return chosen, f"「干」依語境轉為「{chosen}」（候選：乾/幹/干）"

    if ch == "谷":
        # 穀 (grain) vs 谷 (valley)
        if prev_c in _GRAIN_CONTEXT_CHARS or next_c in ("雨", "熟", "登", "神", "食", "實"):
            if prev_c not in ("山", "空", "幽", "深", "寒", "窮", "大", "函", "金", "溪", "澗", "壑", "出", "入", "滿", "陵"):
                chosen = "穀"
            else:
                chosen = "谷"
        else:
            chosen = "谷"
        return chosen, f"「谷」依語境轉為「{chosen}」（候選：谷/穀）"

    if ch == "只":
        # 隻 (single/measure) vs 只 (only)
        if prev_c in _NUMERAL_PREFIX_CHARS or next_c in _ZHI_SINGLE_FOLLOWERS:
            if next_c in _ZHI_ADV_FOLLOWERS and prev_c not in _NUMERAL_PREFIX_CHARS:
                chosen = "只"
            else:
                chosen = "隻"
        else:
            chosen = "只"
        return chosen, f"「只」依語境轉為「{chosen}」（候選：只/隻）"

    if ch == "余":
        # 餘 (surplus/remaining) vs 余 (first-person pronoun 'I')
        if prev_c in _NUMERAL_PREFIX_CHARS or prev_c in (
            "有", "其", "剩", "多", "羨", "殘", "劫", "病", "醉", "夢", "閒", "閑",
            "公", "學", "暇", "雨", "雪", "花", "春", "秋", "歲", "年", "之", "無", "留", "空",
        ):
            chosen = "餘"
        elif next_c in (
            "生", "年", "暉", "光", "霞", "香", "音", "韻", "波", "威", "勇", "力",
            "慶", "歡", "恨", "悲", "愁", "寒", "熱", "清", "芳", "響", "潤", "燼", "喘", "瀝", "澤",
        ):
            chosen = "餘"
        elif idx == 0 and next_c in _YU_FIRST_PERSON_CONTEXT:
            chosen = "余"
        elif prev_c in ("愁", "欺", "笑", "贈", "與", "起", "問", "訪", "愛", "思") and idx == L - 1:
            chosen = "余"
        else:
            chosen = "餘"
        return chosen, f"「余」依語境轉為「{chosen}」（候選：餘/余）"

    if ch == "里":
        # 裏 (inside) vs 里 (mile / hometown / neighborhood)
        if prev_c in _NUMERAL_PREFIX_CHARS or prev_c in _LI_MILE_NEIGHBOR_CONTEXT or next_c in ("閭", "居", "社", "巷", "第", "門"):
            chosen = "里"
        elif prev_c in (
            "山", "水", "雲", "霧", "風", "雨", "雪", "花", "竹", "林", "樹", "草", "煙",
            "夢", "醉", "愁", "心", "眼", "手", "懷", "袖", "鏡", "畫", "詩", "書",
            "暗", "靜", "夜", "春", "秋", "城", "院", "家", "宮", "內", "表", "這", "那", "哪", "何", "此",
        ) or next_c in ("外", "面", "頭", "邊"):
            chosen = "裏"
        else:
            chosen = "里"
        return chosen, f"「里」依語境轉為「{chosen}」（候選：里/裏）"

    if ch == "后":
        bi_p = (prelim_trad[idx - 1] + "后") if idx > 0 else ""
        bi_n = ("后" + prelim_trad[idx + 1]) if idx + 1 < L else ""
        if bi_p in _HOU_MONARCH_BIGRAMS or bi_n in _HOU_MONARCH_BIGRAMS:
            chosen = "后"
        else:
            chosen = "後"
        return chosen, f"「后」依語境轉為「{chosen}」（候選：後/后）"

    if ch == "叶":
        if next_c in ("韻", "音", "律", "吉") or prev_c == "諧":
            chosen = "叶"
        else:
            chosen = "葉"
        return chosen, f"「叶」依語境轉為「{chosen}」（候選：葉/叶）"

    # Default phrase-aware OpenCC fallback for remaining minor 1-to-many chars
    return prelim_trad[idx], None


def normalize_query_to_trad(raw_query: str) -> tuple[str, list[str]]:
    """Convert Simplified or Traditional poetic input to Canonical Traditional Chinese.

    - If the input already contains exclusively Traditional characters (e.g. `白雲`, `萬里`, `長干`),
      preserves canonical Traditional characters (`云/干/谷/只/余/里`) as written and applies
      only variant glyph normalization (`峯→峰`, `裡→裏`, etc.), preventing reverse corruption.
    - Otherwise converts Simplified input to Traditional with poetic context disambiguation
      for 1-to-many characters (`云/干/发/谷/只/余/里/后/叶`) and returns `ambiguous_simp_notes`.
    """
    cleaned = raw_query.strip()
    if not cleaned:
        return "", []

    # Check script BEFORE variant normalization so glyphs like `别->別` don't mask Simplified input!
    has_excl_trad = _has_exclusive_traditional_char(cleaned)
    has_excl_simp = any(
        (c not in AMBIGUOUS_SIMP_CHARS)
        and (normalize_trad_variants(_S2T.convert(c)) != normalize_trad_variants(c))
        for c in cleaned
    )

    pre = normalize_trad_variants(cleaned)
    if has_excl_trad and not has_excl_simp:
        return pre, []

    # Input is Simplified (or all-shared characters containing ambiguous chars like "不畏浮云遮望眼"):
    # First run phrase-level OpenCC s2t for unambiguous characters, while explicitly disambiguating 1-to-many chars.
    phrase_trad = normalize_trad_variants(_S2T.convert(pre))
    if len(phrase_trad) != len(pre):
        # Safety char-by-char fallback if OpenCC ever alters length
        phrase_trad = "".join(normalize_trad_variants(_S2T.convert(c)) for c in pre)

    chars_out = list(phrase_trad)
    notes: list[str] = []

    target_ambig = {"云", "干", "发", "谷", "只", "余", "里", "后", "叶"}
    for i, orig_ch in enumerate(pre):
        if has_excl_trad and orig_ch in AMBIGUOUS_SIMP_CHARS:
            # Mixed-script input: convert only the Simplified-only chars while keeping already-valid
            # Traditional shared characters (`岩/斗/采/里/云/干`) exactly as written!
            chars_out[i] = orig_ch
        elif orig_ch in target_ambig:
            chosen, note = _disambiguate_one_char(orig_ch, i, pre, "".join(chars_out))
            chars_out[i] = chosen
            if note:
                notes.append(note)

    return normalize_trad_variants("".join(chars_out)), notes


def to_simplified_display(trad_text: str) -> str:
    """Convert Canonical Traditional text to Simplified strictly for UI presentation."""
    return _T2S.convert(trad_text)


class PingshuiRhymeTable:
    """Deterministic classical Pingshui 106-rhyme tone table & regulated meter disambiguator."""

    PING_GROUPS: frozenset[str] = frozenset({"上平聲部", "下平聲部"})
    ZE_GROUPS: frozenset[str] = frozenset({"上聲部", "去聲部", "入聲部"})

    def __init__(
        self,
        wikitext_path: Path | str = DEFAULT_PINGSHUI_PATH,
        priors_path: Path | str = DEFAULT_PRIORS_PATH,
        corpus_db_path: Path | str | None = CORPUS_DB_PATH,
    ) -> None:
        self.wikitext_path = Path(wikitext_path)
        self.priors_path = Path(priors_path)

        self.rhyme_sections: list[tuple[str, str]] = []
        self.char_main_groups: dict[str, set[str]] = defaultdict(set)
        self.char_ping_rhymes: dict[str, set[str]] = defaultdict(set)
        self.char_all_rhymes: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.char_tone: dict[str, str] = {}
        self.low_confidence_chars: set[str] = set()
        self.dual_reading_priors: dict[str, float] = {}

        self._load_wikitext()
        self._assert_invariants()
        self._load_or_build_priors(corpus_db_path)

    def _load_wikitext(self) -> None:
        if not self.wikitext_path.is_file():
            raise FileNotFoundError(
                f"Missing Pingshui 106-rhyme source at {self.wikitext_path}. "
                "Run profile source download first."
            )
        wt = self.wikitext_path.read_text(encoding="utf-8")
        section_group: str | None = None
        rhyme_name: str | None = None
        ci_groups: dict[str, set[str]] = defaultdict(set)

        for raw_line in wt.splitlines():
            line = raw_line.strip()
            if (
                not line
                or line.startswith("{{Header")
                or line.startswith("{{PD")
                or line.startswith("{{wiki")
                or line.startswith("[[Category")
            ):
                continue

            m_grp = re.match(r"^==\s*(上平聲部|下平聲部|上聲部|去聲部|入聲部)\s*==$", line)
            if m_grp:
                section_group = m_grp.group(1)
                continue

            m_rhy = re.match(
                r"^(上平聲|下平聲|上聲|去聲|入聲)([一二三四五六七八九十]+)\{\{\+\+\|(.+?)\}\}$",
                line,
            )
            if m_rhy and section_group is not None:
                rhyme_name = f"{m_rhy.group(1)}{m_rhy.group(2)}{m_rhy.group(3)}"
                self.rhyme_sections.append((section_group, rhyme_name))
                continue

            # Exclude 【辭】 archaic Chuci cross-rhymes completely
            if line.startswith("【辭】"):
                continue

            # Record 【詞】 Ci-rhyme additions strictly as secondary fallback for unlisted chars
            if line.startswith("【詞】"):
                if section_group is not None:
                    for ch in line[3:]:
                        if "\u3400" <= ch <= "\u9fff":
                            ci_groups[ch].add(section_group)
                continue

            if section_group is not None and rhyme_name is not None:
                for ch in line:
                    if "\u3400" <= ch <= "\u9fff":
                        self.char_main_groups[ch].add(section_group)
                        self.char_all_rhymes[ch].append((section_group, rhyme_name))
                        if section_group in self.PING_GROUPS:
                            self.char_ping_rhymes[ch].add(rhyme_name)
                        # Mirror canonical variant target if glyph variant appears in rhyme book
                        norm_ch = normalize_trad_variants(ch)
                        if norm_ch != ch and norm_ch not in self.char_main_groups:
                            self.char_main_groups[norm_ch].add(section_group)
                            self.char_all_rhymes[norm_ch].append((section_group, rhyme_name))
                            if section_group in self.PING_GROUPS:
                                self.char_ping_rhymes[norm_ch].add(rhyme_name)

        for ch, grps in self.char_main_groups.items():
            has_p = bool(grps & self.PING_GROUPS)
            has_z = bool(grps & self.ZE_GROUPS)
            if has_p and has_z:
                self.char_tone[ch] = TONE_AMBIG
            elif has_p:
                self.char_tone[ch] = TONE_PING
            else:
                self.char_tone[ch] = TONE_ZE

        for ch, grps in ci_groups.items():
            if ch not in self.char_tone:
                has_p = bool(grps & self.PING_GROUPS)
                has_z = bool(grps & self.ZE_GROUPS)
                self.char_tone[ch] = TONE_AMBIG if (has_p and has_z) else (TONE_PING if has_p else TONE_ZE)

    def _assert_invariants(self) -> None:
        assert len(self.rhyme_sections) == 106, f"Expected 106 Pingshui rhymes, got {len(self.rhyme_sections)}"
        ping_sec = sum(1 for g, _ in self.rhyme_sections if g in self.PING_GROUPS)
        ze_sec = sum(1 for g, _ in self.rhyme_sections if g in self.ZE_GROUPS)
        assert ping_sec == 30 and ze_sec == 76, f"Expected 30 Ping + 76 Ze sections, got {ping_sec} + {ze_sec}"
        for c1, c2 in FORBIDDEN_T2S_COLLAPSE_PAIRS:
            assert normalize_trad_variants(c1) != normalize_trad_variants(c2)
        for ru_ch in HIGH_FREQ_RU_TAILS:
            assert self.char_tone.get(ru_ch) == TONE_ZE, f"Ru-sheng anchor {ru_ch} must be pure Z"

    def _load_or_build_priors(self, corpus_db_path: Path | str | None) -> None:
        if self.priors_path.is_file():
            data = json.loads(self.priors_path.read_text(encoding="utf-8"))
            self.dual_reading_priors = {str(k): float(v) for k, v in data.get("priors", {}).items()}
            return
        if corpus_db_path is not None and Path(corpus_db_path).is_file():
            self.refine_priors_from_corpus(Path(corpus_db_path), save_path=self.priors_path)

    def refine_priors_from_corpus(
        self,
        corpus_db_path: Path | str = CORPUS_DB_PATH,
        *,
        save_path: Path | str | None = DEFAULT_PRIORS_PATH,
    ) -> dict[str, float]:
        """Compute Ping/Ze empirical priors for dual-reading chars over regulated 8-line poems (§5.1.1).

        Poems with `poem_id % 5 == 0` are deterministically held out for Go/No-Go #1 blind evaluation.
        """
        db = Path(corpus_db_path)
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT poem_id, couplet_idx, side, length, norm_text "
                "FROM lines WHERE total_lines = 8 ORDER BY poem_id, couplet_idx, side"
            ).fetchall()
        finally:
            conn.close()

        ambig_p: Counter[str] = Counter()
        ambig_z: Counter[str] = Counter()

        n_rows = len(rows)
        i = 0
        while i <= n_rows - 8:
            pid = rows[i][0]
            if rows[i + 7][0] != pid:
                i += 1
                continue
            chunk = rows[i : i + 8]
            i += 8
            L = chunk[0][3]
            if not all(r[0] == pid and r[3] == L for r in chunk):
                continue
            if [r[1] * 2 + r[2] for r in chunk] != [0, 1, 2, 3, 4, 5, 6, 7]:
                continue
            if pid % 5 == 0:
                # Strictly held out for Go/No-Go #1 regulated rhyme evaluation
                continue

            lines8 = [str(r[4]) for r in chunk]
            rhy_cnt: Counter[str] = Counter()
            for idx_even in (1, 3, 5, 7):
                for rn in self.char_ping_rhymes.get(lines8[idx_even][-1], ()):
                    rhy_cnt[rn] += 1
            if not rhy_cnt or rhy_cnt.most_common(1)[0][1] < 3:
                continue
            dom_rhy = rhy_cnt.most_common(1)[0][0]

            for idx_l, text in enumerate(lines8):
                tail_ch = text[-1]
                if idx_l in (1, 3, 5, 7):
                    if self.char_tone.get(tail_ch) == TONE_AMBIG and dom_rhy in self.char_ping_rhymes.get(tail_ch, ()):
                        ambig_p[tail_ch] += 1
                elif idx_l in (2, 4, 6):
                    if self.char_tone.get(tail_ch) == TONE_AMBIG:
                        ambig_z[tail_ch] += 1

                if L == 5:
                    t1, t3 = self.char_tone.get(text[1]), self.char_tone.get(text[3])
                    if t1 in (TONE_PING, TONE_ZE) and t3 == TONE_AMBIG:
                        (ambig_z if t1 == TONE_PING else ambig_p)[text[3]] += 1
                    elif t3 in (TONE_PING, TONE_ZE) and t1 == TONE_AMBIG:
                        (ambig_z if t3 == TONE_PING else ambig_p)[text[1]] += 1
                elif L == 7:
                    t1, t3, t5 = (
                        self.char_tone.get(text[1]),
                        self.char_tone.get(text[3]),
                        self.char_tone.get(text[5]),
                    )
                    if t1 in (TONE_PING, TONE_ZE) and t1 == t5 and t3 == TONE_AMBIG:
                        (ambig_z if t1 == TONE_PING else ambig_p)[text[3]] += 1
                    if t3 in (TONE_PING, TONE_ZE):
                        exp_15 = TONE_ZE if t3 == TONE_PING else TONE_PING
                        if t1 == TONE_AMBIG:
                            (ambig_p if exp_15 == TONE_PING else ambig_z)[text[1]] += 1
                        if t5 == TONE_AMBIG:
                            (ambig_p if exp_15 == TONE_PING else ambig_z)[text[5]] += 1

        priors: dict[str, float] = {}
        for ch in sorted(set(ambig_p) | set(ambig_z)):
            tot = ambig_p[ch] + ambig_z[ch]
            if tot >= 5:
                priors[ch] = round(ambig_p[ch] / tot, 4)

        self.dual_reading_priors = priors
        if save_path is not None:
            sp = Path(save_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(
                json.dumps({"count": len(priors), "priors": priors}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return priors

    def lookup_char_tone(self, ch: str) -> tuple[str, bool]:
        """Return `(tone, low_confidence)` for a single Traditional character.

        `tone` is `"P"`, `"Z"`, or `"A"`. `low_confidence` is True iff `pypinyin` fallback was used.
        """
        norm_ch = normalize_trad_variants(ch)
        t = self.char_tone.get(norm_ch) or self.char_tone.get(ch)
        if t is not None:
            return t, False

        # Fallback to pypinyin for rare unlisted characters (§5.1.1)
        py_list = pinyin(norm_ch, style=Style.TONE3, heteronym=True, errors="default")
        syllables = py_list[0] if py_list else []
        has_p = False
        has_z = False
        for syl in syllables:
            if syl and syl[-1] in ("1", "2"):
                has_p = True
            elif syl and syl[-1] in ("3", "4"):
                has_z = True
        if has_p and has_z:
            res = TONE_AMBIG
        elif has_p:
            res = TONE_PING
        else:
            res = TONE_ZE
        self.low_confidence_chars.add(norm_ch)
        return res, True

    def get_char_tone_bits(self, ch: str) -> int:
        """Return 2-bit tone representation (`1=can_P, 2=can_Z, 3=both`)."""
        t, _ = self.lookup_char_tone(ch)
        return TONE_TO_BITS[t]

    def disambiguate_line_tones(
        self,
        norm_text: str,
    ) -> tuple[tuple[str, ...], tuple[int, ...], Literal["P", "Z"], float, tuple[bool, ...]]:
        """Compute per-char tones, 2-bit masks, resolved tail tone (`"P"|"Z"`), tail confidence, and low-conf flags.

        Note: `tone_bits` retains `0b11` (`3`) on dual-reading characters for tolerant recall/tier matching
        (§1.3, §5.1.1), while `resolved_tail_tone` and `tail_confidence` drive bucket routing and `can_flip_role`.
        """
        L = len(norm_text)
        raw_tones: list[str] = []
        low_confs: list[bool] = []
        tone_bits: list[int] = []

        for ch in norm_text:
            t, lc = self.lookup_char_tone(ch)
            raw_tones.append(t)
            low_confs.append(lc)
            tone_bits.append(TONE_TO_BITS[t])

        tail_ch = norm_text[-1]
        tail_raw = raw_tones[-1]
        tail_lc = low_confs[-1]

        if tail_raw == TONE_PING:
            return tuple(raw_tones), tuple(tone_bits), "P", (0.75 if tail_lc else 0.99), tuple(low_confs)
        if tail_raw == TONE_ZE:
            return tuple(raw_tones), tuple(tone_bits), "Z", (0.75 if tail_lc else 0.99), tuple(low_confs)

        # Tail is dual-reading ('A'): combine 4-template regulated meter constraints + corpus prior
        prior_p = self.dual_reading_priors.get(tail_ch, 0.55)
        meter_vote_p = 0.0
        meter_vote_z = 0.0

        if L == 5:
            obs = (raw_tones[1], raw_tones[2], raw_tones[3])
            for tp1, tp2, tp3, tail_exp in REGULATED_TEMPLATES_5:
                if all(o == TONE_AMBIG or o == e for o, e in zip(obs, (tp1, tp2, tp3))):
                    matches = sum(1 for o, e in zip(obs, (tp1, tp2, tp3)) if o == e)
                    if tail_exp == "P":
                        meter_vote_p = max(meter_vote_p, matches / 3.0)
                    else:
                        meter_vote_z = max(meter_vote_z, matches / 3.0)
        elif L == 7:
            obs7 = (raw_tones[1], raw_tones[3], raw_tones[4], raw_tones[5])
            for tp1, tp3, tp4, tp5, tail_exp in REGULATED_TEMPLATES_7:
                if all(o == TONE_AMBIG or o == e for o, e in zip(obs7, (tp1, tp3, tp4, tp5))):
                    matches = sum(1 for o, e in zip(obs7, (tp1, tp3, tp4, tp5)) if o == e)
                    if tail_exp == "P":
                        meter_vote_p = max(meter_vote_p, matches / 4.0)
                    else:
                        meter_vote_z = max(meter_vote_z, matches / 4.0)

        if meter_vote_p > meter_vote_z and meter_vote_p >= 0.75:
            # Strict regulated meter + overwhelming >=85% concordant prior reaches >=0.90; otherwise <0.90 exposes flip
            score_p = 0.62 + 0.20 * meter_vote_p + 0.12 * prior_p
            return tuple(raw_tones), tuple(tone_bits), "P", round(min(0.94, score_p), 4), tuple(low_confs)

        if meter_vote_z > meter_vote_p and meter_vote_z >= 0.75:
            score_z = 0.62 + 0.20 * meter_vote_z + 0.12 * (1.0 - prior_p)
            return tuple(raw_tones), tuple(tone_bits), "Z", round(min(0.94, score_z), 4), tuple(low_confs)

        # Unresolved by meter (e.g. ancient-style poem or dual-reading internal positions): route by dominant prior
        # and strictly cap confidence < 0.90 so `can_flip_role = True` is always exposed in UI (§2.1)!
        if prior_p >= 0.50:
            conf = max(0.55, min(0.88, prior_p))
            return tuple(raw_tones), tuple(tone_bits), "P", round(conf, 4), tuple(low_confs)
        conf = max(0.55, min(0.88, 1.0 - prior_p))
        return tuple(raw_tones), tuple(tone_bits), "Z", round(conf, 4), tuple(low_confs)

    def evaluate_gonogo_1(
        self,
        corpus_db_path: Path | str | None = CORPUS_DB_PATH,
        max_regulated_anchors: int = 16_000,
    ) -> dict[str, float | int]:
        """Run Go/No-Go #1 (§6.1) over Pingshui pure-Ping, pure-Ru, regulated rhyme anchors, and Ru-sheng tails."""
        pure_ping_total = 0
        pure_ping_ok = 0
        pure_ru_total = 0
        pure_ru_ok = 0

        for ch, grps in self.char_main_groups.items():
            if grps <= self.PING_GROUPS:
                pure_ping_total += 1
                t, _ = self.lookup_char_tone(ch)
                if t == TONE_PING:
                    pure_ping_ok += 1
            elif grps == {"入聲部"}:
                pure_ru_total += 1
                t, _ = self.lookup_char_tone(ch)
                if t == TONE_ZE:
                    pure_ru_ok += 1

        reg_total = 0
        reg_ok = 0
        if corpus_db_path is not None and Path(corpus_db_path).is_file():
            conn = sqlite3.connect(f"file:{Path(corpus_db_path)}?mode=ro", uri=True)
            try:
                rows = conn.execute(
                    "SELECT poem_id, couplet_idx, side, length, norm_text "
                    "FROM lines WHERE total_lines = 8 AND (poem_id % 5) = 0 "
                    "ORDER BY poem_id, couplet_idx, side"
                ).fetchall()
            finally:
                conn.close()

            i = 0
            n_rows = len(rows)
            while i <= n_rows - 8 and reg_total < max_regulated_anchors:
                pid = rows[i][0]
                if rows[i + 7][0] != pid:
                    i += 1
                    continue
                chunk = rows[i : i + 8]
                i += 8
                L = chunk[0][3]
                if not all(r[0] == pid and r[3] == L for r in chunk):
                    continue
                if [r[1] * 2 + r[2] for r in chunk] != [0, 1, 2, 3, 4, 5, 6, 7]:
                    continue
                lines8 = [str(r[4]) for r in chunk]
                rhy_cnt: Counter[str] = Counter()
                for idx_even in (1, 3, 5, 7):
                    for rn in self.char_ping_rhymes.get(lines8[idx_even][-1], ()):
                        rhy_cnt[rn] += 1
                if not rhy_cnt or rhy_cnt.most_common(1)[0][1] < 3:
                    continue
                dom_rhy = rhy_cnt.most_common(1)[0][0]
                for idx_even in (1, 3, 5, 7):
                    if dom_rhy in self.char_ping_rhymes.get(lines8[idx_even][-1], ()):
                        reg_total += 1
                        _, _, pred_tail, _, _ = self.disambiguate_line_tones(lines8[idx_even])
                        if pred_tail == "P":
                            reg_ok += 1
                        if reg_total >= max_regulated_anchors:
                            break

        ru_tail_ok = sum(1 for ch in HIGH_FREQ_RU_TAILS if self.lookup_char_tone(ch)[0] == TONE_ZE)
        total_anchors = pure_ping_total + pure_ru_total + reg_total
        total_ok = pure_ping_ok + pure_ru_ok + reg_ok

        return {
            "total_anchors": total_anchors,
            "overall_accuracy": total_ok / max(1, total_anchors),
            "pure_ping_total": pure_ping_total,
            "pure_ping_accuracy": pure_ping_ok / max(1, pure_ping_total),
            "pure_ru_total": pure_ru_total,
            "pure_ru_accuracy": pure_ru_ok / max(1, pure_ru_total),
            "regulated_rhyme_total": reg_total,
            "regulated_rhyme_accuracy": reg_ok / max(1, reg_total),
            "high_freq_ru_accuracy": ru_tail_ok / len(HIGH_FREQ_RU_TAILS),
        }
