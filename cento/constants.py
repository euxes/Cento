"""Shared domain constants, bitmasks, tag schemas, and scoring contracts for Cento.

All internal textual representations use Canonical Traditional Chinese (传承正体)
with variant normalization only (strictly NO t2s simplification in internal data).
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Repository Paths (overridable via CENTO_DATA_DIR / CENTO_CONFIG_DIR)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = (
    Path(os.environ["CENTO_DATA_DIR"]).expanduser().resolve()
    if os.environ.get("CENTO_DATA_DIR")
    else (PROJECT_ROOT / "data")
)
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = DATA_DIR / "models"
CONFIG_DIR: Path = (
    Path(os.environ["CENTO_CONFIG_DIR"]).expanduser().resolve()
    if os.environ.get("CENTO_CONFIG_DIR")
    else (PROJECT_ROOT / "config")
)

CORPUS_DB_PATH: Path = PROCESSED_DATA_DIR / "corpus.sqlite"
PROFILES_DIR: Path = PROCESSED_DATA_DIR / "profiles"
BUCKETS_DIR: Path = PROCESSED_DATA_DIR / "buckets"
DATASETS_DIR: Path = PROCESSED_DATA_DIR / "datasets"
WEIGHTS_JSON_PATH: Path = CONFIG_DIR / "weights.json"

# ---------------------------------------------------------------------------
# Physical Routing Buckets & Line Constraints (§2.1, §5.2)
# ---------------------------------------------------------------------------
BUCKETS: tuple[str, ...] = ("5_P", "5_Z", "7_P", "7_Z")
BUCKET_TO_ID: dict[str, int] = {b: idx for idx, b in enumerate(BUCKETS)}

VALID_LENGTHS: tuple[int, int] = (5, 7)
MAX_LINE_LEN: int = 7
CROSS_ENCODER_MAX_LENGTH: int = 18  # [CLS] up(<=7) [SEP] down(<=7) [SEP] -> <=17 tokens

# Recall channel quotas (§2, §5.2)
RECALL_QUOTA_A: int = 80
RECALL_QUOTA_B: int = 20
RECALL_QUOTA_C: int = 40
RERANK_TOP_K: int = 100

# ---------------------------------------------------------------------------
# Classical Pingshui Tone Representation (§2.1, §5.1.1, §6.1)
# ---------------------------------------------------------------------------
TONE_PING: str = "P"
TONE_ZE: str = "Z"
TONE_AMBIG: str = "A"

TONE_BIT_NONE: int = 0b00
TONE_BIT_P: int = 0b01     # 1 = can_P
TONE_BIT_Z: int = 0b10     # 2 = can_Z (includes all Ru-sheng)
TONE_BIT_BOTH: int = 0b11  # 3 = Ping/Ze dual-reading

TONE_TO_BITS: dict[str, int] = {
    TONE_PING: TONE_BIT_P,
    TONE_ZE: TONE_BIT_Z,
    TONE_AMBIG: TONE_BIT_BOTH,
}

BITS_TO_TONE: dict[int, str] = {
    TONE_BIT_P: TONE_PING,
    TONE_BIT_Z: TONE_ZE,
    TONE_BIT_BOTH: TONE_AMBIG,
}

TONE_SYMBOLS: dict[str, str] = {
    TONE_PING: "○",
    TONE_ZE: "●",
    TONE_AMBIG: "◎",
}

# Go/No-Go #1 mandatory 100%-accuracy Ru-sheng tail anchors (§6.1)
HIGH_FREQ_RU_TAILS: tuple[str, ...] = (
    "窟", "出", "月", "雪", "竹", "發", "客", "白", "石", "日"
)

# ---------------------------------------------------------------------------
# 12 Coarse Classical UPOS Categories (0..11, 4 bits) (§5.1.2)
# ---------------------------------------------------------------------------
COARSE_UPOS: tuple[str, ...] = (
    "NOUN",   # 0: Common noun
    "PROPN",  # 1: Proper noun
    "VERB",   # 2: Verb / dynamic predicate
    "ADJ",    # 3: Adjective / stative predicate
    "ADV",    # 4: Adverb
    "NUM",    # 5: Numeral / measure
    "PRON",   # 6: Pronoun / determiner
    "AUX",    # 7: Auxiliary / copula
    "ADP",    # 8: Adposition / preposition
    "CONJ",   # 9: Conjunction (CCONJ / SCONJ)
    "PART",   # 10: Particle / aspect / modal
    "OTHER",  # 11: Interjection / symbol / unclassified
)

COARSE_UPOS_TO_ID: dict[str, int] = {tag: idx for idx, tag in enumerate(COARSE_UPOS)}

COARSE_UPOS_LABELS_TRAD: tuple[str, ...] = (
    "名詞", "專名", "動詞", "形容", "副詞", "數詞",
    "代詞", "助動", "介詞", "連詞", "助詞", "其他",
)
COARSE_UPOS_LABELS_SIMP: tuple[str, ...] = (
    "名词", "专名", "动词", "形容", "副词", "数词",
    "代词", "助动", "介词", "连词", "助词", "其他",
)

UD_TO_COARSE_UPOS: dict[str, int] = {
    "NOUN": 0,
    "PROPN": 1,
    "VERB": 2,
    "ADJ": 3,
    "ADV": 4,
    "NUM": 5,
    "PRON": 6,
    "DET": 6,
    "AUX": 7,
    "ADP": 8,
    "CCONJ": 9,
    "SCONJ": 9,
    "CONJ": 9,
    "PART": 10,
    "INTJ": 11,
    "SYM": 11,
    "PUNCT": 11,
    "X": 11,
    "OTHER": 11,
}

CONTENT_UPOS_IDS: frozenset[int] = frozenset({0, 1, 2, 3, 4, 5})
FUNCTION_UPOS_IDS: frozenset[int] = frozenset({6, 7, 8, 9, 10})

# ---------------------------------------------------------------------------
# 16 Classical Poetry Semantic Categories (bits 0..15, uint16) (§5.1.3)
# ---------------------------------------------------------------------------
SEMANTIC_CLASSES: tuple[str, ...] = (
    "天文",     # bit 0
    "地理山川",  # bit 1
    "時令節氣",  # bit 2
    "草木花果",  # bit 3
    "鳥獸蟲魚",  # bit 4
    "宮室建築",  # bit 5
    "器物衣飾",  # bit 6
    "飲食珍寶",  # bit 7
    "人事肢體",  # bit 8
    "文史官職",  # bit 9
    "數目度量",  # bit 10
    "顏色光影",  # bit 11
    "方位處所",  # bit 12
    "干支專名",  # bit 13
    "情志感官",  # bit 14
    "動作性狀",  # bit 15
)

SEMANTIC_CLASSES_SIMP: tuple[str, ...] = (
    "天文",     # bit 0
    "地理山川",  # bit 1
    "时令节气",  # bit 2
    "草木花果",  # bit 3
    "鸟兽虫鱼",  # bit 4
    "宫室建筑",  # bit 5
    "器物衣饰",  # bit 6
    "饮食珍宝",  # bit 7
    "人事肢体",  # bit 8
    "文史官职",  # bit 9
    "数目度量",  # bit 10
    "颜色光影",  # bit 11
    "方位处所",  # bit 12
    "干支专名",  # bit 13
    "情志感官",  # bit 14
    "动作性状",  # bit 15
)

SEMANTIC_SHORT_LABELS_TRAD: tuple[str, ...] = (
    "天文", "地理", "時令", "草木", "鳥獸", "宮室", "器物", "飲食",
    "人事", "文史", "數目", "顏色", "方位", "干支", "情志", "動作",
)
SEMANTIC_SHORT_LABELS_SIMP: tuple[str, ...] = (
    "天文", "地理", "时令", "草木", "鸟兽", "宫室", "器物", "饮食",
    "人事", "文史", "数目", "颜色", "方位", "干支", "情志", "动作",
)

SEMANTIC_CLASS_KEYS: tuple[str, ...] = (
    "astronomy",     # 0
    "geography",     # 1
    "season_time",   # 2
    "flora",         # 3
    "fauna",         # 4
    "architecture",  # 5
    "artifact",      # 6
    "food_gem",      # 7
    "human_body",    # 8
    "lit_office",    # 9
    "number_meas",   # 10
    "color_light",   # 11
    "direction_loc", # 12
    "stem_proper",   # 13
    "emotion_sense", # 14
    "action_state",  # 15
)

SEMANTIC_CLASS_TO_BIT: dict[str, int] = {}
for _bit in range(16):
    SEMANTIC_CLASS_TO_BIT[SEMANTIC_CLASSES[_bit]] = _bit
    SEMANTIC_CLASS_TO_BIT[SEMANTIC_CLASSES_SIMP[_bit]] = _bit
    SEMANTIC_CLASS_TO_BIT[SEMANTIC_SHORT_LABELS_TRAD[_bit]] = _bit
    SEMANTIC_CLASS_TO_BIT[SEMANTIC_SHORT_LABELS_SIMP[_bit]] = _bit
    SEMANTIC_CLASS_TO_BIT[SEMANTIC_CLASS_KEYS[_bit]] = _bit

SEM_BIT_ASTRONOMY: int = 1 << 0
SEM_BIT_GEOGRAPHY: int = 1 << 1
SEM_BIT_SEASON_TIME: int = 1 << 2
SEM_BIT_FLORA: int = 1 << 3
SEM_BIT_FAUNA: int = 1 << 4
SEM_BIT_ARCHITECTURE: int = 1 << 5
SEM_BIT_ARTIFACT: int = 1 << 6
SEM_BIT_FOOD_GEM: int = 1 << 7
SEM_BIT_HUMAN_BODY: int = 1 << 8
SEM_BIT_LIT_OFFICE: int = 1 << 9
SEM_BIT_NUMBER_MEAS: int = 1 << 10
SEM_BIT_COLOR_LIGHT: int = 1 << 11
SEM_BIT_DIRECTION_LOC: int = 1 << 12
SEM_BIT_STEM_PROPER: int = 1 << 13
SEM_BIT_EMOTION_SENSE: int = 1 << 14
SEM_BIT_ACTION_STATE: int = 1 << 15

# Nominal semantic mask bits pruned when in-context UPOS is purely verbal/adverbial/particle (§5.1.3)
NOMINAL_SEM_MASK: int = (
    SEM_BIT_ASTRONOMY
    | SEM_BIT_GEOGRAPHY
    | SEM_BIT_SEASON_TIME
    | SEM_BIT_FLORA
    | SEM_BIT_FAUNA
    | SEM_BIT_ARCHITECTURE
    | SEM_BIT_ARTIFACT
    | SEM_BIT_FOOD_GEM
    | SEM_BIT_HUMAN_BODY
    | SEM_BIT_LIT_OFFICE
    | SEM_BIT_STEM_PROPER
)

# ---------------------------------------------------------------------------
# Closed Classical Function & Negation Character Sets (§1.2 Rule 3, §5.1.2)
# ---------------------------------------------------------------------------
FUNCTION_CHARS: frozenset[str] = frozenset("之其而以於于不無何相自與為乎者也哉焉矣")
# Pure structural particles exempt from inter-line same-position collision (e.g. `之 == 之`);
# negation/adverb/preposition-verb chars (`不/無/以/為/自/相/何/與`) MUST NOT be exempted when repeated identically!
SAME_POS_EXEMPT_PARTICLES: frozenset[str] = frozenset("之其而於于乎者也哉焉矣")
CLAUSE_FINAL_PARTICLES: frozenset[str] = frozenset("也矣乎哉焉耶兮耳歟邪")
CLASSICAL_NEG_CHARS: frozenset[str] = frozenset("無莫不未非靡勿弗")

# Classical correlative / prepositional frame markers (`以 X 為 Y` / `除 X 盡 Y` / `將 X V`)
FRAME_PREP_HEADS: frozenset[str] = frozenset("以除將把因憑借隨自從微非")
FRAME_PRED_TAILS: frozenset[str] = frozenset("為爲盡作如成似當皆總俱")

# Persistent user feedback database (isolated from read-only `corpus.sqlite`)
FEEDBACK_DIR: Path = DATA_DIR / "feedback"
FEEDBACK_DB_PATH: Path = (
    Path(os.environ["CENTO_FEEDBACK_DB"])
    if os.environ.get("CENTO_FEEDBACK_DB")
    else (FEEDBACK_DIR / "feedback.sqlite")
)

# Strict prohibition of t2s collapse pairs (§3.1 Rule 2)
FORBIDDEN_T2S_COLLAPSE_PAIRS: tuple[tuple[str, str], ...] = (
    ("雲", "云"),
    ("隻", "只"),
    ("乾", "幹"),
    ("乾", "干"),
    ("餘", "余"),
    ("穀", "谷"),
    ("蘋", "苹"),
    ("發", "髮"),
    ("裏", "里"),
)

# ---------------------------------------------------------------------------
# Poetic Evaluation Axes: Styles (体), Defects (病), Tiers (档) (§1, §2.3, §5.3)
# ---------------------------------------------------------------------------
STYLE_GONGDUI: str = "工对"
STYLE_KUANDUI: str = "宽对"
STYLE_DANGJU: str = "当句对"
STYLE_JIEDUI: str = "借对"
STYLE_LIUSHUI: str = "流水对"
STYLE_FANDUI: str = "反对"
STYLE_WUQING: str = "无情对"

STYLE_TAGS: tuple[str, ...] = (
    STYLE_GONGDUI,
    STYLE_KUANDUI,
    STYLE_DANGJU,
    STYLE_JIEDUI,
    STYLE_LIUSHUI,
    STYLE_FANDUI,
    STYLE_WUQING,
)

# Cross-encoder 3-label style classification head order (§5.3)
RERANK_STYLE_HEADS: tuple[str, ...] = (
    STYLE_FANDUI,
    STYLE_LIUSHUI,
    STYLE_JIEDUI,
)

DEFECT_FULL_HEZHANG: str = "全句合掌"
DEFECT_PARTIAL_YIZHONG: str = "局部意重"
DEFECT_SUSPECT_HEZHANG: str = "疑似合掌"
DEFECT_SAME_POS_REPEAT: str = "联间同位重字"
DEFECT_CROSS_POS_REPEAT: str = "联间异位重字"
DEFECT_PIANKU: str = "偏枯"
DEFECT_TOPO_MISMATCH: str = "未应重字"

DEFECT_TAGS: tuple[str, ...] = (
    DEFECT_FULL_HEZHANG,
    DEFECT_PARTIAL_YIZHONG,
    DEFECT_SUSPECT_HEZHANG,
    DEFECT_SAME_POS_REPEAT,
    DEFECT_CROSS_POS_REPEAT,
    DEFECT_PIANKU,
    DEFECT_TOPO_MISMATCH,
)

# Cross-encoder 3-label semantic defect head order (§5.3)
RERANK_DEFECT_HEADS: tuple[str, ...] = (
    DEFECT_FULL_HEZHANG,
    DEFECT_PARTIAL_YIZHONG,
    DEFECT_PIANKU,
)

# Baseline defect penalty deltas (§1.2)
DEFECT_BASE_DELTAS: dict[str, float] = {
    DEFECT_FULL_HEZHANG: 0.85,
    DEFECT_PARTIAL_YIZHONG: 0.08,     # per occurrence, cap 0.12
    DEFECT_SUSPECT_HEZHANG: 0.03,     # grey zone <= 0.03, never sunk
    DEFECT_SAME_POS_REPEAT: 0.08,     # 0.08 for T0/T1, 0.04 for T2/T3, cap 0.16
    DEFECT_CROSS_POS_REPEAT: 0.03,    # per occurrence, cap 0.06
    DEFECT_PIANKU: 0.06,              # <= 0.08
    DEFECT_TOPO_MISMATCH: 0.26,       # broken intra-line repetition conservation
}

DEFECT_CAPS: dict[str, float] = {
    DEFECT_FULL_HEZHANG: 0.85,
    DEFECT_PARTIAL_YIZHONG: 0.12,
    DEFECT_SUSPECT_HEZHANG: 0.03,
    DEFECT_SAME_POS_REPEAT: 0.16,
    DEFECT_CROSS_POS_REPEAT: 0.06,
    DEFECT_PIANKU: 0.18,
    DEFECT_TOPO_MISMATCH: 0.42,
}

# Tonal tiers & initial attenuation gammas (§1.3)
TIERS: tuple[str, ...] = ("T0", "T1", "T2", "T3")
TIER_GAMMAS: dict[str, float] = {
    "T0": 1.00,
    "T1": 0.92,
    "T2": 0.78,
    "T3": 0.65,
}

# Per-position alignment relation tags (§8.3)
RELATION_TAGS: tuple[str, ...] = ("#", "=", "↔", "⟳", "虚字", "")

# Lexical word structure & symmetric intra-line self-parallelism slot contracts (v0.5.0)
WORD_STRUCTURE_LIANMIAN_TRAD: str = "聯綿"
WORD_STRUCTURE_LIANMIAN_SIMP: str = "联绵"
SELF_PAIR_SLOT_NONE: str = "none"
SELF_PAIR_SLOT_HEAD_0_2: str = "head_0_2"
SELF_PAIR_SLOT_CROSS_2_5: str = "cross_2_5"
SELF_PAIR_SLOT_CROSS_0_3: str = "cross_0_3"
SELF_PAIR_SLOT_TYPES: tuple[str, ...] = (
    SELF_PAIR_SLOT_NONE,
    SELF_PAIR_SLOT_HEAD_0_2,
    SELF_PAIR_SLOT_CROSS_2_5,
    SELF_PAIR_SLOT_CROSS_0_3,
)

# Tag Traditional/Simplified display lookup
TAG_DISPLAY_TRAD: dict[str, str] = {
    "工对": "工對",
    "宽对": "寬對",
    "当句对": "當句對",
    "借对": "借對",
    "流水对": "流水對",
    "反对": "反對",
    "无情对": "無情對",
    "全句合掌": "全句合掌",
    "局部意重": "局部意重",
    "疑似合掌": "疑似合掌",
    "联间同位重字": "聯間同位重字",
    "联间异位重字": "聯間異位重字",
    "偏枯": "偏枯",
    "未应重字": "未應重字",
    "虚字": "虛字",
}

# Default bounded positive composite score weights (§2.3, §5.4)
DEFAULT_WEIGHTS: dict[str, float] = {
    "alpha": 0.45,
    "w_t": 0.50,
    "w_d": 1.00,
    "w_b": 1.00,
    "beta_topo": 0.08,
    "max_bonus_anti": 0.08,
    "min_defect_factor": 0.05,
    "gamma_T0": 1.00,
    "gamma_T1": 0.92,
    "gamma_T2": 0.78,
    "gamma_T3": 0.65,
    "tau_h": 0.70,
    "tau_low": 0.45,
}
