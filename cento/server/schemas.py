"""HTTP / SSE API payload contracts, input validators, and composite score helper.

Single source of truth shared across M7 endpoints (`/api/search`, `/api/explain`,
`/api/line/<id>`, `/api/weights`, `/api/stats`, `/healthz`) and aligned with M8 WebUI.
"""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

from cento.constants import TAG_DISPLAY_TRAD, VALID_LENGTHS

RELATION_LABEL_TRAD_MAP: dict[str, str] = {
    "#": "同類",
    "=": "同義",
    "↔": "反義",
    "⟳": "複字回環",
    "虚字": "虛字豁免",
    "": "",
}

RELATION_LABEL_SIMP_MAP: dict[str, str] = {
    "#": "同类",
    "=": "同义",
    "↔": "反义",
    "⟳": "复字回环",
    "虚字": "虚字豁免",
    "": "",
}


class ValidationError(ValueError):
    """Structured client input validation error mapped to HTTP 400 JSON."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detail: dict[str, Any] = detail or {}

    def to_dict(self) -> ErrorResponseDict:
        return {
            "error": self.code,
            "message": self.message,
            "detail": self.detail,
        }


def is_cjk_hanzi(ch: str) -> bool:
    """Return True iff `ch` is a single CJK Unified/Compatibility Ideograph.

    Strictly rejects punctuation, whitespace, ASCII, digits, symbols, and missing-char boxes (□).
    """
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF      # CJK Unified Ideographs
        or 0x3400 <= cp <= 0x4DBF   # Extension A
        or 0x20000 <= cp <= 0x2A6DF # Extension B
        or 0x2A700 <= cp <= 0x2B73F # Extension C
        or 0x2B740 <= cp <= 0x2B81F # Extension D
        or 0x2B820 <= cp <= 0x2CEAF # Extension E
        or 0x2CEB0 <= cp <= 0x2EBEF # Extension F
        or 0x30000 <= cp <= 0x3134F # Extension G
        or 0x31350 <= cp <= 0x323AF # Extension H & I
        or 0x2EBF0 <= cp <= 0x2EE5F # Extension I
        or 0xF900 <= cp <= 0xFAFF   # CJK Compatibility Ideographs
        or 0x2F800 <= cp <= 0x2FA1F # CJK Compatibility Ideographs Supplement
    )


def validate_poem_line(raw: Any, *, field_name: str = "query") -> str:
    """Validate that input is a non-empty pure 5-char or 7-char CJK verse line."""
    if not isinstance(raw, str):
        raise ValidationError(
            "invalid_type",
            f"欄位 {field_name} 必須為字串",
            detail={"field": field_name},
        )
    cleaned = raw.strip()
    if not cleaned:
        raise ValidationError(
            "empty_query",
            "請輸入五言或七言純漢字詩句（輸入不可為空）",
            detail={"field": field_name, "length": 0},
        )
    bad_chars = [ch for ch in cleaned if not is_cjk_hanzi(ch)]
    if bad_chars:
        raise ValidationError(
            "non_hanzi",
            "僅受理純漢字詩句，請勿包含標點符號、空格、數字或非漢字字符",
            detail={"field": field_name, "invalid_chars": bad_chars[:5]},
        )
    length = len(cleaned)
    if length not in VALID_LENGTHS:
        raise ValidationError(
            "invalid_length",
            f"僅受理五言（5字）或七言（7字）純漢字詩句，當前為 {length} 字",
            detail={"field": field_name, "length": length, "allowed": list(VALID_LENGTHS)},
        )
    return cleaned


def validate_couplet_pair(up: Any, down: Any) -> tuple[str, str]:
    """Validate an upper/lower couplet pair for `/api/explain`."""
    up_clean = validate_poem_line(up, field_name="up")
    down_clean = validate_poem_line(down, field_name="down")
    if len(up_clean) != len(down_clean):
        raise ValidationError(
            "length_mismatch",
            f"上下聯字數必須相等（當前上聯 {len(up_clean)} 字，下聯 {len(down_clean)} 字）",
            detail={"up_length": len(up_clean), "down_length": len(down_clean)},
        )
    return up_clean, down_clean


def compute_composite_score(
    s_syn: float,
    s_sem: float,
    topo_bonus: float,
    tier_gamma: float,
    delta_sum: float,
    bonus_anti: float,
    *,
    alpha: float = 0.45,
    w_t: float = 0.50,
    w_d: float = 1.00,
    w_b: float = 0.08,
) -> float:
    """Isomorphic bounded positive composite score formula (§2.3, capped at `<= 1.0`).

    Matches WebUI client-side slider formula identically:
      s_struct = (1 - alpha) * s_syn + alpha * s_sem + topo_bonus
      score = min(1.0, s_struct * (tier_gamma ** w_t) * max(0.05, 1.0 - w_d * delta_sum) + w_b * bonus_anti)
    """
    s_struct = (1.0 - alpha) * s_syn + alpha * s_sem + topo_bonus
    tone_factor = tier_gamma ** w_t
    defect_factor = max(0.05, 1.0 - w_d * delta_sum)
    return min(1.0, float(s_struct * tone_factor * defect_factor + w_b * bonus_anti))


def to_trad_tags(tags: list[str]) -> list[str]:
    """Map canonical tag keys (`工对`, `反对`, ...) to Traditional display labels (`工對`, `反對`, ...)."""
    return [TAG_DISPLAY_TRAD.get(t, t) for t in tags]


# ---------------------------------------------------------------------------
# TypedDict JSON Contracts
# ---------------------------------------------------------------------------


class ErrorResponseDict(TypedDict):
    error: str
    message: str
    detail: dict[str, Any]


class ProfileCharDict(TypedDict):
    index: int
    char_trad: str
    char_simp: str
    tone: Literal["P", "Z", "A"]
    tone_symbol: Literal["○", "●", "◎"]
    upos: str
    upos_label_trad: str
    upos_label_simp: str
    sem_classes: list[str]
    sem_classes_simp: list[str]


WordStructureTrad = Literal[
    "偏正",
    "主謂",
    "動賓",
    "並列",
    "動補",
    "數名",
    "介賓",
    "聯綿",
    "領字",
    "虛詞",
    "單字",
]

WordStructureSimp = Literal[
    "偏正",
    "主谓",
    "动宾",
    "并列",
    "动补",
    "数名",
    "介宾",
    "联绵",
    "领字",
    "虚词",
    "单字",
]

SelfPairSlotType = Literal["none", "head_0_2", "cross_2_5", "cross_0_3"]


class ProfileWordDict(TypedDict):
    span: list[int]
    text_trad: str
    text_simp: str
    upos: str
    upos_label_trad: str
    upos_label_simp: str
    structure_trad: WordStructureTrad | str
    structure_simp: WordStructureSimp | str


class SelfPairDict(TypedDict):
    active: bool
    kind: Literal["none", "antonym", "parallel"]
    slot_type: NotRequired[SelfPairSlotType | str]
    label_trad: str
    label_simp: str
    positions: list[int]
    is_vo_parallel: NotRequired[bool]


class ProfileEventDict(TypedDict):
    query_raw: str
    norm_text: str
    text_trad: str
    text_simp: str
    length: int
    inferred_role: Literal["up", "down"]
    role_flipped: bool
    role_label_trad: str
    role_label_simp: str
    target_bucket: Literal["5_P", "5_Z", "7_P", "7_Z"]
    can_flip_role: bool
    ambiguous_simp_notes: list[str]
    rhythm_str: str
    intra_topo_id: int
    latency_ms: float
    chars: list[ProfileCharDict]
    words: NotRequired[list[ProfileWordDict]]
    segments: NotRequired[list[str]]
    self_pair: NotRequired[SelfPairDict]


class RecallPreviewItemDict(TypedDict):
    line_id: int
    poem_id: int
    text_trad: str
    text_simp: str
    author: str
    author_simp: str
    dynasty: str
    title: str
    title_simp: str
    recall_score: float
    channels: list[str]


class RecallEventDict(TypedDict):
    count: int
    target_bucket: str
    channel_counts: dict[str, int]
    latency_ms: float
    preview_top10: list[RecallPreviewItemDict]


class CharGridCellDict(TypedDict):
    pos: int
    up_char_trad: str
    up_char_simp: str
    down_char_trad: str
    down_char_simp: str
    up_upos: str
    down_upos: str
    up_label_trad: str
    up_label_simp: str
    down_label_trad: str
    down_label_simp: str
    upos_match: bool
    upos_match_level: Literal["exact", "broad", "mismatch"]
    upos_match_label_trad: Literal["詞性相稱", "謂詞通對", "名物通對", "虛詞通對", "—"]
    upos_match_label_simp: Literal["词性相称", "谓词通对", "名物通对", "虚词通对", "—"]
    repeat_conflict: bool
    sem_match: bool
    up_tone: str
    down_tone: str
    up_tone_symbol: str
    down_tone_symbol: str
    tone_rel: Literal["match", "mismatch", "flexible"]
    tone_match: bool
    relation_tag: str
    relation_label_trad: str
    relation_label_simp: str


class DefectDetailDict(TypedDict):
    code: str
    badge_trad: str
    badge_simp: str
    chars_trad: str
    chars_simp: str
    up_positions: list[int]
    down_positions: list[int]


class BorrowNoteDict(TypedDict):
    pos: int
    side: Literal["up", "down"]
    char_trad: str
    char_simp: str
    note_trad: str
    note_simp: str


class TriLayerDict(TypedDict):
    form_trad: str
    form_simp: str
    relation_trad: str
    relation_simp: str
    reading_trad: str
    reading_simp: str
    borrow_notes: list[BorrowNoteDict]


class ScoredCandidateDict(TypedDict, total=False):
    line_id: int
    poem_id: int
    candidate_role: Literal["up", "down", "pair"]
    text_trad: str
    text_simp: str
    up_text_trad: str
    up_text_simp: str
    down_text_trad: str
    down_text_simp: str
    author: str
    author_simp: str
    dynasty: str
    title: str
    title_simp: str
    s_syn: float
    s_sem: float
    topo_bonus: float
    intra_topo_valid: bool
    tier: Literal["T0", "T1", "T2", "T3"]
    tier_gamma: float
    delta_sum: float
    bonus_anti: float
    total_score: float
    styles: list[str]
    styles_trad: list[str]
    defects: list[str]
    defects_trad: list[str]
    defect_details: list[DefectDetailDict]
    tri_layer: TriLayerDict
    is_same_poem: bool
    is_origin_couplet: bool
    origin_is_parallel: bool
    feedback_verdict: Literal["up", "down"] | None
    has_variant: bool
    char_grid: list[CharGridCellDict]


class TopoSummaryDict(TypedDict):
    has_query_topo: bool
    intra_topo_id: int
    exact_bucket_count: int
    qualified_count: int
    strict_topo_active: bool
    note_trad: str
    note_simp: str


class RerankEventDict(TypedDict, total=False):
    degraded: bool
    degrade_reason: str | None
    latency_ms: float
    weights: dict[str, Any]
    candidates: list[ScoredCandidateDict]
    origin_couplets: list[ScoredCandidateDict]
    topo_summary: TopoSummaryDict | None
    feedback_summary: dict[str, Any]


class ExplainResponseDict(ScoredCandidateDict):
    degraded: bool
    degrade_reason: str | None
    latency_ms: float
    weights: dict[str, Any]
    up_profile: ProfileEventDict
    down_profile: ProfileEventDict
    tail_tone_valid: bool
    roles_reversed: bool
    tail_diagnostic: str | None
    diagnostics: list[str]
    score_breakdown: dict[str, float]


class PoemLineItemDict(TypedDict):
    line_id: int | None
    index: int
    couplet_idx: int
    side: int
    text_trad: str
    text_simp: str
    is_highlighted: bool


class LvsuiInfoDict(TypedDict):
    lvsui_id: int
    volume: int
    category: str
    meter: int
    title: str
    title_simp: str
    author: str
    author_simp: str
    edit_distance: int
    fanghui_comment: str
    fanghui_comment_simp: str


class LineVariantDict(TypedDict):
    line_id: int
    source: str
    variant_text_trad: str
    variant_text_simp: str
    diff_positions: list[int]


class LineDetailResponseDict(TypedDict):
    line_id: int
    poem_id: int
    dynasty: str
    author: str
    author_simp: str
    title: str
    title_simp: str
    volume: str
    text_trad: str
    text_simp: str
    highlight_index: int
    lines: list[PoemLineItemDict]
    full_text_trad: str
    full_text_simp: str
    lvsui_info: LvsuiInfoDict | None
    variants: list[LineVariantDict]


class CacheStatsDict(TypedDict):
    size: int
    maxsize: int
    hits: int
    misses: int
    hit_rate: float


class HealthzResponseDict(TypedDict):
    status: Literal["ok", "degraded", "starting"]
    warmed_up: bool
    degraded_mode: bool
    rss_mb: float
    uptime_sec: float
    onnx_threads: int
    rerank_concurrency_limit: int
    buckets: dict[str, int]
    caches: dict[str, CacheStatsDict]
    corpus: dict[str, int]
