"""Bounded positive composite scorer, 3-tier UPOS alignment, phrase gating & F/S/ρ tri-layer builder (§2.3, §8.2–§8.3).

Single source of truth producing `ScoredCandidateDict` and `ExplainResponseDict` payloads
isomorphic with `cento/server/schemas.py` and WebUI client-side slider reranking:
    S_struct(alpha) = (1 - alpha) * s_syn + alpha * s_sem + beta_topo * intra_topo_valid
    Score = min(1.0, S_struct(alpha) * (tier_gamma ** w_t) * max(0.05, 1.0 - w_d * delta_sum) + w_b * bonus_anti)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import opencc

from cento.constants import (
    CLASSICAL_NEG_CHARS,
    COARSE_UPOS,
    COARSE_UPOS_LABELS_SIMP,
    COARSE_UPOS_LABELS_TRAD,
    CONTENT_UPOS_IDS,
    DEFECT_CROSS_POS_REPEAT,
    DEFECT_FULL_HEZHANG,
    DEFECT_PIANKU,
    DEFECT_SAME_POS_REPEAT,
    DEFECT_SUSPECT_HEZHANG,
    DEFECT_TOPO_MISMATCH,
    FUNCTION_CHARS,
    FUNCTION_UPOS_IDS,
    SAME_POS_EXEMPT_PARTICLES,
    SELF_PAIR_SLOT_CROSS_0_3,
    SELF_PAIR_SLOT_CROSS_2_5,
    SELF_PAIR_SLOT_HEAD_0_2,
    SEM_BIT_COLOR_LIGHT,
    SEM_BIT_EMOTION_SENSE,
    SEM_BIT_GEOGRAPHY,
    SEM_BIT_HUMAN_BODY,
    SEM_BIT_LIT_OFFICE,
    SEM_BIT_NUMBER_MEAS,
    SEM_BIT_STEM_PROPER,
    SEMANTIC_SHORT_LABELS_SIMP,
    SEMANTIC_SHORT_LABELS_TRAD,
    STYLE_DANGJU,
    STYLE_FANDUI,
    STYLE_GONGDUI,
    STYLE_JIEDUI,
    STYLE_KUANDUI,
    STYLE_LIUSHUI,
    STYLE_WUQING,
    TAG_DISPLAY_TRAD,
    TIER_GAMMAS,
    WEIGHTS_JSON_PATH,
)
from cento.profile.semantics import detect_prepositional_frame_slots
from cento.profile.upos import (
    CANONICAL_RHYTHMS,
    CLASSICAL_LIANMIAN_UPOS,
    _COORDINATE_TAIL2_NOUNS,
    _FIXED_CLASSICAL_NOUN_COMPOUNDS,
    resolve_lexical_word_spans,
)
from cento.recall.borrow_dict import (
    BorrowDictionary,
    GEM_METAL_CHARS,
    PURE_COLOR_CHARS,
    get_default_borrow_dict,
)
from cento.recall.buckets import expand_to_macro_domain
from cento.scoring.defects import (
    DefectAnalysis,
    LIUSHUI_CORRELATIVE_PAIRS,
    LexicalKnowledgeBase,
    _get_static_char_sem_mask,
    _share_macro_domain,
    analyze_couplet_relations,
    canonical_topo_pattern,
    content_rep_groups,
    detect_line_self_pair,
    evaluate_intra_topology,
    evaluate_pair_dangju,
    get_default_lexical_kb,
    is_clause_final_particle_tail,
)
from cento.scoring.tiers import TierAnalysis, evaluate_tonal_tier

_T2S = opencc.OpenCC("t2s")

_VERB_COMPLEMENT_CHARS: frozenset[str] = frozenset("過上下落入盡遍破倒却定到成開去")

# Sentence-final color/luminous nominal-stative characters compatible with `ADJ` at line tail (`翠/清`)
_TAIL_COLOR_STATE_CHARS: frozenset[str] = frozenset("翠綠紅紫青白碧黃丹朱蒼玄素緋茜皓")

# Classical single-char nominal classifiers (`數詞 + 名量詞 + 名詞 -> NOUN`, e.g. `一層樓`)
_NUMERAL_HEAD_CHARS: frozenset[str] = frozenset("一二三四五六七八九十百千萬億半幾數雙兩")
_NOMINAL_MEASURE_CHARS: frozenset[str] = frozenset(
    "里層重片點曲杯枝朵葉尺丈頃畝步載年日夜聲行家處峰溪川陣場番盞首"
)

# Phrase-construction subcategorization lexicons for strict `工對` gating (Issue #7 §1.3 & §3)
_PERCEPTION_MENTAL_LEAD_VERBS: frozenset[str] = frozenset(
    "見看聞聽知覺愁怕恐喜愛恨思念望視觀道說言疑識記憐惜驚畏"
)
_BODY_ARTIFACT_VO_VERBS: frozenset[str] = frozenset(
    "開低回舉拂拍揮攜抱倚掩閉斂折摘採拔推敲投掛捲舒傾倒垂拭搔整斂叉袖"
)
_BODY_ARTIFACT_VO_NOUNS: frozenset[str] = frozenset(
    "口頭首眉眼手袖衣門窗戶杯樽劍簾扇筆足膝腰襟袂冠杖琴書帆棹鞍轡"
)
_GRADUAL_ASPECT_ADVS: frozenset[str] = frozenset("漸已初乍將方正欲轉逾益")
_RESTRICTIVE_FOCUS_ADVS: frozenset[str] = frozenset("但只唯惟獨空徒漫浪聊偏")
_INTRANS_CHANGE_PREDS: frozenset[str] = frozenset("老衰深寒晚暮遠稀暗明冷暖瘦病醒醉熟落殘歇盡久")
_TRANS_COGNITIVE_VERBS: frozenset[str] = frozenset("知見聞看思求愛惜識記道說言謀貪圖誇憐憂")
_FREQ_REPEAT_ADVS: frozenset[str] = frozenset("頻屢數常每再重疊")
_DAYTIME_PERIOD_MODS: frozenset[str] = frozenset("朝暮晨夕晝夜早晚晏宵午旦")

# Bits 0..14 cover all 15 non-generic nominal/attribute/emotion-sense semantic domains
# (including `bit 14 = 0x4000 情志感官` for `鳥性/人心`; excludes only `bit 15 = 0x8000 動作性狀`).
_NON_ACTION_SEM_MASK: int = 0x7FFF
_HUMAN_DOMAIN_MASK: int = SEM_BIT_HUMAN_BODY | SEM_BIT_LIT_OFFICE | SEM_BIT_EMOTION_SENSE

_NON_PARALLEL_ORIGIN_DEFECTS: frozenset[str] = frozenset(
    {
        DEFECT_FULL_HEZHANG,
        DEFECT_SAME_POS_REPEAT,
        DEFECT_PIANKU,
        DEFECT_TOPO_MISMATCH,
    }
)

RELATION_LABEL_TRAD: dict[str, str] = {
    "#": "同類",
    "=": "同義",
    "↔": "反義",
    "⟳": "複字回環",
    "虚字": "虛字豁免",
    "": "",
}
RELATION_LABEL_SIMP: dict[str, str] = {
    "#": "同类",
    "=": "同义",
    "↔": "反义",
    "⟳": "复字回环",
    "虚字": "虚字豁免",
    "": "",
}

_UPOS_COMPAT: tuple[tuple[float, ...], ...] = (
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


def is_origin_couplet_parallel(styles: Sequence[str], defects: Sequence[str]) -> bool:
    """Return True iff a couplet possesses parallel `工對` / `寬對` form without hard structural defects."""
    has_parallel_style = (STYLE_GONGDUI in styles) or (STYLE_KUANDUI in styles)
    has_hard_defect = any(d in _NON_PARALLEL_ORIGIN_DEFECTS for d in defects)
    return bool(has_parallel_style and not has_hard_defect)


def load_weights(weights_path: Path | str | None = None) -> dict[str, Any]:
    """Load calibrated scoring parameters from `config/weights.json` with safe defaults."""
    path = Path(weights_path) if weights_path else WEIGHTS_JSON_PATH
    base: dict[str, Any] = {
        "alpha": 0.45,
        "w_t": 0.50,
        "w_d": 1.00,
        "w_b": 0.08,
        "beta_topo": 0.08,
        "min_defect_factor": 0.05,
        "tier_gammas": dict(TIER_GAMMAS),
        "gamma_T0": 1.00,
        "gamma_T1": 0.92,
        "gamma_T2": 0.78,
        "gamma_T3": 0.65,
        "tau_h": 0.70,
        "tau_low": 0.45,
        "tau_ccpoem_suspected": 0.78,
    }
    if path.is_file():
        loaded = json.loads(path.read_text("utf-8"))
        base.update(loaded)
        tg = dict(base.get("tier_gammas", TIER_GAMMAS))
        for t in ("T0", "T1", "T2", "T3"):
            if f"gamma_{t}" in loaded and "tier_gammas" not in loaded:
                tg[t] = float(loaded[f"gamma_{t}"])
            base[f"gamma_{t}"] = float(tg.get(t, TIER_GAMMAS[t]))
        base["tier_gammas"] = tg
    return base


def compute_bounded_score(
    *,
    s_syn: float,
    s_sem: float,
    topo_bonus: float,
    tier_gamma: float,
    delta_sum: float,
    bonus_anti: float,
    alpha: float = 0.45,
    w_t: float = 0.50,
    w_d: float = 1.00,
    w_b: float = 0.08,
    min_defect_factor: float = 0.05,
) -> float:
    """Bounded positive composite score (§2.3, capped at `<= 1.0`), 100% isomorphic with `schemas.compute_composite_score`."""
    s_struct = (1.0 - alpha) * float(s_syn) + alpha * float(s_sem) + float(topo_bonus)
    tone_factor = float(tier_gamma) ** float(w_t)
    defect_factor = max(float(min_defect_factor), 1.0 - float(w_d) * float(delta_sum))
    return min(1.0, float(s_struct * tone_factor * defect_factor + float(w_b) * float(bonus_anti)))


@dataclass(slots=True)
class _LineView:
    """Normalized adapter view over `LineProfile`, `RecallCandidate`, or `dict`."""

    line_id: int
    poem_id: int
    text_trad: str
    text_simp: str
    length: int
    role: str
    tone_bits: tuple[int, ...]
    coarse_upos: tuple[int, ...]
    sem_masks: tuple[int, ...]
    func_mask: int
    has_neg: bool
    rhythm_id: int
    intra_topo_id: int
    word_spans: tuple[tuple[int, int], ...] | None
    author: str
    author_simp: str
    dynasty: str
    title: str
    title_simp: str
    has_variant: bool
    ccpoem_cos: float
    channels: tuple[str, ...] = ()
    is_same_poem: bool = False
    is_origin_couplet: bool = False


def _spans_from_rhythm_id(rhythm_id: int, length: int) -> tuple[tuple[int, int], ...] | None:
    if 0 <= rhythm_id < len(CANONICAL_RHYTHMS):
        parts = [int(p) for p in CANONICAL_RHYTHMS[rhythm_id].split("-")]
        if sum(parts) == length:
            spans: list[tuple[int, int]] = []
            cur = 0
            for step in parts:
                spans.append((cur, cur + step))
                cur += step
            return tuple(spans)
    return None


def _to_simp_char_aligned(text_trad: str) -> str:
    simp = _T2S.convert(text_trad)
    if len(simp) == len(text_trad):
        return simp
    return "".join(_T2S.convert(ch)[0] if _T2S.convert(ch) else ch for ch in text_trad)


def _normalize_nominal_classifiers(
    text: str,
    coarse_upos: tuple[int, ...],
) -> tuple[int, ...]:
    """Ensure `NUM + classical classifier + NOUN/PROPN` (e.g. `一層樓`) maps the classifier to `0 (NOUN)`."""
    L = min(len(text), len(coarse_upos))
    if L < 3:
        return coarse_upos
    out: list[int] | None = None
    for i in range(1, L - 1):
        if (
            coarse_upos[i] == 3
            and text[i] in _NOMINAL_MEASURE_CHARS
            and (coarse_upos[i - 1] == 5 or text[i - 1] in _NUMERAL_HEAD_CHARS)
            and coarse_upos[i + 1] in (0, 1)
        ):
            if out is None:
                out = list(coarse_upos)
            out[i] = 0
    return tuple(out) if out is not None else coarse_upos


def _adapt_line(obj: Any, default_role: str = "down") -> _LineView:
    if isinstance(obj, Mapping):
        get = obj.get
    else:
        def get(k: str, default: Any = None) -> Any:
            return getattr(obj, k, default)

    text_trad = str(get("norm_text") or get("text_trad") or get("text") or "")
    L = int(get("length") or len(text_trad))
    text_trad = text_trad[:L]
    raw_simp = get("text_simp")
    text_simp = str(raw_simp) if (raw_simp and len(str(raw_simp)) == L) else _to_simp_char_aligned(text_trad)

    tone_bits = tuple(int(x) for x in (get("tone_bits") or (3,) * L)[:L])
    raw_upos = tuple(int(x) for x in (get("coarse_upos") or (0,) * L)[:L])
    coarse_upos = _normalize_nominal_classifiers(text_trad, raw_upos)
    sem_masks = tuple(int(x) for x in (get("sem_masks") or (0,) * L)[:L])
    func_mask = int(get("func_mask") or 0)
    has_neg = bool(get("has_neg_polarity", False) or get("neg_flag", 0))
    if not has_neg and any(ch in ("無", "莫", "不", "未", "非", "靡") for ch in text_trad):
        has_neg = True

    rhythm_id = int(get("rhythm_id", 0))
    spans_raw = get("word_spans")
    spans = (
        tuple((int(a), int(b)) for a, b in spans_raw)
        if spans_raw
        else _spans_from_rhythm_id(rhythm_id, L)
    )
    raw_channels = get("channels")
    channels = tuple(str(ch) for ch in raw_channels) if raw_channels else ()

    author = str(get("author") or "")
    author_simp = str(get("author_simp") or (_T2S.convert(author) if author else ""))
    title = str(get("title") or "")
    title_simp = str(get("title_simp") or (_T2S.convert(title) if title else ""))

    return _LineView(
        line_id=int(get("line_id", -1)),
        poem_id=int(get("poem_id", -1)),
        text_trad=text_trad,
        text_simp=text_simp,
        length=L,
        role=str(get("inferred_role") or get("role") or default_role),
        tone_bits=tone_bits,
        coarse_upos=coarse_upos,
        sem_masks=sem_masks,
        func_mask=func_mask,
        has_neg=has_neg,
        rhythm_id=rhythm_id,
        intra_topo_id=int(get("intra_topo_id", 0)),
        word_spans=spans,
        author=author,
        author_simp=author_simp,
        dynasty=str(get("dynasty") or ""),
        title=title,
        title_simp=title_simp,
        has_variant=bool(get("has_variant", False)),
        ccpoem_cos=float(get("ccpoem_cos", 0.0)),
        channels=channels,
        is_same_poem=bool(get("is_same_poem", False)),
        is_origin_couplet=bool(get("is_origin_couplet", False)),
    )


def _is_tail_color_state_pair(uc: str, u_id: int, dc: str, d_id: int) -> bool:
    """Return True when line-tail pairs a luminous/color nominal-stative char (`翠/綠/紅/...`) with `ADJ/VERB` (`清`)."""
    u_is_col = uc in _TAIL_COLOR_STATE_CHARS and u_id in (0, 2, 3)
    d_is_col = dc in _TAIL_COLOR_STATE_CHARS and d_id in (0, 2, 3)
    return bool(
        (u_is_col and (d_id in (2, 3) or d_is_col))
        or (d_is_col and (u_id in (2, 3) or u_is_col))
    )


def _is_tail3_attributive_np_vs_lead_vo(up: _LineView, down: _LineView) -> bool:
    """Detect tail-3 `[L-3:L]` 3-char attributive NP (`舊湖海`) vs `1+2` verbal/prep lead (`困路岐/葬洛陽`)."""
    L = min(up.length, down.length)
    if L not in (5, 7):
        return False
    t0 = L - 3
    u_upos, d_upos = up.coarse_upos, down.coarse_upos
    if u_upos[t0 + 2] not in (0, 1) or d_upos[t0 + 2] not in (0, 1):
        return False
    u_is_attr_np = u_upos[t0] in (0, 1, 3, 5) and u_upos[t0 + 1] in (0, 1, 5)
    d_is_attr_np = d_upos[t0] in (0, 1, 3, 5) and d_upos[t0 + 1] in (0, 1, 5)
    u_is_lead_vo = u_upos[t0] in (2, 8) and u_upos[t0 + 1] in (0, 1, 3, 5, 6)
    d_is_lead_vo = d_upos[t0] in (2, 8) and d_upos[t0 + 1] in (0, 1, 3, 5, 6)
    return bool((u_is_attr_np and d_is_lead_vo) or (d_is_attr_np and u_is_lead_vo))


def _find_line_lianmian_spans(text: str) -> list[tuple[int, int]]:
    L = len(text)
    order = (0, 2, 3, 1) if L == 5 else ((0, 2, 5, 4, 1, 3) if L == 7 else tuple(range(max(0, L - 1))))
    used = [False] * L
    found: list[tuple[int, int]] = []
    for s in order:
        if s + 1 < L and not used[s] and not used[s + 1] and text[s : s + 2] in CLASSICAL_LIANMIAN_UPOS:
            used[s] = True
            used[s + 1] = True
            found.append((s, s + 2))
    return found


def _has_lianmian_construct_mismatch(up: _LineView, down: _LineView) -> bool:
    """Return True if an indivisible Lianmian word pairs against a non-Lianmian decomposable/misaligned phrase."""
    L = min(up.length, down.length)
    if L not in (5, 7):
        return False
    u_lms = set(_find_line_lianmian_spans(up.text_trad[:L]))
    d_lms = set(_find_line_lianmian_spans(down.text_trad[:L]))
    asym_lms = u_lms ^ d_lms
    if not asym_lms:
        return False
    u_lex = set(resolve_lexical_word_spans(L, up.word_spans, up.coarse_upos)) if up.word_spans else set()
    d_lex = set(resolve_lexical_word_spans(L, down.word_spans, down.coarse_upos)) if down.word_spans else set()
    for s, e in asym_lms:
        opp = down if (s, e) in u_lms else up
        opp_lex = d_lex if (s, e) in u_lms else u_lex
        if opp_lex and (s, e) not in opp_lex:
            return True
        c0 = min(11, max(0, opp.coarse_upos[s]))
        c1 = min(11, max(0, opp.coarse_upos[s + 1]))
        if c0 != c1 and not ({c0, c1} <= {0, 1}):
            return True
    return False


def _has_homophone_or_cross_domain_borrow(
    borrow_dict: BorrowDictionary,
    up_text: str,
    down_text: str,
    orig_up_sems: Sequence[int],
    orig_down_sems: Sequence[int],
    borrow_hits: Mapping[int, int] | None,
) -> bool:
    """Return True if any active borrow hit relies on a cross-domain homophone (`露↔鷺`, `珠→朱`, `楊→羊`, `鴻→紅`)
    or cross-class Duiyun pun rather than same-character polysemy (`尋常`, `咫尺`, `白首`, `青春`).
    """
    if not borrow_hits:
        return False
    L = min(len(up_text), len(down_text), len(orig_up_sems), len(orig_down_sems))
    polysemy_positions: set[int] = set()
    for i in range(L - 1):
        u_sub = up_text[i : i + 2]
        d_sub = down_text[i : i + 2]
        if u_sub == d_sub:
            continue
        u_w = borrow_dict.word_borrows.get(u_sub)
        d_w = borrow_dict.word_borrows.get(d_sub)
        if u_w is not None:
            for off in (0, 1):
                pos = i + off
                if pos in borrow_hits:
                    hm_p = int(borrow_hits[pos])
                    if (u_w[0][off] & int(orig_down_sems[pos]) & hm_p) != 0:
                        polysemy_positions.add(pos)
        if d_w is not None:
            for off in (0, 1):
                pos = i + off
                if pos in borrow_hits:
                    hm_p = int(borrow_hits[pos])
                    if (d_w[0][off] & int(orig_up_sems[pos]) & hm_p) != 0:
                        polysemy_positions.add(pos)

    for pos, hit_mask in borrow_hits.items():
        if pos in polysemy_positions or not (0 <= pos < L):
            continue
        hm = int(hit_mask)
        uc, dc = up_text[pos], down_text[pos]
        u_mc = borrow_dict.mc_entries.get(uc)
        d_mc = borrow_dict.mc_entries.get(dc)
        u_homo = bool(
            u_mc is not None
            and u_mc.homophone is not None
            and (u_mc.borrowed_mask & hm) != 0
            and (
                (int(orig_up_sems[pos]) & hm) == 0
                or (u_mc.trigger_on_pure_color_partner and dc in PURE_COLOR_CHARS and dc not in GEM_METAL_CHARS)
            )
        )
        d_homo = bool(
            d_mc is not None
            and d_mc.homophone is not None
            and (d_mc.borrowed_mask & hm) != 0
            and (
                (int(orig_down_sems[pos]) & hm) == 0
                or (d_mc.trigger_on_pure_color_partner and uc in PURE_COLOR_CHARS and uc not in GEM_METAL_CHARS)
            )
        )
        if u_homo or d_homo:
            return True
        u_poly1 = bool(u_mc is not None and u_mc.homophone is None and (u_mc.borrowed_mask & hm) != 0)
        d_poly1 = bool(d_mc is not None and d_mc.homophone is None and (d_mc.borrowed_mask & hm) != 0)
        if not (u_poly1 or d_poly1):
            return True
    return False


@dataclass(slots=True, frozen=True)
class _PosUposDetail:
    match: bool
    level: Literal["exact", "broad", "mismatch"]
    label_trad: Literal["詞性相稱", "謂詞通對", "名物通對", "虛詞通對", "—"]
    label_simp: Literal["词性相称", "谓词通对", "名物通对", "虚词通对", "—"]
    is_tail_color_exempt: bool = False


def _compute_position_upos_details(
    up: _LineView,
    down: _LineView,
    borrow_hits: Mapping[int, int] | None = None,
    topo_positions: set[int] | None = None,
    wuqing_static_positions: set[int] | None = None,
    dangju_positions: set[int] | None = None,
) -> tuple[list[_PosUposDetail], float, bool, bool]:
    """Single source of truth for 3-tier UPOS alignment (`exact`, `broad`, `mismatch`)."""
    L = min(up.length, down.length)
    if L == 0:
        return [], 1.0, False, False

    u_tail_part = is_clause_final_particle_tail(up.text_trad[:L], up.coarse_upos, up.sem_masks)
    d_tail_part = is_clause_final_particle_tail(down.text_trad[:L], down.coarse_upos, down.sem_masks)
    tail_part_mismatch = u_tail_part != d_tail_part

    u_f_mark, u_nom_slots = detect_prepositional_frame_slots(up.text_trad[:L])
    d_f_mark, d_nom_slots = detect_prepositional_frame_slots(down.text_trad[:L])
    both_framed = bool(u_nom_slots and d_nom_slots)
    tail3_np_vo_split = _is_tail3_attributive_np_vs_lead_vo(up, down)
    t0_tail3 = L - 3

    details: list[_PosUposDetail] = []
    for i in range(L):
        u_id = min(11, max(0, up.coarse_upos[i]))
        d_id = min(11, max(0, down.coarse_upos[i]))
        uc = up.text_trad[i]
        dc = down.text_trad[i]
        is_wq_pos = bool(wuqing_static_positions and i in wuqing_static_positions)
        in_dangju = bool(dangju_positions and i in dangju_positions)

        if i == L - 1 and tail_part_mismatch and not is_wq_pos:
            details.append(_PosUposDetail(False, "mismatch", "—", "—"))
            continue

        # Special exempt / exact structural alignment slots
        if (
            (borrow_hits is not None and i in borrow_hits)
            or is_wq_pos
            or (topo_positions is not None and i in topo_positions)
            or (both_framed and ((i in u_nom_slots and i in d_nom_slots) or (i in u_f_mark and i in d_f_mark)))
            or (i == L - 1 and u_tail_part and d_tail_part)
        ):
            details.append(_PosUposDetail(True, "exact", "詞性相稱", "词性相称"))
            continue

        # Tail-3 `3-char attributive NP (舊湖海)` vs `1+2 verbal/prep lead (困路岐/葬洛陽)` hard split at `L - 3`
        if i == t0_tail3 and tail3_np_vo_split and not in_dangju:
            details.append(_PosUposDetail(False, "mismatch", "—", "—"))
            continue

        # Disyllabic modifier-noun head check vs VO predicate head split
        mod_check_slots = (0, 2, 3) if L == 5 else (0, 2, 5)
        if i in mod_check_slots and i + 1 < L:
            u_next = min(11, max(0, up.coarse_upos[i + 1]))
            d_next = min(11, max(0, down.coarse_upos[i + 1]))
            is_tail2_slot = (L == 5 and i == 3) or (L == 7 and i == 5)
            tail2_paired = not is_tail2_slot or (
                up.coarse_upos[i - 1] in (2, 4, 7, 8) and down.coarse_upos[i - 1] in (2, 4, 7, 8)
            )
            if tail2_paired and u_next in (0, 1) and d_next in (0, 1) and u_id in (0, 1, 3) and d_id in (0, 1, 3):
                details.append(_PosUposDetail(True, "exact", "詞性相稱", "词性相称"))
                continue
            if i in (0, 2) and not in_dangju and (
                (u_id == 3 and u_next in (0, 1) and d_id == 2)
                or (d_id == 3 and d_next in (0, 1) and u_id == 2)
            ):
                details.append(_PosUposDetail(False, "mismatch", "—", "—"))
                continue

        # Exact same coarse UPOS category
        if u_id == d_id and u_id != 11:
            details.append(_PosUposDetail(True, "exact", "詞性相稱", "词性相称"))
            continue

        # Broad Tier 1a: Sentence-final color/luminous nominal-stative char vs ADJ/VERB (`翠` vs `清`)
        if i == L - 1 and _is_tail_color_state_pair(uc, u_id, dc, d_id):
            details.append(_PosUposDetail(True, "broad", "謂詞通對", "谓词通对", is_tail_color_exempt=True))
            continue

        # Broad Tier 1b: Predicate cross-UPOS (`VERB <-> ADJ`)
        if (u_id, d_id) in ((2, 3), (3, 2)):
            details.append(_PosUposDetail(True, "broad", "謂詞通對", "谓词通对"))
            continue

        # Broad Tier 2: Common noun <-> Proper noun (`NOUN <-> PROPN`)
        if (u_id, d_id) in ((0, 1), (1, 0)):
            details.append(_PosUposDetail(True, "broad", "名物通對", "名物通对"))
            continue

        # Broad Tier 3: Lead auxiliary/adverb & function-word cross-alignment (`AUX <-> ADV`, `2-2-1-2` lead, `可 <-> 誰`)
        is_lead_aux_adv = (u_id, d_id) in ((4, 7), (7, 4))
        is_rhy8_lead = (
            L == 7
            and i == 4
            and up.rhythm_id == 8
            and down.rhythm_id == 8
            and min(11, max(0, up.coarse_upos[6])) in (0, 1)
            and min(11, max(0, down.coarse_upos[6])) in (0, 1)
            and u_id in (2, 4, 7, 8)
            and d_id in (2, 4, 7, 8)
        )
        is_func_pair = (
            i != L - 1
            and uc != dc
            and (u_id in FUNCTION_UPOS_IDS or uc in FUNCTION_CHARS or uc in CLASSICAL_NEG_CHARS)
            and (d_id in FUNCTION_UPOS_IDS or dc in FUNCTION_CHARS or dc in CLASSICAL_NEG_CHARS)
        )
        if is_lead_aux_adv or is_rhy8_lead or is_func_pair:
            details.append(_PosUposDetail(True, "broad", "虛詞通對", "虚词通对"))
            continue

        # Broad Tier 4: Symmetric `當句自對` slot cross-line relaxation (`[0:2]<->[2:4]` self-paired on both sides)
        if in_dangju and u_id in CONTENT_UPOS_IDS and d_id in CONTENT_UPOS_IDS:
            if u_id in (2, 3) or d_id in (2, 3):
                details.append(_PosUposDetail(True, "broad", "謂詞通對", "谓词通对"))
            else:
                details.append(_PosUposDetail(True, "broad", "名物通對", "名物通对"))
            continue

        if _UPOS_COMPAT[u_id][d_id] >= 0.70:
            details.append(_PosUposDetail(True, "broad", "詞性相稱", "词性相称"))
        else:
            details.append(_PosUposDetail(False, "mismatch", "—", "—"))

    u_tail_id = min(11, max(0, up.coarse_upos[L - 1]))
    d_tail_id = min(11, max(0, down.coarse_upos[L - 1]))
    if tail_part_mismatch:
        tail_compat = 0.0
    elif u_tail_part and d_tail_part:
        tail_compat = 1.0
    elif _is_tail_color_state_pair(up.text_trad[L - 1], u_tail_id, down.text_trad[L - 1], d_tail_id):
        tail_compat = 0.88
    else:
        tail_compat = float(_UPOS_COMPAT[u_tail_id][d_tail_id])
    return details, tail_compat, u_tail_part, d_tail_part


def _evaluate_gongdui_phrase_and_nominal_coherence(
    up: _LineView,
    down: _LineView,
    *,
    borrow_hits: Mapping[int, int] | None,
    topo_positions: set[int] | None,
    dangju_active: bool,
) -> tuple[bool, bool]:
    """Check subtle phrase-construction splits & core nominal fine-domain coherence for `工對` gating.

    Returns `(gongdui_phrase_mismatch, nominal_gongdui_ok)`.
    """
    L = min(up.length, down.length)
    if L not in (5, 7):
        return False, True

    u_txt, d_txt = up.text_trad, down.text_trad
    u_upos, d_upos = up.coarse_upos, down.coarse_upos
    u_sems, d_sems = up.sem_masks, down.sem_masks
    b_set = set(borrow_hits.keys()) if borrow_hits else set()
    t_set = set(topo_positions) if topo_positions else set()

    phrase_split = False

    # 1. Tail 3-char `[L-3 : L]` construction split:
    #    `1-2` perception/mental verb + subject-predicate clause (`見-春羞`)
    #    vs `2-1` physical verb-object + intransitive action (`開口-笑`, `低頭-思`, `拂衣-去`)
    t0 = L - 3
    if u_upos[t0] == 2 and d_upos[t0] == 2 and u_upos[t0 + 1] in (0, 1) and d_upos[t0 + 1] in (0, 1):
        u_is_12_perc = u_txt[t0] in _PERCEPTION_MENTAL_LEAD_VERBS and u_upos[t0 + 2] in (2, 3)
        d_is_12_perc = d_txt[t0] in _PERCEPTION_MENTAL_LEAD_VERBS and d_upos[t0 + 2] in (2, 3)
        u_is_21_vo = (
            u_txt[t0] in _BODY_ARTIFACT_VO_VERBS
            and u_txt[t0 + 1] in _BODY_ARTIFACT_VO_NOUNS
            and u_upos[t0 + 2] in (2, 3)
        )
        d_is_21_vo = (
            d_txt[t0] in _BODY_ARTIFACT_VO_VERBS
            and d_txt[t0 + 1] in _BODY_ARTIFACT_VO_NOUNS
            and d_upos[t0 + 2] in (2, 3)
        )
        if (u_is_12_perc and d_is_21_vo) or (d_is_12_perc and u_is_21_vo):
            phrase_split = True

    # 2. 7-char waist `[2:4]` intransitive aspect-state (`漸老`) vs restrictive transitive verb (`但知`)
    if L == 7:
        u_intrans_24 = u_txt[2] in _GRADUAL_ASPECT_ADVS and u_txt[3] in _INTRANS_CHANGE_PREDS
        d_intrans_24 = d_txt[2] in _GRADUAL_ASPECT_ADVS and d_txt[3] in _INTRANS_CHANGE_PREDS
        u_trans_24 = u_txt[2] in _RESTRICTIVE_FOCUS_ADVS and u_txt[3] in _TRANS_COGNITIVE_VERBS
        d_trans_24 = d_txt[2] in _RESTRICTIVE_FOCUS_ADVS and d_txt[3] in _TRANS_COGNITIVE_VERBS
        if (u_intrans_24 and d_trans_24) or (d_intrans_24 and u_trans_24):
            phrase_split = True

        # Penultimate pre-predicate modifier mismatch: pure frequency adverb (`頻`) vs daytime noun/adj (`晏/朝/暮`)
        u_freq5 = u_txt[5] in _FREQ_REPEAT_ADVS
        d_freq5 = d_txt[5] in _FREQ_REPEAT_ADVS
        u_day5 = u_txt[5] in _DAYTIME_PERIOD_MODS
        d_day5 = d_txt[5] in _DAYTIME_PERIOD_MODS
        if (u_freq5 and d_day5) or (d_freq5 and u_day5):
            phrase_split = True

    # 3. Core nominal fine-domain coherence (Wang Li《漢語詩律學》: `工對` requires aligned concrete/emotion categories,
    #    downgrading loose cross-domain pairs like `路 [地理]` vs `朝 [朝廷]` in `醉鄉路穩宜頻到 / 望苑朝稀足晏眠`,
    #    while preserving `0x4000 情志感官` and exempting modifier slots of matched disyllabic heads like `鳥性 / 人心`).
    mod_head_slots: set[int] = {0}
    if L == 5:
        if up.rhythm_id in (0,) and down.rhythm_id in (0,):
            mod_head_slots.add(2)
        if (
            up.rhythm_id in (1, 2, 4)
            or down.rhythm_id in (1, 2, 4)
            or (up.word_spans and (3, 5) in up.word_spans)
            or (down.word_spans and (3, 5) in down.word_spans)
            or (u_upos[2] in (2, 4, 7, 8) and d_upos[2] in (2, 4, 7, 8))
        ):
            mod_head_slots.add(3)
    elif L == 7:
        mod_head_slots.add(2)
        if up.rhythm_id in (7, 10, 12) and down.rhythm_id in (7, 10, 12):
            mod_head_slots.add(4)
        if (
            up.rhythm_id in (8, 11, 13, 14)
            or down.rhythm_id in (8, 11, 13, 14)
            or (up.word_spans and (5, 7) in up.word_spans)
            or (down.word_spans and (5, 7) in down.word_spans)
            or (u_upos[4] in (2, 3, 4, 7, 8) and d_upos[4] in (2, 3, 4, 7, 8))
        ):
            mod_head_slots.add(5)

    core_nom_total = 0
    core_nom_matched = 0
    for i in range(L):
        if i in b_set or i in t_set:
            continue
        # Skip disyllabic modifier-noun attributive head (`暮年/浮世` at pos 0/2, `鳥性/人心` at 5-char pos 3 or 7-char pos 5)
        if i in mod_head_slots and i + 1 < L and u_upos[i + 1] in (0, 1) and d_upos[i + 1] in (0, 1):
            u_bi = u_txt[i : i + 2]
            d_bi = d_txt[i : i + 2]
            if u_bi not in _COORDINATE_TAIL2_NOUNS and d_bi not in _COORDINATE_TAIL2_NOUNS:
                if u_upos[i] != d_upos[i] or (u_sems[i] & d_sems[i] & _NON_ACTION_SEM_MASK) == 0:
                    # Only skip if it's clearly the modifier slot of a matched head noun (`山/水`, `年/世`, `性/心`)
                    if (u_sems[i + 1] & d_sems[i + 1] & _NON_ACTION_SEM_MASK) != 0:
                        continue
        if u_upos[i] in (0, 1, 5) and d_upos[i] in (0, 1, 5):
            core_nom_total += 1
            if (int(u_sems[i]) & int(d_sems[i]) & _NON_ACTION_SEM_MASK) != 0:
                core_nom_matched += 1

    if core_nom_total >= 2 and not dangju_active:
        nominal_ok = (core_nom_matched / core_nom_total) >= 0.60
    else:
        nominal_ok = True

    return phrase_split, nominal_ok


def compute_rule_structural_scores(
    up: _LineView,
    down: _LineView,
    borrow_hits: Mapping[int, int] | None = None,
    topo_positions: set[int] | None = None,
    dangju_positions: set[int] | None = None,
) -> tuple[float, float]:
    """Deterministic structural `(s_syn, s_sem)` scorer used for M3 Judge ① & M7 timeout fallback."""
    L = min(up.length, down.length)
    if L == 0:
        return 0.0, 0.0

    pos_w = (1.0, 1.15, 1.0, 1.15, 1.1) if L == 5 else (1.0, 1.15, 0.95, 1.15, 1.0, 1.15, 1.1)
    w_total = sum(pos_w)

    upos_acc = 0.0
    sem_acc = 0.0
    sem_weight_total = 0.0
    u_f_mark, u_nom_slots = detect_prepositional_frame_slots(up.text_trad[:L])
    d_f_mark, d_nom_slots = detect_prepositional_frame_slots(down.text_trad[:L])
    both_framed = bool(u_nom_slots and d_nom_slots)
    u_tail_part = is_clause_final_particle_tail(up.text_trad[:L], up.coarse_upos, up.sem_masks)
    d_tail_part = is_clause_final_particle_tail(down.text_trad[:L], down.coarse_upos, down.sem_masks)
    tail3_np_vo_split = _is_tail3_attributive_np_vs_lead_vo(up, down)
    t0_tail3 = L - 3

    for i in range(L):
        u_id = min(11, max(0, up.coarse_upos[i]))
        d_id = min(11, max(0, down.coarse_upos[i]))
        uc = up.text_trad[i]
        dc = down.text_trad[i]
        compat = _UPOS_COMPAT[u_id][d_id]
        if i == L - 1 and (u_tail_part != d_tail_part):
            compat = 0.05
        else:
            if borrow_hits and i in borrow_hits:
                compat = max(compat, 0.92)
            if topo_positions and i in topo_positions:
                compat = max(compat, 0.88)
            if both_framed and ((i in u_nom_slots and i in d_nom_slots) or (i in u_f_mark and i in d_f_mark)):
                compat = max(compat, 0.90)
            if i == L - 1 and _is_tail_color_state_pair(uc, u_id, dc, d_id):
                compat = max(compat, 0.88)
            if (u_id, d_id) in ((4, 7), (7, 4)):
                compat = max(compat, 0.85)
            if (
                i != L - 1
                and uc != dc
                and (u_id in FUNCTION_UPOS_IDS or uc in FUNCTION_CHARS or uc in CLASSICAL_NEG_CHARS)
                and (d_id in FUNCTION_UPOS_IDS or dc in FUNCTION_CHARS or dc in CLASSICAL_NEG_CHARS)
            ):
                compat = max(compat, 0.84)
            if dangju_positions and i in dangju_positions and u_id in CONTENT_UPOS_IDS and d_id in CONTENT_UPOS_IDS:
                compat = max(compat, 0.84)
            if i == t0_tail3 and tail3_np_vo_split and not (dangju_positions and i in dangju_positions):
                compat = min(compat, 0.22)
            elif i in ((0, 2, 3) if L == 5 else (0, 2, 5)) and i + 1 < L:
                u_next = min(11, max(0, up.coarse_upos[i + 1]))
                d_next = min(11, max(0, down.coarse_upos[i + 1]))
                is_tail2_slot = (L == 5 and i == 3) or (L == 7 and i == 5)
                tail2_paired = not is_tail2_slot or (
                    up.coarse_upos[i - 1] in (2, 4, 7, 8) and down.coarse_upos[i - 1] in (2, 4, 7, 8)
                )
                if tail2_paired and u_next in (0, 1) and d_next in (0, 1) and u_id in (0, 1, 3) and d_id in (0, 1, 3):
                    compat = max(compat, 0.88)
                elif i in (0, 2) and not (dangju_positions and i in dangju_positions) and (
                    (u_id == 3 and u_next in (0, 1) and d_id == 2)
                    or (d_id == 3 and d_next in (0, 1) and u_id == 2)
                ):
                    compat = min(compat, 0.25)
            if (
                L == 7
                and i == 4
                and not tail3_np_vo_split
                and up.rhythm_id == 8
                and down.rhythm_id == 8
                and min(11, max(0, up.coarse_upos[6])) in (0, 1)
                and min(11, max(0, down.coarse_upos[6])) in (0, 1)
                and u_id in (2, 4, 7, 8)
                and d_id in (2, 4, 7, 8)
            ):
                compat = max(compat, 0.86)
        upos_acc += pos_w[i] * compat

        u_func = u_id in FUNCTION_UPOS_IDS or uc in FUNCTION_CHARS or (i != L - 1 and uc in CLASSICAL_NEG_CHARS)
        d_func = d_id in FUNCTION_UPOS_IDS or dc in FUNCTION_CHARS or (i != L - 1 and dc in CLASSICAL_NEG_CHARS)
        is_lead_pair = (u_id, d_id) in ((4, 7), (7, 4))
        if (u_func and d_func or is_lead_pair) and not (i == L - 1 and (u_tail_part != d_tail_part)):
            sem_acc += 0.65 * pos_w[i]
            sem_weight_total += 0.65 * pos_w[i]
            continue

        sem_weight_total += pos_w[i]
        u_mask = up.sem_masks[i]
        d_mask = down.sem_masks[i]
        inter = u_mask & d_mask
        if inter != 0:
            union_bits = (u_mask | d_mask).bit_count()
            inter_bits = inter.bit_count()
            specificity = 0.82 + 0.18 * min(1.0, inter_bits / max(1, min(u_mask.bit_count(), d_mask.bit_count())))
            if union_bits <= 4:
                specificity = min(1.0, specificity + 0.08)
            u_is_prop = u_id == 1 or bool(u_mask & SEM_BIT_STEM_PROPER)
            d_is_prop = d_id == 1 or bool(d_mask & SEM_BIT_STEM_PROPER)
            if u_is_prop != d_is_prop:
                specificity *= 0.78
            sem_acc += pos_w[i] * specificity
        elif borrow_hits and i in borrow_hits:
            sem_acc += pos_w[i] * 0.88
        elif topo_positions and i in topo_positions:
            sem_acc += pos_w[i] * 0.70
        elif (expand_to_macro_domain(u_mask) & d_mask) != 0 and u_id in (0, 1) and d_id in (0, 1):
            sem_acc += pos_w[i] * 0.72
        elif compat >= 0.85 and u_id in (2, 3):
            sem_acc += pos_w[i] * 0.45

    if tail3_np_vo_split:
        rhythm_bonus = 0.45
    elif up.rhythm_id == down.rhythm_id:
        rhythm_bonus = 1.0
    elif (L == 5 and up.rhythm_id in (0, 1) and down.rhythm_id in (0, 1)) or (
        L == 7 and up.rhythm_id in (7, 8, 9) and down.rhythm_id in (7, 8, 9)
    ):
        rhythm_bonus = 0.78
    else:
        rhythm_bonus = 0.50

    s_syn = min(1.0, max(0.0, 0.80 * (upos_acc / w_total) + 0.20 * rhythm_bonus))
    s_sem = min(1.0, max(0.0, sem_acc / max(1e-6, sem_weight_total)))
    return float(s_syn), float(s_sem)


def _format_pos_sem_label(upos_id: int, sem_mask: int, *, trad: bool) -> tuple[str, bool]:
    u_idx = min(11, max(0, int(upos_id)))
    upos_lbl = COARSE_UPOS_LABELS_TRAD[u_idx] if trad else COARSE_UPOS_LABELS_SIMP[u_idx]
    sem_labels = SEMANTIC_SHORT_LABELS_TRAD if trad else SEMANTIC_SHORT_LABELS_SIMP
    if sem_mask == 0 or u_idx in FUNCTION_UPOS_IDS:
        return upos_lbl, False
    lowest_bit = (sem_mask & -sem_mask).bit_length() - 1
    if 0 <= lowest_bit < 16:
        return f"{upos_lbl}·{sem_labels[lowest_bit]}", True
    return upos_lbl, False


def _build_char_grid(
    up: _LineView,
    down: _LineView,
    tier_info: TierAnalysis,
    relation_tags: Sequence[str],
    borrow_hits: Mapping[int, int] | None = None,
    topo_positions: set[int] | None = None,
    wuqing_static_positions: set[int] | None = None,
    pos_upos_details: Sequence[_PosUposDetail] | None = None,
    repeat_conflict_positions: set[int] | None = None,
) -> list[dict[str, Any]]:
    L = min(up.length, down.length)
    if pos_upos_details is None or len(pos_upos_details) < L:
        computed_details, _, u_tp, d_tp = _compute_position_upos_details(
            up,
            down,
            borrow_hits=borrow_hits,
            topo_positions=topo_positions,
            wuqing_static_positions=wuqing_static_positions,
        )
    else:
        computed_details = list(pos_upos_details)
        u_tp = is_clause_final_particle_tail(up.text_trad[:L], up.coarse_upos, up.sem_masks)
        d_tp = is_clause_final_particle_tail(down.text_trad[:L], down.coarse_upos, down.sem_masks)
    tail_part_mismatch = u_tp != d_tp
    rep_set = repeat_conflict_positions or set()

    grid: list[dict[str, Any]] = []
    for i in range(L):
        u_id = min(11, max(0, up.coarse_upos[i]))
        d_id = min(11, max(0, down.coarse_upos[i]))
        is_wq_pos = bool(wuqing_static_positions and i in wuqing_static_positions)
        det = computed_details[i]
        if is_wq_pos and det.level != "exact":
            det = _PosUposDetail(True, "exact", "詞性相稱", "词性相称")

        u_func = u_id in FUNCTION_UPOS_IDS or up.text_trad[i] in FUNCTION_CHARS
        d_func = d_id in FUNCTION_UPOS_IDS or down.text_trad[i] in FUNCTION_CHARS
        is_non_exempt_same = (
            up.text_trad[i] == down.text_trad[i]
            and up.text_trad[i] not in SAME_POS_EXEMPT_PARTICLES
        )
        sem_inter = (int(up.sem_masks[i]) & int(down.sem_masks[i])) != 0
        if (borrow_hits and i in borrow_hits) or is_wq_pos:
            sem_inter = True
        rel_tag = relation_tags[i] if i < len(relation_tags) else ""
        sem_match = bool(
            not is_non_exempt_same
            and not (i == L - 1 and tail_part_mismatch and not is_wq_pos)
            and (sem_inter or (u_func and d_func) or det.label_trad == "虛詞通對" or rel_tag in ("#", "=", "↔"))
        )

        u_disp_mask = int(up.sem_masks[i])
        d_disp_mask = int(down.sem_masks[i])
        if is_wq_pos:
            u_st = _get_static_char_sem_mask(up.text_trad[i])
            d_st = _get_static_char_sem_mask(down.text_trad[i])
            shared_st = (u_disp_mask | u_st) & (d_disp_mask | d_st) & _NON_ACTION_SEM_MASK
            if shared_st != 0:
                u_disp_mask = shared_st
                d_disp_mask = shared_st

        up_lbl_trad, _ = _format_pos_sem_label(u_id, u_disp_mask, trad=True)
        up_lbl_simp, _ = _format_pos_sem_label(u_id, u_disp_mask, trad=False)
        dn_lbl_trad, _ = _format_pos_sem_label(d_id, d_disp_mask, trad=True)
        dn_lbl_simp, _ = _format_pos_sem_label(d_id, d_disp_mask, trad=False)

        grid.append(
            {
                "pos": i,
                "up_char_trad": up.text_trad[i],
                "up_char_simp": up.text_simp[i],
                "down_char_trad": down.text_trad[i],
                "down_char_simp": down.text_simp[i],
                "up_upos": COARSE_UPOS[u_id],
                "down_upos": COARSE_UPOS[d_id],
                "up_label_trad": up_lbl_trad,
                "up_label_simp": up_lbl_simp,
                "down_label_trad": dn_lbl_trad,
                "down_label_simp": dn_lbl_simp,
                "upos_match": det.match,
                "upos_match_level": det.level,
                "upos_match_label_trad": det.label_trad,
                "upos_match_label_simp": det.label_simp,
                "repeat_conflict": bool(i in rep_set or is_non_exempt_same),
                "sem_match": sem_match,
                "up_tone": tier_info.up_tones[i],
                "down_tone": tier_info.down_tones[i],
                "up_tone_symbol": tier_info.up_symbols[i],
                "down_tone_symbol": tier_info.down_symbols[i],
                "tone_rel": tier_info.tone_rels[i],
                "tone_match": tier_info.tone_matches[i],
                "relation_tag": rel_tag,
                "relation_label_trad": RELATION_LABEL_TRAD.get(rel_tag, ""),
                "relation_label_simp": RELATION_LABEL_SIMP.get(rel_tag, ""),
            }
        )
    return grid


def build_tri_layer_analysis(
    *,
    up: _LineView,
    down: _LineView,
    tier_info: TierAnalysis,
    rel: DefectAnalysis,
    char_grid: Sequence[Mapping[str, Any]],
    borrow_notes: list[dict[str, Any]],
    gongdui_phrase_mismatch: bool = False,
) -> dict[str, Any]:
    """Construct F / S / ρ classical poetic 3-layer analysis (`tri_layer`, zero engineering jargon)."""
    L = len(char_grid)
    num_cn = {0: "零", 1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七"}
    exact_cnt = sum(1 for c in char_grid if c.get("upos_match_level") == "exact")
    broad_cnt = sum(1 for c in char_grid if c.get("upos_match_level") == "broad")
    mis_cnt = L - exact_cnt - broad_cnt

    # --- Layer F: Form & Prosodic Alignment (形式對齊) ---
    meter_lbl = "五言" if L == 5 else "七言"
    if exact_cnt == L:
        pos_clause = f"{meter_lbl}全聯{num_cn.get(L, str(L))}字詞品悉數相稱"
    elif mis_cnt == 0:
        pos_clause = (
            f"{meter_lbl}{num_cn.get(exact_cnt, str(exact_cnt))}字詞品嚴整相稱、"
            f"{num_cn.get(broad_cnt, str(broad_cnt))}字跨品通對"
        )
    else:
        pos_clause = (
            f"{meter_lbl}{num_cn.get(exact_cnt + broad_cnt, str(exact_cnt + broad_cnt))}字詞品相應，"
            f"{num_cn.get(mis_cnt, str(mis_cnt))}處詞品失稱"
        )

    extra_form: list[str] = []
    if gongdui_phrase_mismatch and STYLE_KUANDUI in rel.styles:
        extra_form.append("短語意節構式微殊（故歸寬對）")
    if STYLE_DANGJU in rel.styles:
        extra_form.append("上下聯句內自成對舉（當句對）")
    if rel.intra_topo_valid:
        extra_form.append("句內複字回環同構")

    if not tier_info.tail_tone_valid:
        tone_clause = (
            "句中節奏相諧而尾字未合上仄下平近體常格"
            if tier_info.tier in ("T0", "T1")
            else "上下聯尾字平仄未合上仄下平常格"
        )
    elif tier_info.tier == "T0":
        tone_clause = "平仄節奏嚴整相對"
    elif tier_info.tier == "T1":
        tone_clause = "節奏點平仄相諧"
    elif tier_info.tier == "T2":
        tone_clause = "平仄大體相應而微有拗救"
    else:
        tone_clause = "尾字合律而句中平仄從古風寬格"

    form_parts = [pos_clause, *extra_form, tone_clause]
    form_t = "，".join(form_parts) + "。"

    # --- Layer S: Inter-Line Semantic Relation (句間意脈) ---
    if STYLE_WUQING in rel.styles:
        relation_t = "上下聯整句語意迥異正交，不以意脈相貫，專取字面單字巧對成趣（無情對格）。"
    elif DEFECT_FULL_HEZHANG in rel.defects:
        relation_t = "上下聯命題同指、核心實詞同義複沓，犯全句合掌之忌。"
    elif STYLE_LIUSHUI in rel.styles:
        relation_t = "上下聯意脈順承遞進，如水順流、一氣呵成，非平列兩事（流水對格）。"
    elif STYLE_FANDUI in rel.styles:
        relation_t = "上下聯一正一反、相得益彰，以相反命題映襯見意（反對佳格）。"
    elif DEFECT_SUSPECT_HEZHANG in rel.defects:
        relation_t = "上下聯意境相近相生而無同指複沓，屬正對之深微處。"
    elif STYLE_GONGDUI in rel.styles:
        relation_t = "上下聯平列對舉，名物門類與情景意象切實相稱（正對工格）。"
    elif STYLE_KUANDUI in rel.styles:
        relation_t = "上下聯平列相偶，意象大類相應而名物門類稍寬（正對寬格）。"
    else:
        relation_t = "上下聯以散行語氣相接，非格律駢偶之製。"

    # --- Layer ρ: Lexical Sense & Borrow Reading (字義取讀) ---
    if STYLE_WUQING in rel.styles:
        reading_t = "依無情對法，破除雙音成詞與專名疆界，析取單字靜態字面本義逐字相偶。"
    elif borrow_notes:
        reading_t = "聯中兼用借對修辭：於本句取語境本義，於對仗取諧音或古度制義與對句相應。"
    elif STYLE_JIEDUI in rel.styles:
        reading_t = "聯中含多義或諧音借對取讀，兼顧本句語境與跨聯門類對仗。"
    else:
        reading_t = "全聯各字皆依本句語境本義直讀成對，無假借諧音或拆詞旁讀。"

    return {
        "form_trad": form_t,
        "form_simp": _T2S.convert(form_t),
        "relation_trad": relation_t,
        "relation_simp": _T2S.convert(relation_t),
        "reading_trad": reading_t,
        "reading_simp": _T2S.convert(reading_t),
        "borrow_notes": borrow_notes,
    }


class CoupletScorer:
    """Unified M6 poetic scoring and character-alignment explanation engine."""

    def __init__(
        self,
        weights_path: Path | str | None = None,
        cilin_path: Path | str | None = None,
        erya_path: Path | str | None = None,
        duiyun_path: Path | str | None = None,
        kb: LexicalKnowledgeBase | None = None,
        borrow_dict: BorrowDictionary | None = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else WEIGHTS_JSON_PATH
        self.weights = load_weights(self.weights_path)
        self.kb = kb or (
            LexicalKnowledgeBase(cilin_path=cilin_path, erya_path=erya_path, duiyun_path=duiyun_path)
            if (cilin_path or erya_path or duiyun_path)
            else get_default_lexical_kb()
        )
        self.borrow_dict = borrow_dict or get_default_borrow_dict(duiyun_path=duiyun_path)

    def reload_weights(self, weights_path: Path | str | None = None) -> dict[str, Any]:
        if weights_path is not None:
            self.weights_path = Path(weights_path)
        self.weights = load_weights(self.weights_path)
        return self.weights

    def _effective_weights(self, weights_override: Mapping[str, Any] | None) -> dict[str, Any]:
        if not weights_override:
            return self.weights
        merged = dict(self.weights)
        merged.update(weights_override)
        if "tier_gammas" in weights_override:
            tg = dict(self.weights.get("tier_gammas", TIER_GAMMAS))
            tg.update(weights_override["tier_gammas"])
            merged["tier_gammas"] = tg
        else:
            tg = dict(merged.get("tier_gammas", TIER_GAMMAS))
            for t in ("T0", "T1", "T2", "T3"):
                if f"gamma_{t}" in weights_override:
                    tg[t] = float(weights_override[f"gamma_{t}"])
            merged["tier_gammas"] = tg
        return merged

    def _score_oriented_pair(
        self,
        *,
        up_view: _LineView,
        down_view: _LineView,
        cand_view: _LineView,
        candidate_role: Literal["up", "down", "pair"],
        is_same_poem: bool,
        rerank_out: Mapping[str, float] | None,
        ccpoem_cos: float | None,
        w: Mapping[str, Any],
        allow_wuqing: bool,
    ) -> tuple[dict[str, Any], TierAnalysis, DefectAnalysis]:
        tier_info = evaluate_tonal_tier(
            up_view.tone_bits,
            down_view.tone_bits,
            length=min(up_view.length, down_view.length),
            tier_gammas=w.get("tier_gammas", TIER_GAMMAS),
        )

        orig_u_sems, orig_d_sems = up_view.sem_masks, down_view.sem_masks
        u_sems, u_upos = self.borrow_dict.enrich_proper_nouns(
            up_view.text_trad, orig_u_sems, up_view.coarse_upos
        )
        d_sems, d_upos = self.borrow_dict.enrich_proper_nouns(
            down_view.text_trad, orig_d_sems, down_view.coarse_upos
        )
        L_pair = min(up_view.length, down_view.length)
        up_view = replace(up_view, sem_masks=u_sems, coarse_upos=u_upos)
        down_view = replace(down_view, sem_masks=d_sems, coarse_upos=d_upos)

        u_txt = up_view.text_trad
        d_txt = down_view.text_trad

        borrow_hits = self.borrow_dict.detect_pair_borrows(
            u_txt,
            d_txt,
            up_view.sem_masks,
            down_view.sem_masks,
            up_view.coarse_upos,
            down_view.coarse_upos,
        )
        has_homophone_borrow = _has_homophone_or_cross_domain_borrow(
            self.borrow_dict,
            u_txt[:L_pair],
            d_txt[:L_pair],
            up_view.sem_masks,
            down_view.sem_masks,
            borrow_hits,
        )

        pre_topo_valid, pre_topo_pos = evaluate_intra_topology(u_txt[:L_pair], d_txt[:L_pair])
        u_c_grps = content_rep_groups(u_txt[:L_pair])
        d_c_grps = content_rep_groups(d_txt[:L_pair])
        has_unmatched_rep = bool(not pre_topo_valid and (u_c_grps or d_c_grps))
        same_collision_indices = [
            idx_i
            for idx_i in range(L_pair)
            if u_txt[idx_i] == d_txt[idx_i] and u_txt[idx_i] not in SAME_POS_EXEMPT_PARTICLES
        ]
        non_exempt_same = len(same_collision_indices)

        # Pre-detect strict single-source-of-truth symmetric `當句對`
        u_sp = detect_line_self_pair(
            u_txt[:L_pair], u_upos, u_sems, kb=self.kb, word_spans=up_view.word_spans, func_mask=up_view.func_mask
        )
        d_sp = detect_line_self_pair(
            d_txt[:L_pair], d_upos, d_sems, kb=self.kb, word_spans=down_view.word_spans, func_mask=down_view.func_mask
        )
        dangju_pre, dangju_pos_pre = evaluate_pair_dangju(
            u_sp, d_sp, has_unmatched_repeat=bool(has_unmatched_rep or non_exempt_same > 0)
        )
        u_sp_slot = str(u_sp.get("slot_type", "none"))
        d_sp_slot = str(d_sp.get("slot_type", "none"))
        is_cross_slot_dangju = bool(
            dangju_pre and u_sp_slot in (SELF_PAIR_SLOT_CROSS_2_5, SELF_PAIR_SLOT_CROSS_0_3)
        )
        has_unmatched_cross_self_pair = bool(
            not dangju_pre
            and (u_sp_slot in (SELF_PAIR_SLOT_CROSS_2_5, SELF_PAIR_SLOT_CROSS_0_3))
            != (d_sp_slot in (SELF_PAIR_SLOT_CROSS_2_5, SELF_PAIR_SLOT_CROSS_0_3))
        )

        rule_syn, rule_sem = compute_rule_structural_scores(
            up_view,
            down_view,
            borrow_hits=borrow_hits,
            topo_positions=pre_topo_pos,
            dangju_positions=dangju_pos_pre,
        )

        q_role_for_topo: Literal["up", "down", "pair"] = (
            "down" if candidate_role == "up" else ("up" if candidate_role == "down" else "pair")
        )

        # Hard phrase-construction splits:
        #   a) Front/waist 2-char Verb-Object (`對酒`, `開窗`) vs Modifier-Noun (`白雲`, `眾船`);
        #   b) Tail 3-char attributive NP (`舊湖海 [ADJ+NOUN+NOUN]`) vs `1+2` verbal/prep lead (`困路岐/葬洛陽`).
        front_construct_mismatch = False
        if L_pair in (5, 7) and not borrow_hits and not dangju_pre:
            check_slots = (0,) if L_pair == 5 else (0, 2)
            for sl in check_slots:
                if sl + 1 >= L_pair:
                    continue
                if pre_topo_pos and (sl in pre_topo_pos or (sl + 1) in pre_topo_pos):
                    continue
                u_c0, u_c1 = u_upos[sl], u_upos[sl + 1]
                d_c0, d_c1 = d_upos[sl], d_upos[sl + 1]
                if u_c1 in (0, 1) and d_c1 in (0, 1):
                    u_is_vo = u_c0 in (2, 8) and u_txt[sl] not in "有無"
                    d_is_vo = d_c0 in (2, 8) and d_txt[sl] not in "有無"
                    u_is_np = u_c0 in (0, 1, 3, 5)
                    d_is_np = d_c0 in (0, 1, 3, 5)
                    if (u_is_vo and d_is_np) or (d_is_vo and u_is_np):
                        front_construct_mismatch = True

        tail3_construct_mismatch = (
            not dangju_pre
            and not (pre_topo_pos and (L_pair - 3) in pre_topo_pos)
            and _is_tail3_attributive_np_vs_lead_vo(up_view, down_view)
        )
        construct_mismatch = front_construct_mismatch or tail3_construct_mismatch
        lianmian_mismatch = _has_lianmian_construct_mismatch(up_view, down_view)

        pos_upos_details, tail_upos_compat, u_tail_part, d_tail_part = _compute_position_upos_details(
            up_view,
            down_view,
            borrow_hits=borrow_hits,
            topo_positions=pre_topo_pos,
            dangju_positions=dangju_pos_pre,
        )
        upos_mismatch_cnt = sum(1 for d in pos_upos_details if not d.match)
        eff_broad_cnt = sum(
            1 for d in pos_upos_details if d.level == "broad" and not d.is_tail_color_exempt
        )
        tail_part_mismatch = u_tail_part != d_tail_part

        gongdui_phrase_mismatch, nominal_gongdui_ok = _evaluate_gongdui_phrase_and_nominal_coherence(
            up_view,
            down_view,
            borrow_hits=borrow_hits,
            topo_positions=pre_topo_pos,
            dangju_active=dangju_pre,
        )
        if lianmian_mismatch:
            gongdui_phrase_mismatch = True

        # Guard a: Standalone single-char VO object head noun macro-domain clash (`如-雪 [Nature]` vs `去-家 / 有-人 / 傍-牆`)
        vo_obj_macro_clashes = 0
        for i_obj in range(1, L_pair):
            if (borrow_hits and i_obj in borrow_hits) or (pre_topo_pos and i_obj in pre_topo_pos) or (
                dangju_pos_pre and i_obj in dangju_pos_pre
            ):
                continue
            if (
                u_upos[i_obj - 1] == 2
                and d_upos[i_obj - 1] == 2
                and u_upos[i_obj] in (0, 1)
                and d_upos[i_obj] in (0, 1)
                and (i_obj + 1 == L_pair or (u_upos[i_obj + 1] not in (0, 1) and d_upos[i_obj + 1] not in (0, 1)))
            ):
                us_o, ds_o = int(u_sems[i_obj]) & _NON_ACTION_SEM_MASK, int(d_sems[i_obj]) & _NON_ACTION_SEM_MASK
                if us_o != 0 and ds_o != 0 and not _share_macro_domain(us_o, ds_o):
                    vo_obj_macro_clashes += 1
        if vo_obj_macro_clashes > 0 and not dangju_pre:
            nominal_gongdui_ok = False

        # Guard b: Fixed human title compound at `[0:2]` (`使君/先生/將軍`) vs non-human flora/fauna/scenery (`燕子/細草/斷樹`)
        human_title_scenery_clash = False
        if L_pair in (5, 7) and not borrow_hits and not dangju_pre:
            u_w02, d_w02 = u_txt[0:2], d_txt[0:2]
            u_is_ht = u_w02 in _FIXED_CLASSICAL_NOUN_COMPOUNDS
            d_is_ht = d_w02 in _FIXED_CLASSICAL_NOUN_COMPOUNDS
            if u_is_ht != d_is_ht:
                opp_w02 = d_w02 if u_is_ht else u_w02
                opp_s0 = int(d_sems[0] if u_is_ht else u_sems[0])
                opp_s1 = int(d_sems[1] if u_is_ht else u_sems[1])
                opp_has_human = ((opp_s0 & _HUMAN_DOMAIN_MASK) != 0) or (
                    (opp_s1 & _HUMAN_DOMAIN_MASK) != 0 and opp_w02[1] != "子"
                )
                if not opp_has_human:
                    human_title_scenery_clash = True
                    nominal_gongdui_ok = False

        u_hist_prop46 = L_pair == 7 and len(u_txt) >= 7 and u_txt[4:6] in self.borrow_dict.proper_fixes
        d_hist_prop46 = L_pair == 7 and len(d_txt) >= 7 and d_txt[4:6] in self.borrow_dict.proper_fixes
        strict_2221_isomorphic = False
        if front_construct_mismatch and tail3_construct_mismatch:
            subtype_syn_scale, subtype_sem_scale = 0.72, 0.76
        elif tail3_construct_mismatch:
            subtype_syn_scale, subtype_sem_scale = 0.80, 0.85
        elif front_construct_mismatch:
            subtype_syn_scale, subtype_sem_scale = 0.80, 0.85
        else:
            subtype_syn_scale, subtype_sem_scale = 1.0, 1.0

        if lianmian_mismatch:
            subtype_syn_scale *= 0.88
            subtype_sem_scale *= 0.90

        if has_unmatched_cross_self_pair:
            subtype_syn_scale *= 0.88
            subtype_sem_scale *= 0.86

        if vo_obj_macro_clashes > 0 and not dangju_pre:
            subtype_sem_scale *= 0.88 ** min(2, vo_obj_macro_clashes)

        if human_title_scenery_clash:
            subtype_sem_scale *= 0.82

        if tail_part_mismatch:
            subtype_syn_scale *= 0.72
            subtype_sem_scale *= 0.75

        has_correlative_flow = any(
            (a in u_txt and b in d_txt) for a, b in LIUSHUI_CORRELATIVE_PAIRS
        )
        if eff_broad_cnt > 0 and not dangju_pre and not has_correlative_flow and not borrow_hits:
            subtype_syn_scale *= 0.96 ** min(2, eff_broad_cnt)

        mod_cross_upos_cnt = sum(
            1
            for sl_m in ((0, 2, 3) if L_pair == 5 else (0, 2, 5))
            if sl_m + 1 < L_pair
            and pos_upos_details[sl_m].level == "exact"
            and u_upos[sl_m] != d_upos[sl_m]
            and not ({u_upos[sl_m], d_upos[sl_m]} <= {0, 1})
            and not (borrow_hits and sl_m in borrow_hits)
            and not (pre_topo_pos and sl_m in pre_topo_pos)
        )
        if mod_cross_upos_cnt > 0 and not dangju_pre:
            subtype_syn_scale *= 0.97 ** min(2, mod_cross_upos_cnt)

        has_single_content_same_isomorphic = bool(
            non_exempt_same == 1
            and u_txt[same_collision_indices[0]] not in FUNCTION_CHARS
            and u_txt[same_collision_indices[0]] not in CLASSICAL_NEG_CHARS
            and upos_mismatch_cnt == 0
            and not construct_mismatch
            and not gongdui_phrase_mismatch
            and not tail_part_mismatch
            and not has_unmatched_rep
            and up_view.rhythm_id == down_view.rhythm_id
            and rule_syn >= 0.88
            and rule_sem >= 0.80
        )

        if non_exempt_same > 0:
            if has_single_content_same_isomorphic:
                subtype_syn_scale *= 0.97
                subtype_sem_scale *= 0.98
            else:
                subtype_syn_scale *= 0.86 ** non_exempt_same
                subtype_sem_scale *= 0.90 ** non_exempt_same

        if not pre_topo_pos and (u_c_grps or d_c_grps):
            u_e = {(a, b) for g in u_c_grps for ia, a in enumerate(g) for b in g[ia + 1 :]}
            d_e = {(a, b) for g in d_c_grps for ia, a in enumerate(g) for b in g[ia + 1 :]}
            if not u_c_grps or not d_c_grps or not (u_e & d_e):
                max_g = max(len(u_c_grps), len(d_c_grps))
                subtype_syn_scale *= 0.76 if max_g >= 2 else 0.86
                subtype_sem_scale *= 0.78 if max_g >= 2 else 0.88

        if (u_hist_prop46 or d_hist_prop46) and not pre_topo_pos and not borrow_hits:
            u_is_vv = u_upos[2:4] == (2, 2)
            d_is_vv = d_upos[2:4] == (2, 2)
            u_has_vc = u_txt[3] in _VERB_COMPLEMENT_CHARS
            d_has_vc = d_txt[3] in _VERB_COMPLEMENT_CHARS
            verb_subtype_mismatch = (u_is_vv and d_is_vv and (u_has_vc != d_has_vc)) or (u_is_vv != d_is_vv)

            if u_hist_prop46 and d_hist_prop46:
                head_geo_ok = bool(u_sems[6] & d_sems[6] & SEM_BIT_GEOGRAPHY)
                noun01_same_upos = u_upos[0:2] == (0, 0) and d_upos[0:2] == (0, 0)
                noun01_macro_ok = all(
                    (expand_to_macro_domain(u_sems[k]) & d_sems[k]) != 0 or (u_sems[k] & d_sems[k]) != 0
                    for k in (0, 1)
                )
                closed_mask = SEM_BIT_COLOR_LIGHT | SEM_BIT_NUMBER_MEAS
                closed_mismatch = any(
                    bool(u_sems[k] & closed_mask) != bool(d_sems[k] & closed_mask) for k in (0, 1)
                )
                has_nonfunc_repeat = non_exempt_same > 0 or any(
                    ch not in SAME_POS_EXEMPT_PARTICLES and ch in d_txt for ch in u_txt
                )
                if (
                    head_geo_ok
                    and noun01_same_upos
                    and noun01_macro_ok
                    and not closed_mismatch
                    and not verb_subtype_mismatch
                    and not has_nonfunc_repeat
                ):
                    strict_2221_isomorphic = True
                else:
                    if verb_subtype_mismatch:
                        subtype_syn_scale *= 0.86
                        subtype_sem_scale *= 0.84
                    if not (noun01_same_upos and noun01_macro_ok) or closed_mismatch:
                        subtype_syn_scale *= 0.90
                        subtype_sem_scale *= 0.88
            else:
                subtype_syn_scale *= 0.83
                subtype_sem_scale *= 0.79
                if verb_subtype_mismatch:
                    subtype_syn_scale *= 0.90
                    subtype_sem_scale *= 0.88

        if upos_mismatch_cnt >= 4:
            mis_syn_scale, mis_sem_scale = 0.60, 0.68
        elif upos_mismatch_cnt == 3:
            mis_syn_scale, mis_sem_scale = 0.72, 0.80
        elif upos_mismatch_cnt == 2:
            mis_syn_scale, mis_sem_scale = 0.84, 0.90
        else:
            mis_syn_scale, mis_sem_scale = 1.0, 1.0

        # Detect cross-position repeat presence & correlative Liushui-dui for Cross-Encoder de-biasing (Issue #8 Bug 5 & 6)
        _, up_all_rep = canonical_topo_pattern(u_txt[:L_pair])
        _, dn_all_rep = canonical_topo_pattern(d_txt[:L_pair])
        is_chiasm = bool(
            pre_topo_valid
            and len(up_all_rep) >= 2
            and len(up_all_rep) == len(dn_all_rep)
            and {u_txt[g[0]] for g in up_all_rep} == {d_txt[g[0]] for g in dn_all_rep}
        )
        has_cross_repeat_only = bool(
            non_exempt_same == 0
            and not is_chiasm
            and not has_unmatched_rep
            and any(
                u_txt[i] not in SAME_POS_EXEMPT_PARTICLES
                and u_txt[i] != d_txt[i]
                and any(
                    d_txt[j] == u_txt[i] and u_txt[j] != d_txt[j]
                    for j in range(L_pair)
                )
                for i in range(L_pair)
            )
        )
        is_exact_phrase_isomorphic = bool(
            upos_mismatch_cnt == 0
            and eff_broad_cnt == 0
            and not construct_mismatch
            and not gongdui_phrase_mismatch
            and not tail_part_mismatch
            and non_exempt_same == 0
            and not has_unmatched_rep
            and u_upos[:L_pair] == d_upos[:L_pair]
            and up_view.rhythm_id == down_view.rhythm_id
        )

        if rerank_out is not None and "s_syn" in rerank_out and "s_sem" in rerank_out:
            m_syn = float(min(1.0, max(0.0, rerank_out["s_syn"])))
            m_sem = float(min(1.0, max(0.0, rerank_out["s_sem"])))
            p_anti_m = float(rerank_out.get("p_anti", 0.0))
            has_antonym_anchor = p_anti_m >= 0.45 and any(
                self.kb.is_antonym(u_txt[i], d_txt[i])
                and u_txt[i] not in ("有", "無", "不", "未", "莫", "非")
                and _UPOS_COMPAT[min(11, max(0, u_upos[i]))][min(11, max(0, d_upos[i]))] >= 0.45
                for i in range(L_pair)
            )
            if strict_2221_isomorphic:
                s_syn = max(m_syn, rule_syn, 0.96)
                s_sem = max(m_sem, rule_sem, 0.94)
            elif pre_topo_pos:
                s_syn = max(m_syn, rule_syn) * min(1.0, subtype_syn_scale)
                s_sem = max(m_sem, rule_sem) * min(1.0, subtype_sem_scale)
            elif upos_mismatch_cnt >= 2:
                s_syn = (0.55 * m_syn + 0.45 * rule_syn) * subtype_syn_scale * mis_syn_scale
                s_sem = (0.60 * m_sem + 0.40 * rule_sem) * subtype_sem_scale * mis_sem_scale
                if dangju_pre and upos_mismatch_cnt <= 2:
                    s_syn = min(1.0, s_syn + (0.07 if is_cross_slot_dangju else 0.05))
                    s_sem = min(1.0, s_sem + (0.06 if is_cross_slot_dangju else 0.04))
            elif (has_cross_repeat_only and upos_mismatch_cnt <= 1) or has_single_content_same_isomorphic:
                # Prevent Cross-Encoder duplicate-attention triple-collapse on otherwise isomorphic couplets
                # (`撥草瞻風尋劍客`, `禪老家風古少林`) while explicit `subtype_*_scale` & `delta` penalize the repeat!
                base_syn = max(0.85 * m_syn + 0.15 * rule_syn, 0.20 * m_syn + 0.80 * rule_syn)
                base_sem = max(0.85 * m_sem + 0.15 * rule_sem, 0.20 * m_sem + 0.80 * rule_sem)
                if is_exact_phrase_isomorphic:
                    base_syn = max(base_syn, 0.90 * rule_syn)
                    base_sem = max(base_sem, 0.92 * rule_sem)
                s_syn = base_syn * subtype_syn_scale
                s_sem = base_sem * subtype_sem_scale
            elif has_correlative_flow and upos_mismatch_cnt == 0 and non_exempt_same == 0:
                # Issue #7 §4: Correlative `流水對` (e.g. `欲窮千里目 / 更上一層樓`) with clean syntax
                s_syn = max(m_syn, rule_syn, 0.90) * min(1.0, subtype_syn_scale)
                s_sem = max(m_sem, rule_sem, 0.84) * min(1.0, subtype_sem_scale)
            elif has_antonym_anchor and not construct_mismatch:
                s_syn = max(m_syn, rule_syn) * min(1.0, subtype_syn_scale)
                s_sem = max(m_sem, rule_sem) * min(1.0, subtype_sem_scale)
            elif is_exact_phrase_isomorphic and rule_sem >= 0.65:
                # Issue #8 Bug 5: Eliminate `rbt3` register bias against colloquial diction (`繞樹藏身打雀兒`)
                # when every character UPOS, rhythm beat, and phrase construction is 100% isomorphic!
                w_m_sem = 0.20 if rule_sem >= 0.75 else 0.35
                s_syn = max(0.85 * m_syn + 0.15 * rule_syn, 0.25 * m_syn + 0.75 * rule_syn) * subtype_syn_scale
                s_sem = max(0.85 * m_sem + 0.15 * rule_sem, w_m_sem * m_sem + (1.0 - w_m_sem) * rule_sem) * subtype_sem_scale
            else:
                s_syn = (0.85 * m_syn + 0.15 * rule_syn) * subtype_syn_scale
                s_sem = (0.85 * m_sem + 0.15 * rule_sem) * subtype_sem_scale

            # Explicit symmetric `當句對` structural affinity bonus (Issue #10 Bug 1)
            if dangju_pre and upos_mismatch_cnt <= 1:
                if is_cross_slot_dangju:
                    s_syn = min(1.0, max(s_syn, (0.45 * m_syn + 0.55 * rule_syn) * subtype_syn_scale) + 0.06)
                    s_sem = min(1.0, max(s_sem, (0.45 * m_sem + 0.55 * rule_sem) * subtype_sem_scale) + 0.06)
                elif u_sp_slot == SELF_PAIR_SLOT_HEAD_0_2:
                    s_syn = min(1.0, max(s_syn, (0.50 * m_syn + 0.50 * rule_syn) * subtype_syn_scale) + 0.03)
                    s_sem = min(1.0, max(s_sem, (0.50 * m_sem + 0.50 * rule_sem) * subtype_sem_scale) + 0.03)
        else:
            s_syn = rule_syn * subtype_syn_scale * min(1.0, mis_syn_scale + (0.08 if upos_mismatch_cnt >= 2 else 0.0))
            s_sem = rule_sem * subtype_sem_scale * min(1.0, mis_sem_scale + (0.06 if upos_mismatch_cnt >= 2 else 0.0))
            if has_correlative_flow and upos_mismatch_cnt == 0 and non_exempt_same == 0:
                s_syn = max(s_syn, 0.88)
                s_sem = max(s_sem, 0.84)
            if dangju_pre and upos_mismatch_cnt <= 1:
                dj_add = 0.05 if is_cross_slot_dangju else 0.03
                s_syn = min(1.0, s_syn + dj_add)
                s_sem = min(1.0, s_sem + dj_add)

        if not tier_info.tail_tone_valid:
            s_syn *= 0.82

        rel = analyze_couplet_relations(
            up_text=u_txt,
            down_text=d_txt,
            up_upos=up_view.coarse_upos,
            down_upos=down_view.coarse_upos,
            up_sem_masks=up_view.sem_masks,
            down_sem_masks=down_view.sem_masks,
            up_func_mask=up_view.func_mask,
            down_func_mask=down_view.func_mask,
            up_neg=up_view.has_neg,
            down_neg=down_view.has_neg,
            tier=tier_info.tier,
            s_syn=s_syn,
            s_sem=s_sem,
            up_spans=up_view.word_spans,
            down_spans=down_view.word_spans,
            borrow_hits=borrow_hits,
            rerank_out=rerank_out,
            ccpoem_cos=ccpoem_cos,
            weights=w,
            kb=self.kb,
            allow_wuqing=allow_wuqing,
            query_role=q_role_for_topo,
            construct_mismatch=construct_mismatch,
            gongdui_phrase_mismatch=gongdui_phrase_mismatch,
            upos_mismatch_cnt=upos_mismatch_cnt,
            broad_upos_cnt=eff_broad_cnt,
            nominal_gongdui_ok=nominal_gongdui_ok,
            tail_upos_compat=tail_upos_compat,
            up_tail_is_part=u_tail_part,
            down_tail_is_part=d_tail_part,
            has_homophone_borrow=has_homophone_borrow,
            tail_tone_valid=tier_info.tail_tone_valid,
        )

        if STYLE_WUQING in rel.styles and rel.wuqing_static_positions:
            s_syn = max(s_syn, 0.90)
            s_sem = max(s_sem, 0.86)

        total_score = compute_bounded_score(
            s_syn=s_syn,
            s_sem=s_sem,
            topo_bonus=rel.topo_bonus,
            tier_gamma=tier_info.tier_gamma,
            delta_sum=rel.delta_sum,
            bonus_anti=rel.bonus_anti,
            alpha=float(w.get("alpha", 0.45)),
            w_t=float(w.get("w_t", 0.50)),
            w_d=float(w.get("w_d", 1.00)),
            w_b=float(w.get("w_b", 0.08)),
            min_defect_factor=float(w.get("min_defect_factor", 0.05)),
        )

        char_grid = _build_char_grid(
            up_view,
            down_view,
            tier_info,
            rel.relation_tags,
            borrow_hits=borrow_hits,
            topo_positions=pre_topo_pos,
            wuqing_static_positions=rel.wuqing_static_positions,
            pos_upos_details=pos_upos_details,
            repeat_conflict_positions=rel.repeat_conflict_positions,
        )

        borrow_notes = (
            []
            if STYLE_WUQING in rel.styles
            else self.borrow_dict.describe_pair_borrows(
                u_txt,
                d_txt,
                up_view.sem_masks,
                down_view.sem_masks,
                borrow_hits,
            )
        )
        tri_layer = build_tri_layer_analysis(
            up=up_view,
            down=down_view,
            tier_info=tier_info,
            rel=rel,
            char_grid=char_grid,
            borrow_notes=borrow_notes,
            gongdui_phrase_mismatch=gongdui_phrase_mismatch,
        )

        styles_trad = [TAG_DISPLAY_TRAD.get(t, t) for t in rel.styles]
        defects_trad = [TAG_DISPLAY_TRAD.get(t, t) for t in rel.defects]
        origin_is_parallel = is_origin_couplet_parallel(rel.styles, rel.defects)

        scored: dict[str, Any] = {
            "line_id": cand_view.line_id,
            "poem_id": cand_view.poem_id,
            "candidate_role": candidate_role,
            "text_trad": cand_view.text_trad,
            "text_simp": cand_view.text_simp,
            "up_text_trad": up_view.text_trad,
            "up_text_simp": up_view.text_simp,
            "down_text_trad": down_view.text_trad,
            "down_text_simp": down_view.text_simp,
            "author": cand_view.author,
            "author_simp": cand_view.author_simp,
            "dynasty": cand_view.dynasty,
            "title": cand_view.title,
            "title_simp": cand_view.title_simp,
            "s_syn": round(s_syn, 6),
            "s_sem": round(s_sem, 6),
            "topo_bonus": round(rel.topo_bonus, 6),
            "intra_topo_valid": rel.intra_topo_valid,
            "tier": tier_info.tier,
            "tier_gamma": round(tier_info.tier_gamma, 6),
            "delta_sum": round(rel.delta_sum, 6),
            "bonus_anti": round(rel.bonus_anti, 6),
            "total_score": round(total_score, 6),
            "styles": rel.styles,
            "styles_trad": styles_trad,
            "defects": rel.defects,
            "defects_trad": defects_trad,
            "defect_details": rel.defect_details,
            "tri_layer": tri_layer,
            "is_same_poem": bool(is_same_poem),
            "is_origin_couplet": bool(cand_view.is_origin_couplet),
            "origin_is_parallel": origin_is_parallel,
            "has_variant": bool(cand_view.has_variant),
            "char_grid": char_grid,
        }
        return scored, tier_info, rel

    def score_candidates(
        self,
        q_prof: Any,
        candidates: Sequence[Any],
        rerank_outputs: Sequence[Mapping[str, float]] | None = None,
        weights_override: Mapping[str, Any] | None = None,
        top_k: int = 100,
    ) -> list[dict[str, Any]]:
        """Score, explain, and rank recalled candidates against query profile `q_prof`."""
        w = self._effective_weights(weights_override)
        q_view = _adapt_line(q_prof, default_role="up")
        q_is_up = q_view.role == "up"
        cand_role: Literal["up", "down"] = "down" if q_is_up else "up"

        results: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            c_view = _adapt_line(cand, default_role=cand_role)
            up_v = q_view if q_is_up else c_view
            down_v = c_view if q_is_up else q_view
            r_out = rerank_outputs[idx] if (rerank_outputs is not None and idx < len(rerank_outputs)) else None
            is_same = bool(
                c_view.is_same_poem
                or c_view.is_origin_couplet
                or (q_view.poem_id >= 0 and c_view.poem_id >= 0 and q_view.poem_id == c_view.poem_id)
            )

            eff_cos: float | None = (
                None if (c_view.ccpoem_cos == 0.0 and "C" not in c_view.channels) else c_view.ccpoem_cos
            )
            scored, _, _ = self._score_oriented_pair(
                up_view=up_v,
                down_view=down_v,
                cand_view=c_view,
                candidate_role=cand_role,
                is_same_poem=is_same,
                rerank_out=r_out,
                ccpoem_cos=eff_cos,
                w=w,
                allow_wuqing=False,
            )
            results.append(scored)

        def _rank_key(item: Mapping[str, Any]) -> tuple[int, float, int]:
            return (
                0 if DEFECT_FULL_HEZHANG in item["defects"] else 1,
                float(item["total_score"]),
                -int(item["line_id"]),
            )

        results.sort(key=_rank_key, reverse=True)
        deduped: list[dict[str, Any]] = []
        seen_texts: dict[tuple[str, bool], int] = {}
        replaced_origin = False
        for item in results:
            txt = item["text_trad"]
            if txt:
                key = (txt, bool(item["is_same_poem"]))
                prev_idx = seen_texts.get(key)
                if prev_idx is not None:
                    if item.get("is_origin_couplet") and not deduped[prev_idx].get("is_origin_couplet"):
                        deduped[prev_idx] = item
                        replaced_origin = True
                    continue
                seen_texts[key] = len(deduped)
            deduped.append(item)
        if replaced_origin:
            deduped.sort(key=_rank_key, reverse=True)
        results = deduped
        if top_k > 0 and len(results) > top_k:
            kept = results[:top_k]
            kept_topo_cnt = sum(1 for r in kept if r["intra_topo_valid"])
            if q_view.intra_topo_id != 0 and kept_topo_cnt < 2:
                need = 2 - kept_topo_cnt
                extra_topo = [
                    r
                    for r in results[top_k:]
                    if r["intra_topo_valid"] and DEFECT_FULL_HEZHANG not in r["defects"]
                ][:need]
                if extra_topo:
                    kept = kept[: top_k - len(extra_topo)] + extra_topo
                    kept.sort(key=_rank_key, reverse=True)
            return kept
        return results

    def explain_pair(
        self,
        up_prof: Any,
        down_prof: Any,
        rerank_out: Mapping[str, float] | None = None,
        ccpoem_cos: float | None = None,
        weights_override: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate an arbitrary user-provided upper/lower couplet for `GET /api/explain`."""
        w = self._effective_weights(weights_override)
        up_v = _adapt_line(up_prof, default_role="up")
        down_v = _adapt_line(down_prof, default_role="down")
        is_same = bool(up_v.poem_id >= 0 and down_v.poem_id >= 0 and up_v.poem_id == down_v.poem_id)

        scored, tier_info, rel = self._score_oriented_pair(
            up_view=up_v,
            down_view=down_v,
            cand_view=down_v,
            candidate_role="pair",
            is_same_poem=is_same,
            rerank_out=rerank_out,
            ccpoem_cos=ccpoem_cos,
            w=w,
            allow_wuqing=True,
        )
        scored["text_trad"] = f"{up_v.text_trad}／{down_v.text_trad}"
        scored["text_simp"] = f"{up_v.text_simp}／{down_v.text_simp}"

        diagnostics = list(rel.diagnostics)
        if not tier_info.tail_tone_valid and tier_info.tail_diagnostic:
            diagnostics.insert(0, tier_info.tail_diagnostic)

        alpha = float(w.get("alpha", 0.45))
        w_t = float(w.get("w_t", 0.50))
        w_d = float(w.get("w_d", 1.00))
        w_b = float(w.get("w_b", 0.08))
        min_df = float(w.get("min_defect_factor", 0.05))

        s_struct = (1.0 - alpha) * scored["s_syn"] + alpha * scored["s_sem"] + scored["topo_bonus"]
        tone_factor = scored["tier_gamma"] ** w_t
        defect_factor = max(min_df, 1.0 - w_d * scored["delta_sum"])
        anti_term = w_b * scored["bonus_anti"]

        scored.update(
            {
                "tail_tone_valid": tier_info.tail_tone_valid,
                "tail_diagnostic": tier_info.tail_diagnostic,
                "diagnostics": diagnostics,
                "score_breakdown": {
                    "s_syn": scored["s_syn"],
                    "s_sem": scored["s_sem"],
                    "topo_bonus": scored["topo_bonus"],
                    "s_struct": round(s_struct, 6),
                    "tone_factor": round(tone_factor, 6),
                    "defect_factor": round(defect_factor, 6),
                    "anti_term": round(anti_term, 6),
                    "total_score": scored["total_score"],
                },
            }
        )
        return scored
