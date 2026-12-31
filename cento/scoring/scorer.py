"""Bounded positive composite scorer & character-alignment grid builder (§2.3, §8.2–§8.3).

Single source of truth producing `ScoredCandidateDict` and `ExplainResponseDict` payloads
isomorphic with `cento/server/schemas.py` and WebUI client-side slider reranking:
    S_struct(alpha) = (1 - alpha) * s_syn + alpha * s_sem + beta_topo * intra_topo_valid
    Score = S_struct(alpha) * (tier_gamma ** w_t) * max(0.05, 1.0 - w_d * delta_sum) + w_b * bonus_anti
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import opencc

from cento.constants import (
    COARSE_UPOS,
    COARSE_UPOS_LABELS_SIMP,
    COARSE_UPOS_LABELS_TRAD,
    CONTENT_UPOS_IDS,
    DEFECT_FULL_HEZHANG,
    DEFECT_TOPO_MISMATCH,
    FUNCTION_CHARS,
    FUNCTION_UPOS_IDS,
    SAME_POS_EXEMPT_PARTICLES,
    SEM_BIT_ASTRONOMY,
    SEM_BIT_COLOR_LIGHT,
    SEM_BIT_EMOTION_SENSE,
    SEM_BIT_FAUNA,
    SEM_BIT_FLORA,
    SEM_BIT_GEOGRAPHY,
    SEM_BIT_NUMBER_MEAS,
    SEM_BIT_SEASON_TIME,
    SEM_BIT_STEM_PROPER,
    SEMANTIC_SHORT_LABELS_SIMP,
    SEMANTIC_SHORT_LABELS_TRAD,
    STYLE_WUQING,
    TAG_DISPLAY_TRAD,
    TIER_GAMMAS,
    WEIGHTS_JSON_PATH,
)
from cento.profile.semantics import detect_prepositional_frame_slots
from cento.profile.upos import CANONICAL_RHYTHMS
from cento.recall.borrow_dict import BorrowDictionary, get_default_borrow_dict
from cento.recall.buckets import expand_to_macro_domain
from cento.scoring.defects import (
    LexicalKnowledgeBase,
    _get_static_char_sem_mask,
    analyze_couplet_relations,
    content_rep_groups,
    evaluate_intra_topology,
    get_default_lexical_kb,
    is_clause_final_particle_tail,
)
from cento.scoring.tiers import TierAnalysis, evaluate_tonal_tier

_T2S = opencc.OpenCC("t2s")

# Grammaticalized directional/resultative complement characters at slot 2 of a 2-char verb predicate
# (distinguishes coordinate/serial lexical verbs like `來出 / 飲餞 / 回想` from verb-complements `飛過 / 吹落 / 點破 / 遮盡`)
_VERB_COMPLEMENT_CHARS: frozenset[str] = frozenset("過上下落入盡遍破倒却定到成開去")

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

# Soft UPOS compatibility matrix for deterministic rule structural fallback (`rerank_out=None`)
# Order: 0:NOUN, 1:PROPN, 2:VERB, 3:ADJ, 4:ADV, 5:NUM, 6:PRON, 7:AUX, 8:ADP, 9:CONJ, 10:PART, 11:OTHER
# Note (§1.2 Pianku): PROPN vs generic NOUN is 0.74 (lower than exact PROPN==PROPN 1.00).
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
    """Reconstruct canonical word spans from 4-bit `rhythm_id` (`0..14`) when unpacking 32B bucket records."""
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
    coarse_upos = tuple(int(x) for x in (get("coarse_upos") or (0,) * L)[:L])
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


def _compute_position_upos_matches(
    up: _LineView,
    down: _LineView,
    borrow_hits: Mapping[int, int] | None = None,
    topo_positions: set[int] | None = None,
    wuqing_static_positions: set[int] | None = None,
) -> tuple[list[bool], float, bool, bool]:
    """Single source of truth for per-position UPOS alignment (`char_grid.upos_match` & `upos_mismatch_cnt`)."""
    L = min(up.length, down.length)
    if L == 0:
        return [], 1.0, False, False

    u_tail_part = is_clause_final_particle_tail(up.text_trad[:L], up.coarse_upos, up.sem_masks)
    d_tail_part = is_clause_final_particle_tail(down.text_trad[:L], down.coarse_upos, down.sem_masks)
    tail_part_mismatch = u_tail_part != d_tail_part

    u_f_mark, u_nom_slots = detect_prepositional_frame_slots(up.text_trad[:L])
    d_f_mark, d_nom_slots = detect_prepositional_frame_slots(down.text_trad[:L])
    both_framed = bool(u_nom_slots and d_nom_slots)

    matches: list[bool] = []
    for i in range(L):
        u_id = min(11, max(0, up.coarse_upos[i]))
        d_id = min(11, max(0, down.coarse_upos[i]))
        is_wq_pos = bool(wuqing_static_positions and i in wuqing_static_positions)

        if i == L - 1 and tail_part_mismatch and not is_wq_pos:
            matches.append(False)
            continue
        if (
            (borrow_hits is not None and i in borrow_hits)
            or is_wq_pos
            or (topo_positions is not None and i in topo_positions)
            or (both_framed and ((i in u_nom_slots and i in d_nom_slots) or (i in u_f_mark and i in d_f_mark)))
            or (i == L - 1 and u_tail_part and d_tail_part)
        ):
            matches.append(True)
            continue
        if i in (0, 2) and i + 1 < L:
            u_next = min(11, max(0, up.coarse_upos[i + 1]))
            d_next = min(11, max(0, down.coarse_upos[i + 1]))
            # Disyllabic modifier-noun head parity (`暮年 [NOUN+NOUN]` <-> `浮世 [ADJ+NOUN]`)
            if u_next in (0, 1) and d_next in (0, 1) and u_id in (0, 1, 3) and d_id in (0, 1, 3):
                matches.append(True)
                continue
            # Modifier-noun `[ADJ+NOUN]` (`落梅`) MUST NOT falsely match verbal predicate head `[VERB+...]` (`望遠`)
            if (u_id == 3 and u_next in (0, 1) and d_id == 2) or (d_id == 3 and d_next in (0, 1) and u_id == 2):
                matches.append(False)
                continue
        if (
            L == 7
            and i == 4
            and up.rhythm_id == 8
            and down.rhythm_id == 8
            and min(11, max(0, up.coarse_upos[6])) in (0, 1)
            and min(11, max(0, down.coarse_upos[6])) in (0, 1)
            and u_id in (2, 4, 7, 8)
            and d_id in (2, 4, 7, 8)
        ):
            matches.append(True)
            continue

        matches.append(bool(_UPOS_COMPAT[u_id][d_id] >= 0.70))

    u_tail_id = min(11, max(0, up.coarse_upos[L - 1]))
    d_tail_id = min(11, max(0, down.coarse_upos[L - 1]))
    if tail_part_mismatch:
        tail_compat = 0.0
    elif u_tail_part and d_tail_part:
        tail_compat = 1.0
    else:
        tail_compat = float(_UPOS_COMPAT[u_tail_id][d_tail_id])
    return matches, tail_compat, u_tail_part, d_tail_part


def compute_rule_structural_scores(
    up: _LineView,
    down: _LineView,
    borrow_hits: Mapping[int, int] | None = None,
    topo_positions: set[int] | None = None,
) -> tuple[float, float]:
    """Deterministic structural `(s_syn, s_sem)` scorer used for M3 Judge ① & M7 timeout fallback."""
    L = min(up.length, down.length)
    if L == 0:
        return 0.0, 0.0

    # Position weights: rhythm & content slots slightly emphasized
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

    for i in range(L):
        u_id = min(11, max(0, up.coarse_upos[i]))
        d_id = min(11, max(0, down.coarse_upos[i]))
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
            if i in (0, 2) and i + 1 < L:
                u_next = min(11, max(0, up.coarse_upos[i + 1]))
                d_next = min(11, max(0, down.coarse_upos[i + 1]))
                if u_next in (0, 1) and d_next in (0, 1) and u_id in (0, 1, 3) and d_id in (0, 1, 3):
                    compat = max(compat, 0.88)
                elif (u_id == 3 and u_next in (0, 1) and d_id == 2) or (d_id == 3 and d_next in (0, 1) and u_id == 2):
                    compat = min(compat, 0.25)
            if (
                L == 7
                and i == 4
                and up.rhythm_id == 8
                and down.rhythm_id == 8
                and min(11, max(0, up.coarse_upos[6])) in (0, 1)
                and min(11, max(0, down.coarse_upos[6])) in (0, 1)
                and u_id in (2, 4, 7, 8)
                and d_id in (2, 4, 7, 8)
            ):
                compat = max(compat, 0.86)
        upos_acc += pos_w[i] * compat

        u_func = u_id in FUNCTION_UPOS_IDS or up.text_trad[i] in FUNCTION_CHARS
        d_func = d_id in FUNCTION_UPOS_IDS or down.text_trad[i] in FUNCTION_CHARS
        if u_func and d_func and not (i == L - 1 and (u_tail_part != d_tail_part)):
            sem_acc += 0.6 * pos_w[i]
            sem_weight_total += 0.6 * pos_w[i]
            continue

        sem_weight_total += pos_w[i]
        u_mask = up.sem_masks[i]
        d_mask = down.sem_masks[i]
        inter = u_mask & d_mask
        if inter != 0:
            # Bonus if narrow intersection rather than overly broad 16-bit mask
            union_bits = (u_mask | d_mask).bit_count()
            inter_bits = inter.bit_count()
            specificity = 0.82 + 0.18 * min(1.0, inter_bits / max(1, min(u_mask.bit_count(), d_mask.bit_count())))
            if union_bits <= 4:
                specificity = min(1.0, specificity + 0.08)
            # §1.2 Pianku: Proper noun paired with generic common noun naturally scores lower on semantic parity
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
            # Classical Kuandui adjacent macro-domain match (e.g. 天[天文]/春[時令], 馬[鳥獸]/風[天文])
            sem_acc += pos_w[i] * 0.72
        elif compat >= 0.85 and u_id in (2, 3):
            # Parallel dynamic verbs/adjectives with compatible UPOS still carry moderate semantic affinity
            sem_acc += pos_w[i] * 0.45

    # Score rhythm match consistently via `rhythm_id` so 32B bucket records & online profiles yield identical scores!
    rhythm_bonus = 1.0 if up.rhythm_id == down.rhythm_id else 0.50

    s_syn = min(1.0, max(0.0, 0.80 * (upos_acc / w_total) + 0.20 * rhythm_bonus))
    s_sem = min(1.0, max(0.0, sem_acc / max(1e-6, sem_weight_total)))
    return float(s_syn), float(s_sem)


def _format_pos_sem_label(upos_id: int, sem_mask: int, *, trad: bool) -> tuple[str, bool]:
    u_idx = min(11, max(0, int(upos_id)))
    upos_lbl = COARSE_UPOS_LABELS_TRAD[u_idx] if trad else COARSE_UPOS_LABELS_SIMP[u_idx]
    sem_labels = SEMANTIC_SHORT_LABELS_TRAD if trad else SEMANTIC_SHORT_LABELS_SIMP
    if sem_mask == 0 or u_idx in FUNCTION_UPOS_IDS:
        return upos_lbl, False
    # Pick lowest set bit (most specific nominal domain 0..13 precedes generic 14..15)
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
    pos_upos_matches: Sequence[bool] | None = None,
) -> list[dict[str, Any]]:
    L = min(up.length, down.length)
    if pos_upos_matches is None or len(pos_upos_matches) < L:
        computed_matches, _, u_tp, d_tp = _compute_position_upos_matches(
            up,
            down,
            borrow_hits=borrow_hits,
            topo_positions=topo_positions,
            wuqing_static_positions=wuqing_static_positions,
        )
    else:
        computed_matches = list(pos_upos_matches)
        u_tp = is_clause_final_particle_tail(up.text_trad[:L], up.coarse_upos, up.sem_masks)
        d_tp = is_clause_final_particle_tail(down.text_trad[:L], down.coarse_upos, down.sem_masks)
    tail_part_mismatch = u_tp != d_tp

    grid: list[dict[str, Any]] = []
    for i in range(L):
        u_id = min(11, max(0, up.coarse_upos[i]))
        d_id = min(11, max(0, down.coarse_upos[i]))
        is_wq_pos = bool(wuqing_static_positions and i in wuqing_static_positions)
        upos_match = bool(computed_matches[i] or is_wq_pos)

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
            and (sem_inter or (u_func and d_func) or rel_tag in ("#", "=", "↔"))
        )

        u_disp_mask = int(up.sem_masks[i])
        d_disp_mask = int(down.sem_masks[i])
        if is_wq_pos:
            u_st = _get_static_char_sem_mask(up.text_trad[i])
            d_st = _get_static_char_sem_mask(down.text_trad[i])
            shared_st = (u_disp_mask | u_st) & (d_disp_mask | d_st)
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
                "upos_match": upos_match,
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
    ) -> tuple[dict[str, Any], TierAnalysis, Any]:
        tier_info = evaluate_tonal_tier(
            up_view.tone_bits,
            down_view.tone_bits,
            length=min(up_view.length, down_view.length),
            tier_gammas=w.get("tier_gammas", TIER_GAMMAS),
        )

        # Apply 2-char classical proper toponym disambiguation without mutating shared `q_view` across candidates!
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

        borrow_hits = self.borrow_dict.detect_pair_borrows(
            up_view.text_trad,
            down_view.text_trad,
            up_view.sem_masks,
            down_view.sem_masks,
            up_view.coarse_upos,
            down_view.coarse_upos,
        )

        _, pre_topo_pos = evaluate_intra_topology(up_view.text_trad, down_view.text_trad)
        rule_syn, rule_sem = compute_rule_structural_scores(
            up_view, down_view, borrow_hits=borrow_hits, topo_positions=pre_topo_pos
        )

        u_txt = up_view.text_trad
        d_txt = down_view.text_trad
        q_role_for_topo: Literal["up", "down", "pair"] = (
            "down" if candidate_role == "up" else ("up" if candidate_role == "down" else "pair")
        )

        # Detect 2-char Verb-Object (`對酒`, `開窗`) vs Modifier-Noun (`白雲`, `眾船`, `主人`, `返景`) construct split
        construct_mismatch = False
        if L_pair in (5, 7) and not borrow_hits:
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
                        construct_mismatch = True

        pos_upos_matches, tail_upos_compat, u_tail_part, d_tail_part = _compute_position_upos_matches(
            up_view,
            down_view,
            borrow_hits=borrow_hits,
            topo_positions=pre_topo_pos,
        )
        upos_mismatch_cnt = sum(1 for m in pos_upos_matches if not m)
        tail_part_mismatch = u_tail_part != d_tail_part

        # Classical 7-char `2-2-2-1` historical toponym & predicate-subtype isomorphism check (§1.2, §2.4):
        u_hist_prop46 = L_pair == 7 and len(u_txt) >= 7 and u_txt[4:6] in self.borrow_dict.proper_fixes
        d_hist_prop46 = L_pair == 7 and len(d_txt) >= 7 and d_txt[4:6] in self.borrow_dict.proper_fixes
        strict_2221_isomorphic = False
        subtype_syn_scale = 0.80 if construct_mismatch else 1.0
        subtype_sem_scale = 0.85 if construct_mismatch else 1.0

        # Sentence-final modal particle vs content tail asymmetry (`流水落花春去也 / 新秋過雨月如霜`)
        if tail_part_mismatch:
            subtype_syn_scale *= 0.72
            subtype_sem_scale *= 0.75

        # Deflate cross-encoder token-identity self-attention inflation on non-exempt same-position collisions (`不 == 不`)
        non_exempt_same = sum(
            1 for idx_i in range(L_pair) if u_txt[idx_i] == d_txt[idx_i] and u_txt[idx_i] not in SAME_POS_EXEMPT_PARTICLES
        )
        if non_exempt_same > 0:
            subtype_syn_scale *= 0.86 ** non_exempt_same
            subtype_sem_scale *= 0.90 ** non_exempt_same

        # Symmetric intra-line repetition conservation deflation (identical across `search` and `explain`)
        if not pre_topo_pos:
            u_c_grps = content_rep_groups(u_txt[:L_pair])
            d_c_grps = content_rep_groups(d_txt[:L_pair])
            if u_c_grps or d_c_grps:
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
                # §1.2 Pianku: Historical proper toponym paired with generic descriptive modifier
                subtype_syn_scale *= 0.83
                subtype_sem_scale *= 0.79
                if verb_subtype_mismatch:
                    subtype_syn_scale *= 0.90
                    subtype_sem_scale *= 0.88

        # Monotonic structural attenuation when `upos_mismatch_cnt >= 2` so Cross-Encoder single-sentence
        # fluency shortcuts (`急流勇退真難事`, `亭高望遠破天慳`) never override positional misalignment!
        if upos_mismatch_cnt >= 4:
            mis_syn_scale, mis_sem_scale = 0.60, 0.68
        elif upos_mismatch_cnt == 3:
            mis_syn_scale, mis_sem_scale = 0.72, 0.80
        elif upos_mismatch_cnt == 2:
            mis_syn_scale, mis_sem_scale = 0.84, 0.90
        else:
            mis_syn_scale, mis_sem_scale = 1.0, 1.0

        if rerank_out is not None and "s_syn" in rerank_out and "s_sem" in rerank_out:
            m_syn = float(min(1.0, max(0.0, rerank_out["s_syn"])))
            m_sem = float(min(1.0, max(0.0, rerank_out["s_sem"])))
            p_anti_m = float(rerank_out.get("p_anti", 0.0))
            has_antonym_anchor = p_anti_m >= 0.35 and any(
                self.kb.is_antonym(u_txt[i], d_txt[i])
                and (
                    (u_txt[i] in ("有", "無") and d_txt[i] in ("有", "無"))
                    or _UPOS_COMPAT[min(11, max(0, u_upos[i]))][min(11, max(0, d_upos[i]))] >= 0.45
                )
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
            elif borrow_hits or has_antonym_anchor:
                s_syn = max(m_syn, rule_syn) * min(1.0, subtype_syn_scale)
                s_sem = max(m_sem, rule_sem) * min(1.0, subtype_sem_scale)
            else:
                s_syn = (0.85 * m_syn + 0.15 * rule_syn) * subtype_syn_scale
                s_sem = (0.85 * m_sem + 0.15 * rule_sem) * subtype_sem_scale
        else:
            s_syn = rule_syn * subtype_syn_scale * min(1.0, mis_syn_scale + (0.08 if upos_mismatch_cnt >= 2 else 0.0))
            s_sem = rule_sem * subtype_sem_scale * min(1.0, mis_sem_scale + (0.06 if upos_mismatch_cnt >= 2 else 0.0))

        rel = analyze_couplet_relations(
            up_text=up_view.text_trad,
            down_text=down_view.text_trad,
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
            upos_mismatch_cnt=upos_mismatch_cnt,
            tail_upos_compat=tail_upos_compat,
            up_tail_is_part=u_tail_part,
            down_tail_is_part=d_tail_part,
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
            pos_upos_matches=pos_upos_matches,
        )

        styles_trad = [TAG_DISPLAY_TRAD.get(t, t) for t in rel.styles]
        defects_trad = [TAG_DISPLAY_TRAD.get(t, t) for t in rel.defects]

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
            "is_same_poem": bool(is_same_poem),
            "is_origin_couplet": bool(cand_view.is_origin_couplet),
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

        # Sort descending by total_score, sinking `全句合掌` strictly to the bottom tier (§1.2)
        results.sort(key=_rank_key, reverse=True)
        # Deduplicate identical non-empty verse texts within the same `is_same_poem` partition
        # (preserving highest-scoring / earliest-poem entry while ensuring Channel O `is_origin_couplet` partners survive!)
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
                    kept.sort(
                        key=lambda item: (
                            0 if DEFECT_FULL_HEZHANG in item["defects"] else 1,
                            item["total_score"],
                            -item["line_id"],
                        ),
                        reverse=True,
                    )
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
