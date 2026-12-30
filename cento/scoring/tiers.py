"""Tonal tier evaluation (T0..T3) with 5-char vs 7-char rhythm separation (§1.3).

Rules:
- Tonal tiers ONLY evaluate inter-line tonal opposition across aligned positions,
  NEVER penalizing intra-line Gu-Ping / Ao-Jiu / San-Ping-Wei (§1.2 Rule 4).
- Non-tail dual-reading characters (`0b11`) take the most charitable valid reading
  that maximizes inter-line tonal opposition (`tone_rel = "flexible"`).
- Tail position enforces hard rule `上仄下平` (`up` can read Ze `0b10`, `down` can read Ping `0b01`).
- 5-char lines (0-indexed):
    rhythm positions = (1, 3) [2nd, 4th chars]; non-rhythm = (0, 2) [1st, 3rd chars]
    T0: 2/2 rhythm opposite AND pos 2 (3rd char) opposite
    T1: 2/2 rhythm opposite (pos 0, 2 unconstrained)
    T2: 1/2 rhythm opposite
    T3: 0/2 rhythm opposite (tail-only opposition)
- 7-char lines (0-indexed):
    rhythm positions = (1, 3, 5) [2nd, 4th, 6th chars]; non-rhythm = (0, 2, 4) [1st, 3rd, 5th chars]
    T0: 3/3 rhythm opposite AND pos 2, 4 (3rd, 5th chars) both opposite
    T1: 3/3 rhythm opposite (pos 0, 2, 4 unconstrained)
    T2: 2/3 rhythm opposite
    T3: <=1/3 rhythm opposite (tail-only opposition)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

from cento.constants import (
    BITS_TO_TONE,
    TIER_GAMMAS,
    TONE_AMBIG,
    TONE_BIT_BOTH,
    TONE_BIT_P,
    TONE_BIT_Z,
    TONE_PING,
    TONE_SYMBOLS,
    TONE_ZE,
    VALID_LENGTHS,
)

TierName = Literal["T0", "T1", "T2", "T3"]
ToneRel = Literal["match", "mismatch", "flexible"]


@dataclass(slots=True, frozen=True)
class TierAnalysis:
    """Detailed tonal alignment and tier classification for an upper/lower couplet."""

    tier: TierName
    tier_gamma: float
    rhythm_matches: int
    rhythm_total: int
    tail_tone_valid: bool
    tail_diagnostic: str | None
    tone_rels: tuple[ToneRel, ...]
    tone_matches: tuple[bool, ...]
    up_tones: tuple[str, ...]
    down_tones: tuple[str, ...]
    up_symbols: tuple[str, ...]
    down_symbols: tuple[str, ...]


def bits_to_tone_code(bit: int) -> str:
    """Convert 2-bit tone mask (`1=P, 2=Z, 3=A`) to `'P' | 'Z' | 'A'`."""
    masked = int(bit) & TONE_BIT_BOTH
    return BITS_TO_TONE.get(masked, TONE_AMBIG)


def eval_non_tail_opposition(up_bit: int, down_bit: int) -> tuple[ToneRel, bool]:
    """Evaluate tonal opposition at a non-tail position under charitable dual-reading."""
    u = int(up_bit) & TONE_BIT_BOTH
    d = int(down_bit) & TONE_BIT_BOTH
    if u == 0 or d == 0:
        return "mismatch", False

    can_oppose = bool(((u & TONE_BIT_P) and (d & TONE_BIT_Z)) or ((u & TONE_BIT_Z) and (d & TONE_BIT_P)))
    if not can_oppose:
        return "mismatch", False

    if u == TONE_BIT_BOTH or d == TONE_BIT_BOTH:
        return "flexible", True
    return "match", True


def eval_tail_opposition(up_bit: int, down_bit: int) -> tuple[ToneRel, bool, str | None]:
    """Evaluate hard `上仄下平` constraint at the tail character (`pos = L - 1`)."""
    u = int(up_bit) & TONE_BIT_BOTH
    d = int(down_bit) & TONE_BIT_BOTH
    up_can_z = bool(u & TONE_BIT_Z)
    down_can_p = bool(d & TONE_BIT_P)

    if up_can_z and down_can_p:
        if u == TONE_BIT_BOTH or d == TONE_BIT_BOTH:
            return "flexible", True, None
        return "match", True, None

    if (u & TONE_BIT_P) and not up_can_z and (d & TONE_BIT_Z) and not down_can_p:
        diag = "失对/同平仄尾（上下颠倒）：上联末字为平、下联末字为仄，违背「上仄下平」定格"
    elif not up_can_z and down_can_p:
        diag = "失对/同平仄尾（同平尾）：上联末字为平声，上下联同平尾不入对"
    elif up_can_z and not down_can_p:
        diag = "失对/同平仄尾（同仄尾）：下联末字为仄声，上下联同仄尾不入对"
    else:
        diag = "失对/同平仄尾：末字古音平仄未能满足「上仄下平」"
    return "mismatch", False, diag


def evaluate_tonal_tier(
    up_tone_bits: Sequence[int],
    down_tone_bits: Sequence[int],
    length: int | None = None,
    tier_gammas: Mapping[str, float] | None = None,
) -> TierAnalysis:
    """Classify couplet into T0..T3 and return per-character tonal alignment metadata."""
    L = length if length is not None else min(len(up_tone_bits), len(down_tone_bits))
    if L not in VALID_LENGTHS:
        raise ValueError(f"Unsupported verse length {L}; expected one of {VALID_LENGTHS}")
    if len(up_tone_bits) < L or len(down_tone_bits) < L:
        raise ValueError(
            f"Tone bit sequences shorter than length {L}: "
            f"len(up)={len(up_tone_bits)}, len(down)={len(down_tone_bits)}"
        )

    gammas = TIER_GAMMAS if tier_gammas is None else tier_gammas

    rels: list[ToneRel] = []
    matches: list[bool] = []
    up_tones: list[str] = []
    down_tones: list[str] = []
    up_syms: list[str] = []
    down_syms: list[str] = []

    for i in range(L - 1):
        ub = int(up_tone_bits[i])
        db = int(down_tone_bits[i])
        rel, matched = eval_non_tail_opposition(ub, db)
        ut = bits_to_tone_code(ub)
        dt = bits_to_tone_code(db)
        rels.append(rel)
        matches.append(matched)
        up_tones.append(ut)
        down_tones.append(dt)
        up_syms.append(TONE_SYMBOLS[ut])
        down_syms.append(TONE_SYMBOLS[dt])

    # Tail position L - 1
    ub_tail = int(up_tone_bits[L - 1])
    db_tail = int(down_tone_bits[L - 1])
    tail_rel, tail_valid, tail_diag = eval_tail_opposition(ub_tail, db_tail)
    ut_tail = bits_to_tone_code(ub_tail)
    dt_tail = bits_to_tone_code(db_tail)
    rels.append(tail_rel)
    matches.append(tail_valid)
    up_tones.append(ut_tail)
    down_tones.append(dt_tail)
    up_syms.append(TONE_SYMBOLS[ut_tail])
    down_syms.append(TONE_SYMBOLS[dt_tail])

    if L == 5:
        rhy_total = 2
        rhy_matches = int(matches[1]) + int(matches[3])
        if rhy_matches == 2 and matches[2]:
            tier: TierName = "T0"
        elif rhy_matches == 2:
            tier = "T1"
        elif rhy_matches == 1:
            tier = "T2"
        else:
            tier = "T3"
    else:
        # L == 7: rhythm = pos 1, 3, 5 (2nd, 4th, 6th); T0 also checks pos 2, 4 (3rd, 5th)
        rhy_total = 3
        rhy_matches = int(matches[1]) + int(matches[3]) + int(matches[5])
        if rhy_matches == 3 and matches[2] and matches[4]:
            tier = "T0"
        elif rhy_matches == 3:
            tier = "T1"
        elif rhy_matches == 2:
            tier = "T2"
        else:
            tier = "T3"

    gamma = float(gammas.get(tier, TIER_GAMMAS[tier]))

    return TierAnalysis(
        tier=tier,
        tier_gamma=gamma,
        rhythm_matches=rhy_matches,
        rhythm_total=rhy_total,
        tail_tone_valid=tail_valid,
        tail_diagnostic=tail_diag,
        tone_rels=tuple(rels),
        tone_matches=tuple(matches),
        up_tones=tuple(up_tones),
        down_tones=tuple(down_tones),
        up_symbols=tuple(up_syms),
        down_symbols=tuple(down_syms),
    )
