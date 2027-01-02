"""4-Bucket 32-Byte Structural Signature Array & `<8ms` Vectorized Dual-Transform Scanner (§2.2, §5.2).

Exact 32-Byte fixed-width record layout (`BUCKET_RECORD_DTYPE.itemsize == 32`):
  - `char_sig`      : `uint8[7]`  (7 B) — per position: `bit0..1 = tone_bits`, `bit2..5 = coarse_upos`, `bit6 = is_func`
  - `rhythm_neg`    : `uint8`     (1 B) — `bit0..5 = rhythm_id (0..63)`, `bit7 = neg_flag (0|1)`
  - `intra_topo_id` : `uint8`     (1 B) — `0` = all distinct, `1..255` = intra-line repetition equivalence ID
  - `flags`         : `uint8`     (1 B) — `bit0 = tail_is_dual`, `bit1..3 = length (5 or 7)`, `bit4..7 = self_pair_mask`
  - `sem_masks`     : `uint16[7]` (14 B) — 16-bit classical semantic bitmask per char
  - `line_id`       : `int32`     (4 B) — contiguous primary key in `corpus.sqlite` (`0..N-1`)
  - `poem_id`       : `int32`     (4 B) — poem primary key in `corpus.sqlite`
  Total = 7 + 1 + 1 + 1 + 14 + 4 + 4 = 32 Bytes/line (~86.4 MB across 2.7M lines).

Physical bucket routing rule (§2.1, §5.2):
  - Tail `tone_bits & 0b01` (can read Ping) -> enters `{length}_P`
  - Tail `tone_bits & 0b10` (can read Ze)   -> enters `{length}_Z`
  - Unresolved dual-reading tail (`tone_bits == 0b11`) enters BOTH `{length}_P` and `{length}_Z`!
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from cento.constants import (
    BUCKETS,
    BUCKETS_DIR,
    FUNCTION_UPOS_IDS,
    PROFILES_DIR,
    SEM_BIT_ACTION_STATE,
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
    TONE_BIT_BOTH,
    TONE_BIT_P,
    TONE_BIT_Z,
    TONE_PING,
    TONE_ZE,
    VALID_LENGTHS,
)

# Classical Kuandui (邻近宽对) macro-domains (Wang Li《汉语诗律学》)
MACRO_NATURE_MASK: int = (
    SEM_BIT_ASTRONOMY | SEM_BIT_GEOGRAPHY | SEM_BIT_SEASON_TIME | SEM_BIT_FLORA | SEM_BIT_FAUNA
)
MACRO_MATERIAL_MASK: int = SEM_BIT_ARCHITECTURE | SEM_BIT_ARTIFACT | SEM_BIT_FOOD_GEM
MACRO_HUMAN_MASK: int = SEM_BIT_HUMAN_BODY | SEM_BIT_LIT_OFFICE | SEM_BIT_EMOTION_SENSE


def expand_to_macro_domain(sem_mask: int) -> int:
    """Map a fine 16-bit semantic mask to its enclosing classical macro-domain mask for Kuandui recall."""
    m = int(sem_mask)
    out = 0
    if m & MACRO_NATURE_MASK:
        out |= MACRO_NATURE_MASK
    if m & MACRO_MATERIAL_MASK:
        out |= MACRO_MATERIAL_MASK
    if m & MACRO_HUMAN_MASK:
        out |= MACRO_HUMAN_MASK
    return out
from cento.recall.borrow_dict import BorrowExpansion

BUCKET_RECORD_DTYPE = np.dtype(
    [
        ("char_sig", np.uint8, (7,)),
        ("rhythm_neg", np.uint8),
        ("intra_topo_id", np.uint8),
        ("flags", np.uint8),
        ("sem_masks", np.uint16, (7,)),
        ("line_id", np.int32),
        ("poem_id", np.int32),
    ],
    align=False,
)
assert BUCKET_RECORD_DTYPE.itemsize == 32, f"Expected 32B record, got {BUCKET_RECORD_DTYPE.itemsize}B"

# Soft UPOS compatibility matrix M_upos[q_upos, c_upos] (12 x 12, float32) (§2.2)
# Separates dynamic action verbs (2: VERB, e.g. `對酒/持杯`) from attributive adjectives (3: ADJ, e.g. `白雲/眾船`)
UPOS_COMPAT_MATRIX = np.array(
    [
        # NOUN  PROPN VERB  ADJ   ADV   NUM   PRON  AUX   ADP   CONJ  PART  OTHER
        [1.00, 0.88, 0.12, 0.32, 0.04, 0.28, 0.28, 0.00, 0.04, 0.00, 0.00, 0.18],  # 0 NOUN
        [0.88, 1.00, 0.08, 0.18, 0.04, 0.24, 0.24, 0.00, 0.04, 0.00, 0.00, 0.18],  # 1 PROPN
        [0.12, 0.08, 1.00, 0.48, 0.22, 0.04, 0.04, 0.32, 0.38, 0.04, 0.04, 0.12],  # 2 VERB
        [0.32, 0.18, 0.48, 1.00, 0.32, 0.26, 0.08, 0.18, 0.08, 0.04, 0.04, 0.12],  # 3 ADJ
        [0.04, 0.04, 0.22, 0.32, 1.00, 0.12, 0.18, 0.38, 0.32, 0.32, 0.22, 0.12],  # 4 ADV
        [0.28, 0.24, 0.04, 0.26, 0.12, 1.00, 0.18, 0.00, 0.00, 0.00, 0.00, 0.12],  # 5 NUM
        [0.28, 0.24, 0.04, 0.08, 0.18, 0.18, 1.00, 0.24, 0.18, 0.14, 0.18, 0.12],  # 6 PRON
        [0.00, 0.00, 0.32, 0.18, 0.38, 0.00, 0.24, 1.00, 0.34, 0.28, 0.34, 0.12],  # 7 AUX
        [0.04, 0.04, 0.38, 0.08, 0.32, 0.00, 0.18, 0.34, 1.00, 0.44, 0.28, 0.12],  # 8 ADP
        [0.00, 0.00, 0.04, 0.04, 0.32, 0.00, 0.14, 0.28, 0.44, 1.00, 0.34, 0.12],  # 9 CONJ
        [0.00, 0.00, 0.04, 0.04, 0.22, 0.00, 0.18, 0.34, 0.28, 0.34, 1.00, 0.18],  # 10 PART
        [0.18, 0.18, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.18, 0.55],  # 11 OTHER
    ],
    dtype=np.float32,
)

# Pre-decode lookup tables for all 128 possible 7-bit `char_sig` byte values (0..127)
_ALL_SIG_BYTES = np.arange(128, dtype=np.uint8)
_SIG_TONE = (_ALL_SIG_BYTES & 0x03).astype(np.int32)
_SIG_UPOS = np.minimum(11, (_ALL_SIG_BYTES >> 2) & 0x0F).astype(np.int32)
_SIG_FUNC = ((_ALL_SIG_BYTES >> 6) & 0x01).astype(np.int32)


def pack_char_sig(tone_bits: int, coarse_upos: int, is_func: int | bool) -> int:
    """Pack a character's `(tone_bits[2b], coarse_upos[4b], is_func[1b])` into a 7-bit `uint8` (`0..127`)."""
    t = int(tone_bits) & 0x03
    u = min(11, max(0, int(coarse_upos))) & 0x0F
    f = 1 if is_func else 0
    return int(t | (u << 2) | (f << 6))


def unpack_record_profile(rec: np.void | Mapping[str, Any], length: int | None = None) -> dict[str, Any]:
    """Unpack a 32-Byte bucket record back into full M2 linguistic features in `O(1)`."""
    flags = int(rec["flags"])
    L = int(length) if length is not None else ((flags >> 1) & 0x07)
    if L not in VALID_LENGTHS:
        L = 7
    self_pair_mask = (flags >> 4) & 0x0F
    csig = rec["char_sig"]
    sem = rec["sem_masks"]
    rhy_neg = int(rec["rhythm_neg"])

    tone_bits = tuple(int(csig[i]) & 0x03 for i in range(L))
    coarse_upos = tuple(min(11, (int(csig[i]) >> 2) & 0x0F) for i in range(L))
    func_mask = 0
    for i in range(L):
        if (int(csig[i]) >> 6) & 0x01:
            func_mask |= 1 << i

    return {
        "line_id": int(rec["line_id"]),
        "poem_id": int(rec["poem_id"]),
        "length": L,
        "tone_bits": tone_bits,
        "coarse_upos": coarse_upos,
        "sem_masks": tuple(int(sem[i]) for i in range(L)),
        "func_mask": func_mask,
        "neg_flag": 1 if (rhy_neg & 0x80) else 0,
        "has_neg_polarity": bool(rhy_neg & 0x80),
        "rhythm_id": rhy_neg & 0x3F,
        "intra_topo_id": int(rec["intra_topo_id"]),
        "self_pair_mask": self_pair_mask,
    }


def route_line_to_buckets(length: int, tail_tone_bits: int) -> list[str]:
    """Route a corpus line into 1 or 2 physical buckets (`{5,7}_{P,Z}`).

    Lines with unresolved dual-reading tail (`tail_tone_bits == 3`) enter BOTH `P` and `Z` buckets!
    """
    if length not in VALID_LENGTHS:
        return []
    t = int(tail_tone_bits) & TONE_BIT_BOTH
    targets: list[str] = []
    if t & TONE_BIT_P:
        targets.append(f"{length}_P")
    if t & TONE_BIT_Z:
        targets.append(f"{length}_Z")
    return targets


@dataclass(slots=True, frozen=True)
class QueryRouting:
    inferred_role: Literal["up", "down"]
    target_bucket: str
    can_flip_role: bool
    role_flipped: bool


def infer_query_routing(
    length: int,
    tail_tone_bits: int,
    *,
    tail_confidence: float = 1.0,
    primary_tail_tone: Literal["P", "Z"] | None = None,
    flip_role: bool = False,
) -> QueryRouting:
    """Infer query couplet role (`up` Ze-tail -> `{L}_P`; `down` Ping-tail -> `{L}_Z`) and `can_flip_role`."""
    if length not in VALID_LENGTHS:
        raise ValueError(f"Query length must be 5 or 7, got {length}")

    t = int(tail_tone_bits) & TONE_BIT_BOTH
    is_dual = t == TONE_BIT_BOTH
    can_flip = bool(is_dual and tail_confidence < 0.90)

    if t == TONE_BIT_Z:
        base_tail = TONE_ZE
    elif t == TONE_BIT_P:
        base_tail = TONE_PING
    else:
        base_tail = primary_tail_tone if primary_tail_tone in (TONE_PING, TONE_ZE) else TONE_PING

    effective_tail = base_tail
    did_flip = False
    if flip_role and (is_dual or can_flip):
        effective_tail = TONE_ZE if base_tail == TONE_PING else TONE_PING
        did_flip = True

    if effective_tail == TONE_ZE:
        role: Literal["up", "down"] = "up"
        bucket = f"{length}_P"
    else:
        role = "down"
        bucket = f"{length}_Z"

    return QueryRouting(
        inferred_role=role,
        target_bucket=bucket,
        can_flip_role=can_flip,
        role_flipped=did_flip,
    )


def build_structural_buckets(
    profiles_dir: Path | str = PROFILES_DIR,
    buckets_dir: Path | str = BUCKETS_DIR,
) -> dict[str, int]:
    """Compile M2 batch profile arrays into 4 contiguous 32-Byte `.npy` bucket files."""
    p_dir = Path(profiles_dir)
    out_dir = Path(buckets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = p_dir / "corpus_profiles.npz"
    self_pair: np.ndarray | None = None
    if (p_dir / "lengths.npy").is_file():
        lengths = np.load(p_dir / "lengths.npy", mmap_mode="r")
        tone_bits = np.load(p_dir / "tone_bits.npy", mmap_mode="r")
        coarse_upos = np.load(p_dir / "coarse_upos.npy", mmap_mode="r")
        func_mask = np.load(p_dir / "func_mask.npy", mmap_mode="r")
        neg_flag = np.load(p_dir / "neg_flag.npy", mmap_mode="r")
        rhythm_id = np.load(p_dir / "rhythm_id.npy", mmap_mode="r")
        intra_topo_id = np.load(p_dir / "intra_topo_id.npy", mmap_mode="r")
        sem_masks = np.load(p_dir / "sem_masks.npy", mmap_mode="r")
        poem_ids = np.load(p_dir / "poem_ids.npy", mmap_mode="r")
        if (p_dir / "self_pair.npy").is_file():
            self_pair = np.load(p_dir / "self_pair.npy", mmap_mode="r")
    elif npz_path.is_file():
        npz = np.load(npz_path)
        lengths = npz["lengths"]
        tone_bits = npz["tone_bits"]
        coarse_upos = npz["coarse_upos"]
        func_mask = npz["func_mask"]
        neg_flag = npz["neg_flag"]
        rhythm_id = npz["rhythm_id"]
        intra_topo_id = npz["intra_topo_id"]
        sem_masks = npz["sem_masks"]
        poem_ids = npz["poem_ids"]
        if "self_pair" in npz:
            self_pair = npz["self_pair"]
    else:
        raise FileNotFoundError(f"M2 profile arrays not found in {p_dir}")

    N = int(lengths.shape[0])
    all_line_ids = np.arange(N, dtype=np.int32)

    # Vectorized packing of all N lines into 32-Byte records
    t_clamped = np.bitwise_and(tone_bits[:, :7], 0x03).astype(np.uint8)
    u_clamped = np.minimum(11, np.bitwise_and(coarse_upos[:, :7], 0x0F)).astype(np.uint8)
    bit_shifts = np.arange(7, dtype=np.uint8)[None, :]
    f_bits = np.bitwise_and(np.right_shift(func_mask[:, None], bit_shifts), 0x01).astype(np.uint8)
    packed_char_sig = (t_clamped | np.left_shift(u_clamped, 2) | np.left_shift(f_bits, 6)).astype(np.uint8)

    packed_rhy_neg = (
        np.bitwise_and(rhythm_id, 0x3F).astype(np.uint8)
        | np.where(neg_flag > 0, np.uint8(0x80), np.uint8(0))
    )

    counts: dict[str, int] = {}
    dual_tail_total = 0

    for L in VALID_LENGTHS:
        len_mask = lengths == L
        len_idx = np.flatnonzero(len_mask)
        if len_idx.size == 0:
            for suffix in ("P", "Z"):
                b_name = f"{L}_{suffix}"
                empty_rec = np.zeros(0, dtype=BUCKET_RECORD_DTYPE)
                np.save(out_dir / f"{b_name}_records.npy", empty_rec)
                np.save(out_dir / f"{b_name}_line_ids.npy", np.zeros(0, dtype=np.int32))
                counts[b_name] = 0
            continue

        tail_col = t_clamped[len_idx, L - 1]
        dual_tail_total += int(np.count_nonzero(tail_col == TONE_BIT_BOTH))

        for suffix, req_bit in (("P", TONE_BIT_P), ("Z", TONE_BIT_Z)):
            b_name = f"{L}_{suffix}"
            hit = (tail_col & req_bit) != 0
            sel = len_idx[hit]
            m = int(sel.size)
            recs = np.zeros(m, dtype=BUCKET_RECORD_DTYPE)
            if m > 0:
                recs["char_sig"] = packed_char_sig[sel]
                recs["rhythm_neg"] = packed_rhy_neg[sel]
                recs["intra_topo_id"] = intra_topo_id[sel].astype(np.uint8)
                tail_is_dual = (t_clamped[sel, L - 1] == TONE_BIT_BOTH).astype(np.uint8)
                if self_pair is not None:
                    sp_bits = np.left_shift(np.bitwise_and(self_pair[sel], 0x0F).astype(np.uint8), np.uint8(4))
                else:
                    sp_bits = np.uint8(0)
                recs["flags"] = tail_is_dual | np.uint8(L << 1) | sp_bits
                recs["sem_masks"] = sem_masks[sel, :7].astype(np.uint16)
                recs["line_id"] = all_line_ids[sel]
                recs["poem_id"] = poem_ids[sel].astype(np.int32)

            np.save(out_dir / f"{b_name}_records.npy", recs)
            np.save(out_dir / f"{b_name}_line_ids.npy", recs["line_id"])
            counts[b_name] = m

    meta = {
        "total_corpus_lines": N,
        "dual_tail_lines": dual_tail_total,
        "dual_tail_ratio": round(dual_tail_total / max(1, N), 6),
        "record_itemsize_bytes": BUCKET_RECORD_DTYPE.itemsize,
        "bucket_counts": counts,
    }
    (out_dir / "buckets_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return counts


def _position_weights(length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(w_pos[7], w_sem[7], w_tone[7])` with higher tonal weight on rhythm points 2,4,[6] (§2.2).

    Non-tail tonal weight is kept mild in recall so T3 classical masterpieces (e.g. `春風飲餞灞陵原`)
    are never pruned before reaching reranking & M6 `gamma(T) ** w_t` attenuation (§2.4).
    """
    w_pos = np.zeros(7, dtype=np.float32)
    w_sem = np.zeros(7, dtype=np.float32)
    w_tone = np.zeros(7, dtype=np.float32)
    if length == 5:
        w_pos[:5] = [0.46, 0.48, 0.45, 0.48, 0.52]
        w_sem[:5] = [0.44, 0.48, 0.42, 0.48, 0.52]
        # Rhythm positions 1, 3 (2nd, 4th chars) strictly outweigh non-rhythm 0, 2 (1st, 3rd chars)
        w_tone[:5] = [0.015, 0.050, 0.020, 0.055, 0.100]
    else:
        w_pos[:7] = [0.46, 0.48, 0.44, 0.48, 0.50, 0.50, 0.52]
        w_sem[:7] = [0.44, 0.46, 0.40, 0.46, 0.52, 0.52, 0.54]
        # Rhythm positions 1, 3, 5 (2nd, 4th, 6th chars) strictly outweigh non-rhythm 0, 2, 4
        w_tone[:7] = [0.015, 0.045, 0.020, 0.045, 0.020, 0.045, 0.100]
    return w_pos, w_sem, w_tone


def _build_single_pos_lut(
    pos: int,
    length: int,
    q_tone_bit: int,
    q_upos_id: int,
    q_is_func: int,
    inferred_role: str,
    w_pos_i: float,
    w_tone_i: float,
) -> np.ndarray:
    """Build exact 128-entry float32 dual-transform score LUT for position `pos` (§2.2 T(q))."""
    u_q = min(11, max(0, int(q_upos_id)))
    upos_scores = UPOS_COMPAT_MATRIX[u_q, _SIG_UPOS].copy()
    if q_is_func:
        # Classical negative/function words (e.g. `無`[VERB,func=1] vs `不`[ADV]) align syntactically
        upos_scores = np.where(
            (_SIG_UPOS == 4) | (_SIG_FUNC == 1),
            np.maximum(upos_scores, np.float32(0.82)),
            upos_scores,
        )
    func_match = (_SIG_FUNC == (1 if q_is_func else 0)).astype(np.float32)
    pos_term = w_pos_i * (0.88 * upos_scores + 0.12 * func_match)

    # Sentence-final modal particle conservation (§1.2: e.g. `流水落花春去也` -> `...乎/哉/焉/耶/兮`)
    if pos == length - 1:
        if u_q == 10:
            pos_term = (
                pos_term
                + np.where(_SIG_UPOS == 10, np.float32(2.4), np.float32(0.0))
                + np.where(_SIG_FUNC == 1, np.float32(1.1), np.float32(-0.8))
            )
        elif not q_is_func:
            pos_term = pos_term - np.where(_SIG_UPOS == 10, np.float32(1.2), np.float32(0.0))

    # Dual tonal inversion T(q): pure opposite tone (1.0) slightly preferred over dual-reading (0.82)
    qt = int(q_tone_bit) & TONE_BIT_BOTH
    if pos == length - 1:
        req_bit = TONE_BIT_P if inferred_role == "up" else TONE_BIT_Z
        anti_tone = np.where(
            _SIG_TONE == req_bit,
            np.float32(1.0),
            np.where((_SIG_TONE & req_bit) != 0, np.float32(0.85), np.float32(0.0)),
        )
    else:
        if qt == TONE_BIT_P:
            anti_tone = np.where(
                _SIG_TONE == TONE_BIT_Z,
                np.float32(1.0),
                np.where((_SIG_TONE & TONE_BIT_Z) != 0, np.float32(0.82), np.float32(0.0)),
            )
        elif qt == TONE_BIT_Z:
            anti_tone = np.where(
                _SIG_TONE == TONE_BIT_P,
                np.float32(1.0),
                np.where((_SIG_TONE & TONE_BIT_P) != 0, np.float32(0.82), np.float32(0.0)),
            )
        elif qt == TONE_BIT_BOTH:
            anti_tone = np.where(_SIG_TONE != 0, np.float32(0.85), np.float32(0.0))
        else:
            anti_tone = np.zeros(128, dtype=np.float32)

    return (pos_term + w_tone_i * anti_tone).astype(np.float32)


# Shared scratch pool across all 4 BucketScanners (only 1 bucket is scanned per query call;
# max bucket ~800k / 4 workers = ~200k rows -> total shared scratch < 18 MB instead of 4x!)
_SHARED_SCAN_LOCK = threading.Lock()
_SHARED_SCRATCH: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []


def _ensure_shared_scratch(
    num_workers: int,
    max_chunk_rows: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    while len(_SHARED_SCRATCH) < num_workers:
        _SHARED_SCRATCH.append(
            (
                np.empty(max_chunk_rows, dtype=np.uint64),
                np.empty(max_chunk_rows, dtype=np.uint64),
                np.empty(max_chunk_rows, dtype=np.uint16),
                np.empty(max_chunk_rows, dtype=np.uint16),
                np.empty(max_chunk_rows, dtype=np.uint8),
                np.empty(max_chunk_rows, dtype=np.int32),
            )
        )
    for idx in range(num_workers):
        if _SHARED_SCRATCH[idx][0].shape[0] < max_chunk_rows:
            _SHARED_SCRATCH[idx] = (
                np.empty(max_chunk_rows, dtype=np.uint64),
                np.empty(max_chunk_rows, dtype=np.uint64),
                np.empty(max_chunk_rows, dtype=np.uint16),
                np.empty(max_chunk_rows, dtype=np.uint16),
                np.empty(max_chunk_rows, dtype=np.uint8),
                np.empty(max_chunk_rows, dtype=np.int32),
            )
    return _SHARED_SCRATCH


# Precompute 65536-entry specificity delta table once (128 KB total, ZERO per-bucket float64 heap bloat!)
_POP8_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_U16_ALL = np.arange(65536, dtype=np.uint16)
_BC16_ALL = _POP8_LUT[_U16_ALL & 0xFF] + _POP8_LUT[_U16_ALL >> 8]
_SPEC_DELTA_I16 = np.round(
    np.where(
        (_BC16_ALL >= 1) & (_BC16_ALL <= 2),
        np.float32(0.035),
        np.where(
            _BC16_ALL >= 4,
            np.float32(-0.025) * (_BC16_ALL.astype(np.float32) - np.float32(3.0)),
            np.float32(0.0),
        ),
    )
    * np.float32(2048.0)
).astype(np.int16)
_SPEC_BIAS_I32 = np.int32(round(0.50 * 2048.0))
_TOPO_ROW0_BIAS_I32 = np.int32(2560)
_TOPO_ROW0_BIAS_F32 = np.float32(2560.0 / 2048.0)
del _U16_ALL, _BC16_ALL


def _build_topo_affinity_luts() -> dict[int, np.ndarray]:
    """Precompute `256 x 256` int16 fixed-point (`scale=2048`) intra-line topology affinity LUTs.

    - Exact topology match (`q_topo == c_topo != 0`): `+4.20`
    - Partial subset/superset repetition pairs (`E_q ∩ E_c != ∅`, e.g. 1 of 2 loops in `中巴之東巴東山`): `+1.40 .. +2.40`
    - Different non-zero repetition slots when query also repeats: `+0.25`
    - Asymmetric unrequested repetition (`q_topo == 0` and `c_topo != 0`, e.g. `兩個` vs `雙雙`): `-0.85`
    """
    from cento.profile.profiler import _TOPO_TABLE_5, _TOPO_TABLE_7

    out: dict[int, np.ndarray] = {}
    for L, tbl in ((5, _TOPO_TABLE_5), (7, _TOPO_TABLE_7)):
        id_to_edges: dict[int, frozenset[tuple[int, int]]] = {}
        id_has_adj_aa: dict[int, bool] = {}
        for pat, tid in tbl.items():
            edges = frozenset(
                (i, j) for i in range(L) for j in range(i + 1, L) if pat[i] == pat[j]
            )
            id_to_edges[tid] = edges
            id_has_adj_aa[tid] = any((j - i) == 1 for i, j in edges)

        mat = np.zeros((256, 256), dtype=np.int16)
        # Row 0: query has NO intra-line repetition -> penalize unrequested single-side repetition (`AA` or `A_A`)
        for c_id in range(1, 256):
            pen = -1.15 if id_has_adj_aa.get(c_id, True) else -0.95
            mat[0, c_id] = np.int16(round(pen * 2048.0))

        for q_id in range(1, 256):
            eq = id_to_edges.get(q_id)
            for c_id in range(1, 256):
                if q_id == c_id:
                    mat[q_id, c_id] = np.int16(round(4.20 * 2048.0))
                elif eq:
                    ec = id_to_edges.get(c_id)
                    if ec:
                        inter = len(eq & ec)
                        if inter > 0:
                            ratio = inter / max(len(eq), len(ec))
                            mat[q_id, c_id] = np.int16(round((1.35 + 1.45 * ratio) * 2048.0))
                        else:
                            mat[q_id, c_id] = np.int16(round(0.25 * 2048.0))
                    else:
                        mat[q_id, c_id] = np.int16(round(1.20 * 2048.0))
                else:
                    # Hashed multi-group repetition patterns (`q_id >= 162`, e.g. 3+ repeat groups in 7-char verse):
                    # retain positive semi-isomorphic affinity so `strict_topo` does not zero out 1-2 group matches.
                    mat[q_id, c_id] = np.int16(round(1.20 * 2048.0))
        out[L] = mat
    return out


_TOPO_AFFINITY_I16: dict[int, np.ndarray] = _build_topo_affinity_luts()


class BucketScanner:
    """In-memory 32B structural bucket scanner executing exact `<8ms` Channel A + Channel B recall."""

    _SWAR_L15 = np.uint64(0x7FFF7FFF7FFF7FFF)
    _SWAR_H16 = np.uint64(0x8000800080008000)
    _SWAR_MAGIC_DIRECT = np.uint64(0x0000200040008001)

    def __init__(
        self,
        bucket_name: str,
        records: np.ndarray,
        *,
        num_workers: int = 8,
        source_path: Path | None = None,
    ) -> None:
        if bucket_name not in BUCKETS:
            raise ValueError(f"Unknown bucket {bucket_name}; expected one of {BUCKETS}")
        if records.dtype != BUCKET_RECORD_DTYPE:
            raise ValueError(f"Expected dtype {BUCKET_RECORD_DTYPE}, got {records.dtype}")

        self.bucket_name = bucket_name
        self.length = 5 if bucket_name.startswith("5_") else 7
        self.size = int(records.shape[0])

        # Stream-pack compact 14-bit Pair-LUT indices & 64-bit SWAR semantic lanes in 64K-row blocks
        # (<2 MB transient peak, saving ~338 MB resident RSS across 4 buckets vs whole-table float64 ops!)
        N = self.size
        L = self.length
        self._p01 = np.empty(N, dtype=np.uint16)
        self._p23 = np.empty(N, dtype=np.uint16)
        self._p45 = np.empty(N, dtype=np.uint16)
        self._p6r = np.empty(N, dtype=np.uint16)
        self._spec_bias_f32 = np.float32(0.50)
        self._spec_u16 = np.empty(N, dtype=np.uint16)
        self._sem_lo64 = np.empty(N, dtype=np.uint64)
        self._sem_hi64 = np.empty(N, dtype=np.uint64)
        self._topo_col = np.empty(N, dtype=np.uint8)
        self._neg_col = np.empty(N, dtype=np.uint8)

        step = 65_536
        acc_buf = np.empty(min(step, max(1, N)), dtype=np.int32)
        row0_topo_i32 = _TOPO_AFFINITY_I16[L][0].astype(np.int32)
        for s in range(0, N, step):
            e = min(N, s + step)
            sub = records[s:e]
            cs = sub["char_sig"]
            rn = sub["rhythm_neg"]
            sm = sub["sem_masks"]

            self._p01[s:e] = cs[:, 0].astype(np.uint16) | np.left_shift(cs[:, 1].astype(np.uint16), 7)
            self._p23[s:e] = cs[:, 2].astype(np.uint16) | np.left_shift(cs[:, 3].astype(np.uint16), 7)
            self._p45[s:e] = cs[:, 4].astype(np.uint16) | np.left_shift(cs[:, 5].astype(np.uint16), 7)
            rhy4 = (rn & np.uint8(0x0F)).astype(np.uint16)
            sp3 = (np.right_shift(sub["flags"], np.uint8(4)) & np.uint8(0x07)).astype(np.uint16)
            self._p6r[s:e] = cs[:, 6].astype(np.uint16) | np.left_shift(rhy4 | np.left_shift(sp3, 4), 7)
            self._neg_col[s:e] = np.right_shift(rn, np.uint8(7))
            t_col = sub["intra_topo_id"]
            self._topo_col[s:e] = t_col

            self._sem_lo64[s:e] = (
                sm[:, 0].astype(np.uint64)
                | np.left_shift(sm[:, 1].astype(np.uint64), 16)
                | np.left_shift(sm[:, 2].astype(np.uint64), 32)
                | np.left_shift(sm[:, 3].astype(np.uint64), 48)
            )
            self._sem_hi64[s:e] = (
                sm[:, 4].astype(np.uint64)
                | np.left_shift(sm[:, 5].astype(np.uint64), 16)
                | np.left_shift(sm[:, 6].astype(np.uint64), 32)
            )

            acc = acc_buf[: e - s]
            acc.fill(_SPEC_BIAS_I32)
            for col_i in range(L):
                acc += _SPEC_DELTA_I16[sm[:, col_i]]
            np.maximum(acc, 0, out=acc)
            # Pre-fuse `+2560` bias + `q_topo == 0` row-0 penalty directly into `_spec_u16` (0 extra memory,
            # 0 runtime topo passes for the 95% `q_topo == 0` queries!)
            acc += _TOPO_ROW0_BIAS_I32
            acc += row0_topo_i32[t_col]
            self._spec_u16[s:e] = acc.astype(np.uint16)
        del acc_buf

        # If backed by a file memmap, close sequential-scan pages and reopen a fresh lazy read-only memmap
        # so 0 file pages stay resident until random Top-140 candidate unpacking!
        if source_path is not None and isinstance(records, np.memmap):
            if getattr(records, "_mmap", None) is not None:
                records._mmap.close()
            del records
            self.records = np.load(source_path, mmap_mode="r")
        else:
            self.records = records

        self._sem_mat = self.records["sem_masks"]
        self._cs_raw = self.records["char_sig"]

        self._num_workers = max(1, int(num_workers))
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self._num_workers, thread_name_prefix=f"scan-{bucket_name}")
            if self.size >= 32_768 and self._num_workers > 1
            else None
        )
        if self._pool is not None:
            bounds = np.linspace(0, self.size, self._num_workers + 1, dtype=int)
            self._chunks = [(int(bounds[i]), int(bounds[i + 1])) for i in range(self._num_workers)]
        else:
            self._chunks = [(0, self.size)]

        self._max_chunk = max((e - s for s, e in self._chunks), default=1)
        with _SHARED_SCAN_LOCK:
            _ensure_shared_scratch(len(self._chunks), max(1, self._max_chunk))

    @classmethod
    def from_file(cls, bucket_name: str, buckets_dir: Path | str = BUCKETS_DIR, num_workers: int = 8) -> BucketScanner:
        path = Path(buckets_dir) / f"{bucket_name}_records.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Bucket file missing: {path}")
        recs = np.load(path, mmap_mode="r")
        return cls(bucket_name, recs, num_workers=num_workers, source_path=path)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def scan_dual_transform(
        self,
        *,
        tone_bits: Sequence[int],
        coarse_upos: Sequence[int],
        sem_masks: Sequence[int],
        func_mask: int,
        rhythm_id: int,
        intra_topo_id: int,
        inferred_role: str,
        has_neg_polarity: bool = False,
        self_pair_mask: int = 0,
        top_k_a: int = 80,
        borrows: Sequence[BorrowExpansion] = (),
        top_k_b: int = 20,
        feedback_spec: Mapping[str, Any] | None = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Execute exact Channel A (`top_k_a`) and incremental Channel B (`top_k_b`) scan in one pass."""
        if self.size == 0:
            empty_i = np.zeros(0, dtype=np.int64)
            empty_f = np.zeros(0, dtype=np.float32)
            return (empty_i, empty_f), (empty_i, empty_f)

        L = self.length
        w_pos, w_sem, w_tone = _position_weights(L)
        w_sem = w_sem.copy()
        q_rhy = int(rhythm_id) & 0x0F

        pos_luts = [np.zeros(128, dtype=np.float32) for _ in range(7)]
        q_sem = np.zeros(7, dtype=np.uint16)
        q_macro_extra = np.zeros(7, dtype=np.uint16)
        for i in range(L):
            u_i = int(coarse_upos[i])
            is_f = ((int(func_mask) >> i) & 1) or (u_i in FUNCTION_UPOS_IDS)
            lut = _build_single_pos_lut(
                pos=i,
                length=L,
                q_tone_bit=int(tone_bits[i]),
                q_upos_id=u_i,
                q_is_func=int(is_f),
                inferred_role=inferred_role,
                w_pos_i=float(w_pos[i]),
                w_tone_i=float(w_tone[i]),
            )
            # Tail-3 attributive nominal compound (`舊湖海 [ADJ+NOUN+NOUN]` <-> `古少林 / 小樓臺`, NOT `困路岐 [VERB+N+N]`)
            is_tail3_attr_nominal = (
                i == L - 3
                and not is_f
                and u_i == 3
                and int(coarse_upos[i + 1]) in (0, 1)
                and int(coarse_upos[i + 2]) in (0, 1)
            )
            if is_tail3_attr_nominal:
                noun_mod_mask = (_SIG_FUNC == 0) & (_SIG_UPOS == 0)
                cur_u = UPOS_COMPAT_MATRIX[3, _SIG_UPOS]
                boost_noun = np.maximum(cur_u, np.float32(0.90)) - cur_u
                lut = lut + np.float32(float(w_pos[i]) * 0.88) * np.where(noun_mod_mask, boost_noun, np.float32(0.0))
                iso_attr_mask = (_SIG_FUNC == 0) & ((_SIG_UPOS == 3) | (_SIG_UPOS == 0))
                propn_attr_mask = (_SIG_FUNC == 0) & (_SIG_UPOS == 1)
                lead_verb_mask = (_SIG_UPOS == 2) | (_SIG_UPOS == 7) | (_SIG_UPOS == 8)
                lut = (
                    lut
                    + np.where(iso_attr_mask, np.float32(0.48 * float(w_pos[i])), np.float32(0.0))
                    + np.where(propn_attr_mask, np.float32(0.24 * float(w_pos[i])), np.float32(0.0))
                    - np.where(lead_verb_mask, np.float32(0.68 * float(w_pos[i])), np.float32(0.0))
                )
                if int(sem_masks[i]) == SEM_BIT_ACTION_STATE:
                    w_sem[i] *= np.float32(0.25)
            # Symmetric disyllabic modifier-noun head (`浮世 [ADJ+NOUN]` <-> `暮年 [NOUN+NOUN]`)
            elif i in (0, 2) and i + 1 < L and int(coarse_upos[i + 1]) in (0, 1) and u_i in (0, 3):
                mod_mask = (_SIG_UPOS == 0) | (_SIG_UPOS == 3)
                cur_u = UPOS_COMPAT_MATRIX[min(11, max(0, u_i)), _SIG_UPOS]
                boost_u = np.maximum(cur_u, np.float32(0.88)) - cur_u
                lut = lut + np.float32(float(w_pos[i]) * 0.88) * np.where(mod_mask, boost_u, np.float32(0.0))
                if u_i == 3 and int(sem_masks[i]) == SEM_BIT_ACTION_STATE:
                    w_sem[i] *= np.float32(0.25)
                elif u_i == 0 and (int(sem_masks[i]) & int(sem_masks[i + 1])) != 0:
                    q_macro_extra[i] = np.uint16(SEM_BIT_ACTION_STATE)
            # Compensate cleared `sem_mask=0` on frame-marked light verbs/prepositions (`作吏` <-> `除詩`)
            if i in (2, 4) and not is_f and u_i == 2 and (int(sem_masks[i]) & SEM_BIT_ACTION_STATE) != 0:
                frame_func_verb = (_SIG_FUNC == 1) & ((_SIG_UPOS == 2) | (_SIG_UPOS == 8))
                lut = lut + np.where(frame_func_verb, np.float32(0.82 * float(w_sem[i])), np.float32(0.0))
            # 7-char `2-2-1-2` (`rhy == 8`) single-char lead slot `pos == 4` (`盡-強名` <-> `寧-長策`)
            if L == 7 and i == 4 and q_rhy == 8 and u_i in (2, 4, 7, 8) and int(coarse_upos[6]) in (0, 1):
                lead_mask = (_SIG_UPOS == 2) | (_SIG_UPOS == 4) | (_SIG_UPOS == 7) | (_SIG_UPOS == 8)
                cur_u = UPOS_COMPAT_MATRIX[min(11, max(0, u_i)), _SIG_UPOS]
                boost_u = np.maximum(cur_u, np.float32(0.88)) - cur_u
                lut = lut + np.float32(float(w_pos[i]) * 0.88) * np.where(lead_mask, boost_u, np.float32(0.0))

            pos_luts[i] = lut
            q_sem[i] = np.uint16(int(sem_masks[i]) & 0xFFFF)

        # Apply interactive feedback prototype boosts & negative syntax/meaning penalties directly to LUTs!
        strict_topo = False
        excluded_bpos = np.empty(0, dtype=np.int64)
        if feedback_spec:
            strict_topo = bool(feedback_spec.get("strict_topo", False))
            for proto in feedback_spec.get("pos_prototypes", ()):
                p_upos = proto.get("coarse_upos", ())
                p_sems = proto.get("sem_masks", ())
                weight = float(proto.get("weight", 0.35))
                for i in range(min(L, len(p_upos))):
                    target_u = min(11, max(0, int(p_upos[i])))
                    pos_luts[i] += np.float32(weight * float(w_pos[i])) * (_SIG_UPOS == target_u).astype(np.float32)
                for i in range(min(L, len(p_sems))):
                    q_sem[i] = np.uint16(int(q_sem[i]) | (int(p_sems[i]) & 0xFFFF))

            for pen in feedback_spec.get("neg_upos_penalties", ()):
                p_idx = int(pen["pos"])
                bad_u = int(pen["upos_id"])
                strength = float(pen.get("penalty", 0.55))
                if 0 <= p_idx < L:
                    pos_luts[p_idx] = (
                        pos_luts[p_idx] - np.float32(strength) * (_SIG_UPOS == bad_u).astype(np.float32)
                    )

            for s_pen in feedback_spec.get("neg_sem_penalties", ()):
                p_idx = int(s_pen["pos"])
                bad_mask = np.uint16(int(s_pen["sem_mask"]) & 0xFFFF)
                if 0 <= p_idx < L and (q_sem[p_idx] & ~bad_mask) != 0:
                    q_sem[p_idx] = np.uint16(q_sem[p_idx] & ~bad_mask)

            excl_lids = feedback_spec.get("exclude_line_ids")
            if excl_lids:
                excl_arr = np.array(sorted({int(x) for x in excl_lids}), dtype=np.int32)
                lid_col = self.records["line_id"]
                # Bucket records are built in strictly ascending `line_id` order (`np.flatnonzero`):
                # O(K log N) binary search touches <= K*20 mmap pages instead of faulting the 24.5 MB table!
                if isinstance(self.records, np.memmap) or self.size > 4096:
                    cand_pos = np.searchsorted(lid_col, excl_arr)
                    in_bounds = cand_pos < self.size
                    if np.any(in_bounds):
                        valid_pos = cand_pos[in_bounds]
                        matched = lid_col[valid_pos] == excl_arr[in_bounds]
                        if np.any(matched):
                            excluded_bpos = np.unique(valid_pos[matched].astype(np.int64))
                else:
                    # Small in-memory synthetic unit-test arrays (which may use unsorted fixture `line_id`s)
                    excluded_bpos = np.flatnonzero(np.isin(lid_col, excl_arr)).astype(np.int64)

        # Combined 7-bit `(rhythm_id[4b] | self_pair_sig[3b])` LUT (128 entries -> 16384-entry `lut6r`)
        rhy_base = np.zeros(16, dtype=np.float32)
        if L == 5 and q_rhy in (0, 1):
            for compat_r in (0, 1):
                rhy_base[compat_r] = np.float32(0.25)
        elif L == 7 and q_rhy in (7, 8, 9):
            for compat_r in (7, 8, 9):
                rhy_base[compat_r] = np.float32(0.28)
        rhy_base[q_rhy] = np.float32(0.85)

        q_sp_kind = int(self_pair_mask) & 0x03
        q_sp_front = (int(self_pair_mask) >> 2) & 0x01
        sp_bonus = np.zeros(8, dtype=np.float32)
        if q_sp_kind != 0:
            for c_sp in range(1, 8):
                c_kind = c_sp & 0x03
                c_front = (c_sp >> 2) & 0x01
                same_slot = c_front == q_sp_front
                if c_kind == 1:
                    sp_bonus[c_sp] = np.float32(1.75 if same_slot else 1.35)
                elif c_kind == 2:
                    sp_bonus[c_sp] = np.float32(1.15 if same_slot else 0.85)

        rhy_lut = (rhy_base[None, :] + sp_bonus[:, None]).ravel().astype(np.float32)

        q_topo = int(intra_topo_id) & 0xFF
        topo_row_i16 = _TOPO_AFFINITY_I16[L][q_topo]
        topo_diff_i32 = (
            (topo_row_i16.astype(np.int32) - _TOPO_AFFINITY_I16[L][0].astype(np.int32))
            if q_topo != 0
            else None
        )
        topo_nonpos_lut = (topo_row_i16 <= 0) if (strict_topo and q_topo != 0) else None
        bias_f32 = _TOPO_ROW0_BIAS_F32
        min_valid_raw = int(_TOPO_ROW0_BIAS_I32) + 1

        SCALE = np.float32(2048.0)
        INV_SCALE = np.float32(1.0 / 2048.0)

        # Precompute incremental per-position delta LUTs & masks for <=2 Channel B borrow expansions
        # BEFORE applying constant non-negativity shifts to `pos_luts` so `new_lut - pos_luts[pos]` is shift-invariant!
        borrow_specs: list[list[tuple[int, np.ndarray | None, np.uint16, np.uint16, np.int32]]] = []
        if borrows and top_k_b > 0:
            for b_exp in borrows[:2]:
                pos_ops: list[tuple[int, np.ndarray | None, np.uint16, np.uint16, np.int32]] = []
                for pos in b_exp.positions:
                    if not (0 <= pos < L):
                        continue
                    alt_u = b_exp.alt_upos.get(pos, int(coarse_upos[pos]))
                    delta_lut_i32: np.ndarray | None = None
                    if alt_u != int(coarse_upos[pos]):
                        new_lut = _build_single_pos_lut(
                            pos=pos,
                            length=L,
                            q_tone_bit=int(tone_bits[pos]),
                            q_upos_id=alt_u,
                            q_is_func=int(alt_u in FUNCTION_UPOS_IDS),
                            inferred_role=inferred_role,
                            w_pos_i=float(w_pos[pos]),
                            w_tone_i=float(w_tone[pos]),
                        )
                        delta_lut_i32 = np.round((new_lut - pos_luts[pos]) * SCALE).astype(np.int32)
                    old_m = q_sem[pos]
                    new_m = np.uint16(b_exp.alt_sem_masks.get(pos, int(old_m)) & 0xFFFF)
                    ws_i32 = np.int32(round(float(w_sem[pos]) * 2048.0))
                    pos_ops.append((pos, delta_lut_i32, old_m, new_m, ws_i32))
                if pos_ops:
                    borrow_specs.append(pos_ops)

        # Shift any negative penalty entries (e.g. tail particle `-1.2`, tail-3 lead-verb suppression, or feedback penalty)
        # by a constant `>= 0` so all candidate relative differences stay 100% exact while `uint16` Pair LUTs never underflow!
        for i in range(L):
            min_v = float(pos_luts[i].min())
            if min_v < 0.0:
                pos_luts[i] = pos_luts[i] - np.float32(min_v)

        # Build 4 L1-cache-resident 14-bit Pair LUTs (float32 -> fixed-point uint16, scale=2048, max < 36000)
        lut01 = np.round((pos_luts[0][None, :] + pos_luts[1][:, None]).ravel() * SCALE).astype(np.uint16)
        lut23 = np.round((pos_luts[2][None, :] + pos_luts[3][:, None]).ravel() * SCALE).astype(np.uint16)
        lut45 = np.round((pos_luts[4][None, :] + pos_luts[5][:, None]).ravel() * SCALE).astype(np.uint16)
        lut6r = np.round((pos_luts[6][None, :] + rhy_lut[:, None]).ravel() * SCALE).astype(np.uint16)

        q_macro = np.array(
            [expand_to_macro_domain(int(q_sem[i])) | int(q_macro_extra[i]) for i in range(7)],
            dtype=np.uint16,
        )
        idx128 = np.arange(128, dtype=np.uint8)
        fine_combo_f32 = np.zeros(128, dtype=np.float32)
        macro_combo_f32 = np.zeros(128, dtype=np.float32)
        for b in range(L):
            bit_f = ((idx128 >> b) & 1).astype(np.float32)
            if q_macro[b] != 0:
                fine_combo_f32 += bit_f * (np.float32(0.72) * w_sem[b])
                macro_combo_f32 += bit_f * (np.float32(0.28) * w_sem[b])
            else:
                fine_combo_f32 += bit_f * w_sem[b]
        sem_lut_u16 = np.round(fine_combo_f32 * SCALE).astype(np.uint16)
        macro_lut_u16 = np.round(macro_combo_f32 * SCALE).astype(np.uint16)

        q_lo64 = np.uint64(
            int(q_sem[0])
            | (int(q_sem[1]) << 16)
            | (int(q_sem[2]) << 32)
            | (int(q_sem[3]) << 48)
        )
        q_hi64 = np.uint64(
            int(q_sem[4])
            | (int(q_sem[5]) << 16)
            | (int(q_sem[6]) << 32)
        )
        qm_lo64 = np.uint64(
            int(q_macro[0])
            | (int(q_macro[1]) << 16)
            | (int(q_macro[2]) << 32)
            | (int(q_macro[3]) << 48)
        )
        qm_hi64 = np.uint64(
            int(q_macro[4])
            | (int(q_macro[5]) << 16)
            | (int(q_macro[6]) << 32)
        )
        has_macro = bool(qm_lo64 != 0 or qm_hi64 != 0)
        w_neg_u16 = np.uint16(round(0.22 * 2048.0)) if has_neg_polarity else np.uint16(0)

        eff_ka = min(int(top_k_a), self.size)
        eff_kb = min(int(top_k_b), self.size) if borrow_specs else 0

        L15 = self._SWAR_L15
        H16 = self._SWAR_H16
        M_DIR = self._SWAR_MAGIC_DIRECT
        q_lo_no_h16 = (q_lo64 & H16) == 0
        q_hi_no_h16 = (q_hi64 & H16) == 0
        qm_lo_no_h16 = (qm_lo64 & H16) == 0
        qm_hi_no_h16 = (qm_hi64 & H16) == 0

        def _eval_chunk(chunk_id: int) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
            s, e = self._chunks[chunk_id]
            n_c = e - s
            if n_c <= 0:
                ei = np.zeros(0, dtype=np.int64)
                ef = np.zeros(0, dtype=np.float32)
                return ei, ef, []

            raw_a, raw_b, raw_sc, raw_tmp, raw_sem, raw_i32 = _SHARED_SCRATCH[chunk_id]
            u64_a = raw_a[:n_c]
            u64_b = raw_b[:n_c]
            sc_u16 = raw_sc[:n_c]
            tmp_u16 = raw_tmp[:n_c]
            sem_idx = raw_sem[:n_c]
            work_i32 = raw_i32[:n_c]

            # Zero-allocation Carry-SWAR fine semantic lanes (`M_DIR` gathers bits 15,31,47,63 into 60..63)
            np.bitwise_and(self._sem_lo64[s:e], q_lo64, out=u64_a)
            if q_lo_no_h16:
                np.add(u64_a, L15, out=u64_a)
                np.bitwise_and(u64_a, H16, out=u64_a)
                np.multiply(u64_a, M_DIR, out=u64_a)
                np.right_shift(u64_a, np.uint64(60), out=u64_a)
            else:
                np.bitwise_and(u64_a, L15, out=u64_b)
                np.add(u64_b, L15, out=u64_b)
                np.bitwise_or(u64_b, u64_a, out=u64_b)
                np.bitwise_and(u64_b, H16, out=u64_b)
                np.multiply(u64_b, M_DIR, out=u64_b)
                np.right_shift(u64_b, np.uint64(60), out=u64_a)

            if L == 7 and q_hi64 != 0:
                np.bitwise_and(self._sem_hi64[s:e], q_hi64, out=u64_b)
                if q_hi_no_h16:
                    np.add(u64_b, L15, out=u64_b)
                    np.bitwise_and(u64_b, H16, out=u64_b)
                    np.multiply(u64_b, M_DIR, out=u64_b)
                    np.right_shift(u64_b, np.uint64(56), out=u64_b)
                    np.bitwise_or(u64_a, u64_b, out=u64_a)
                else:
                    # Save 4-bit `b_lo` in `sem_idx` so `u64_a` can serve as temp carry buffer (0 extra buffer!)
                    np.copyto(sem_idx, u64_a, casting="unsafe")
                    np.bitwise_and(u64_b, L15, out=u64_a)
                    np.add(u64_a, L15, out=u64_a)
                    np.bitwise_or(u64_a, u64_b, out=u64_b)
                    np.bitwise_and(u64_b, H16, out=u64_b)
                    np.multiply(u64_b, M_DIR, out=u64_b)
                    np.right_shift(u64_b, np.uint64(56), out=u64_b)
                    u64_a[:] = sem_idx
                    np.bitwise_or(u64_a, u64_b, out=u64_a)
            elif L == 5 and q_hi64 != 0:
                np.bitwise_and(self._sem_hi64[s:e], q_hi64, out=u64_b)
                u64_a |= np.where(u64_b != 0, np.uint64(16), np.uint64(0))

            np.take(lut01, self._p01[s:e], out=sc_u16)
            np.take(sem_lut_u16, u64_a.view(np.intp), out=tmp_u16)
            np.add(sc_u16, tmp_u16, out=sc_u16)
            np.take(lut23, self._p23[s:e], out=tmp_u16)
            np.add(sc_u16, tmp_u16, out=sc_u16)
            np.take(lut45, self._p45[s:e], out=tmp_u16)
            np.add(sc_u16, tmp_u16, out=sc_u16)
            np.take(lut6r, self._p6r[s:e], out=tmp_u16)
            np.add(sc_u16, tmp_u16, out=sc_u16)
            np.add(sc_u16, self._spec_u16[s:e], out=sc_u16)

            if has_macro:
                np.bitwise_and(self._sem_lo64[s:e], qm_lo64, out=u64_a)
                if qm_lo_no_h16:
                    np.add(u64_a, L15, out=u64_a)
                    np.bitwise_and(u64_a, H16, out=u64_a)
                    np.multiply(u64_a, M_DIR, out=u64_a)
                    np.right_shift(u64_a, np.uint64(60), out=u64_a)
                else:
                    np.bitwise_and(u64_a, L15, out=u64_b)
                    np.add(u64_b, L15, out=u64_b)
                    np.bitwise_or(u64_b, u64_a, out=u64_b)
                    np.bitwise_and(u64_b, H16, out=u64_b)
                    np.multiply(u64_b, M_DIR, out=u64_b)
                    np.right_shift(u64_b, np.uint64(60), out=u64_a)
                if L == 7 and qm_hi64 != 0:
                    np.bitwise_and(self._sem_hi64[s:e], qm_hi64, out=u64_b)
                    if qm_hi_no_h16:
                        np.add(u64_b, L15, out=u64_b)
                        np.bitwise_and(u64_b, H16, out=u64_b)
                        np.multiply(u64_b, M_DIR, out=u64_b)
                        np.right_shift(u64_b, np.uint64(56), out=u64_b)
                        np.bitwise_or(u64_a, u64_b, out=u64_a)
                    else:
                        np.copyto(sem_idx, u64_a, casting="unsafe")
                        np.bitwise_and(u64_b, L15, out=u64_a)
                        np.add(u64_a, L15, out=u64_a)
                        np.bitwise_or(u64_a, u64_b, out=u64_b)
                        np.bitwise_and(u64_b, H16, out=u64_b)
                        np.multiply(u64_b, M_DIR, out=u64_b)
                        np.right_shift(u64_b, np.uint64(56), out=u64_b)
                        u64_a[:] = sem_idx
                        np.bitwise_or(u64_a, u64_b, out=u64_a)
                elif L == 5 and qm_hi64 != 0:
                    np.bitwise_and(self._sem_hi64[s:e], qm_hi64, out=u64_b)
                    u64_a |= np.where(u64_b != 0, np.uint64(16), np.uint64(0))
                np.take(macro_lut_u16, u64_a.view(np.intp), out=tmp_u16)
                np.add(sc_u16, tmp_u16, out=sc_u16)

            if w_neg_u16 != 0:
                sc_u16 += self._neg_col[s:e].astype(np.uint16) * w_neg_u16

            topo_zero_mask = None
            chunk_excl: np.ndarray | None = None
            if excluded_bpos.size > 0:
                lo_ex = int(np.searchsorted(excluded_bpos, s, side="left"))
                hi_ex = int(np.searchsorted(excluded_bpos, e, side="left"))
                if lo_ex < hi_ex:
                    chunk_excl = excluded_bpos[lo_ex:hi_ex] - s

            if topo_diff_i32 is None:
                # `q_topo == 0`: `_spec_u16` already includes `+2560 + row0_penalty` -> ZERO topo array passes!
                if chunk_excl is not None:
                    sc_u16[chunk_excl] = 0
            else:
                t_slice = self._topo_col[s:e]
                np.take(topo_diff_i32, t_slice, out=work_i32)
                if topo_nonpos_lut is not None:
                    topo_zero_mask = topo_nonpos_lut[t_slice]
                work_i32 += sc_u16
                np.clip(work_i32, min_valid_raw, 65000, out=work_i32)
                if topo_zero_mask is not None:
                    work_i32[topo_zero_mask] = 0
                if chunk_excl is not None:
                    work_i32[chunk_excl] = 0
                np.copyto(sc_u16, work_i32, casting="unsafe")

            ka = min(eff_ka, n_c)
            if ka < n_c:
                part_a = np.argpartition(sc_u16, -ka)[-ka:]
            else:
                part_a = np.arange(n_c, dtype=np.int64)

            b_chunk_out: list[tuple[np.ndarray, np.ndarray]] = []
            if eff_kb > 0:
                kb = min(eff_kb, n_c)
                s_mat = self._sem_mat[s:e]
                c_raw = self._cs_raw[s:e]
                base_i32 = sc_u16.astype(np.int32)
                for ops in borrow_specs:
                    np.copyto(work_i32, base_i32)
                    for pos, d_lut, old_m, new_m, ws_i32 in ops:
                        if d_lut is not None:
                            work_i32 += d_lut[c_raw[:, pos]]
                        if new_m != old_m:
                            old_hit = (s_mat[:, pos] & old_m) != 0 if old_m != 0 else False
                            new_hit = (s_mat[:, pos] & new_m) != 0
                            work_i32 += new_hit * np.int32(round(ws_i32 * 1.15)) - old_hit * ws_i32
                    # Re-apply hard feedback / strict-topology masks so Channel B never resurrects masked rows!
                    if topo_zero_mask is not None:
                        work_i32[topo_zero_mask] = 0
                    if chunk_excl is not None:
                        work_i32[chunk_excl] = 0
                    if kb < n_c:
                        part_b = np.argpartition(work_i32, -kb)[-kb:]
                    else:
                        part_b = np.arange(n_c, dtype=np.int64)
                    sb_raw = work_i32[part_b]
                    sb_out = np.where(
                        sb_raw > _TOPO_ROW0_BIAS_I32,
                        sb_raw.astype(np.float32) * INV_SCALE - bias_f32,
                        np.float32(0.0),
                    )
                    b_chunk_out.append((part_b + s, sb_out))

            sa_raw = sc_u16[part_a]
            sa_out = np.where(
                sa_raw > _TOPO_ROW0_BIAS_I32,
                sa_raw.astype(np.float32) * INV_SCALE - bias_f32,
                np.float32(0.0),
            )
            return part_a + s, sa_out, b_chunk_out

        with _SHARED_SCAN_LOCK:
            _ensure_shared_scratch(len(self._chunks), max(1, self._max_chunk))
            chunk_ids = range(len(self._chunks))
            if self._pool is not None and len(self._chunks) > 1:
                chunk_results = list(self._pool.map(_eval_chunk, chunk_ids))
            else:
                chunk_results = [_eval_chunk(0)]

        # Merge exact Top-K for Channel A (dropping zeroed/masked slots)
        all_ia = np.concatenate([r[0] for r in chunk_results])
        all_sa = np.concatenate([r[1] for r in chunk_results])
        pos_mask_a = all_sa > 0
        all_ia = all_ia[pos_mask_a]
        all_sa = all_sa[pos_mask_a]
        if all_ia.size > eff_ka:
            top_a = np.argpartition(all_sa, -eff_ka)[-eff_ka:]
        else:
            top_a = np.arange(all_ia.size, dtype=np.int64)
        # Deterministic descending order (tie-break by smaller bucket index)
        order_a = np.lexsort((all_ia[top_a], -all_sa[top_a]))
        sel_a = top_a[order_a]
        final_ia = all_ia[sel_a]
        final_sa = all_sa[sel_a]

        if eff_kb == 0:
            return (final_ia, final_sa), (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32))

        # Merge Top-K across up to 2 borrow expansions for Channel B (excluding masked/zeroed items & Channel A top)
        a_set = set(int(x) for x in final_ia.tolist())
        b_best_score: dict[int, float] = {}
        for _, _, b_list in chunk_results:
            for ib_arr, sb_arr in b_list:
                for idx_val, sc_val in zip(ib_arr.tolist(), sb_arr.tolist()):
                    if sc_val <= 0:
                        continue
                    iv = int(idx_val)
                    if iv in a_set:
                        continue
                    prev = b_best_score.get(iv)
                    if prev is None or sc_val > prev:
                        b_best_score[iv] = float(sc_val)

        if not b_best_score:
            return (final_ia, final_sa), (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32))

        sorted_b = sorted(b_best_score.items(), key=lambda kv: (-kv[1], kv[0]))[:eff_kb]
        final_ib = np.array([kv[0] for kv in sorted_b], dtype=np.int64)
        final_sb = np.array([kv[1] for kv in sorted_b], dtype=np.float32)
        return (final_ia, final_sa), (final_ib, final_sb)
