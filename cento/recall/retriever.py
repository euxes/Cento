"""M4 Tri-Channel 4-Bucket Retriever & Full Offline Bucket Builder (§2.2, §5.2).

Merges:
  - Channel A (Quota 80, or 100 when Channel B triggers 0 borrows): 32B Dual-Transform Exact NumPy Scan
  - Channel B (Quota 20): Multi-Sense / Homophone / Duiyun Borrow Expansion Scan
  - Channel C (Quota 40): Per-Bucket `BERT-CCPoem` 512d FAISS `IndexScalarQuantizer(QT_8bit)` Search

Executes Channel A+B and Channel C concurrently (`<15ms` total wall-clock latency across ~800k-line buckets),
deduplicates by `line_id`, and populates exact SQ8 `ccpoem_cos` + unpacked M2 linguistic profile attributes
on every returned `RecallCandidate` so downstream M5/M6 require zero redundant re-profiling.
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from cento.constants import (
    BUCKETS,
    BUCKETS_DIR,
    CORPUS_DB_PATH,
    DATASETS_DIR,
    EXTERNAL_DATA_DIR,
    FUNCTION_UPOS_IDS,
    PROFILES_DIR,
    RECALL_QUOTA_A,
    RECALL_QUOTA_B,
    RECALL_QUOTA_C,
    SEM_BIT_ACTION_STATE,
    SEM_BIT_COLOR_LIGHT,
    SEM_BIT_DIRECTION_LOC,
    SEM_BIT_FOOD_GEM,
    SEM_BIT_GEOGRAPHY,
    SEM_BIT_LIT_OFFICE,
    SEM_BIT_NUMBER_MEAS,
    SEM_BIT_SEASON_TIME,
)
from cento.profile.semantics import detect_prepositional_frame_slots
from cento.recall.borrow_dict import BorrowDictionary, BorrowExpansion, get_default_borrow_dict
from cento.recall.buckets import (
    BucketScanner,
    build_structural_buckets,
    infer_query_routing,
    unpack_record_profile,
)
from cento.recall.ccpoem_faiss import (
    BucketFaissIndex,
    CCPoemQueryEncoder,
    DEFAULT_CCPOEM_DIR,
    DEFAULT_CCPOEM_ONNX_PATH,
    build_ccpoem_faiss_buckets,
    export_ccpoem_int8_onnx,
    extract_ccpoem_embeddings_mps,
)


@dataclass(slots=True)
class RecallCandidate:
    """Deduplicated tri-channel candidate carrying both recall scores and unpacked M2 profile fields."""

    line_id: int
    poem_id: int
    length: int
    recall_score: float
    ccpoem_cos: float
    channels: list[str]
    tone_bits: tuple[int, ...]
    coarse_upos: tuple[int, ...]
    sem_masks: tuple[int, ...]
    func_mask: int
    neg_flag: int
    has_neg_polarity: bool
    rhythm_id: int
    intra_topo_id: int
    self_pair_mask: int = 0
    # Optional presentation metadata (populated by store/engine if attached)
    norm_text: str = ""
    text_trad: str = ""
    text_simp: str = ""
    author: str = ""
    dynasty: str = ""
    title: str = ""
    has_variant: bool = False


@dataclass(slots=True)
class RecallBatch:
    """Complete result of a single tri-channel recall invocation."""

    target_bucket: str
    inferred_role: str
    can_flip_role: bool
    latency_ms: float
    channel_counts: dict[str, int]
    active_borrows: list[BorrowExpansion]
    candidates: list[RecallCandidate]

    @property
    def count(self) -> int:
        return len(self.candidates)


# Two-tier bounded adaptive Channel-A recall constants (Issue #10 Bug 3, #11 §1)
RECALL_SCAN_CAP_A: int = 260
RECALL_ADAPTIVE_EXTRA_MAX: int = 36
RECALL_ADAPTIVE_SCORE_MARGIN: float = 0.055
RECALL_MAX_TOTAL_CANDIDATES: int = 156


def _infer_query_self_pair_recall_spec(
    norm_text: str,
    coarse_upos: Sequence[int],
    sem_masks: Sequence[int],
    func_mask: int,
    raw_self_pair: Any,
    raw_self_pair_mask: Any,
) -> tuple[int, tuple[int, ...]]:
    """Derive 4-bit `self_pair_mask` (`kind[2b] | front_slot[1b] | cross_tail[1b]`) and cross-slot antonym positions."""
    from cento.profile.profiler import _INTRA_ANTONYM_SET, detect_self_pair

    sp_code, sp_dict = detect_self_pair(
        norm_text,
        word_spans=(),
        coarse_upos=coarse_upos,
        sem_masks=sem_masks,
        func_mask=func_mask,
    )
    cross_ant_pos: tuple[int, ...] = ()
    if (
        sp_dict.get("active")
        and sp_dict.get("kind") == "antonym"
        and sp_dict.get("slot_type") in ("cross_2_5", "cross_0_3")
    ):
        pos_list = [int(p) for p in (sp_dict.get("positions") or ())]
        if len(pos_list) == 4:
            p0, p1, p2, p3 = pos_list
            if (norm_text[p0], norm_text[p2]) in _INTRA_ANTONYM_SET:
                cross_ant_pos = (p0, p2)
            elif (norm_text[p1], norm_text[p3]) in _INTRA_ANTONYM_SET:
                cross_ant_pos = (p1, p3)
            else:
                cross_ant_pos = (p0, p2)

    if raw_self_pair_mask is not None and int(raw_self_pair_mask) > 0:
        return int(raw_self_pair_mask) & 0x0F, cross_ant_pos

    if isinstance(raw_self_pair, Mapping) and "active" in raw_self_pair:
        if not raw_self_pair.get("active"):
            return 0, ()
        kind_str = str(raw_self_pair.get("kind", "none"))
        k_bits = 1 if kind_str == "antonym" else (2 if kind_str == "parallel" else 0)
        slot_type = str(raw_self_pair.get("slot_type", ""))
        pos_set = {int(p) for p in (raw_self_pair.get("positions") or ())}
        if slot_type == "head_0_2" or {0, 1, 2, 3}.issubset(pos_set):
            slot_bit = 4
        elif slot_type in ("cross_2_5", "cross_0_3") or pos_set:
            slot_bit = 8
        else:
            slot_bit = 0
        if not cross_ant_pos and slot_bit == 8 and k_bits == 1 and len(pos_set) == 4:
            p0, p1, p2, p3 = sorted(pos_set)
            if p2 < len(norm_text) and (norm_text[p0], norm_text[p2]) in _INTRA_ANTONYM_SET:
                cross_ant_pos = (p0, p2)
            elif p3 < len(norm_text) and (norm_text[p1], norm_text[p3]) in _INTRA_ANTONYM_SET:
                cross_ant_pos = (p1, p3)
            else:
                cross_ant_pos = (p0, p2)
        return (k_bits | slot_bit) & 0x0F, cross_ant_pos

    return int(sp_code) & 0x0F, cross_ant_pos


def _passes_adaptive_structural_guard(
    *,
    length: int,
    q_tone_bits: tuple[int, ...],
    q_upos: tuple[int, ...],
    q_func_mask: int,
    q_rhythm_id: int,
    q_topo_id: int,
    q_sp_mask: int,
    c_char_sig: Any,
    c_rhythm_neg: int,
    c_topo_id: int,
    c_flags: int,
) -> bool:
    """Return True iff an expansion-pool candidate (`effective_ka..260`) satisfies:
    1. Per-position zero hard UPOS mismatch (and no unrequested single-side char repetition);
    2. Opposed tones on metrical rhythm points (2nd, 4th, [6th] chars) OR symmetric `self_pair` slot mask match.
    """
    if q_topo_id == 0 and c_topo_id != 0:
        return False
    if len(q_upos) < length or len(q_tone_bits) < length:
        return False

    c_rhy = int(c_rhythm_neg) & 0x0F
    q_rhy = int(q_rhythm_id) & 0x0F
    c_upos = [min(11, (int(c_char_sig[i]) >> 2) & 0x0F) for i in range(length)]
    c_funcs = [(int(c_char_sig[i]) >> 6) & 0x01 for i in range(length)]
    c_tones = [int(c_char_sig[i]) & 0x03 for i in range(length)]

    t3 = length - 3
    q_tail3_nom = (
        q_upos[t3] == 3 and not ((q_func_mask >> t3) & 1) and q_upos[t3 + 1] in (0, 1) and q_upos[t3 + 2] in (0, 1)
    )
    c_tail3_nom = (
        c_upos[t3] == 3 and not c_funcs[t3] and c_upos[t3 + 1] in (0, 1) and c_upos[t3 + 2] in (0, 1)
    )

    for i in range(length):
        qu = q_upos[i]
        cu = c_upos[i]
        qf = bool((q_func_mask >> i) & 1) or (qu in FUNCTION_UPOS_IDS)
        cf = bool(c_funcs[i]) or (cu in FUNCTION_UPOS_IDS)

        if i == length - 1:
            if (qu == 10) != (cu == 10):
                return False
            if qu == 10 and cu == 10:
                continue

        if i == t3 and ((q_tail3_nom and cu in (2, 7, 8)) or (c_tail3_nom and qu in (2, 7, 8))):
            return False
        if (
            i == t3
            and q_upos[t3 + 1] in (0, 1)
            and q_upos[t3 + 2] in (0, 1)
            and c_upos[t3 + 1] in (0, 1)
            and c_upos[t3 + 2] in (0, 1)
            and qu in (0, 1, 3)
            and cu in (0, 1, 3)
        ):
            continue

        if i in (0, 2) and i + 1 < length and q_upos[i + 1] in (0, 1) and c_upos[i + 1] in (0, 1):
            if qu in (0, 1, 3) and cu in (0, 1, 3):
                continue
            if (qu == 3 and cu == 2) or (cu == 3 and qu == 2):
                return False

        if qu == cu and qu != 11:
            continue
        if qu in (0, 1) and cu in (0, 1):
            continue
        if qu in (2, 3) and cu in (2, 3):
            continue
        if (qu, cu) in ((4, 7), (7, 4)):
            continue
        if i != length - 1 and qf and cf:
            continue
        if i != length - 1 and ((qf and cu == 4) or (cf and qu == 4)):
            continue
        if (
            length == 7
            and i == 4
            and q_rhy == 8
            and c_rhy == 8
            and q_upos[6] in (0, 1)
            and c_upos[6] in (0, 1)
            and qu in (2, 4, 7, 8)
            and cu in (2, 4, 7, 8)
        ):
            continue
        return False

    c_sp_mask = (int(c_flags) >> 4) & 0x0F
    if q_sp_mask != 0 and c_sp_mask != 0 and (q_sp_mask & 0x0C) == (c_sp_mask & 0x0C):
        return True

    pivots = (1, 3) if length == 5 else (1, 3, 5)
    for p in pivots:
        qt = q_tone_bits[p] & 0x03
        ct = c_tones[p]
        if qt == 1:
            if (ct & 2) == 0:
                return False
        elif qt == 2:
            if (ct & 1) == 0:
                return False
        elif qt == 3:
            if ct == 0:
                return False
        else:
            return False
    return True


class TriChannelRetriever:
    """Online 4-bucket tri-channel retriever (`<15ms` target latency)."""

    def __init__(
        self,
        buckets_dir: Path | str = BUCKETS_DIR,
        ccpoem_model_dir: Path | str = DEFAULT_CCPOEM_DIR,
        ccpoem_onnx_path: Path | str | None = DEFAULT_CCPOEM_ONNX_PATH,
        duiyun_path: Path | str | None = None,
        intra_op_num_threads: int | None = None,
        enable_channel_c: bool = True,
        scanner_workers: int = 4,
    ) -> None:
        self.buckets_dir = Path(buckets_dir)
        self.borrow_dict: BorrowDictionary = get_default_borrow_dict(duiyun_path=duiyun_path)
        self.scanners: dict[str, BucketScanner] = {}
        self.faiss_indexes: dict[str, BucketFaissIndex] = {}

        # Load largest buckets first (`7_P -> 5_Z -> 5_P -> 7_Z`) so any temporary allocator blocks reuse cleanly
        load_order = ("7_P", "5_Z", "5_P", "7_Z")
        for b_name in load_order:
            rec_path = self.buckets_dir / f"{b_name}_records.npy"
            if not rec_path.is_file():
                raise FileNotFoundError(f"Structural bucket missing: {rec_path}")
            self.scanners[b_name] = BucketScanner.from_file(
                b_name, self.buckets_dir, num_workers=scanner_workers
            )

            faiss_path = self.buckets_dir / f"{b_name}_ccpoem_sq8.faiss"
            if enable_channel_c and faiss_path.is_file():
                self.faiss_indexes[b_name] = BucketFaissIndex.from_file(b_name, self.buckets_dir)

        self.ccpoem_encoder: CCPoemQueryEncoder | None = None
        if enable_channel_c and self.faiss_indexes:
            self.ccpoem_encoder = CCPoemQueryEncoder(
                model_dir=ccpoem_model_dir,
                onnx_path=ccpoem_onnx_path,
                intra_op_num_threads=intra_op_num_threads,
            )

        self._async_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tri-recall")

    @property
    def bucket_counts(self) -> dict[str, int]:
        return {b: sc.size for b, sc in self.scanners.items()}

    def warmup(self) -> None:
        """Warm up NumPy thread pools, ONNX CCPoem encoder, and FAISS SQ8 shards."""
        dummy_5 = {
            "norm_text": "白日依山盡",
            "length": 5,
            "inferred_role": "up",
            "target_bucket": "5_P",
            "can_flip_role": False,
            "tone_bits": (2, 2, 1, 1, 2),
            "coarse_upos": (3, 0, 2, 0, 2),
            "sem_masks": (2048, 1, 32768, 2, 32768),
            "func_mask": 0,
            "rhythm_id": 1,
            "intra_topo_id": 0,
        }
        dummy_7 = {
            "norm_text": "天馬來出月支窟",
            "length": 7,
            "inferred_role": "up",
            "target_bucket": "7_P",
            "can_flip_role": False,
            "tone_bits": (1, 2, 1, 2, 2, 1, 2),
            "coarse_upos": (0, 0, 2, 2, 1, 1, 0),
            "sem_masks": (1, 16, 32768, 32768, 2, 2, 2),
            "func_mask": 0,
            "rhythm_id": 2,
            "intra_topo_id": 0,
        }
        for d in (dummy_5, dummy_7):
            if self.scanners[d["target_bucket"]].size > 0:
                self.retrieve(d)

    def close(self) -> None:
        self._async_pool.shutdown(wait=False)
        for sc in self.scanners.values():
            sc.close()
        for fi in self.faiss_indexes.values():
            fi.close()

    def encode_ccpoem(self, text_trad: str) -> np.ndarray | None:
        if self.ccpoem_encoder is None or not text_trad:
            return None
        return self.ccpoem_encoder.encode(text_trad)

    def compute_pair_cosine(self, up_prof: Any, down_prof: Any) -> float:
        """Compute `BERT-CCPoem` cosine similarity between an upper/lower line pair for `/api/explain`."""
        if self.ccpoem_encoder is None:
            return 0.0
        u_txt = str(
            up_prof.get("norm_text") or up_prof.get("text_trad") or ""
            if isinstance(up_prof, Mapping)
            else getattr(up_prof, "norm_text", None) or getattr(up_prof, "text_trad", "") or ""
        )
        d_txt = str(
            down_prof.get("norm_text") or down_prof.get("text_trad") or ""
            if isinstance(down_prof, Mapping)
            else getattr(down_prof, "norm_text", None) or getattr(down_prof, "text_trad", "") or ""
        )
        if not u_txt or not d_txt:
            return 0.0
        vecs = self.ccpoem_encoder.encode([u_txt, d_txt])
        return float(np.clip(np.dot(vecs[0], vecs[1]), -1.0, 1.0))

    def count_exact_topology_in_bucket(self, bucket_name: str, intra_topo_id: int) -> int:
        """Return total number of records in `bucket_name` sharing exact `intra_topo_id` (<0.3ms)."""
        if intra_topo_id <= 0 or bucket_name not in self.scanners:
            return 0
        sc = self.scanners[bucket_name]
        return int(np.count_nonzero(sc._topo_col == np.uint8(intra_topo_id & 0xFF)))

    def retrieve(
        self,
        q_prof: Any,
        *,
        flip_role: bool = False,
        top_k_a: int = RECALL_QUOTA_A,
        top_k_b: int = RECALL_QUOTA_B,
        top_k_c: int = RECALL_QUOTA_C,
        feedback_spec: Mapping[str, Any] | None = None,
    ) -> RecallBatch:
        """Execute tri-channel single-bucket recall for `q_prof` (`LineProfile` or dict)."""
        t0 = time.perf_counter()

        def _get(k: str, default: Any = None) -> Any:
            return q_prof.get(k, default) if isinstance(q_prof, Mapping) else getattr(q_prof, k, default)

        norm_text = str(_get("norm_text") or _get("text_trad") or "")
        L = int(_get("length") or len(norm_text))
        tone_bits = tuple(int(x) for x in _get("tone_bits", ()))
        coarse_upos = tuple(int(x) for x in _get("coarse_upos", ()))
        sem_masks = tuple(int(x) for x in _get("sem_masks", ()))
        if norm_text and len(sem_masks) >= L and len(coarse_upos) >= L:
            sem_masks, coarse_upos = self.borrow_dict.enrich_proper_nouns(
                norm_text[:L], sem_masks[:L], coarse_upos[:L]
            )
        func_mask = int(_get("func_mask", 0))
        has_neg = bool(_get("has_neg_polarity", False) or _get("neg_flag", 0))
        rhythm_id = int(_get("rhythm_id", 0))
        intra_topo_id = int(_get("intra_topo_id", 0))
        q_line_id = int(_get("line_id", -1))
        q_sp_mask, q_sp_cross_pos = _infer_query_self_pair_recall_spec(
            norm_text[:L],
            coarse_upos[:L],
            sem_masks[:L],
            func_mask,
            _get("self_pair"),
            _get("self_pair_mask"),
        )

        explicit_bucket = _get("target_bucket")
        explicit_role = _get("inferred_role")
        can_flip = bool(_get("can_flip_role", False))

        if explicit_bucket in BUCKETS and explicit_role in ("up", "down") and not flip_role:
            target_bucket = str(explicit_bucket)
            inferred_role = str(explicit_role)
        else:
            tail_tb = tone_bits[L - 1] if len(tone_bits) >= L else 3
            primary_t = "Z" if explicit_role == "up" else ("P" if explicit_role == "down" else None)
            routing = infer_query_routing(
                L,
                tail_tb,
                tail_confidence=0.70 if can_flip else 0.99,
                primary_tail_tone=primary_t,  # type: ignore[arg-type]
                flip_role=flip_role,
            )
            target_bucket = routing.target_bucket
            inferred_role = routing.inferred_role
            can_flip = can_flip or routing.can_flip_role

        scanner = self.scanners[target_bucket]
        faiss_idx = self.faiss_indexes.get(target_bucket)

        # Expand Channel B borrow items (<= 2) + endogenous prepositional-frame nominalization expansion!
        borrows = (
            list(self.borrow_dict.expand_query_borrows(norm_text, sem_masks, coarse_upos, max_expansions=2))
            if (norm_text and top_k_b > 0)
            else []
        )
        if norm_text and top_k_b > 0 and len(borrows) < 2 and len(coarse_upos) >= L and len(sem_masks) >= L:
            f_markers, nom_slots = detect_prepositional_frame_slots(norm_text[:L])
            if nom_slots:
                alt_u: dict[int, int] = {}
                alt_s: dict[int, int] = {}
                positions: list[int] = []
                for ns in sorted(nom_slots):
                    positions.append(ns)
                    alt_u[ns] = 2 if coarse_upos[ns] == 0 else 0
                    cultural_bridge = SEM_BIT_LIT_OFFICE | SEM_BIT_FOOD_GEM
                    color_geo_bridge = SEM_BIT_COLOR_LIGHT | SEM_BIT_GEOGRAPHY
                    sm = int(sem_masks[ns])
                    if sm & cultural_bridge:
                        sm |= cultural_bridge
                    if sm & color_geo_bridge:
                        sm |= color_geo_bridge
                    alt_s[ns] = sm if sm != 0 else (SEM_BIT_LIT_OFFICE | SEM_BIT_FOOD_GEM)
                for fm in sorted(f_markers):
                    if fm not in alt_u:
                        positions.append(fm)
                        alt_u[fm] = 8 if coarse_upos[fm] != 8 else 2
                        alt_s[fm] = 0
                borrows.append(
                    BorrowExpansion(
                        positions=tuple(positions),
                        alt_upos=alt_u,
                        alt_sem_masks=alt_s,
                        reason="frame_nominalization",
                    )
                )

        # Endogenous cross-slot intra-line antonym self-pair bridge (e.g. `何人左手作右字`: `左[2] ↔ 右[5]`):
        # broaden modifier UPOS/domain in Channel B so cross-slot antonym couplets (`前/後`, `東/西`, `新/舊`, `朝/暮`) surface!
        if norm_text and top_k_b > 0 and len(borrows) < 2 and len(q_sp_cross_pos) == 2:
            p_a, p_b = q_sp_cross_pos
            if 0 <= p_a < L and 0 <= p_b < L:
                bridge_sem = (
                    SEM_BIT_DIRECTION_LOC
                    | SEM_BIT_SEASON_TIME
                    | SEM_BIT_COLOR_LIGHT
                    | SEM_BIT_NUMBER_MEAS
                    | SEM_BIT_ACTION_STATE
                )
                borrows.append(
                    BorrowExpansion(
                        positions=(p_a, p_b),
                        alt_upos={
                            p_a: 3 if coarse_upos[p_a] != 3 else 0,
                            p_b: 3 if coarse_upos[p_b] != 3 else 0,
                        },
                        alt_sem_masks={
                            p_a: int(sem_masks[p_a]) | bridge_sem,
                            p_b: int(sem_masks[p_b]) | bridge_sem,
                        },
                        reason="self_pair_antonym_bridge",
                    )
                )

        effective_ka = int(top_k_a + top_k_b) if not borrows else int(top_k_a)
        effective_kb = int(top_k_b) if borrows else 0
        excl_lids: set[int] = set(int(x) for x in (feedback_spec.get("exclude_line_ids") or ())) if feedback_spec else set()
        strict_topo_flag: bool = bool(feedback_spec.get("strict_topo", False)) if feedback_spec else False
        enable_adaptive_a = int(top_k_a) >= RECALL_QUOTA_A
        scan_ka = (
            max(effective_ka, RECALL_SCAN_CAP_A) + 1 + len(excl_lids)
            if enable_adaptive_a
            else (effective_ka + 1 + len(excl_lids))
        )

        # Overlap Channel A+B NumPy scan (background) with ONNX query encode + FAISS SQ8 shard dispatch
        ab_fut = self._async_pool.submit(
            scanner.scan_dual_transform,
            tone_bits=tone_bits,
            coarse_upos=coarse_upos,
            sem_masks=sem_masks,
            func_mask=func_mask,
            rhythm_id=rhythm_id,
            intra_topo_id=intra_topo_id,
            inferred_role=inferred_role,
            has_neg_polarity=has_neg,
            self_pair_mask=q_sp_mask,
            top_k_a=scan_ka,
            borrows=borrows,
            top_k_b=effective_kb,
            feedback_spec=feedback_spec,
        )

        q_vec: np.ndarray | None = None
        c_futs = []
        if faiss_idx is not None and self.ccpoem_encoder is not None and top_k_c > 0 and norm_text:
            q_vec = self.ccpoem_encoder.encode(norm_text)
            c_futs = faiss_idx.search_async(q_vec, top_k=int(top_k_c) + 1)

        (pos_a, sc_a), (pos_b, sc_b) = ab_fut.result()

        pos_c = np.zeros(0, dtype=np.int64)
        cos_c = np.zeros(0, dtype=np.float32)
        if c_futs and faiss_idx is not None:
            pos_c, cos_c = faiss_idx.finalize_async(c_futs, top_k=int(top_k_c) + 1)

        recs = scanner.records
        max_sc_a = float(sc_a[0]) if sc_a.size > 0 and sc_a[0] > 0 else 1.0

        merged_by_lid: dict[int, dict[str, Any]] = {}
        need_cos_bpos: list[tuple[int, int]] = []  # (line_id, bucket_pos)
        count_a = 0
        cutoff_raw_sc = 0.0
        min_adaptive_sc = float("inf")
        valid_seen_a = 0
        adaptive_pool_a: list[tuple[int, int, float]] = []  # (line_id, b_pos, norm_sc)
        count_b = 0
        count_c = 0

        for b_pos, raw_sc in zip(pos_a.tolist(), sc_a.tolist()):
            if raw_sc <= 0:
                continue
            rec_row = recs[b_pos]
            lid = int(rec_row["line_id"])
            if lid == q_line_id or lid in excl_lids:
                continue
            valid_seen_a += 1
            if count_a < effective_ka:
                count_a += 1
                cutoff_raw_sc = float(raw_sc)
                if count_a == effective_ka and enable_adaptive_a:
                    min_adaptive_sc = cutoff_raw_sc - RECALL_ADAPTIVE_SCORE_MARGIN * max_sc_a
                merged_by_lid[lid] = {
                    "b_pos": int(b_pos),
                    "recall_score": float(raw_sc) / max_sc_a,
                    "ccpoem_cos": None,
                    "channels": ["A"],
                }
                continue

            if (
                not enable_adaptive_a
                or valid_seen_a > RECALL_SCAN_CAP_A
                or len(adaptive_pool_a) >= RECALL_ADAPTIVE_EXTRA_MAX
                or float(raw_sc) < min_adaptive_sc
            ):
                break
            if strict_topo_flag and intra_topo_id != 0 and int(rec_row["intra_topo_id"]) == 0:
                continue
            if not _passes_adaptive_structural_guard(
                length=L,
                q_tone_bits=tone_bits[:L],
                q_upos=coarse_upos[:L],
                q_func_mask=func_mask,
                q_rhythm_id=rhythm_id,
                q_topo_id=intra_topo_id,
                q_sp_mask=q_sp_mask,
                c_char_sig=rec_row["char_sig"],
                c_rhythm_neg=int(rec_row["rhythm_neg"]),
                c_topo_id=int(rec_row["intra_topo_id"]),
                c_flags=int(rec_row["flags"]),
            ):
                continue
            adaptive_pool_a.append((lid, int(b_pos), float(raw_sc) / max_sc_a))

        for b_pos, raw_sc in zip(pos_b.tolist(), sc_b.tolist()):
            if count_b >= effective_kb:
                break
            if strict_topo_flag and intra_topo_id != 0 and int(recs[b_pos]["intra_topo_id"]) == 0:
                continue
            lid = int(recs[b_pos]["line_id"])
            if lid == q_line_id or lid in excl_lids or raw_sc <= 0:
                continue
            count_b += 1
            norm_sc = min(1.0, float(raw_sc) / max_sc_a)
            entry = merged_by_lid.get(lid)
            if entry is None:
                merged_by_lid[lid] = {
                    "b_pos": int(b_pos),
                    "recall_score": norm_sc,
                    "ccpoem_cos": None,
                    "channels": ["B"],
                }
            else:
                if "B" not in entry["channels"]:
                    entry["channels"].append("B")
                entry["recall_score"] = max(entry["recall_score"], norm_sc)

        for b_pos, cos_val in zip(pos_c.tolist(), cos_c.tolist()):
            if count_c >= top_k_c:
                break
            if strict_topo_flag and intra_topo_id != 0 and int(recs[b_pos]["intra_topo_id"]) == 0:
                continue
            lid = int(recs[b_pos]["line_id"])
            if lid == q_line_id or lid in excl_lids:
                continue
            count_c += 1
            entry = merged_by_lid.get(lid)
            if entry is None:
                merged_by_lid[lid] = {
                    "b_pos": int(b_pos),
                    "recall_score": max(0.05, 0.55 * float(cos_val)),
                    "ccpoem_cos": float(cos_val),
                    "channels": ["C"],
                }
            else:
                if "C" not in entry["channels"]:
                    entry["channels"].append("C")
                entry["ccpoem_cos"] = float(cos_val)

        # Merge up to 36 structure-guarded Channel-A adaptive items while capping total rerank batch <= 156 (<= 5x32 ORT chunks)
        for lid, b_pos_ext, norm_sc_ext in adaptive_pool_a:
            entry = merged_by_lid.get(lid)
            if entry is not None:
                if "A" not in entry["channels"]:
                    entry["channels"].insert(0, "A")
                    count_a += 1
                entry["recall_score"] = max(entry["recall_score"], norm_sc_ext)
            elif len(merged_by_lid) < RECALL_MAX_TOTAL_CANDIDATES:
                count_a += 1
                merged_by_lid[lid] = {
                    "b_pos": b_pos_ext,
                    "recall_score": norm_sc_ext,
                    "ccpoem_cos": None,
                    "channels": ["A"],
                }

        # Populate exact SQ8-reconstructed `ccpoem_cos` for A/B candidates outside Channel C Top-40 (<0.1ms)
        if q_vec is not None and faiss_idx is not None:
            for lid, entry in merged_by_lid.items():
                if entry["ccpoem_cos"] is None:
                    need_cos_bpos.append((lid, entry["b_pos"]))
            if need_cos_bpos:
                recon_cos = faiss_idx.reconstruct_cosines(q_vec, [bp for _, bp in need_cos_bpos])
                for (lid, _), cv in zip(need_cos_bpos, recon_cos.tolist()):
                    merged_by_lid[lid]["ccpoem_cos"] = float(cv)

        # Batch-slice selected records and unpack vectorized (~0.08ms vs ~1.5ms scalar loop)
        items = list(merged_by_lid.items())
        candidates: list[RecallCandidate] = []
        if items:
            bpos_arr = np.array([e["b_pos"] for _, e in items], dtype=np.int64)
            sub_recs = recs[bpos_arr]
            csigs = sub_recs["char_sig"][:, :L]
            t_mat = (csigs & 0x03).tolist()
            u_mat = np.minimum(11, (csigs >> 2) & 0x0F).tolist()
            f_bits = ((csigs >> 6) & 0x01).astype(np.int32)
            shifts = (1 << np.arange(L, dtype=np.int32))[None, :]
            f_masks = (f_bits * shifts).sum(axis=1).tolist()
            s_mat = sub_recs["sem_masks"][:, :L].tolist()
            rhy_negs = sub_recs["rhythm_neg"].tolist()
            topos = sub_recs["intra_topo_id"].tolist()
            flags_list = sub_recs["flags"].tolist()
            pids = sub_recs["poem_id"].tolist()

            for idx_i, (lid, entry) in enumerate(items):
                rn = int(rhy_negs[idx_i])
                neg = 1 if (rn & 0x80) else 0
                candidates.append(
                    RecallCandidate(
                        line_id=lid,
                        poem_id=int(pids[idx_i]),
                        length=L,
                        recall_score=round(float(entry["recall_score"]), 6),
                        ccpoem_cos=round(float(entry["ccpoem_cos"] or 0.0), 6),
                        channels=entry["channels"],
                        tone_bits=tuple(t_mat[idx_i]),
                        coarse_upos=tuple(u_mat[idx_i]),
                        sem_masks=tuple(s_mat[idx_i]),
                        func_mask=int(f_masks[idx_i]),
                        neg_flag=neg,
                        has_neg_polarity=bool(neg),
                        rhythm_id=rn & 0x3F,
                        intra_topo_id=int(topos[idx_i]),
                        self_pair_mask=(int(flags_list[idx_i]) >> 4) & 0x0F,
                    )
                )

        candidates.sort(key=lambda c: (-c.recall_score, c.line_id))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return RecallBatch(
            target_bucket=target_bucket,
            inferred_role=inferred_role,
            can_flip_role=can_flip,
            latency_ms=round(latency_ms, 3),
            channel_counts={"A": count_a, "B": count_b, "C": count_c},
            active_borrows=borrows,
            candidates=candidates,
        )


def build_all_buckets(
    *,
    corpus_db_path: Path | str = CORPUS_DB_PATH,
    profiles_dir: Path | str = PROFILES_DIR,
    buckets_dir: Path | str = BUCKETS_DIR,
    ccpoem_model_dir: Path | str = DEFAULT_CCPOEM_DIR,
    batch_size: int = 1024,
    keep_raw_embeddings: bool = False,
    precomputed_embeddings_path: Path | str | None = None,
) -> dict[str, Any]:
    """End-to-end Stage S3 builder: 4x 32B structural `.npy` buckets + `ccpoem_int8.onnx` + 4x FAISS SQ8."""
    t_start = time.perf_counter()
    b_dir = Path(buckets_dir)
    b_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build 4x 32-Byte structural buckets from M2 batch profiles
    struct_counts = build_structural_buckets(profiles_dir=profiles_dir, buckets_dir=b_dir)

    # 2. Export online `ccpoem_int8.onnx` encoder if missing
    onnx_path = b_dir / "ccpoem_int8.onnx"
    if not onnx_path.is_file():
        export_ccpoem_int8_onnx(model_dir=ccpoem_model_dir, onnx_out_path=onnx_path)

    # 3. Load precomputed embeddings if provided, else extract from `corpus.sqlite` on M4 MPS fp16
    if precomputed_embeddings_path is not None and Path(precomputed_embeddings_path).is_file():
        embs = np.load(Path(precomputed_embeddings_path), mmap_mode="r")
    else:
        db_path = Path(corpus_db_path)
        if not db_path.is_file():
            raise FileNotFoundError(f"corpus.sqlite missing at {db_path}")

        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT line_id, norm_text FROM lines ORDER BY line_id ASC").fetchall()
        finally:
            conn.close()

        if not rows:
            raise RuntimeError(f"No lines found in {db_path}")

        max_lid = int(rows[-1][0])
        if len(rows) != max_lid + 1:
            texts = [""] * (max_lid + 1)
            for lid, txt in rows:
                texts[int(lid)] = str(txt)
        else:
            texts = [str(r[1]) for r in rows]

        raw_emb_path = b_dir / "ccpoem_all_fp16.npy" if keep_raw_embeddings else None
        embs = extract_ccpoem_embeddings_mps(
            texts,
            model_dir=ccpoem_model_dir,
            batch_size=batch_size,
            fp16=True,
            out_npy_path=raw_emb_path,
        )

    # 4. Build 4 per-bucket FAISS `IndexScalarQuantizer(QT_8bit, METRIC_INNER_PRODUCT)` indexes
    faiss_counts = build_ccpoem_faiss_buckets(embs, buckets_dir=b_dir)
    del embs

    elapsed = round(time.perf_counter() - t_start, 2)
    return {
        "structural_bucket_counts": struct_counts,
        "faiss_bucket_counts": faiss_counts,
        "ccpoem_onnx_path": str(onnx_path),
        "elapsed_sec": elapsed,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage S3 M4 4-bucket structural & FAISS SQ8 indexes.")
    parser.add_argument("--corpus-db", type=Path, default=CORPUS_DB_PATH)
    parser.add_argument("--profiles-dir", type=Path, default=PROFILES_DIR)
    parser.add_argument("--buckets-dir", type=Path, default=BUCKETS_DIR)
    parser.add_argument("--ccpoem-dir", type=Path, default=DEFAULT_CCPOEM_DIR)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--keep-raw-emb", action="store_true")
    args = parser.parse_args()

    summary = build_all_buckets(
        corpus_db_path=args.corpus_db,
        profiles_dir=args.profiles_dir,
        buckets_dir=args.buckets_dir,
        ccpoem_model_dir=args.ccpoem_dir,
        batch_size=args.batch_size,
        keep_raw_embeddings=args.keep_raw_emb,
    )
    print("Stage S3 bucket build complete:", summary)


if __name__ == "__main__":
    _main()
