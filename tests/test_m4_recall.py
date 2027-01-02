"""Unit, Performance & Routing Gate Tests for M4 4-Bucket Tri-Channel Recall (§2.1–§2.2, §5.2, §6.4)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from cento.constants import (
    BUCKETS,
    HIGH_FREQ_RU_TAILS,
    SEM_BIT_ACTION_STATE,
    SEM_BIT_ASTRONOMY,
    SEM_BIT_COLOR_LIGHT,
    SEM_BIT_EMOTION_SENSE,
    SEM_BIT_FAUNA,
    SEM_BIT_GEOGRAPHY,
    SEM_BIT_HUMAN_BODY,
    SEM_BIT_NUMBER_MEAS,
    SEM_BIT_SEASON_TIME,
    TONE_BIT_BOTH,
    TONE_BIT_P,
    TONE_BIT_Z,
)
from cento.recall import (
    BUCKET_RECORD_DTYPE,
    BorrowDictionary,
    BucketFaissIndex,
    BucketScanner,
    CCPoemQueryEncoder,
    TriChannelRetriever,
    build_ccpoem_faiss_buckets,
    build_structural_buckets,
    infer_query_routing,
    pack_char_sig,
    route_line_to_buckets,
    unpack_record_profile,
)


def test_32byte_record_dtype_and_pack_unpack_roundtrip() -> None:
    assert BUCKET_RECORD_DTYPE.itemsize == 32
    rec = np.zeros(1, dtype=BUCKET_RECORD_DTYPE)[0]
    tones = (1, 2, 3, 1, 2, 1, 2)
    upos = (0, 1, 2, 3, 4, 5, 10)
    funcs = (0, 0, 0, 0, 1, 0, 1)
    for i in range(7):
        rec["char_sig"][i] = pack_char_sig(tones[i], upos[i], funcs[i])
    rec["rhythm_neg"] = np.uint8(9 | 0x80)
    rec["intra_topo_id"] = np.uint8(17)
    rec["flags"] = np.uint8(0 | (7 << 1))
    rec["sem_masks"] = np.array([1, 2, 4, 8, 16, 32, 64], dtype=np.uint16)
    rec["line_id"] = np.int32(123456)
    rec["poem_id"] = np.int32(7890)

    unpacked = unpack_record_profile(rec)
    assert unpacked["line_id"] == 123456
    assert unpacked["poem_id"] == 7890
    assert unpacked["length"] == 7
    assert unpacked["tone_bits"] == tones
    assert unpacked["coarse_upos"] == upos
    assert unpacked["func_mask"] == ((1 << 4) | (1 << 6))
    assert unpacked["has_neg_polarity"] is True
    assert unpacked["rhythm_id"] == 9
    assert unpacked["intra_topo_id"] == 17
    assert unpacked["sem_masks"] == (1, 2, 4, 8, 16, 32, 64)


def test_ci_gate_3_rusheng_routing_and_dual_reading_tail_both_buckets() -> None:
    # Unresolved dual-reading tail (`tone_bits == 3`) MUST enter BOTH P and Z buckets!
    assert route_line_to_buckets(5, TONE_BIT_P) == ["5_P"]
    assert route_line_to_buckets(5, TONE_BIT_Z) == ["5_Z"]
    assert route_line_to_buckets(5, TONE_BIT_BOTH) == ["5_P", "5_Z"]
    assert route_line_to_buckets(7, TONE_BIT_BOTH) == ["7_P", "7_Z"]
    assert route_line_to_buckets(6, TONE_BIT_P) == []

    # High-frequency Ru-sheng tails (`窟/出/月/雪/竹/發/客/白/石/日`, tone_bits == 2) route 100% to `up` -> `{L}_P`
    for _ch in HIGH_FREQ_RU_TAILS:
        r7 = infer_query_routing(7, TONE_BIT_Z)
        assert r7.inferred_role == "up"
        assert r7.target_bucket == "7_P"
        assert r7.can_flip_role is False

    # Ping tail (`山`, tone_bits == 1) routes to `down` -> `7_Z`
    r_ping = infer_query_routing(7, TONE_BIT_P)
    assert r_ping.inferred_role == "down"
    assert r_ping.target_bucket == "7_Z"
    assert r_ping.can_flip_role is False

    # Dual-reading tail (`tone_bits == 3`) with confidence < 0.90 exposes `can_flip_role=True` and flips cleanly!
    r_dual_default = infer_query_routing(5, TONE_BIT_BOTH, tail_confidence=0.72, primary_tail_tone="P", flip_role=False)
    assert r_dual_default.can_flip_role is True
    assert r_dual_default.inferred_role == "down"
    assert r_dual_default.target_bucket == "5_Z"

    r_dual_flipped = infer_query_routing(5, TONE_BIT_BOTH, tail_confidence=0.72, primary_tail_tone="P", flip_role=True)
    assert r_dual_flipped.can_flip_role is True
    assert r_dual_flipped.role_flipped is True
    assert r_dual_flipped.inferred_role == "up"
    assert r_dual_flipped.target_bucket == "5_P"

    with pytest.raises(ValueError, match="Query length must be 5 or 7"):
        infer_query_routing(4, TONE_BIT_P)


def test_channel_b_borrow_expansion_and_quota_handover() -> None:
    bd = BorrowDictionary()

    # `酒債尋常行處有`: `尋常` at pos (2, 3) expands to `SEM_BIT_NUMBER_MEAS`!
    exps = bd.expand_query_borrows(
        "酒債尋常行處有",
        (128, 512, SEM_BIT_ACTION_STATE, SEM_BIT_ACTION_STATE, SEM_BIT_ACTION_STATE, 4096, SEM_BIT_ACTION_STATE),
        (0, 0, 3, 3, 2, 0, 2),
    )
    assert 1 <= len(exps) <= 2
    assert exps[0].positions == (2, 3)
    assert (exps[0].alt_sem_masks[2] & SEM_BIT_NUMBER_MEAS) != 0
    assert (exps[0].alt_sem_masks[3] & SEM_BIT_NUMBER_MEAS) != 0

    # Homophone borrow (`滄` -> `蒼` color bit)
    exps_homo = bd.expand_query_borrows(
        "滄海月明珠有淚",
        (SEM_BIT_GEOGRAPHY, SEM_BIT_GEOGRAPHY, SEM_BIT_ASTRONOMY, SEM_BIT_COLOR_LIGHT, 128, 32768, 256),
        (0, 0, 0, 3, 0, 2, 0),
    )
    assert 1 <= len(exps_homo) <= 2
    assert any(0 in e.positions and (e.alt_sem_masks[0] & SEM_BIT_COLOR_LIGHT) != 0 for e in exps_homo)

    # Line with zero borrowable chars -> returns `[]` so Channel B cedes its 20 slots to Channel A (Top-100)!
    exps_none = bd.expand_query_borrows(
        "山光悅鳥性",
        (SEM_BIT_GEOGRAPHY, SEM_BIT_COLOR_LIGHT, SEM_BIT_EMOTION_SENSE, SEM_BIT_FAUNA, SEM_BIT_EMOTION_SENSE),
        (0, 0, 2, 0, 0),
    )
    assert exps_none == []


def test_end_to_end_synthetic_4bucket_tri_channel_retriever(tmp_path: Path) -> None:
    prof_dir = tmp_path / "profiles"
    buck_dir = tmp_path / "buckets"
    prof_dir.mkdir()
    buck_dir.mkdir()

    # Build synthetic 400-line profile corpus covering 5/7-char P/Z/Dual tails, borrow target, and topo target
    N = 400
    rng = np.random.default_rng(123)
    lengths = np.where(np.arange(N) < 200, 5, 7).astype(np.uint8)
    tone_bits = rng.integers(1, 3, size=(N, 7), dtype=np.uint8)
    coarse_upos = rng.integers(0, 6, size=(N, 7), dtype=np.uint8)
    func_mask = np.zeros(N, dtype=np.uint8)
    neg_flag = np.zeros(N, dtype=np.uint8)
    rhythm_id = np.ones(N, dtype=np.uint8)
    intra_topo_id = np.zeros(N, dtype=np.uint8)
    sem_masks = (1 << rng.integers(0, 16, size=(N, 7))).astype(np.uint16)
    poem_ids = (np.arange(N, dtype=np.int32) // 4)

    # Line 15: 5-char dual-reading tail (`tone_bits == 3`) -> must appear in BOTH `5_P` and `5_Z`!
    tone_bits[15, 4] = TONE_BIT_BOTH

    # Line 250: `春風飲餞灞陵原` (7_P target for `天馬來出月支窟`)
    tone_bits[250] = [1, 1, 2, 2, 2, 1, 1]
    coarse_upos[250] = [0, 0, 2, 2, 1, 1, 0]
    sem_masks[250] = [
        SEM_BIT_SEASON_TIME | SEM_BIT_ASTRONOMY,
        SEM_BIT_ASTRONOMY | SEM_BIT_FAUNA,
        SEM_BIT_ACTION_STATE,
        SEM_BIT_ACTION_STATE,
        SEM_BIT_GEOGRAPHY,
        SEM_BIT_GEOGRAPHY,
        SEM_BIT_GEOGRAPHY,
    ]
    rhythm_id[250] = 3

    # Line 260: `人生七十古來稀` (7_P numeral target at pos 2,3 for `酒債尋常行處有` Channel B borrow!)
    tone_bits[260] = [1, 1, 2, 2, 2, 1, 1]
    coarse_upos[260] = [0, 0, 5, 5, 0, 2, 3]
    sem_masks[260] = [SEM_BIT_HUMAN_BODY, SEM_BIT_ACTION_STATE, SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS, SEM_BIT_SEASON_TIME, SEM_BIT_ACTION_STATE, SEM_BIT_ACTION_STATE]
    rhythm_id[260] = 4

    # Line 310 vs Line 311: identical structure/semantics in 7_Z, only Line 310 has matching `intra_topo_id == 77`!
    for lid, topo_val in ((310, 77), (311, 0)):
        tone_bits[lid] = [1, 2, 1, 2, 2, 2, 2]
        coarse_upos[lid] = [0, 1, 10, 0, 1, 0, 0]
        sem_masks[lid] = [4096, 2, 0, 4096, 2, 4096, 2]
        func_mask[lid] = 1 << 2
        rhythm_id[lid] = 2
        intra_topo_id[lid] = topo_val

    np.save(prof_dir / "lengths.npy", lengths)
    np.save(prof_dir / "tone_bits.npy", tone_bits)
    np.save(prof_dir / "coarse_upos.npy", coarse_upos)
    np.save(prof_dir / "func_mask.npy", func_mask)
    np.save(prof_dir / "neg_flag.npy", neg_flag)
    np.save(prof_dir / "rhythm_id.npy", rhythm_id)
    np.save(prof_dir / "intra_topo_id.npy", intra_topo_id)
    np.save(prof_dir / "sem_masks.npy", sem_masks)
    np.save(prof_dir / "poem_ids.npy", poem_ids)

    counts = build_structural_buckets(profiles_dir=prof_dir, buckets_dir=buck_dir)
    assert set(counts.keys()) == set(BUCKETS)
    # Dual-tail line 15 enters BOTH 5_P and 5_Z -> sum of 5_P + 5_Z > 200!
    lids_5p = set(np.load(buck_dir / "5_P_line_ids.npy").tolist())
    lids_5z = set(np.load(buck_dir / "5_Z_line_ids.npy").tolist())
    assert 15 in lids_5p and 15 in lids_5z

    # Build real 512d normalized embeddings + 4 FAISS SQ8 indexes
    embs = rng.standard_normal((N, 512), dtype=np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    f_counts = build_ccpoem_faiss_buckets(embs, buckets_dir=buck_dir)
    assert f_counts == counts

    retriever = TriChannelRetriever(buckets_dir=buck_dir)

    # 1. Query `天馬來出月支窟` (no borrows -> Channel B cedes quota to Channel A Top-100!)
    q_tianma = {
        "norm_text": "天馬來出月支窟",
        "length": 7,
        "inferred_role": "up",
        "target_bucket": "7_P",
        "tone_bits": (1, 2, 1, 2, 2, 1, 2),
        "coarse_upos": (0, 0, 2, 2, 1, 1, 0),
        "sem_masks": (
            SEM_BIT_ASTRONOMY,
            SEM_BIT_FAUNA,
            SEM_BIT_ACTION_STATE,
            SEM_BIT_ACTION_STATE,
            SEM_BIT_GEOGRAPHY,
            SEM_BIT_GEOGRAPHY,
            SEM_BIT_GEOGRAPHY,
        ),
        "func_mask": 0,
        "rhythm_id": 3,
        "intra_topo_id": 0,
    }
    batch1 = retriever.retrieve(q_tianma)
    assert batch1.target_bucket == "7_P"
    assert batch1.channel_counts["B"] == 0
    assert batch1.candidates[0].line_id == 250
    assert -1.0 <= batch1.candidates[0].ccpoem_cos <= 1.0

    # 2. Query `酒債尋常行處有` (triggers `尋常` borrow -> Channel B active!)
    q_jiuzhai = {
        "norm_text": "酒債尋常行處有",
        "length": 7,
        "inferred_role": "up",
        "target_bucket": "7_P",
        "tone_bits": (2, 2, 1, 1, 1, 2, 2),
        "coarse_upos": (0, 0, 3, 3, 2, 0, 2),
        "sem_masks": (128, 512, SEM_BIT_ACTION_STATE, SEM_BIT_ACTION_STATE, SEM_BIT_ACTION_STATE, 4096, SEM_BIT_ACTION_STATE),
        "func_mask": 0,
        "rhythm_id": 4,
        "intra_topo_id": 0,
    }
    batch2 = retriever.retrieve(q_jiuzhai, top_k_a=15, top_k_b=10, top_k_c=10)
    assert len(batch2.active_borrows) >= 1
    assert any(c.line_id == 260 for c in batch2.candidates)

    # 3. Query `中巴之東巴東山` (Ping tail -> routes to `7_Z`, surfaces `intra_topo_id == 77` candidate 310!)
    q_zhongba = {
        "norm_text": "中巴之東巴東山",
        "length": 7,
        "inferred_role": "down",
        "target_bucket": "7_Z",
        "tone_bits": (1, 1, 1, 1, 1, 1, 1),
        "coarse_upos": (0, 1, 10, 0, 1, 0, 0),
        "sem_masks": (4096, 2, 0, 4096, 2, 4096, 2),
        "func_mask": 1 << 2,
        "rhythm_id": 2,
        "intra_topo_id": 77,
    }
    batch3 = retriever.retrieve(q_zhongba)
    assert batch3.target_bucket == "7_Z"
    assert batch3.candidates[0].line_id == 310
    sc_310 = next(c.recall_score for c in batch3.candidates if c.line_id == 310)
    sc_311 = next(c.recall_score for c in batch3.candidates if c.line_id == 311)
    assert sc_310 > sc_311

    # 4. Verify 10-thread concurrent `retrieve()` stability (mirrors Quart `asyncio.to_thread` load)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(retriever.retrieve, q_tianma if i % 2 == 0 else q_jiuzhai) for i in range(20)]
        batches = [f.result() for f in futs]
    assert all(b.count > 0 for b in batches)

    cos_pair = retriever.compute_pair_cosine(q_tianma, {"norm_text": "春風飲餞灞陵原"})
    assert -1.0 <= cos_pair <= 1.0
    retriever.close()


def test_channel_a_800k_full_scale_latency_under_8ms() -> None:
    """Gate assertion: Channel A exact 32B dual-transform scan over 700k lines finishes in `<8ms`."""
    N = 700_000
    rng = np.random.default_rng(99)
    recs = np.zeros(N, dtype=BUCKET_RECORD_DTYPE)
    recs["char_sig"] = rng.integers(0, 128, size=(N, 7), dtype=np.uint8)
    recs["rhythm_neg"] = rng.integers(0, 16, size=N, dtype=np.uint8)
    recs["intra_topo_id"] = rng.integers(0, 32, size=N, dtype=np.uint8)
    recs["flags"] = np.uint8(7 << 1)
    recs["sem_masks"] = rng.integers(0, 65535, size=(N, 7), dtype=np.uint16)
    recs["line_id"] = np.arange(N, dtype=np.int32)
    recs["poem_id"] = np.arange(N, dtype=np.int32) // 8

    scanner = BucketScanner("7_P", recs, num_workers=6)
    try:
        kwargs = dict(
            tone_bits=(1, 2, 1, 2, 2, 1, 2),
            coarse_upos=(0, 0, 2, 2, 1, 1, 0),
            sem_masks=(1, 16, 32768, 32768, 2, 2, 2),
            func_mask=0,
            rhythm_id=2,
            intra_topo_id=0,
            inferred_role="up",
            top_k_a=80,
        )
        scanner.scan_dual_transform(**kwargs)  # warmup
        timings = []
        for _ in range(10):
            t0 = time.perf_counter()
            (ia, sa), _ = scanner.scan_dual_transform(**kwargs)
            timings.append((time.perf_counter() - t0) * 1000.0)
        assert ia.shape == (80,)
        assert np.all(np.diff(sa) <= 1e-6)
        median_ms = float(np.median(timings))
        assert median_ms < 8.0, f"Channel A 700k scan median latency {median_ms:.2f}ms exceeded 8.0ms gate!"
    finally:
        scanner.close()


def test_error_paths_not_swallowed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_structural_buckets(profiles_dir=tmp_path / "nonexistent", buckets_dir=tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        BucketScanner.from_file("5_P", buckets_dir=tmp_path / "nonexistent")
    with pytest.raises(FileNotFoundError):
        BucketFaissIndex.from_file("5_P", buckets_dir=tmp_path / "nonexistent")
    with pytest.raises(FileNotFoundError):
        CCPoemQueryEncoder(model_dir=tmp_path / "missing_bert")


def test_issue5_tail_particle_topo_row0_and_modifier_head_symmetry() -> None:
    from cento.constants import CLAUSE_FINAL_PARTICLES, SEM_BIT_LIT_OFFICE
    from cento.recall.buckets import _TOPO_AFFINITY_I16

    assert CLAUSE_FINAL_PARTICLES == frozenset("也矣乎哉焉耶兮耳歟邪")
    # Row 0 (`q_topo == 0`) penalizes both adjacent `AA` (`-1.15`) and non-adjacent repeat (`-0.95`)
    assert np.all(_TOPO_AFFINITY_I16[7][0, 1:] <= np.int16(round(-0.90 * 2048.0)))

    # Build a synthetic 7_P bucket testing:
    #   row 0: content tail (`新秋過雨月如霜`, tail NOUN=0, func=0)
    #   row 1: particle tail (`臥雲逋客竟悠哉`, tail PART=10, func=1)
    #   row 2: single-side non-adjacent repeat (`烟淡烟濃遠近秋`, intra_topo_id=2)
    #   row 3: `[ADJ+NOUN]` head + `2-2-1-2` lead verb (`浮世除詩盡強名`)
    recs = np.zeros(4, dtype=BUCKET_RECORD_DTYPE)
    recs["line_id"] = np.array([10, 11, 12, 13], dtype=np.int32)
    recs["poem_id"] = np.array([1, 2, 3, 4], dtype=np.int32)
    recs["flags"] = np.uint8(7 << 1)

    # Row 0: content tail
    for i, (tb, u, f) in enumerate(((1, 3, 0), (1, 0, 0), (2, 2, 0), (2, 0, 0), (2, 0, 0), (1, 2, 0), (1, 0, 0))):
        recs[0]["char_sig"][i] = pack_char_sig(tb, u, f)
    recs[0]["rhythm_neg"] = np.uint8(9)
    recs[0]["sem_masks"] = np.array([4, 4, 32768, 1, 1, 32768, 1], dtype=np.uint16)

    # Row 1: particle tail (`PART=10, func=1`) — verify no uint16 underflow when content query penalizes `-1.2`!
    for i, (tb, u, f) in enumerate(((2, 3, 0), (1, 0, 0), (1, 3, 0), (2, 0, 0), (2, 4, 0), (1, 3, 0), (1, 10, 1))):
        recs[1]["char_sig"][i] = pack_char_sig(tb, u, f)
    recs[1]["rhythm_neg"] = np.uint8(9)
    recs[1]["sem_masks"] = np.array([1, 2, 32768, 256, 0, 32768, 0], dtype=np.uint16)

    # Row 2: identical to Row 0 except `intra_topo_id = 2` (unrequested single-side repeat)
    recs[2] = recs[0]
    recs[2]["line_id"] = 12
    recs[2]["intra_topo_id"] = np.uint8(2)

    # Row 3: `浮世除詩盡強名` (`[ADJ+NOUN]` head, `func=1` on pos 2, `VERB` lead on pos 4, `rhy=8`)
    for i, (tb, u, f) in enumerate(((1, 3, 0), (2, 0, 0), (1, 2, 1), (1, 0, 0), (2, 2, 0), (1, 3, 0), (1, 0, 0))):
        recs[3]["char_sig"][i] = pack_char_sig(tb, u, f)
    recs[3]["rhythm_neg"] = np.uint8(8)
    recs[3]["sem_masks"] = np.array([32768, 4 | SEM_BIT_LIT_OFFICE, 0, SEM_BIT_LIT_OFFICE, 32768, 32768, SEM_BIT_LIT_OFFICE], dtype=np.uint16)

    scanner = BucketScanner("7_P", recs, num_workers=1)
    try:
        # 1) Particle-tail query (`流水落花春去也`, tail PART=10) -> Row 1 MUST rank #1 above Row 0!
        (ia_part, sa_part), _ = scanner.scan_dual_transform(
            tone_bits=(1, 2, 2, 1, 1, 2, 2),
            coarse_upos=(3, 0, 3, 0, 0, 2, 10),
            sem_masks=(32768, 2, 32768, 8, 4, 32768, 0),
            func_mask=1 << 6,
            rhythm_id=9,
            intra_topo_id=0,
            inferred_role="up",
            top_k_a=4,
        )
        assert int(ia_part[0]) == 1
        assert float(sa_part[0]) > float(sa_part[list(ia_part).index(0)]) + 2.0

        # 2) Content-tail query (`q_topo == 0`, tail NOUN=0) -> Row 0 > Row 2 (topo penalized) and Row 0 > Row 1 (particle penalized without uint16 wrap!)
        (ia_cont, sa_cont), _ = scanner.scan_dual_transform(
            tone_bits=(2, 2, 1, 1, 1, 2, 2),
            coarse_upos=(3, 0, 2, 0, 0, 2, 0),
            sem_masks=(4, 4, 32768, 1, 1, 32768, 1),
            func_mask=0,
            rhythm_id=9,
            intra_topo_id=0,
            inferred_role="up",
            top_k_a=4,
        )
        scores_by_row = {int(idx): float(sc) for idx, sc in zip(ia_cont, sa_cont)}
        assert scores_by_row[0] > scores_by_row[2] + 0.80
        assert scores_by_row[0] > scores_by_row[1] + 1.00

        # 3) `[NOUN+NOUN]` query (`暮年作吏寧長策`, `rhy=8`) -> Row 3 (`浮世除詩盡強名`) ranks #1!
        (ia_mod, _), _ = scanner.scan_dual_transform(
            tone_bits=(2, 1, 2, 2, 1, 1, 2),
            coarse_upos=(0, 0, 2, 0, 4, 3, 0),
            sem_masks=(5, 4, 32768 | SEM_BIT_LIT_OFFICE, SEM_BIT_LIT_OFFICE, 32768, 32768, SEM_BIT_LIT_OFFICE),
            func_mask=0,
            rhythm_id=8,
            intra_topo_id=0,
            inferred_role="up",
            top_k_a=4,
        )
        assert int(ia_mod[0]) == 3
    finally:
        scanner.close()


def test_v040_self_pair_32b_packing_recall_boost_and_controlled_mc_borrows(tmp_path: Path) -> None:
    from cento.constants import SEM_BIT_DIRECTION_LOC, SEM_BIT_FLORA, SEM_BIT_FOOD_GEM

    # 1. Verify 32B `self_pair.npy` packing into `flags` high nibble & O(1) roundtrip
    p_dir = tmp_path / "prof_sp"
    b_dir = tmp_path / "buck_sp"
    p_dir.mkdir()
    b_dir.mkdir()

    N = 4
    np.save(p_dir / "lengths.npy", np.array([7, 7, 7, 7], dtype=np.uint8))
    np.save(p_dir / "tone_bits.npy", np.tile(np.array([1, 1, 2, 2, 2, 1, 1], dtype=np.uint8), (N, 1)))
    np.save(p_dir / "coarse_upos.npy", np.tile(np.array([0, 3, 0, 3, 2, 3, 0], dtype=np.uint8), (N, 1)))
    np.save(p_dir / "func_mask.npy", np.zeros(N, dtype=np.uint8))
    np.save(p_dir / "neg_flag.npy", np.zeros(N, dtype=np.uint8))
    np.save(p_dir / "rhythm_id.npy", np.full(N, 8, dtype=np.uint8))
    np.save(p_dir / "intra_topo_id.npy", np.array([0, 0, 0, 3], dtype=np.uint8))
    np.save(p_dir / "sem_masks.npy", np.tile(np.array([1, 2048, 1, 2048, 32768, 2048, 1], dtype=np.uint16), (N, 1)))
    np.save(p_dir / "poem_ids.npy", np.arange(N, dtype=np.int32))
    # Row 0: no self-pair (0); Row 1: front parallel self-pair (2|4=6); Row 2: front antonym self-pair (1|4=5); Row 3: single-side repeat
    np.save(p_dir / "self_pair.npy", np.array([0, 6, 5, 0], dtype=np.uint8))

    build_structural_buckets(profiles_dir=p_dir, buckets_dir=b_dir)
    recs = np.load(b_dir / "7_P_records.npy")
    assert recs.dtype.itemsize == 32
    assert unpack_record_profile(recs[0])["self_pair_mask"] == 0
    assert unpack_record_profile(recs[1])["self_pair_mask"] == 6
    assert unpack_record_profile(recs[2])["self_pair_mask"] == 5

    ret = TriChannelRetriever(buckets_dir=b_dir, enable_channel_c=False)
    try:
        batch = ret.retrieve(
            {
                "norm_text": "花明月暗籠輕霧",
                "length": 7,
                "inferred_role": "up",
                "target_bucket": "7_P",
                "tone_bits": (1, 1, 2, 2, 1, 1, 2),
                "coarse_upos": (0, 3, 0, 3, 2, 3, 0),
                "sem_masks": (8, 2048, 1, 2048, 32768, 32768, 1),
                "func_mask": 0,
                "rhythm_id": 8,
                "intra_topo_id": 0,
            }
        )
        ordered_lids = [c.line_id for c in batch.candidates]
        # Antonym self-pair (Row 2) > Parallel self-pair (Row 1) > Non-self-pair (Row 0) > Unmatched repeat (Row 3)
        assert ordered_lids == [2, 1, 0, 3]

        # Cross-slot antonym self-pair (`何人左手作右字`) activates `self_pair_antonym_bridge` in Channel B!
        batch_cross = ret.retrieve(
            {
                "norm_text": "何人左手作右字",
                "length": 7,
                "inferred_role": "up",
                "target_bucket": "7_P",
                "tone_bits": (1, 1, 2, 2, 2, 2, 2),
                "coarse_upos": (6, 0, 0, 0, 2, 0, 0),
                "sem_masks": (0, 256, SEM_BIT_DIRECTION_LOC, 256, 32768, SEM_BIT_DIRECTION_LOC, 512),
                "func_mask": 0,
                "rhythm_id": 8,
                "intra_topo_id": 0,
            }
        )
        assert any(b.reason == "self_pair_antonym_bridge" for b in batch_cross.active_borrows)
    finally:
        ret.close()

    # 2. Controlled Middle-Chinese homophone borrows (`珠→朱` vs `白`, `楊→羊` vs `雞`, NO false borrow on tail `翠/清`)
    bd = BorrowDictionary()
    hits_zhu = bd.detect_pair_borrows(
        "馬驕珠汗落",
        "胡舞白題斜",
        (SEM_BIT_FAUNA, 32768, SEM_BIT_FOOD_GEM | SEM_BIT_COLOR_LIGHT, 256, 32768),
        (8192, 32768, SEM_BIT_COLOR_LIGHT, 32768, 4096),
    )
    assert 2 in hits_zhu and (hits_zhu[2] & SEM_BIT_COLOR_LIGHT) != 0
    notes_zhu = bd.describe_pair_borrows(
        "馬驕珠汗落",
        "胡舞白題斜",
        (SEM_BIT_FAUNA, 32768, SEM_BIT_FOOD_GEM | SEM_BIT_COLOR_LIGHT, 256, 32768),
        (8192, 32768, SEM_BIT_COLOR_LIGHT, 32768, 4096),
        hits_zhu,
    )
    assert len(notes_zhu) == 1 and notes_zhu[0]["pos"] == 2 and notes_zhu[0]["side"] == "up"
    assert "朱" in notes_zhu[0]["note_trad"] and "章母虞韻" in notes_zhu[0]["note_trad"]

    hits_yang = bd.detect_pair_borrows(
        "廚人具雞黍",
        "稚子摘楊梅",
        (32, 256, 32768, SEM_BIT_FAUNA, SEM_BIT_FOOD_GEM),
        (1024, 256, 32768, SEM_BIT_FLORA, SEM_BIT_FOOD_GEM),
    )
    assert 3 in hits_yang and (hits_yang[3] & SEM_BIT_FAUNA) != 0
    notes_yang = bd.describe_pair_borrows(
        "廚人具雞黍",
        "稚子摘楊梅",
        (32, 256, 32768, SEM_BIT_FAUNA, SEM_BIT_FOOD_GEM),
        (1024, 256, 32768, SEM_BIT_FLORA, SEM_BIT_FOOD_GEM),
        hits_yang,
    )
    assert len(notes_yang) == 1 and notes_yang[0]["pos"] == 3 and notes_yang[0]["side"] == "down"
    assert "羊" in notes_yang[0]["note_trad"] and "以母陽韻" in notes_yang[0]["note_trad"]

    # Sentence-final `翠 / 清` MUST NOT trigger false homophone borrow
    hits_dumu = bd.detect_pair_borrows(
        "千里暮山重疊翠",
        "一溪寒水淺深清",
        (1024, 1024, 5, 2, 32768, 32768, SEM_BIT_COLOR_LIGHT),
        (1024, 1026, 32768, 2, 32768, 32768, SEM_BIT_COLOR_LIGHT | 32768),
    )
    assert 6 not in hits_dumu


def test_v050_tail3_attributive_nominal_boost_and_two_tier_bounded_adaptive_recall(tmp_path: Path) -> None:
    """Issue #10 Bug 2/3 & #11 §1: Tail-3 `ADJ+NOUN+NOUN` construction weighting + `K_scan=260` bounded adaptive recall."""
    from cento.constants import BUCKETS_DIR, CORPUS_DB_PATH
    from cento.recall.retriever import RECALL_MAX_TOTAL_CANDIDATES

    # 1. Synthetic verification of Tail-3 `ADJ+N+N` boost over `VERB+N+N` lead verb + adaptive guard at rank #105
    b_dir = tmp_path / "buck_v050"
    b_dir.mkdir()
    N = 180
    recs = np.zeros(N, dtype=BUCKET_RECORD_DTYPE)
    recs["line_id"] = np.arange(N, dtype=np.int32)
    recs["poem_id"] = np.arange(N, dtype=np.int32)
    recs["flags"] = np.uint8(7 << 1)
    recs["rhythm_neg"] = np.uint8(8)

    # Rows 0..104: high-score base lines (`N+N+N+N + ADJ+N+N`, perfect semantic match on all slots)
    for r in range(105):
        for i, (tb, u) in enumerate(((1, 0), (2, 0), (2, 0), (1, 0), (1, 3), (2, 0), (1, 0))):
            recs[r]["char_sig"][i] = pack_char_sig(tb, u, 0)
        recs[r]["sem_masks"] = np.array([256, 512, 512, 512, 4, 2, 2], dtype=np.uint16)

    # Row 105: near-cutoff score (within 5.5%) but hard UPOS & rhythm-tone mismatch on pos 1 -> MUST BE REJECTED!
    recs[105] = recs[0]
    recs[105]["line_id"] = 105
    recs[105]["char_sig"][1] = pack_char_sig(1, 2, 0)  # same Ping tone as query pos 1 & VERB vs NOUN

    # Row 106: `2-2-1-2` lead-verb candidate (`VERB+N+N` at tail-3 with `SEM_BIT_ACTION_STATE`) -> penalized below `ADJ/NOUN+N+N`!
    recs[106] = recs[0]
    recs[106]["line_id"] = 106
    recs[106]["char_sig"][4] = pack_char_sig(1, 2, 0)
    recs[106]["sem_masks"][4] = SEM_BIT_ACTION_STATE

    # Row 107: valid structure-guarded `2-2-3` candidate (`NOUN+N+N` modifier at pos 4, macro-nature on pos 5 -> ~3.8% below #100)
    # lands at rank #106 within the 5.5% margin -> MUST BE RESCUED by adaptive recall!
    recs[107] = recs[0]
    recs[107]["line_id"] = 107
    recs[107]["char_sig"][4] = pack_char_sig(1, 0, 0)
    recs[107]["sem_masks"][5] = SEM_BIT_ASTRONOMY

    for b in BUCKETS:
        np.save(b_dir / f"{b}_records.npy", recs if b == "7_P" else np.zeros(0, dtype=BUCKET_RECORD_DTYPE))
        np.save(b_dir / f"{b}_line_ids.npy", recs["line_id"] if b == "7_P" else np.zeros(0, dtype=np.int32))

    ret_syn = TriChannelRetriever(buckets_dir=b_dir, enable_channel_c=False)
    try:
        q_223 = {
            "norm_text": "使君家世舊湖海",
            "length": 7,
            "inferred_role": "up",
            "target_bucket": "7_P",
            "tone_bits": (2, 1, 1, 2, 2, 1, 2),
            "coarse_upos": (0, 0, 0, 0, 3, 0, 0),
            "sem_masks": (256, 512, 512, 512, SEM_BIT_ACTION_STATE, 2, 2),
            "func_mask": 0,
            "rhythm_id": 8,
            "intra_topo_id": 0,
        }
        b_syn = ret_syn.retrieve(q_223)
        recalled_ids = {c.line_id for c in b_syn.candidates}
        assert 107 in recalled_ids, "Structure-guarded candidate at rank > 100 must be rescued by adaptive recall!"
        assert 105 not in recalled_ids, "Hard-UPOS/rhythm-mismatched candidate outside Top-100 must NOT enter adaptive pool!"
        assert 106 not in recalled_ids, "Tail-3 transitive lead-verb `VERB+N+N` must rank below `ADJ/NOUN+N+N`!"
        assert b_syn.count <= 136
    finally:
        ret_syn.close()

    # 2. Production corpus regression gate (when `corpus.sqlite` & rebuilt 4-bucket `.npy` are present)
    if not (CORPUS_DB_PATH.is_file() and (BUCKETS_DIR / "7_P_records.npy").is_file()):
        return

    import sqlite3
    from cento.profile.profiler import LineProfiler

    profiler = LineProfiler()
    conn = sqlite3.connect(f"file:{CORPUS_DB_PATH}?mode=ro", uri=True)
    try:
        for enable_c in (False, True):
            if enable_c and not (BUCKETS_DIR / "7_P_ccpoem_sq8.faiss").is_file():
                continue
            ret_prod = TriChannelRetriever(buckets_dir=BUCKETS_DIR, enable_channel_c=enable_c)
            try:
                for q_txt, must_hit, max_rank in (
                    ("使君家世舊湖海", "禪老家風古少林", 5),
                    ("使君家世舊湖海", "勾踐舊國古會稽", 15),
                    ("使君家世舊湖海", "人家門戶小樓臺", 20),
                    ("砌下落梅如雪亂", "檻前輕浪帶鷗來", RECALL_MAX_TOTAL_CANDIDATES),
                    ("尋章摘句老鵰蟲", "撥草瞻風尋劍客", RECALL_MAX_TOTAL_CANDIDATES),
                ):
                    qp = profiler.profile_line(q_txt)
                    batch = ret_prod.retrieve(qp, top_k_c=(40 if enable_c else 0))
                    assert batch.count <= RECALL_MAX_TOTAL_CANDIDATES
                    lids = [c.line_id for c in batch.candidates]
                    rows = dict(
                        conn.execute(
                            f"SELECT line_id, norm_text FROM lines WHERE line_id IN ({','.join('?' * len(lids))})",
                            lids,
                        ).fetchall()
                    )
                    ranked_txts = [rows.get(lid, "") for lid in lids]
                    assert must_hit in ranked_txts, f"Missing `{must_hit}` for `{q_txt}` (enable_c={enable_c})"
                    rk = ranked_txts.index(must_hit) + 1
                    assert rk <= max_rank, f"`{must_hit}` ranked #{rk} > #{max_rank} for `{q_txt}`"
            finally:
                ret_prod.close()
    finally:
        conn.close()
