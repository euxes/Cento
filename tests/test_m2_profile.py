"""Stage S2 (M2 Linguistic Profiling Pipeline) Unit Tests & Go/No-Go #1/#2 Gates."""

from __future__ import annotations

import time
import numpy as np
import pytest

from cento.constants import (
    COARSE_UPOS_TO_ID,
    CORPUS_DB_PATH,
    HIGH_FREQ_RU_TAILS,
    MODELS_DIR,
    NOMINAL_SEM_MASK,
    PROFILES_DIR,
    SEM_BIT_ACTION_STATE,
    SEM_BIT_ASTRONOMY,
    SEM_BIT_COLOR_LIGHT,
    SEM_BIT_EMOTION_SENSE,
    SEM_BIT_GEOGRAPHY,
)
from cento.profile import (
    ClassicalSemantics,
    ClassicalUposTagger,
    LineProfiler,
    PingshuiRhymeTable,
    compute_intra_topo,
    normalize_query_to_trad,
)


@pytest.fixture(scope="module")
def profiler() -> LineProfiler:
    return LineProfiler(onnx_path=MODELS_DIR / "upos_int8.onnx", intra_op_num_threads=4)


def test_gonogo_1_pingshui_tones_and_ru_tails(profiler: LineProfiler) -> None:
    """Go/No-Go #1 (§6.1): >=98% classical tone accuracy + 100% on high-frequency Ru-sheng tails."""
    rt: PingshuiRhymeTable = profiler.rhyme_table
    assert len(rt.rhyme_sections) == 106

    metrics = rt.evaluate_gonogo_1(corpus_db_path=CORPUS_DB_PATH if CORPUS_DB_PATH.is_file() else None)
    assert metrics["high_freq_ru_accuracy"] == 1.0, f"Ru-sheng tail anchors failed: {metrics}"
    assert metrics["overall_accuracy"] >= 0.98, f"Go/No-Go #1 overall accuracy < 98%: {metrics}"
    if CORPUS_DB_PATH.is_file():
        assert metrics["total_anchors"] >= 18_000
        assert metrics["regulated_rhyme_accuracy"] >= 0.98

    # Verify individual Ru-sheng tail anchors route strictly as Ze ('Z') -> upper line ('up')
    for ru_ch in HIGH_FREQ_RU_TAILS:
        tone, low_conf = rt.lookup_char_tone(ru_ch)
        assert tone == "Z" and not low_conf, f"Ru-sheng char {ru_ch} misclassified: {(tone, low_conf)}"

    # Rare character unlisted in Pingshui 106 rhymes must fall back to pypinyin with low_confidence=True
    rare_tone, rare_low_conf = rt.lookup_char_tone("Kq"[0])
    assert rare_tone in ("P", "Z", "A")
    assert rare_low_conf is True


def test_gonogo_2_ud_kyoto_upos_and_xunmeng_blind_lift(profiler: LineProfiler) -> None:
    """Go/No-Go #2 (§6.2): >=90% UPOS accuracy on `lzh_kyoto` AND >=0.55 Lift / >=0.80 hit on blind 50% `訓蒙駢句`."""
    upos_metrics = profiler.upos_tagger.evaluate_lzh_kyoto()
    assert upos_metrics["all_coarse_accuracy"] >= 0.90, f"lzh_kyoto coarse UPOS < 90%: {upos_metrics}"
    assert upos_metrics["all_content_func_accuracy"] >= 0.90
    assert upos_metrics["slice_5_7_coarse_accuracy"] >= 0.90, f"lzh_kyoto 5/7 slice < 90%: {upos_metrics}"

    sem_metrics = profiler.semantics.evaluate_xunmeng_blind_lift(profiler.upos_tagger)
    assert sem_metrics["leaked_pair_count"] == 0, "Train/holdout dictionary leakage detected!"
    assert sem_metrics["positive_hit_rate"] >= 0.80, f"Blind Xunmeng positive hit rate < 80%: {sem_metrics}"
    assert sem_metrics["contrastive_lift"] >= 0.55, f"Blind Xunmeng Contrastive Lift < 0.55: {sem_metrics}"


def test_dynamic_upos_pruning_and_behavioral_anchors(profiler: LineProfiler) -> None:
    """Verify Appendix A behavioral anchors: dynamic verbal pruning on `空`, Ru-tail routing, and topology."""
    # 1. 山光悅鳥性 / 潭影空人心: `空` dynamically tagged VERB, nominal sky/geography bits pruned!
    p_up = profiler.profile_line("山光悅鳥性")
    p_dn = profiler.profile_line("潭影空人心")
    assert p_up.inferred_role == "up" and p_up.target_bucket == "5_P"
    assert p_dn.inferred_role == "down" and p_dn.target_bucket == "5_Z"
    assert p_up.rhythm_str == "2-1-2" and p_dn.rhythm_str == "2-1-2"

    kong_char = p_dn.chars[2]
    yue_char = p_up.chars[2]
    assert kong_char.char_trad == "空"
    assert kong_char.upos == "VERB" and kong_char.upos_id == COARSE_UPOS_TO_ID["VERB"]
    assert (kong_char.sem_mask & (SEM_BIT_ASTRONOMY | SEM_BIT_GEOGRAPHY)) == 0
    assert (kong_char.sem_mask & NOMINAL_SEM_MASK) == 0
    assert (kong_char.sem_mask & SEM_BIT_ACTION_STATE) != 0
    assert (kong_char.sem_mask & yue_char.sem_mask) != 0

    # 2. 天馬來出月支窟 (Simplified & Traditional) -> Ru-sheng tail `窟` -> `up` seeking `7_P`
    p_tm_trad = profiler.profile_line("天馬來出月支窟")
    p_tm_simp = profiler.profile_line("天马来出月支窟")
    assert p_tm_simp.norm_text == "天馬來出月支窟"
    assert p_tm_trad.inferred_role == "up" and p_tm_trad.target_bucket == "7_P"
    assert p_tm_trad.rhythm_str in ("2-2-2-1", "2-2-3")
    assert p_tm_trad.intra_topo_id == 0

    p_cf = profiler.profile_line("春風飲餞灞陵原")
    assert p_cf.inferred_role == "down" and p_cf.target_bucket == "7_Z"
    assert p_cf.rhythm_str == p_tm_trad.rhythm_str

    # 3. 中巴之東巴東山 -> Ping tail `山` -> `down` seeking `7_Z` + double-loop intra_topo_id
    p_zb = profiler.profile_line("中巴之東巴東山")
    assert p_zb.inferred_role == "down" and p_zb.target_bucket == "7_Z"
    assert p_zb.intra_topo_pattern == (0, 1, 2, 3, 1, 3, 4)
    assert p_zb.intra_topo_id > 0

    # Same topology on isomorphic verse, distinct topology on single-pair `即從巴峽穿巫峽`
    pat_iso, tid_iso = compute_intra_topo("南楚之北楚北水")
    assert pat_iso == (0, 1, 2, 3, 1, 3, 4) and tid_iso == p_zb.intra_topo_id
    p_bx = profiler.profile_line("即從巴峽穿巫峽")
    p_xy = profiler.profile_line("便下襄陽向洛陽")
    assert p_bx.intra_topo_id == p_xy.intra_topo_id > 0
    assert p_bx.intra_topo_id != p_zb.intra_topo_id

    # 4. Negation polarity detection (`身無彩鳳雙飛翼` vs `心有靈犀一點通`)
    p_neg = profiler.profile_line("身無彩鳳雙飛翼")
    p_pos = profiler.profile_line("心有靈犀一點通")
    assert p_neg.has_neg_polarity is True and p_neg.neg_flag == 1
    assert p_pos.has_neg_polarity is False and p_pos.neg_flag == 0


def test_simplified_1_to_many_context_disambiguation_and_role_flip(profiler: LineProfiler) -> None:
    """Verify context-aware 1-to-many Simplified disambiguation and dual-reading tail `can_flip_role`."""
    cases = [
        ("白云千载空悠悠", "白雲千載空悠悠"),
        ("不畏浮云遮望眼", "不畏浮雲遮望眼"),
        ("朝辞白帝彩云间", "朝辭白帝彩雲間"),
        ("白发三千丈", "白髮三千丈"),
        ("朝发白帝城", "朝發白帝城"),
        ("乾坤日夜浮", "乾坤日夜浮"),
        ("辛苦遭逢起一经", "辛苦遭逢起一經"),
        ("万里悲秋常作客", "萬里悲秋常作客"),
        ("花里逢君就此别", "花裏逢君就此別"),
        ("五谷丰登岁满仓", "五穀豐登歲滿倉"),
        ("空谷传声远", "空谷傳聲遠"),
        ("一行白鹭上青天", "一行白鷺上青天"),
        ("只在此山中", "只在此山中"),
        ("孤帆远影碧空尽", "孤帆遠影碧空盡"),
        ("两只黄鹂鸣翠柳", "兩隻黃鸝鳴翠柳"),
        ("大劫余生鬓已秋", "大劫餘生鬢已秋"),
    ]
    for simp, expected_trad in cases:
        norm, _ = normalize_query_to_trad(simp)
        assert norm == expected_trad, f"Disambiguation failed for {simp!r}: got {norm!r}, expected {expected_trad!r}"

    p_cloud = profiler.profile_line("白云千载空悠悠")
    assert p_cloud.norm_text == "白雲千載空悠悠"
    assert any("云" in n and "雲" in n for n in p_cloud.ambiguous_simp_notes)

    # Already-Traditional input containing `云` / `干` / `里` must NOT be reverse-corrupted!
    norm_trad, notes_trad = normalize_query_to_trad("萬里長干道")
    assert norm_trad == "萬里長干道" and notes_trad == []

    # Dual-reading tail character in ancient-style / unresolved meter -> `can_flip_role = True` + flip routing
    # `看` (上平十四寒 / 去聲十五翰) in all-ambiguous/unregulated context `古道自相看`
    p_amb = profiler.profile_line("古道獨相看")
    assert p_amb.chars[-1].tone == "A"
    assert p_amb.can_flip_role is True
    p_flipped = profiler.profile_line("古道獨相看", flip_role=True)
    assert p_flipped.inferred_role != p_amb.inferred_role
    assert p_flipped.target_bucket != p_amb.target_bucket
    assert p_flipped.role_flipped is True

    # Explicit `force_tail_tone` parameter contract
    p_forced_p = profiler.profile_line("古道獨相看", force_tail_tone="P")
    p_forced_z = profiler.profile_line("古道獨相看", force_tail_tone="Z")
    assert p_forced_p.inferred_role == "down" and p_forced_p.target_bucket == "5_Z"
    assert p_forced_z.inferred_role == "up" and p_forced_z.target_bucket == "5_P"


def test_error_paths_and_onnx_latency(profiler: LineProfiler) -> None:
    """Verify strict input error rejection (zero swallowed errors) and online CPU inference speed."""
    for bad in ("", "   ", "天馬來出", "天馬來出月支", "天馬來出月支窟也", "天馬來出，月支", "abcde", "12345"):
        with pytest.raises(ValueError):
            profiler.profile_line(bad)

    with pytest.raises(ValueError):
        profiler.profile_line("天馬來出月支窟", force_tail_tone="X")  # type: ignore[arg-type]

    # Warmup & verify online single-line ONNX UPOS latency
    for _ in range(15):
        profiler.upos_tagger.tag_line("天馬來出月支窟")
    t0 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        profiler.upos_tagger.tag_line("天馬來出月支窟")
    avg_upos_ms = (time.perf_counter() - t0) * 1000.0 / iters
    # Allow slight headroom under multi-process CI load while enforcing < 5ms full profile budget
    assert avg_upos_ms < 4.0, f"Single-line ONNX UPOS too slow: {avg_upos_ms:.2f} ms"

    sse_payload = profiler.profile_line("天马来出月支窟").to_sse_dict()
    assert sse_payload["norm_text"] == "天馬來出月支窟"
    assert sse_payload["target_bucket"] == "7_P"
    assert len(sse_payload["chars"]) == 7


def test_offline_corpus_profiles_schema_when_built() -> None:
    """When `data/processed/profiles/corpus_profiles.npz` exists, verify full array alignment & shapes."""
    npz_path = PROFILES_DIR / "corpus_profiles.npz"
    if not npz_path.is_file():
        pytest.skip("corpus_profiles.npz not built yet")

    data = np.load(npz_path)
    expected = {
        "tone_bits": (2, np.uint8),
        "coarse_upos": (2, np.uint8),
        "func_mask": (1, np.uint8),
        "neg_flag": (1, np.uint8),
        "rhythm_id": (1, np.uint8),
        "intra_topo_id": (1, np.uint8),
        "self_pair": (1, np.uint8),
        "sem_masks": (2, np.uint16),
        "lengths": (1, np.uint8),
        "poem_ids": (1, np.int32),
    }
    N = int(data["lengths"].shape[0])
    assert N > 2_000_000
    for key, (ndim, dtype) in expected.items():
        arr = data[key]
        assert arr.ndim == ndim and arr.dtype == dtype, f"Bad schema for {key}: {arr.shape} {arr.dtype}"
        assert arr.shape[0] == N
        if ndim == 2:
            assert arr.shape[1] == 7
        assert (PROFILES_DIR / f"{key}.npy").is_file()


def test_issue5_predicative_adjectives_tail3_rhythm_and_avx2_safe_onnx(profiler: LineProfiler) -> None:
    """Issue #5 regressions: `Degree=Pos` predicative `ADJ`, `ADV+ADJ+NOUN` tail-3 `2-2-1-2` rhythm, and `U8S8`-free ONNX."""
    import onnx
    from onnx import numpy_helper

    # 1. Every signed INT8 weight matrix in `upos_int8.onnx` & `reranker_int8.onnx` MUST be strictly 7-bit `[-64, 64]`
    # (`reduce_range=True`, `2 * 255 * 64 = 32640 <= 32767`), mathematically preventing `x86_64 AVX2` `VPMADDUBSW` overflow!
    for onnx_file in (MODELS_DIR / "upos_int8.onnx", MODELS_DIR / "reranker_int8.onnx"):
        if not onnx_file.is_file():
            continue
        model_proto = onnx.load(str(onnx_file))
        overflow_weights = []
        for init in model_proto.graph.initializer:
            if init.data_type == onnx.TensorProto.INT8 and len(init.dims) >= 2:
                arr = numpy_helper.to_array(init)
                if int(arr.min()) < -64 or int(arr.max()) > 64:
                    overflow_weights.append((init.name, int(arr.min()), int(arr.max())))
        assert overflow_weights == [], f"AVX2 VPMADDUBSW overflow-prone INT8 weights in {onnx_file.name}: {overflow_weights[:5]}"

    # 2. All 6 Issue #5 AVX2-repro lines decode cleanly without corrupted `OTHER` / spurious all-`VERB` collapse
    p_sg = profiler.profile_line("山光悅鳥性")
    assert [c.upos for c in p_sg.chars] == ["NOUN", "NOUN", "VERB", "NOUN", "NOUN"]

    p_ty = profiler.profile_line("潭影空人心")
    assert [c.upos for c in p_ty.chars] == ["NOUN", "NOUN", "VERB", "NOUN", "NOUN"]

    p_yt = profiler.profile_line("鴉啼影亂天將暮")
    assert p_yt.chars[0].upos == "NOUN" and p_yt.chars[2].upos == "NOUN"
    assert p_yt.chars[5].upos == "ADV" and p_yt.chars[6].upos == "VERB"

    # 3. Tail-3 `ADV + ADJ + NOUN` (`暮年作吏【寧-長策】`) matches `2-2-1-2` (`rhythm_id == 8`) of `浮世除詩【盡-強名】`
    p_mn = profiler.profile_line("暮年作吏寧長策")
    p_fs = profiler.profile_line("浮世除詩盡強名")
    assert [c.upos for c in p_mn.chars[4:]] == ["ADV", "ADJ", "NOUN"]
    assert p_mn.rhythm_str == "2-2-1-2" and p_mn.rhythm_id == 8
    assert p_fs.rhythm_str == "2-2-1-2" and p_fs.rhythm_id == 8

    # 4. Predicative stative adjectives (`Degree=Pos`) map to `ADJ` and preserve stative / color-light / emotion bits
    p_by = profiler.profile_line("別易會難無可奈")
    assert p_by.chars[0].upos == "VERB"
    assert p_by.chars[1].upos == "ADJ" and (p_by.chars[1].sem_mask & SEM_BIT_ACTION_STATE) != 0
    assert p_by.chars[3].upos == "ADJ" and (p_by.chars[3].sem_mask & SEM_BIT_ACTION_STATE) != 0

    p_qx = profiler.profile_line("砌下落梅如雪亂")
    assert p_qx.chars[2].upos == "ADJ" and p_qx.chars[3].upos == "NOUN"

    p_hm = profiler.profile_line("花明月暗籠輕霧")
    assert p_hm.chars[1].upos == "ADJ" and (p_hm.chars[1].sem_mask & SEM_BIT_COLOR_LIGHT) != 0
    assert p_hm.chars[1].sem_mask & SEM_BIT_ACTION_STATE
    assert p_hm.chars[3].upos == "ADJ" and (p_hm.chars[3].sem_mask & SEM_BIT_COLOR_LIGHT) != 0

    p_zx = profiler.profile_line("醉鄉路穩宜頻到")
    assert p_zx.chars[3].upos == "ADJ" and (p_zx.chars[3].sem_mask & SEM_BIT_ACTION_STATE) != 0

    p_fq = profiler.profile_line("風情漸老見春羞")
    assert p_fq.chars[6].upos == "ADJ" and (p_fq.chars[6].sem_mask & SEM_BIT_EMOTION_SENSE) != 0
    assert p_fq.chars[6].sem_mask & SEM_BIT_ACTION_STATE


def test_issue7_rec1_cadence_segments_lexical_words_classifiers_and_self_pair(
    profiler: LineProfiler,
) -> None:
    """Issue #7 Rec 1 + classifier fix: 8 cadence regressions, `層=NOUN`, `words`, and `self_pair`."""
    from cento.profile import (
        SELF_PAIR_ANTONYM,
        SELF_PAIR_NONE,
        SELF_PAIR_PARALLEL,
        SELF_PAIR_SLOT_CROSS_TAIL,
        SELF_PAIR_SLOT_HEAD4,
    )
    from cento.profile.upos import decode_upos_sequence

    valid_structures = {
        "偏正", "主謂", "動賓", "並列", "動補", "數名", "介賓", "領字", "虛詞", "單字"
    }

    # 1. All 8 Issue #7 cadence regression lines must resolve to natural 2-2-3 (`2-2-1-2` / `2-2-2-1`) cadences
    expected_8 = {
        "使君家世舊湖海": ("2-2-3", "2-2-1-2"),
        "何人左手作右字": ("2-2-3", "2-2-1-2"),
        "花明月暗籠輕霧": ("2-2-3", "2-2-1-2"),
        "流水落花春去也": ("2-2-3", "2-2-2-1"),
        "別易會難無可奈": ("2-2-3", "2-2-1-2"),
        "鴉啼影亂天將暮": ("2-2-3", "2-2-1-2"),
        "砌下落梅如雪亂": ("2-2-3", "2-2-2-1"),
        "醉鄉路穩宜頻到": ("2-2-3", "2-2-1-2"),
    }
    for verse, (exp_macro, exp_fine) in expected_8.items():
        prof = profiler.profile_line(verse)
        sse = prof.to_sse_dict()
        assert prof.rhythm_str == exp_fine, f"{verse}: unexpected rhythm_str={prof.rhythm_str}"
        assert sse["segments"] == [exp_macro, exp_fine], f"{verse}: unexpected segments={sse['segments']}"
        words = sse["words"]
        assert words and words[0]["span"][0] == 0 and words[-1]["span"][1] == 7
        for i_w, w in enumerate(words):
            assert w["structure_trad"] in valid_structures
            if i_w > 0:
                assert w["span"][0] == words[i_w - 1]["span"][1]

    # Specific compound & modifier checks on `使君家世舊湖海`
    p_sj = profiler.profile_line("使君家世舊湖海")
    assert [c.upos for c in p_sj.chars[:2]] == ["NOUN", "NOUN"]
    assert p_sj.chars[4].upos == "ADJ"
    assert [w["text_trad"] for w in p_sj.words] == ["使君", "家世", "舊湖海"]
    assert p_sj.words[0]["upos"] == "NOUN" and p_sj.words[2]["structure_trad"] == "偏正"

    # 2. Classifier fix (`NUM + measure + NOUN -> NOUN`) on `欲窮千里目 / 更上一層樓` (online + simulated offline fp16)
    p_yq = profiler.profile_line("欲窮千里目")
    p_gs = profiler.profile_line("更上一層樓")
    assert p_yq.chars[3].upos == "NOUN" and p_gs.chars[3].upos == "NOUN"
    assert p_yq.segments == ("2-3", "2-2-1") and p_gs.segments == ("2-3", "2-2-1")

    id2l = profiler.upos_tagger.id2label
    vpart_id = next(k for k, v in id2l.items() if v == "VERB|VerbForm=Part")
    deg_id = next(k for k, v in id2l.items() if v == "VERB|Degree=Pos")
    num_id = next(k for k, v in id2l.items() if v == "NUM")
    adv_id = next(k for k, v in id2l.items() if v == "ADV|VerbForm=Conv")
    verb_id = next(k for k, v in id2l.items() if v == "VERB")
    noun_id = next(k for k, v in id2l.items() if v == "NOUN|Case=Loc")
    for tricky_id in (vpart_id, deg_id):
        dec = decode_upos_sequence("更上一層樓", [adv_id, verb_id, num_id, tricky_id, noun_id], id2l)
        assert dec.coarse_upos[3] == 0, f"Classifier 層 drifted to {dec.coarse_upos[3]}"

    # 3. Intra-line self-parallelism (`self_pair`) positive & negative anchors
    p_hm = profiler.profile_line("花明月暗籠輕霧")
    assert p_hm.self_pair["active"] is True and p_hm.self_pair["kind"] == "antonym"
    assert p_hm.self_pair["positions"] == [0, 1, 2, 3]
    assert (p_hm.self_pair_kind & 0x03) == SELF_PAIR_ANTONYM
    assert bool(p_hm.self_pair_kind & SELF_PAIR_SLOT_HEAD4)

    p_by = profiler.profile_line("別易會難無可奈")
    assert p_by.self_pair["active"] is True and p_by.self_pair["kind"] == "antonym"
    assert p_by.self_pair["positions"] == [0, 1, 2, 3]

    p_zy = profiler.profile_line("何人左手作右字")
    assert p_zy.self_pair["active"] is True and p_zy.self_pair["kind"] == "antonym"
    assert p_zy.self_pair["positions"] == [2, 3, 5, 6]
    assert bool(p_zy.self_pair_kind & SELF_PAIR_SLOT_CROSS_TAIL)

    p_qs = profiler.profile_line("一溪寒水淺深清")
    assert p_qs.self_pair["active"] is True and p_qs.self_pair["kind"] == "antonym"
    assert p_qs.self_pair["positions"] == [4, 5]

    for par_line in ("雲黯天低樹", "鴉啼影亂天將暮", "流水落花春去也", "履堅抱節有誰如"):
        p_par = profiler.profile_line(par_line)
        assert p_par.self_pair["active"] is True and p_par.self_pair["kind"] == "parallel", par_line
        assert (p_par.self_pair_kind & 0x03) == SELF_PAIR_PARALLEL
        assert bool(p_par.self_pair_kind & SELF_PAIR_SLOT_HEAD4)

    for non_sp_line in ("使君家世舊湖海", "砌下落梅如雪亂", "醉鄉路穩宜頻到"):
        p_non = profiler.profile_line(non_sp_line)
        assert p_non.self_pair["active"] is False and p_non.self_pair["kind"] == "none", non_sp_line
        assert p_non.self_pair_kind == SELF_PAIR_NONE

    # Character repetition `烟淡烟濃` in head-4 MUST NOT set `SELF_PAIR_SLOT_HEAD4` (guarded for `未應重字`)
    p_yd = profiler.profile_line("烟淡烟濃遠近秋")
    assert not bool(p_yd.self_pair_kind & SELF_PAIR_SLOT_HEAD4)
    assert p_yd.intra_topo_id > 0
