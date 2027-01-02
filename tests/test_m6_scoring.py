"""Unit & Behavioral Gate Tests for M6 Poetic Scoring, Explanation & Optuna Calibration (§1, §2.3, §5.4, §6.4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cento.constants import (
    DEFECT_CROSS_POS_REPEAT,
    DEFECT_FULL_HEZHANG,
    DEFECT_PARTIAL_YIZHONG,
    DEFECT_SAME_POS_REPEAT,
    DEFECT_SUSPECT_HEZHANG,
    RELATION_TAGS,
    SEM_BIT_ACTION_STATE,
    SEM_BIT_ASTRONOMY,
    SEM_BIT_COLOR_LIGHT,
    SEM_BIT_EMOTION_SENSE,
    SEM_BIT_FAUNA,
    SEM_BIT_FLORA,
    SEM_BIT_FOOD_GEM,
    SEM_BIT_GEOGRAPHY,
    SEM_BIT_HUMAN_BODY,
    SEM_BIT_NUMBER_MEAS,
    SEM_BIT_SEASON_TIME,
    STYLE_FANDUI,
    STYLE_GONGDUI,
    STYLE_JIEDUI,
    STYLE_LIUSHUI,
    STYLE_WUQING,
    TONE_BIT_BOTH,
    TONE_BIT_P,
    TONE_BIT_Z,
    WEIGHTS_JSON_PATH,
)
from cento.scoring import (
    CoupletScorer,
    LexicalKnowledgeBase,
    calibrate_weights,
    compute_bounded_score,
    evaluate_concordance,
    evaluate_tonal_tier,
    load_weights,
)
from cento.scoring.calibrate import build_synthetic_multi_dim_assertions


def _mk_line(
    text: str,
    tones: tuple[int, ...],
    upos: tuple[int, ...],
    sems: tuple[int, ...],
    *,
    role: str = "up",
    neg: bool = False,
    func_mask: int = 0,
    spans: tuple[tuple[int, int], ...] | None = None,
    line_id: int = 1,
    poem_id: int = 10,
) -> dict:
    return {
        "line_id": line_id,
        "poem_id": poem_id,
        "norm_text": text,
        "length": len(text),
        "inferred_role": role,
        "tone_bits": tones,
        "coarse_upos": upos,
        "sem_masks": sems,
        "func_mask": func_mask,
        "has_neg_polarity": neg,
        "word_spans": spans,
    }


def test_weights_json_exists_and_schema_valid() -> None:
    assert WEIGHTS_JSON_PATH.is_file()
    w = load_weights(WEIGHTS_JSON_PATH)
    for k in ("alpha", "w_t", "w_d", "w_b", "beta_topo", "tau_h", "tau_low", "tier_gammas", "sliders"):
        assert k in w
    assert 0.0 <= w["alpha"] <= 1.0
    assert 0.0 <= w["w_t"] <= 2.0
    assert 0.0 <= w["w_d"] <= 2.0
    tg = w["tier_gammas"]
    assert 1.0 == tg["T0"] > tg["T1"] > tg["T2"] > tg["T3"] >= 0.50


def test_tonal_tiers_5char_and_7char_and_charitable_dual_reading() -> None:
    # 5-char T0: rhythm (1,3) both opposite AND pos 2 (3rd char) opposite; pos 0 even if same is still T0!
    t0_5 = evaluate_tonal_tier(
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_Z),
        (TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P),
    )
    assert t0_5.tier == "T0"
    assert t0_5.tail_tone_valid is True

    # 5-char T1: rhythm (1,3) both opposite, pos 2 (3rd char) same
    t1_5 = evaluate_tonal_tier(
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z),
        (TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P),
    )
    assert t1_5.tier == "T1"

    # 5-char T2 & T3
    t2_5 = evaluate_tonal_tier(
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_Z),
        (TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P),
    )
    assert t2_5.tier == "T2"
    t3_5 = evaluate_tonal_tier(
        (TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_Z),
        (TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P),
    )
    assert t3_5.tier == "T3"

    # Non-tail dual-reading `0b11` chooses charitable reading -> T0 with `flexible` tone_rel!
    dual_5 = evaluate_tonal_tier(
        (TONE_BIT_P, TONE_BIT_BOTH, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_Z),
        (TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P),
    )
    assert dual_5.tier == "T0"
    assert dual_5.tone_rels[1] == "flexible"

    # 7-char Benchmark Anchor ①: 天馬來出月支窟 (P Z P Z Z P Z) / 春風飲餞灞陵原 (P P Z Z Z P P)
    # Rhythm positions (1, 3, 5): pos 1 馬(Z)/風(P) match, pos 3 出(Z)/餞(Z) mismatch, pos 5 支(P)/陵(P) mismatch -> 1/3 -> T3!
    tianma_t = evaluate_tonal_tier(
        (TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_Z),
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P),
    )
    assert tianma_t.tier == "T3"
    assert tianma_t.rhythm_matches == 1
    assert tianma_t.tail_tone_valid is True

    # Invalid tail tones (same-Ping tail) reported cleanly without swallowing
    bad_tail = evaluate_tonal_tier(
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P),
        (TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P),
    )
    assert bad_tail.tail_tone_valid is False
    assert bad_tail.tail_diagnostic is not None and "失对/同平仄尾" in bad_tail.tail_diagnostic

    with pytest.raises(ValueError, match="Unsupported verse length"):
        evaluate_tonal_tier((1, 2, 1, 2), (2, 1, 2, 1))


def test_antonym_hard_exclusion_prevents_false_synonym_kill() -> None:
    kb = LexicalKnowledgeBase()
    # Iron Law 2: Classical antonym pairs MUST NEVER be classified as synonyms (`=`)
    for a, b in (("來", "去"), ("去", "往"), ("有", "無"), ("出", "入"), ("動", "靜"), ("貧", "富"), ("主", "客")):
        assert kb.is_antonym(a, b) is True, (a, b)
        assert kb.is_synonym(a, b) is False, (a, b)

    # Atomic `=` synonyms MUST be recognized
    assert kb.is_synonym("英雄", "豪傑") is True
    assert kb.is_synonym("神州", "赤縣") is True
    assert kb.is_synonym("聽", "聞") is True
    assert kb.is_synonym("舟", "船") is True
    # Parallel concrete objects (`#` category) MUST NOT be false-positive `=` synonyms
    assert kb.is_synonym("蟬", "鳥") is False
    assert kb.is_synonym("林", "山") is False


def test_intra_line_topology_vs_inter_line_collision_iron_law_3() -> None:
    scorer = CoupletScorer()

    # 1. `即從巴峽穿巫峽 / 便下襄陽向洛陽`: pos (3, 6) [4th, 7th chars] repeat within each line, `峽 != 陽`
    # -> `流水对` + positive `topo_bonus > 0`, ZERO collision defects!
    up_ba = _mk_line(
        "即從巴峽穿巫峽",
        (TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z),
        (4, 8, 1, 0, 2, 1, 0),
        (0, 0, SEM_BIT_GEOGRAPHY, SEM_BIT_GEOGRAPHY, SEM_BIT_ACTION_STATE, SEM_BIT_GEOGRAPHY, SEM_BIT_GEOGRAPHY),
        role="up",
    )
    dn_xiang = _mk_line(
        "便下襄陽向洛陽",
        (TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P),
        (4, 2, 1, 0, 8, 1, 0),
        (0, SEM_BIT_ACTION_STATE, SEM_BIT_GEOGRAPHY, SEM_BIT_GEOGRAPHY, 0, SEM_BIT_GEOGRAPHY, SEM_BIT_GEOGRAPHY),
        role="down",
    )
    res_flow = scorer.explain_pair(up_ba, dn_xiang)
    assert res_flow["intra_topo_valid"] is True
    assert res_flow["topo_bonus"] > 0.0
    assert STYLE_LIUSHUI in res_flow["styles"]
    assert DEFECT_SAME_POS_REPEAT not in res_flow["defects"]
    assert DEFECT_CROSS_POS_REPEAT not in res_flow["defects"]
    assert res_flow["char_grid"][3]["relation_tag"] == "⟳"
    assert res_flow["char_grid"][6]["relation_tag"] == "⟳"

    # 2. Anchor ② `中巴之東巴東山` double-loop `[0,1,2,3,1,3,4]` paired with valid `[a,X,b,Y,X,Y,c]` (`X!=巴, Y!=東`, `之==之` exempt!)
    up_loop = _mk_line(
        "南楚之西楚西水",
        (TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_Z),
        (0, 1, 10, 0, 1, 0, 0),
        (4096, 2, 0, 4096, 2, 4096, 2),
        role="up",
        func_mask=1 << 2,
    )
    dn_zhongba = _mk_line(
        "中巴之東巴東山",
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P),
        (0, 1, 10, 0, 1, 0, 0),
        (4096, 2, 0, 4096, 2, 4096, 2),
        role="down",
        func_mask=1 << 2,
    )
    res_loop = scorer.explain_pair(up_loop, dn_zhongba)
    assert res_loop["intra_topo_valid"] is True
    assert res_loop["topo_bonus"] > 0.0
    # `之 == 之` is in closed `FUNCTION_CHARS` -> exempt from same-position collision!
    assert DEFECT_SAME_POS_REPEAT not in res_loop["defects"]
    assert res_loop["char_grid"][2]["relation_tag"] == "虚字"
    assert res_loop["char_grid"][1]["relation_tag"] == "⟳"
    assert res_loop["char_grid"][4]["relation_tag"] == "⟳"

    # 3. Non-function same-position collision (`山` == `山` at pos 0) on T0/T1 -> 0.08 penalty!
    up_col = _mk_line(
        "山光悅鳥性",
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_Z),
        (0, 0, 2, 0, 0),
        (2, 2048, 32768, 16, 16384),
        role="up",
    )
    dn_col = _mk_line(
        "山影空人心",
        (TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P),
        (0, 0, 2, 0, 0),
        (2, 2048, 32768, 256, 16384),
        role="down",
    )
    res_col = scorer.explain_pair(up_col, dn_col)
    assert res_col["tier"] == "T0"
    assert DEFECT_SAME_POS_REPEAT in res_col["defects"]
    assert pytest.approx(res_col["delta_sum"], abs=1e-5) == 0.08


def test_ci_gates_4_and_5_hezhang_paths_borderline_and_antithesis() -> None:
    scorer = CoupletScorer()

    # CI Gate ④a (Path II Double-Negation Hezhang): `獨有英雄驅虎豹 / 更無豪傑怕熊羆` -> `全句合掌` (`delta >= 0.85`)
    up_duyou = _mk_line(
        "獨有英雄驅虎豹",
        (TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z),
        (4, 2, 0, 0, 2, 0, 0),
        (0, 32768, 256, 256, 32768, 16, 16),
        role="up",
        neg=False,
        spans=((0, 2), (2, 4), (4, 5), (5, 7)),
    )
    dn_gengwu = _mk_line(
        "更無豪傑怕熊羆",
        (TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P),
        (4, 2, 0, 0, 2, 0, 0),
        (0, 32768, 256, 256, 16384, 16, 16),
        role="down",
        neg=True,
        spans=((0, 2), (2, 4), (4, 5), (5, 7)),
    )
    res_hz2 = scorer.explain_pair(up_duyou, dn_gengwu)
    assert DEFECT_FULL_HEZHANG in res_hz2["defects"]
    assert res_hz2["delta_sum"] >= 0.85
    assert STYLE_FANDUI not in res_hz2["styles"]
    assert res_hz2["bonus_anti"] == 0.0

    # CI Gate ④a (Path I Lexical Replacement Hezhang): `孤舟獨宿寒江夜 / 單船孤眠冷浦宵` (>=2/3 `=` spans)
    up_hz1 = _mk_line(
        "孤舟獨眠寒江夜",
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z),
        (3, 0, 4, 2, 3, 0, 0),
        (32768, 64, 0, 32768, 32768, 2, 4),
        role="up",
    )
    dn_hz1 = _mk_line(
        "單船孤睡冷浦宵",
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P),
        (3, 0, 4, 2, 3, 0, 0),
        (32768, 64, 0, 32768, 32768, 2, 4),
        role="down",
    )
    res_hz1 = scorer.explain_pair(up_hz1, dn_hz1)
    assert DEFECT_FULL_HEZHANG in res_hz1["defects"]
    assert res_hz1["delta_sum"] >= 0.85

    # CI Gate ④b (`蟬噪林逾靜 / 鳥鳴山更幽`): `疑似合掌` ONLY (`delta <= 0.03`, NEVER sunk!)
    up_chan = _mk_line(
        "蟬噪林逾靜",
        (TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z),
        (0, 2, 0, 4, 3),
        (SEM_BIT_FAUNA, SEM_BIT_ACTION_STATE, SEM_BIT_FLORA | SEM_BIT_GEOGRAPHY, 0, SEM_BIT_ACTION_STATE),
        role="up",
    )
    dn_niao = _mk_line(
        "鳥鳴山更幽",
        (TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P),
        (0, 2, 0, 4, 3),
        (SEM_BIT_FAUNA, SEM_BIT_ACTION_STATE, SEM_BIT_GEOGRAPHY, 0, SEM_BIT_ACTION_STATE),
        role="down",
    )
    res_suspect = scorer.explain_pair(up_chan, dn_niao, rerank_out={"s_syn": 0.94, "s_sem": 0.91, "p_hezhang": 0.56})
    assert DEFECT_SUSPECT_HEZHANG in res_suspect["defects"]
    assert DEFECT_FULL_HEZHANG not in res_suspect["defects"]
    assert res_suspect["delta_sum"] <= 0.03
    assert res_suspect["total_score"] > 0.75

    # CI Gate ⑤ (`身無彩鳳雙飛翼 / 心有靈犀一點通`, and canonical `綵`): `反对` + `bonus_anti > 0`, zero Hezhang!
    for up_txt in ("身無彩鳳雙飛翼", "身無綵鳳雙飛翼"):
        up_anti = _mk_line(
            up_txt,
            (TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z),
            (0, 2, 3, 0, 5, 2, 0),
            (SEM_BIT_HUMAN_BODY, SEM_BIT_ACTION_STATE, SEM_BIT_COLOR_LIGHT, SEM_BIT_FAUNA, SEM_BIT_NUMBER_MEAS, SEM_BIT_ACTION_STATE, SEM_BIT_FAUNA),
            role="up",
            neg=True,
        )
        dn_anti = _mk_line(
            "心有靈犀一點通",
            (TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P),
            (0, 2, 3, 0, 5, 0, 2),
            (SEM_BIT_HUMAN_BODY | SEM_BIT_EMOTION_SENSE, SEM_BIT_ACTION_STATE, SEM_BIT_EMOTION_SENSE, SEM_BIT_FAUNA, SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS, SEM_BIT_ACTION_STATE),
            role="down",
            neg=False,
        )
        res_anti = scorer.explain_pair(up_anti, dn_anti)
        assert STYLE_FANDUI in res_anti["styles"]
        assert res_anti["bonus_anti"] > 0.0
        assert DEFECT_FULL_HEZHANG not in res_anti["defects"]
        assert DEFECT_SUSPECT_HEZHANG not in res_anti["defects"]
        assert res_anti["char_grid"][1]["relation_tag"] == "↔"


def test_appendix_a_borrow_and_wuqing_anchors() -> None:
    scorer = CoupletScorer()

    # Borrow anchor: `酒債尋常行處有 / 人生七十古來稀` (`尋常` measure borrow vs `七十`, `借对`, NO Pianku!)
    up_borrow = _mk_line(
        "酒債尋常行處有",
        (TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z),
        (0, 0, 3, 3, 2, 0, 2),
        (SEM_BIT_FOOD_GEM, 512, SEM_BIT_ACTION_STATE, SEM_BIT_ACTION_STATE, SEM_BIT_ACTION_STATE, 4096, SEM_BIT_ACTION_STATE),
        role="up",
    )
    dn_borrow = _mk_line(
        "人生七十古來稀",
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P),
        (0, 0, 5, 5, 0, 2, 3),
        (SEM_BIT_HUMAN_BODY, SEM_BIT_ACTION_STATE, SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS, SEM_BIT_SEASON_TIME, SEM_BIT_ACTION_STATE, SEM_BIT_ACTION_STATE),
        role="down",
    )
    res_b = scorer.explain_pair(up_borrow, dn_borrow)
    assert STYLE_JIEDUI in res_b["styles"]
    assert "偏枯" not in res_b["defects"]
    assert res_b["char_grid"][2]["sem_match"] is True
    assert res_b["char_grid"][3]["sem_match"] is True

    # Wuqing-dui anchor: `三星白蘭地 / 五月黃梅天`
    up_wq = _mk_line(
        "三星白蘭地",
        (TONE_BIT_P, TONE_BIT_P, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_Z),
        (5, 0, 3, 0, 0),
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_ASTRONOMY, SEM_BIT_COLOR_LIGHT, SEM_BIT_FLORA, SEM_BIT_GEOGRAPHY),
        role="up",
        spans=((0, 2), (2, 5)),
    )
    dn_wq = _mk_line(
        "五月黃梅天",
        (TONE_BIT_Z, TONE_BIT_Z, TONE_BIT_P, TONE_BIT_P, TONE_BIT_P),
        (5, 0, 3, 0, 0),
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_ASTRONOMY | SEM_BIT_SEASON_TIME, SEM_BIT_COLOR_LIGHT, SEM_BIT_FLORA, SEM_BIT_ASTRONOMY | SEM_BIT_GEOGRAPHY),
        role="down",
        spans=((0, 2), (2, 4), (4, 5)),
    )
    res_wq = scorer.explain_pair(up_wq, dn_wq, ccpoem_cos=0.08)
    assert STYLE_WUQING in res_wq["styles"]
    assert res_wq["delta_sum"] == 0.0
    assert res_wq["defects"] == []

    # Verify all char_grid relation_tags belong strictly to canonical set
    for cell in res_wq["char_grid"]:
        assert cell["relation_tag"] in RELATION_TAGS


def test_bounded_positive_formula_and_hezhang_sinking_in_score_candidates() -> None:
    # Extreme slider stress: w_d = 2.0, delta_sum = 1.5 -> strictly positive via max(0.05, ...)
    val = compute_bounded_score(
        s_syn=0.8,
        s_sem=0.8,
        topo_bonus=0.0,
        tier_gamma=0.65,
        delta_sum=1.5,
        bonus_anti=0.0,
        alpha=1.0,
        w_t=2.0,
        w_d=2.0,
        w_b=0.08,
    )
    assert val > 0.0
    assert pytest.approx(val, rel=1e-5) == 0.8 * (0.65**2) * 0.05

    scorer = CoupletScorer()
    q_up = _mk_line(
        "天馬來出月支窟",
        (1, 2, 1, 2, 2, 1, 2),
        (0, 0, 2, 2, 1, 1, 0),
        (SEM_BIT_ASTRONOMY, SEM_BIT_FAUNA, SEM_BIT_ACTION_STATE, SEM_BIT_ACTION_STATE, SEM_BIT_GEOGRAPHY, SEM_BIT_GEOGRAPHY, SEM_BIT_GEOGRAPHY),
        role="up",
        poem_id=100,
    )
    c_good = _mk_line(
        "春風飲餞灞陵原",
        (1, 1, 2, 2, 2, 1, 1),
        (0, 0, 2, 2, 1, 1, 0),
        (SEM_BIT_SEASON_TIME | SEM_BIT_ASTRONOMY, SEM_BIT_ASTRONOMY | SEM_BIT_FAUNA, SEM_BIT_ACTION_STATE, SEM_BIT_ACTION_STATE, SEM_BIT_GEOGRAPHY, SEM_BIT_GEOGRAPHY, SEM_BIT_GEOGRAPHY),
        role="down",
        line_id=201,
        poem_id=200,
    )
    c_hz = _mk_line(
        "更無豪傑怕熊羆",
        (2, 1, 1, 2, 2, 1, 1),
        (4, 2, 0, 0, 2, 0, 0),
        (0, 32768, 256, 256, 16384, 16, 16),
        role="down",
        neg=True,
        line_id=202,
        poem_id=300,
    )
    # Query `獨有英雄驅虎豹` vs `[c_hz, c_good]` -> `c_hz` MUST sink to last!
    q_duyou = _mk_line(
        "獨有英雄驅虎豹",
        (2, 2, 1, 1, 1, 2, 2),
        (4, 2, 0, 0, 2, 0, 0),
        (0, 32768, 256, 256, 32768, 16, 16),
        role="up",
        neg=False,
        poem_id=99,
    )
    ranked = scorer.score_candidates(q_duyou, [c_hz, c_good])
    assert ranked[0]["line_id"] == 201
    assert ranked[-1]["line_id"] == 202
    assert DEFECT_FULL_HEZHANG in ranked[-1]["defects"]


def test_optuna_constrained_pairwise_calibration(tmp_path: Path) -> None:
    assertions = build_synthetic_multi_dim_assertions(n_total=600, seed=7)
    out_file = tmp_path / "weights_cal.json"
    cal = calibrate_weights(assertions, n_trials=35, seed=7, output_path=out_file)

    assert out_file.is_file()
    saved = json.loads(out_file.read_text("utf-8"))
    assert saved["calibrated"] is True
    stats = evaluate_concordance(assertions, saved)
    assert stats["hezhang_violation_rate"] < 0.01
    assert stats["antithesis_violation_rate"] < 0.05
    assert stats["weighted_concordance"] > 0.92
    assert 1.0 == cal["gamma_T0"] > cal["gamma_T1"] > cal["gamma_T2"] > cal["gamma_T3"] >= 0.55

    # Verify failure branch when hard_anchor_check rejects all candidates -> raises RuntimeError (never swallowed)
    with pytest.raises(RuntimeError, match="failed to find any feasible weight vector"):
        calibrate_weights(assertions[:20], hard_anchor_check=lambda _p: False, n_trials=5)


def test_offline_feedback_tuner_pipeline(tmp_path: Path) -> None:
    from cento.constants import MODELS_DIR
    from cento.scoring.feedback_tuner import run_feedback_tuning
    from cento.server.feedback import FeedbackStore

    if not (MODELS_DIR / "upos_int8.onnx").is_file():
        pytest.skip("upos_int8.onnx not yet built")

    fb_db = tmp_path / "feedback.sqlite"
    hn_out = tmp_path / "hard_negatives.json"
    w_out = tmp_path / "weights_tuned.json"

    # 1) Empty feedback DB -> clean no_actionable_pairs report (never crashes or swallows)
    empty_rep = run_feedback_tuning(
        feedback_db_path=fb_db,
        hard_negatives_out=hn_out,
        n_trials=10,
    )
    assert empty_rep["status"] == "no_actionable_pairs"
    assert empty_rep["feedback_pairs"] == 0

    # 2) Record positive benchmark (`負秦況有秦有司`) > negative non-repeating (`衡陽以西大酉麓`) on `中巴之東巴東山`
    store = FeedbackStore(fb_db)
    store.record_feedback(
        query_trad="中巴之東巴東山",
        query_role="down",
        candidate_line_id=1542133,
        candidate_trad="負秦況有秦有司",
        verdict="up",
        reason="good_match",
    )
    store.record_feedback(
        query_trad="中巴之東巴東山",
        query_role="down",
        candidate_line_id=99901,
        candidate_trad="衡陽以西大酉麓",
        verdict="down",
        reason="topo_mismatch",
    )

    rep = run_feedback_tuning(
        feedback_db_path=fb_db,
        base_pairs_path=tmp_path / "nonexistent_base.json",
        output_weights_path=w_out,
        hard_negatives_out=hn_out,
        n_trials=25,
        apply_weights=True,
    )
    assert rep["status"] == "calibrated"
    assert rep["feedback_pairs"] == 1
    assert rep["feedback_concordance"] == 1.0
    assert w_out.is_file()
    assert hn_out.is_file()
    hn_data = json.loads(hn_out.read_text("utf-8"))
    assert len(hn_data) == 1
    assert hn_data[0]["positives"] == ["負秦況有秦有司"]
    assert hn_data[0]["hard_negatives"][0]["text_trad"] == "衡陽以西大酉麓"

    # 3) High-structure `char_repeat` negative critique (`不==不` local collision, NOT Full Hezhang)
    #    MUST map to `"defect_sink"` (never `<1%` `"hezhang_sink"` hard gate that crashes Optuna!)
    from cento.scoring.feedback_tuner import build_feedback_calibration_assertions

    store.record_feedback(
        query_trad="對酒當歌歌不成",
        query_role="down",
        candidate_line_id=278610,
        candidate_trad="行樂及時時已晚",
        verdict="up",
        reason="good_match",
    )
    store.record_feedback(
        query_trad="對酒當歌歌不成",
        query_role="down",
        candidate_line_id=88802,
        candidate_trad="眾船遏水水不去",
        verdict="down",
        reason="char_repeat",
    )
    built_assertions, _ = build_feedback_calibration_assertions(feedback_db_path=fb_db)
    zb_pair = next(a for a in built_assertions if a.better.intra_topo_valid and a.better.topo_scale > 1.5)
    assert zb_pair.better.topo_scale == pytest.approx(1.75)
    dj_pair = next(a for a in built_assertions if a.category == "defect_sink")
    assert dj_pair.category == "defect_sink"

    rep2 = run_feedback_tuning(
        feedback_db_path=fb_db,
        base_pairs_path=tmp_path / "nonexistent_base.json",
        output_weights_path=w_out,
        hard_negatives_out=hn_out,
        n_trials=25,
        apply_weights=True,
    )
    assert rep2["status"] == "calibrated"
    assert rep2["feedback_pairs"] == 2


def test_round1_review_poetics_dedup_and_scanner_regressions() -> None:
    """True falsification regressions for Round-1 review P1-1, P1-3, P1-4, P1-5, and P1-7."""
    import numpy as np

    from cento.constants import DEFECT_CROSS_POS_REPEAT, DEFECT_SAME_POS_REPEAT
    from cento.profile.rhyme import normalize_query_to_trad
    from cento.profile.upos import decode_upos_sequence
    from cento.recall.borrow_dict import BorrowExpansion
    from cento.recall.buckets import BUCKET_RECORD_DTYPE, BucketScanner, pack_char_sig

    # [P1-1] Single-source-of-truth orthographic normalization preserves corpus `絃/鷄/脣/岩` & shared classical chars
    for canonical_line in (
        "急管韻朱絃",
        "喔喔晨鷄鳴",
        "朱脣一點桃花殷",
        "萬壑千岩鎖翠煙",
        "斗酒十千恣歡謔",
        "采菊東籬下",
    ):
        norm_txt, _ = normalize_query_to_trad(canonical_line)
        assert norm_txt == canonical_line

    # [R2-P1-3] Mixed-script lines containing Simplified-only `发/历/复/尽` MUST convert cleanly to Traditional!
    for mixed_in, expected_trad in (
        ("朝发白帝彩雲間", "朝發白帝彩雲間"),
        ("黃鶴一去不复返", "黃鶴一去不復返"),
        ("孤帆遠影碧空尽", "孤帆遠影碧空盡"),
        ("山中無历日", "山中無歷日"),
        ("萬壑千岩锁翠煙", "萬壑千岩鎖翠煙"),
    ):
        assert normalize_query_to_trad(mixed_in)[0] == expected_trad

    # [P1-4a] Online `decode_upos_sequence` merges prepositional frame markers into `func_mask` identically to offline batch
    u_frame1 = decode_upos_sequence("浮世除詩盡強名", [0] * 7, {0: "VERB"})
    assert (u_frame1.func_mask & (1 << 2)) != 0  # `除` @ pos 2 marked functional
    u_frame2 = decode_upos_sequence("高人以飲為忙事", [0] * 7, {0: "VERB"})
    assert (u_frame2.func_mask & (1 << 2)) != 0 and (u_frame2.func_mask & (1 << 4)) != 0
    u_frame3 = decode_upos_sequence("一水護田將綠繞", [0] * 7, {0: "VERB"})
    assert (u_frame3.func_mask & (1 << 4)) != 0  # `將` @ pos 4 marked functional

    scorer = CoupletScorer()

    # [P1-3a] Non-exempt `不 == 不` collision NEVER receives `relation_tag == "虚字"` or `sem_match == True`
    up_bu = {
        "text_trad": "黃鶴一去不復返",
        "tone_bits": (1, 2, 2, 2, 2, 2, 2),
        "coarse_upos": (0, 0, 5, 2, 4, 4, 2),
        "sem_masks": (16, 16, 1024, 32768, 0, 32768, 32768),
        "func_mask": 1 << 4,
        "has_neg_polarity": True,
    }
    dn_bu = {
        "text_trad": "白雲千載不悠悠",
        "tone_bits": (2, 1, 1, 2, 2, 1, 1),
        "coarse_upos": (3, 0, 5, 0, 4, 3, 3),
        "sem_masks": (2048, 1, 1024, 4, 0, 16384, 16384),
        "func_mask": 1 << 4,
        "has_neg_polarity": True,
    }
    exp_bu = scorer.explain_pair(up_bu, dn_bu)
    assert DEFECT_SAME_POS_REPEAT in exp_bu["defects"]
    assert exp_bu["char_grid"][4]["relation_tag"] == ""
    assert exp_bu["char_grid"][4]["sem_match"] is False

    # [P1-3b] `strict_2221_isomorphic` MUST NOT bypass `0.86 ** non_exempt_same` deflation when `不 == 不` collides
    up_2221 = {
        "text_trad": "春風不度玉門關",
        "tone_bits": (1, 1, 2, 2, 2, 1, 2),
        "coarse_upos": (0, 0, 4, 2, 1, 1, 0),
        "sem_masks": (4, 1, 0, 32768, 2, 2, 2),
        "func_mask": 1 << 2,
    }
    dn_2221 = {
        "text_trad": "秋月不照灞陵原",
        "tone_bits": (1, 2, 2, 2, 2, 1, 1),
        "coarse_upos": (0, 0, 4, 2, 1, 1, 0),
        "sem_masks": (4, 1, 0, 32768, 2, 2, 2),
        "func_mask": 1 << 2,
    }
    exp_2221 = scorer.explain_pair(up_2221, dn_2221, rerank_out={"s_syn": 0.90, "s_sem": 0.90})
    assert DEFECT_SAME_POS_REPEAT in exp_2221["defects"]
    assert exp_2221["s_syn"] < 0.85  # deflated from 0.90 rather than boosted to 0.96!

    # [P1-4b] Chiasmic loop exemption only exempts swapped loop slots, catching cross-repeats in remaining chars!
    chiasm_clean = scorer.explain_pair(
        {"text_trad": "年年歲歲花相似", "tone_bits": (1, 1, 2, 2, 1, 1, 2), "coarse_upos": (0, 0, 0, 0, 0, 4, 2), "sem_masks": (4, 4, 4, 4, 8, 0, 32768)},
        {"text_trad": "歲歲年年人不同", "tone_bits": (2, 2, 1, 1, 1, 2, 1), "coarse_upos": (0, 0, 0, 0, 0, 4, 3), "sem_masks": (4, 4, 4, 4, 256, 0, 32768)},
    )
    assert DEFECT_CROSS_POS_REPEAT not in chiasm_clean["defects"]

    chiasm_tail_dup = scorer.explain_pair(
        {"text_trad": "年年歲歲花相似", "tone_bits": (1, 1, 2, 2, 1, 1, 2), "coarse_upos": (0, 0, 0, 0, 0, 4, 2), "sem_masks": (4, 4, 4, 4, 8, 0, 32768)},
        {"text_trad": "歲歲年年似花人", "tone_bits": (2, 2, 1, 1, 2, 1, 1), "coarse_upos": (0, 0, 0, 0, 2, 0, 0), "sem_masks": (4, 4, 4, 4, 32768, 8, 256)},
    )
    assert DEFECT_CROSS_POS_REPEAT in chiasm_tail_dup["defects"]
    assert any("花" in d and "似" in d for d in chiasm_tail_dup["diagnostics"])

    # [P1-5] Identical verse text in cross-poem anthology NEVER swallows `Channel O` `is_origin_couplet` partner
    q_stub = {
        "line_id": 100,
        "poem_id": -1,
        "norm_text": "急管韻朱絃",
        "inferred_role": "down",
        "tone_bits": (2, 2, 2, 1, 1),
        "coarse_upos": (3, 0, 2, 3, 0),
        "sem_masks": (32768, 64, 16384, 2048, 64),
    }
    dup_cross = {
        "line_id": 10,
        "poem_id": 5,
        "text_trad": "清歌凝白雪",
        "tone_bits": (1, 1, 1, 2, 2),
        "coarse_upos": (3, 0, 2, 3, 0),
        "sem_masks": (2048, 512, 32768, 2048, 1),
        "is_same_poem": False,
        "is_origin_couplet": False,
    }
    dup_same_non_orig = {**dup_cross, "line_id": 50, "poem_id": 99, "is_same_poem": True, "is_origin_couplet": False}
    mid_other = {**dup_cross, "line_id": 60, "poem_id": 77, "text_trad": "幽鳥語晴煙", "is_same_poem": False}
    orig_partner = {**dup_cross, "line_id": 200, "poem_id": 99, "is_same_poem": True, "is_origin_couplet": True}
    ranked_dedup = scorer.score_candidates(
        q_stub,
        [dup_cross, dup_same_non_orig, mid_other, orig_partner],
        rerank_outputs=[
            {"s_syn": 0.92, "s_sem": 0.90},
            {"s_syn": 0.96, "s_sem": 0.95},
            {"s_syn": 0.90, "s_sem": 0.88},
            {"s_syn": 0.78, "s_sem": 0.76},
        ],
        top_k=10,
    )
    survived_lids = {r["line_id"] for r in ranked_dedup}
    assert 10 in survived_lids  # cross-poem partition survives
    assert 200 in survived_lids  # Channel O origin partner survives over line_id=50!
    # [R2-P1-2] In-place replacement of lower-scoring origin partner MUST re-sort monotonically!
    non_hz_scores = [r["total_score"] for r in ranked_dedup]
    assert non_hz_scores == sorted(non_hz_scores, reverse=True)

    # [P1-7] `BucketScanner` O(K log N) binary search exclusion + Channel B strict_topo/exclusion mask + hashed q_topo>=162
    n_rows = 4200
    recs = np.zeros(n_rows, dtype=BUCKET_RECORD_DTYPE)
    recs["line_id"] = np.arange(1000, 1000 + n_rows, dtype=np.int32)
    recs["poem_id"] = np.arange(n_rows, dtype=np.int32)
    base_sig = [pack_char_sig(2 if i == 6 else 1, 0, 0) for i in range(7)]
    recs["char_sig"] = np.tile(np.array(base_sig, dtype=np.uint8), (n_rows, 1))
    recs["sem_masks"] = np.tile(np.array([1, 1, 2, 2, 4, 4, 8], dtype=np.uint16), (n_rows, 1))
    recs["intra_topo_id"] = 0
    # Inject only 3 topology-matching lines (bpos 50, 1500, 3800), of which bpos 1500 (line_id=2500) will be user-excluded
    recs["intra_topo_id"][50] = 16
    recs["intra_topo_id"][1500] = 16
    recs["intra_topo_id"][3800] = 16
    # Give bpos 900 (non-topo) and bpos 1500 (excluded) a huge borrow semantic hit on bit 1024 to test Channel B resurrection!
    recs["sem_masks"][900, 0] = 1024
    recs["sem_masks"][1500, 0] = 1024
    recs["sem_masks"][3800, 0] = 1024

    scanner = BucketScanner("7_Z", recs, num_workers=2)
    try:
        borrow_exp = BorrowExpansion(
            positions=(0,),
            alt_upos={0: 5},
            alt_sem_masks={0: 1024},
            reason="test_borrow",
        )
        for q_topo_test in (16, 200):  # 16 = standard table ID; 200 = hashed 3-group ID (>= 162)
            (ia, sa), (ib, sb) = scanner.scan_dual_transform(
                tone_bits=(2, 2, 1, 1, 2, 2, 1),
                coarse_upos=(0, 0, 0, 0, 0, 0, 0),
                sem_masks=(1, 1, 2, 2, 4, 4, 8),
                func_mask=0,
                rhythm_id=7,
                intra_topo_id=q_topo_test,
                inferred_role="down",
                top_k_a=20,
                borrows=[borrow_exp],
                top_k_b=20,
                feedback_spec={"strict_topo": True, "exclude_line_ids": {2500}},
            )
            recalled_bpos = set(ia.tolist()) | set(ib.tolist())
            assert recalled_bpos == {50, 3800}, f"q_topo={q_topo_test} leaked masked rows: {recalled_bpos}"
            assert all(x > 0 for x in sa.tolist()) and all(x > 0 for x in sb.tolist())
    finally:
        scanner.close()


def test_real_line_profiler_appendix_a_wuqing_and_flow_regressions() -> None:
    """Integration regression test with the real ONNX `LineProfiler` (verifying #30 & #31 fixes)."""
    from cento.constants import MODELS_DIR

    if not (MODELS_DIR / "upos_int8.onnx").is_file():
        pytest.skip("upos_int8.onnx not yet built")

    from cento.profile.profiler import LineProfiler

    prof = LineProfiler()
    scorer = CoupletScorer()

    # 1. Regression #30: `三星白蘭地 / 五月黃梅天` with REAL LineProfiler (even when `白/蘭` dynamically tagged PROPN Geo!)
    res_wq_none = scorer.explain_pair(prof.profile_line("三星白蘭地"), prof.profile_line("五月黃梅天"))
    assert res_wq_none["styles"] == [STYLE_WUQING]
    assert STYLE_FANDUI not in res_wq_none["styles"]
    assert res_wq_none["bonus_anti"] == 0.0
    assert res_wq_none["delta_sum"] == 0.0
    assert res_wq_none["defects"] == []
    assert [c["relation_tag"] for c in res_wq_none["char_grid"]] == ["#", "#", "#", "#", "↔"]
    assert all(c["sem_match"] is True for c in res_wq_none["char_grid"])

    # 2. Regression #31: `即從巴峽穿巫峽 / 便下襄陽向洛陽` called WITHOUT `ccpoem_cos` (default None)
    # MUST NOT false-trigger `无情对` despite differing word_spans!
    res_flow = scorer.explain_pair(prof.profile_line("即從巴峽穿巫峽"), prof.profile_line("便下襄陽向洛陽"))
    assert STYLE_WUQING not in res_flow["styles"]
    assert STYLE_LIUSHUI in res_flow["styles"]
    assert res_flow["topo_bonus"] > 0.0
    assert res_flow["defects"] == []

    # 3. Real LineProfiler verification on CI Gates ④ & ⑤ & Borrow
    res_hz2 = scorer.explain_pair(prof.profile_line("獨有英雄驅虎豹"), prof.profile_line("更無豪傑怕熊羆"))
    assert DEFECT_FULL_HEZHANG in res_hz2["defects"]

    res_susp = scorer.explain_pair(prof.profile_line("蟬噪林逾靜"), prof.profile_line("鳥鳴山更幽"))
    assert DEFECT_SUSPECT_HEZHANG in res_susp["defects"]
    assert DEFECT_FULL_HEZHANG not in res_susp["defects"]

    res_anti = scorer.explain_pair(prof.profile_line("身無彩鳳雙飛翼"), prof.profile_line("心有靈犀一點通"))
    assert STYLE_FANDUI in res_anti["styles"] and res_anti["bonus_anti"] > 0.0
    assert not res_anti["defects"]

    res_bor = scorer.explain_pair(prof.profile_line("酒債尋常行處有"), prof.profile_line("人生七十古來稀"))
    assert STYLE_JIEDUI in res_bor["styles"] and "偏枯" not in res_bor["defects"]


def test_live_full_corpus_calibrated_ci_gates_and_dedup() -> None:
    """End-to-end Stage S6 gate test on the live 2.58M-line corpus + ONNX reranker + calibrated `weights.json`."""
    import sqlite3
    from cento.constants import BUCKETS_DIR, CORPUS_DB_PATH, MODELS_DIR

    if not (
        CORPUS_DB_PATH.is_file()
        and (MODELS_DIR / "upos_int8.onnx").is_file()
        and (MODELS_DIR / "reranker_int8.onnx").is_file()
        and all((BUCKETS_DIR / f"{b}_records.npy").is_file() for b in ("5_P", "5_Z", "7_P", "7_Z"))
    ):
        pytest.skip("Full Stage S1-S5 artifacts not mounted")

    from cento.profile.profiler import LineProfiler
    from cento.recall.retriever import TriChannelRetriever
    from cento.rerank.infer import OnnxReranker

    w = load_weights(WEIGHTS_JSON_PATH)
    assert w.get("calibrated") is True
    meta = w.get("calibration_meta", {})
    assert meta.get("hezhang_violation_rate", 1.0) < 0.01
    assert meta.get("antithesis_violation_rate", 1.0) < 0.05

    prof = LineProfiler()
    ret = TriChannelRetriever(BUCKETS_DIR)
    rr = OnnxReranker(MODELS_DIR / "reranker_int8.onnx")
    scorer = CoupletScorer()
    conn = sqlite3.connect(f"file:{CORPUS_DB_PATH}?mode=ro", uri=True)

    try:
        # CI Gate ① (Traditional & Simplified): `"天馬來出月支窟" -> "春風飲餞灞陵原"` MUST be in cross-poem Top-10, T3, 0 defects!
        q_pids = {
            int(r[0])
            for r in conn.execute("SELECT poem_id FROM lines WHERE norm_text = ?", ("天馬來出月支窟",)).fetchall()
        }
        for q_text in ("天馬來出月支窟", "天马来出月支窟"):
            q_p = prof.profile_line(q_text)
            batch = ret.retrieve(q_p)
            cands = batch.candidates
            lids = [c.line_id for c in cands]
            rows = conn.execute(
                f"SELECT line_id, poem_id, norm_text FROM lines WHERE line_id IN ({','.join('?' * len(lids))})",
                lids,
            ).fetchall()
            row_map = {int(r[0]): (int(r[1]), str(r[2])) for r in rows}
            for c in cands:
                c.poem_id, c.norm_text = row_map[c.line_id]
                c.text_trad = c.norm_text

            outs = rr.score_pairs(q_p, cands, ccpoem_cos=[c.ccpoem_cos for c in cands])
            ranked = scorer.score_candidates(q_p, cands, rerank_outputs=outs, top_k=100)
            cross = [r for r in ranked if r["poem_id"] not in q_pids and not r["is_same_poem"]]

            # No duplicate verse texts in cross-poem results (#47a)
            cross_texts = [r["text_trad"] for r in cross]
            assert len(cross_texts) == len(set(cross_texts))

            top10 = cross[:10]
            hit = next((r for r in top10 if r["text_trad"] == "春風飲餞灞陵原"), None)
            assert hit is not None, f"{q_text} missed 春風飲餞灞陵原 in Top-10: {[r['text_trad'] for r in top10]}"
            assert hit["tier"] == "T3"
            assert hit["defects"] == []
            assert STYLE_GONGDUI in hit["styles"]

        # CI Gate ②: `"中巴之東巴東山"` recalls & preserves valid double-loop intra-line topology hits with positive bonus
        q_zb = prof.profile_line("中巴之東巴東山")
        b_zb = ret.retrieve(q_zb)
        c_zb = b_zb.candidates
        lids_zb = [c.line_id for c in c_zb]
        rows_zb = conn.execute(
            f"SELECT line_id, poem_id, norm_text FROM lines WHERE line_id IN ({','.join('?' * len(lids_zb))})",
            lids_zb,
        ).fetchall()
        map_zb = {int(r[0]): (int(r[1]), str(r[2])) for r in rows_zb}
        for c in c_zb:
            c.poem_id, c.norm_text = map_zb[c.line_id]
            c.text_trad = c.norm_text
        outs_zb = rr.score_pairs(q_zb, c_zb, ccpoem_cos=[c.ccpoem_cos for c in c_zb])
        ranked_zb = scorer.score_candidates(q_zb, c_zb, rerank_outputs=outs_zb, top_k=100)
        valid_topo = [r for r in ranked_zb if r["intra_topo_valid"] and not r["defects"]]
        assert len(valid_topo) >= 1
        assert all(r["topo_bonus"] > 0.0 for r in valid_topo)
    finally:
        conn.close()
        ret.close()


def test_issue5_poetic_gates_topo_particle_gongdui_fandui_and_score_cap() -> None:
    """Comprehensive Issue #5 regression suite for defects, strict Gongdui, particle tails, and <=1.0 score cap."""
    from cento.constants import (
        DEFECT_PIANKU,
        DEFECT_TOPO_MISMATCH,
        SEM_BIT_ARCHITECTURE,
        SEM_BIT_DIRECTION_LOC,
        SEM_BIT_LIT_OFFICE,
        STYLE_KUANDUI,
    )
    from cento.scoring.scorer import _adapt_line, compute_rule_structural_scores
    from cento.server.schemas import compute_composite_score

    scorer = CoupletScorer()

    # 1. Score cap `<= 1.0` (`100.0 pts`) parity across `compute_bounded_score` and `compute_composite_score`
    capped_a = compute_bounded_score(
        s_syn=1.0,
        s_sem=1.0,
        topo_bonus=0.14,
        tier_gamma=1.0,
        delta_sum=0.0,
        bonus_anti=1.0,
    )
    capped_b = compute_composite_score(1.0, 1.0, 0.14, 1.0, 0.0, 1.0)
    assert capped_a == 1.0
    assert capped_b == 1.0

    # 2. Bidirectional `未应重字` on single non-adjacent repeat (`花明月暗籠輕霧 / 烟淡烟濃遠近秋`) in BOTH search & explain
    up_hua = _mk_line(
        "花明月暗籠輕霧",
        (1, 1, 2, 2, 1, 1, 2),
        (0, 3, 0, 3, 2, 3, 0),
        (SEM_BIT_FLORA, SEM_BIT_COLOR_LIGHT, SEM_BIT_ASTRONOMY, SEM_BIT_COLOR_LIGHT, 32768, 32768, SEM_BIT_ASTRONOMY),
        role="up",
    )
    dn_yan = _mk_line(
        "烟淡烟濃遠近秋",
        (1, 2, 1, 1, 2, 2, 1),
        (0, 3, 0, 3, 3, 3, 0),
        (SEM_BIT_ASTRONOMY, SEM_BIT_COLOR_LIGHT, SEM_BIT_ASTRONOMY, SEM_BIT_COLOR_LIGHT, 4096, 4096, SEM_BIT_SEASON_TIME),
        role="down",
        line_id=428101,
        poem_id=46045,
    )
    rr_stub = {"s_syn": 0.97, "s_sem": 0.95}
    exp_yan = scorer.explain_pair(up_hua, dn_yan, rerank_out=rr_stub)
    sc_from_up = scorer.score_candidates(up_hua, [dn_yan], rerank_outputs=[rr_stub])[0]
    sc_from_dn = scorer.score_candidates(dn_yan, [up_hua], rerank_outputs=[rr_stub])[0]
    for out in (exp_yan, sc_from_up, sc_from_dn):
        assert DEFECT_TOPO_MISMATCH in out["defects"]
        assert STYLE_GONGDUI not in out["styles"]
        assert out["delta_sum"] >= 0.16
    assert pytest.approx(exp_yan["total_score"], abs=1e-6) == sc_from_up["total_score"]
    assert pytest.approx(exp_yan["total_score"], abs=1e-6) == sc_from_dn["total_score"]

    # Particle-only repetition (`之...之...`) MUST NOT trigger false `未应重字`
    up_zhi = _mk_line("春風吹之秋月之", (1, 1, 1, 1, 1, 2, 2), (0, 0, 2, 10, 0, 0, 10), (4, 1, 32768, 0, 4, 1, 0), role="up")
    dn_no_zhi = _mk_line("白雲歸去青山高", (2, 1, 1, 2, 1, 1, 1), (3, 0, 2, 2, 3, 0, 3), (2048, 1, 32768, 32768, 2048, 2, 32768), role="down")
    assert DEFECT_TOPO_MISMATCH not in scorer.explain_pair(up_zhi, dn_no_zhi)["defects"]

    # 3. Sentence-final modal particle conservation (`流水落花春去也`)
    up_liushui = _mk_line(
        "流水落花春去也",
        (1, 2, 2, 1, 1, 2, 2),
        (3, 0, 3, 0, 0, 2, 10),
        (32768, SEM_BIT_GEOGRAPHY, 32768, SEM_BIT_FLORA, SEM_BIT_SEASON_TIME, 32768, 0),
        role="up",
        func_mask=1 << 6,
    )
    dn_shuang = _mk_line(
        "新秋過雨月如霜",
        (1, 1, 2, 2, 2, 1, 1),
        (3, 0, 2, 0, 0, 2, 0),
        (32768, SEM_BIT_SEASON_TIME, 32768, SEM_BIT_ASTRONOMY, SEM_BIT_ASTRONOMY, 32768, SEM_BIT_ASTRONOMY),
        role="down",
    )
    dn_xiaoran = _mk_line(
        "故家遺俗日蕭然",
        (2, 1, 1, 2, 2, 1, 1),
        (3, 0, 3, 0, 0, 3, 10),
        (32768, 32, 32768, 512, 1, 32768, 0),
        role="down",
        func_mask=1 << 6,
    )
    dn_youzai = _mk_line(
        "遠山高樹思悠哉",
        (2, 1, 1, 2, 2, 1, 1),
        (3, 0, 3, 0, 0, 3, 10),
        (32768, SEM_BIT_GEOGRAPHY, 32768, SEM_BIT_FLORA, SEM_BIT_EMOTION_SENSE, 32768, 0),
        role="down",
        func_mask=1 << 6,
    )
    exp_shuang = scorer.explain_pair(up_liushui, dn_shuang, rerank_out={"s_syn": 0.94, "s_sem": 0.92})
    exp_xiaoran = scorer.explain_pair(up_liushui, dn_xiaoran, rerank_out={"s_syn": 0.95, "s_sem": 0.92})
    exp_youzai = scorer.explain_pair(up_liushui, dn_youzai, rerank_out={"s_syn": 0.92, "s_sem": 0.90})
    for bad_tail_exp in (exp_shuang, exp_xiaoran):
        assert DEFECT_PIANKU in bad_tail_exp["defects"]
        assert STYLE_GONGDUI not in bad_tail_exp["styles"]
        assert bad_tail_exp["delta_sum"] >= 0.14
        assert any("句尾虚实失称" in d for d in bad_tail_exp["diagnostics"])
        assert bad_tail_exp["char_grid"][-1]["upos_match"] is False
    assert DEFECT_PIANKU not in exp_youzai["defects"]
    assert STYLE_GONGDUI in exp_youzai["styles"]
    assert exp_youzai["total_score"] > exp_shuang["total_score"] + 0.25

    # 4. Positional mismatch gating (`暮年作吏寧長策` >> `急流勇退真難事`), false `反对` block (`砌下 / 亭高`), and cross-repeat `工对` block
    dn_fushi = {
        **_mk_line(
            "浮世除詩盡強名",
            (1, 2, 1, 1, 2, 1, 1),
            (3, 0, 2, 0, 2, 3, 0),
            (32768, SEM_BIT_SEASON_TIME | SEM_BIT_LIT_OFFICE, 0, SEM_BIT_LIT_OFFICE, 32768, 32768, SEM_BIT_LIT_OFFICE),
            role="down",
            func_mask=1 << 2,
        ),
        "rhythm_id": 8,
    }
    up_munian = {
        **_mk_line(
            "暮年作吏寧長策",
            (2, 1, 2, 2, 1, 1, 2),
            (0, 0, 2, 0, 4, 3, 0),
            (SEM_BIT_SEASON_TIME, SEM_BIT_SEASON_TIME, 32768 | SEM_BIT_LIT_OFFICE, SEM_BIT_LIT_OFFICE, 32768, 32768, SEM_BIT_LIT_OFFICE),
            role="up",
        ),
        "rhythm_id": 8,
    }
    up_jiliu = {
        **_mk_line(
            "急流勇退真難事",
            (2, 1, 2, 2, 1, 1, 2),
            (4, 2, 4, 2, 4, 3, 0),
            (32768, 32768, 32768, 32768, 32768, 32768, 32768 | SEM_BIT_LIT_OFFICE),
            role="up",
        ),
        "rhythm_id": 8,
    }
    exp_munian = scorer.explain_pair(up_munian, dn_fushi, rerank_out={"s_syn": 0.90, "s_sem": 0.86})
    exp_jiliu = scorer.explain_pair(up_jiliu, dn_fushi, rerank_out={"s_syn": 0.96, "s_sem": 0.94})
    assert STYLE_GONGDUI in exp_munian["styles"]
    assert STYLE_GONGDUI not in exp_jiliu["styles"]
    assert exp_munian["total_score"] > exp_jiliu["total_score"] + 0.15

    # `砌下落梅如雪亂 / 亭高望遠破天慳`: 3 UPOS mismatches -> NO `工对` AND NO false `反对` on `下[NOUN]` vs `高[ADJ]`!
    up_qixia = _mk_line(
        "砌下落梅如雪亂",
        (2, 2, 2, 1, 1, 2, 2),
        (0, 0, 3, 0, 2, 0, 3),
        (SEM_BIT_ARCHITECTURE, SEM_BIT_DIRECTION_LOC, 32768, SEM_BIT_FLORA, 32768, SEM_BIT_ASTRONOMY, 32768),
        role="up",
    )
    dn_tinggao = _mk_line(
        "亭高望遠破天慳",
        (1, 1, 2, 2, 2, 1, 1),
        (0, 3, 2, 3, 2, 0, 3),
        (SEM_BIT_ARCHITECTURE, 32768, 32768, 4096 | 32768, 32768, SEM_BIT_ASTRONOMY, 32768),
        role="down",
    )
    exp_ting = scorer.explain_pair(up_qixia, dn_tinggao, rerank_out={"s_syn": 0.88, "s_sem": 0.82, "p_anti": 0.70})
    assert STYLE_GONGDUI not in exp_ting["styles"]
    assert STYLE_FANDUI not in exp_ting["styles"]
    assert exp_ting["bonus_anti"] == 0.0
    assert sum(1 for c in exp_ting["char_grid"] if not c["upos_match"]) == 3

    # Cross-position character repeat (`綠暗紅藏起暝煙` repeats `暗` vs `花明月暗籠輕霧`) MUST forbid `工对`
    dn_cross_rep = _mk_line(
        "綠暗紅藏起暝煙",
        (2, 2, 1, 1, 2, 2, 1),
        (0, 3, 0, 3, 2, 3, 0),
        (SEM_BIT_COLOR_LIGHT, SEM_BIT_COLOR_LIGHT, SEM_BIT_COLOR_LIGHT, 32768, 32768, SEM_BIT_COLOR_LIGHT, SEM_BIT_ASTRONOMY),
        role="down",
    )
    exp_cross = scorer.explain_pair(up_hua, dn_cross_rep, rerank_out={"s_syn": 0.98, "s_sem": 0.92})
    assert DEFECT_CROSS_POS_REPEAT in exp_cross["defects"]
    assert STYLE_GONGDUI not in exp_cross["styles"]
    assert STYLE_KUANDUI in exp_cross["styles"]

    # 5. Presence vs absence of `word_spans` NEVER creates a `compute_rule_structural_scores` gap
    with_spans = _adapt_line({**up_munian, "word_spans": ((0, 2), (2, 4), (4, 5), (5, 7))}, "up")
    without_spans = _adapt_line({k: v for k, v in up_munian.items() if k != "word_spans"}, "up")
    dn_no_spans = _adapt_line({k: v for k, v in dn_fushi.items() if k != "word_spans"}, "down")
    assert compute_rule_structural_scores(with_spans, dn_no_spans) == compute_rule_structural_scores(without_spans, dn_no_spans)


def test_v040_poetics_overhaul_all_gates() -> None:
    """Comprehensive v0.4.0 regression tests for Issue #7 & Issue #8 poetic scoring & tri-layer gates."""
    from cento.constants import (
        DEFECT_PIANKU,
        DEFECT_TOPO_MISMATCH,
        MODELS_DIR,
        STYLE_DANGJU,
        STYLE_KUANDUI,
    )

    if not (MODELS_DIR / "upos_int8.onnx").is_file():
        pytest.skip("upos_int8.onnx not yet built")

    from cento.profile.profiler import LineProfiler

    prof = LineProfiler()
    scorer = CoupletScorer()

    # 1. Du Mu tail color-state compatibility (`千里暮山重疊翠 / 一溪寒水淺深清` -> `工对` + tail `謂詞通對`)
    exp_dumu = scorer.explain_pair(
        prof.profile_line("千里暮山重疊翠"),
        prof.profile_line("一溪寒水淺深清"),
        rerank_out={"s_syn": 0.978, "s_sem": 0.960},
    )
    assert STYLE_GONGDUI in exp_dumu["styles"]
    assert STYLE_JIEDUI not in exp_dumu["styles"]
    assert exp_dumu["origin_is_parallel"] is True
    assert exp_dumu["char_grid"][6]["upos_match"] is True
    assert exp_dumu["char_grid"][6]["upos_match_level"] == "broad"
    assert exp_dumu["char_grid"][6]["upos_match_label_trad"] == "謂詞通對"

    # 2. Tightened `工对` phrase-construction & nominal-coherence gates (Issue #7 §1.3 & §3)
    exp_fengqing = scorer.explain_pair(
        prof.profile_line("風情漸老見春羞"),
        prof.profile_line("世事但知開口笑"),
        rerank_out={"s_syn": 0.981, "s_sem": 0.966},
    )
    assert STYLE_GONGDUI not in exp_fengqing["styles"]
    assert STYLE_KUANDUI in exp_fengqing["styles"]

    exp_zuixiang = scorer.explain_pair(
        prof.profile_line("醉鄉路穩宜頻到"),
        prof.profile_line("望苑朝稀足晏眠"),
        rerank_out={"s_syn": 0.962, "s_sem": 0.939},
    )
    assert STYLE_GONGDUI not in exp_zuixiang["styles"]
    assert STYLE_KUANDUI in exp_zuixiang["styles"]

    # 3. `反对` false-trigger elimination & `当句对` award (Issue #8 Bug 7(1) & Issue #7 §1)
    exp_bieyi = scorer.explain_pair(
        prof.profile_line("別易會難無可奈"),
        prof.profile_line("履堅抱節有誰如"),
        rerank_out={"s_syn": 0.959, "s_sem": 0.926, "p_anti": 0.109},
    )
    assert STYLE_FANDUI not in exp_bieyi["styles"]
    assert exp_bieyi["bonus_anti"] == 0.0
    assert STYLE_DANGJU in exp_bieyi["styles"]
    assert "當句對" in exp_bieyi["styles_trad"]

    # `談笑有鴻儒 / 往來無白丁` retains `反对` via `鴻儒/白丁` core nominal antithesis + `p_anti >= 0.80`
    exp_tanxiao = scorer.explain_pair(
        prof.profile_line("談笑有鴻儒"),
        prof.profile_line("往來無白丁"),
        rerank_out={"s_syn": 0.926, "s_sem": 0.876, "p_anti": 0.827},
    )
    assert STYLE_FANDUI in exp_tanxiao["styles"]
    assert STYLE_JIEDUI in exp_tanxiao["styles"]
    assert exp_tanxiao["bonus_anti"] > 0.0

    # `花明月暗籠輕霧 / 雲黯天低結暝陰` gets `当句对`, while `烟淡烟濃遠近秋` remains `未应重字` without `当句对`!
    exp_dangju = scorer.explain_pair(
        prof.profile_line("花明月暗籠輕霧"),
        prof.profile_line("雲黯天低結暝陰"),
        rerank_out={"s_syn": 0.978, "s_sem": 0.967},
    )
    assert STYLE_DANGJU in exp_dangju["styles"]
    assert STYLE_GONGDUI in exp_dangju["styles"]

    exp_yandan = scorer.explain_pair(
        prof.profile_line("花明月暗籠輕霧"),
        prof.profile_line("烟淡烟濃遠近秋"),
        rerank_out={"s_syn": 0.963, "s_sem": 0.938},
    )
    assert DEFECT_TOPO_MISMATCH in exp_yandan["defects"]
    assert STYLE_DANGJU not in exp_yandan["styles"]
    assert exp_yandan["origin_is_parallel"] is False
    assert exp_yandan["defect_details"][0]["badge_trad"] == "未應重字：烟（下1、3）"
    assert [i for i, c in enumerate(exp_yandan["char_grid"]) if c["repeat_conflict"]] == [0, 2]

    # 4. Register de-biasing (`繞樹藏身打雀兒`), cross-repeat anti-collapse (`撥草瞻風尋劍客`), and `欲窮千里目` recovery
    exp_quers = scorer.explain_pair(
        prof.profile_line("繞樹藏身打雀兒"),
        prof.profile_line("尋章摘句老鵰蟲"),
        rerank_out={"s_syn": 0.788, "s_sem": 0.706},
    )
    assert exp_quers["total_score"] >= 0.82

    exp_bacao = scorer.explain_pair(
        prof.profile_line("撥草瞻風尋劍客"),
        prof.profile_line("尋章摘句老鵰蟲"),
        rerank_out={"s_syn": 0.433, "s_sem": 0.333, "p_local_dup": 0.966},
    )
    assert exp_bacao["s_syn"] >= 0.88
    assert exp_bacao["total_score"] >= 0.74
    assert DEFECT_CROSS_POS_REPEAT in exp_bacao["defects"]
    assert exp_bacao["defect_details"][0]["badge_trad"] == "異位重字：尋（上5/下1）"
    assert exp_bacao["defect_details"][0]["badge_simp"] == "异位重字：寻（上5/下1）"
    assert exp_bacao["defect_details"][0]["up_positions"] == [4]
    assert exp_bacao["defect_details"][0]["down_positions"] == [0]
    assert [i for i, c in enumerate(exp_bacao["char_grid"]) if c["repeat_conflict"]] == [0, 4]

    exp_yuqiong = scorer.explain_pair(
        prof.profile_line("欲窮千里目"),
        prof.profile_line("更上一層樓"),
        rerank_out={"s_syn": 0.880, "s_sem": 0.803},
    )
    assert STYLE_LIUSHUI in exp_yuqiong["styles"]
    assert exp_yuqiong["total_score"] >= 0.85
    assert exp_yuqiong["char_grid"][0]["upos_match_label_trad"] == "虛詞通對"
    assert exp_yuqiong["char_grid"][3]["upos_match_level"] == "exact"

    # 5. Controlled MC homophone borrows (`珠→朱`, `楊→羊`), Wuqing-dui (`庭前花始放 / 閣下李先生`), and riddle rejection
    exp_majiao = scorer.explain_pair(
        prof.profile_line("馬驕珠汗落"),
        prof.profile_line("胡舞白題斜"),
        rerank_out={"s_syn": 0.770, "s_sem": 0.643},
    )
    assert STYLE_JIEDUI in exp_majiao["styles"]
    assert any(b["char_trad"] == "珠" and "朱" in b["note_trad"] for b in exp_majiao["tri_layer"]["borrow_notes"])

    exp_churen = scorer.explain_pair(
        prof.profile_line("廚人具雞黍"),
        prof.profile_line("稚子摘楊梅"),
        rerank_out={"s_syn": 0.769, "s_sem": 0.677},
    )
    assert STYLE_JIEDUI in exp_churen["styles"]
    assert any(b["char_trad"] == "楊" and "羊" in b["note_trad"] for b in exp_churen["tri_layer"]["borrow_notes"])

    exp_tingqian = scorer.explain_pair(
        prof.profile_line("庭前花始放"),
        prof.profile_line("閣下李先生"),
        rerank_out={"s_syn": 0.289, "s_sem": 0.162},
    )
    assert exp_tingqian["styles"] == [STYLE_WUQING]
    assert exp_tingqian["defects"] == []

    exp_riddle = scorer.explain_pair(
        prof.profile_line("樹已半枯休縱斧"),
        prof.profile_line("果然一點不相干"),
        rerank_out={"s_syn": 0.245, "s_sem": 0.167},
    )
    assert STYLE_WUQING not in exp_riddle["styles"]
    assert STYLE_GONGDUI not in exp_riddle["styles"]
    assert DEFECT_PIANKU in exp_riddle["defects"]

    # Non-parallel origin couplet (`黃鶴一去不復返 / 白雲千載空悠悠`)
    exp_hhl = scorer.explain_pair(
        prof.profile_line("黃鶴一去不復返"),
        prof.profile_line("白雲千載空悠悠"),
        rerank_out={"s_syn": 0.780, "s_sem": 0.704},
    )
    assert exp_hhl["origin_is_parallel"] is False
    assert DEFECT_TOPO_MISMATCH in exp_hhl["defects"]

    # Ensure zero engineering tokens leak into `tri_layer` classical copy
    for sample in (exp_dumu, exp_fengqing, exp_bieyi, exp_bacao, exp_majiao, exp_tingqian):
        tl = sample["tri_layer"]
        joined = tl["form_trad"] + tl["relation_trad"] + tl["reading_trad"]
        for forbidden in ("UPOS", "T0", "T1", "T2", "T3", "p_anti", "s_syn", "bitmask"):
            assert forbidden not in joined


def test_v050_poetics_overhaul_issue10_and_issue11_unit_gates() -> None:
    """Hard unit & LineProfiler regression gates for v0.5.0 (Issue #10 Bugs 1-5 & Issue #11 §4)."""
    from cento.constants import (
        MODELS_DIR,
        SELF_PAIR_SLOT_CROSS_0_3,
        SELF_PAIR_SLOT_CROSS_2_5,
        SELF_PAIR_SLOT_NONE,
        SEM_BIT_COLOR_LIGHT,
        SEM_BIT_EMOTION_SENSE,
        SEM_BIT_GEOGRAPHY,
        SEM_BIT_HUMAN_BODY,
        STYLE_DANGJU,
        STYLE_KUANDUI,
        WORD_STRUCTURE_LIANMIAN_SIMP,
        WORD_STRUCTURE_LIANMIAN_TRAD,
    )
    from cento.scoring.defects import detect_line_self_pair, evaluate_pair_dangju

    # 0. Slot-symmetry strictness on `evaluate_pair_dangju` (rejects cross-slot mismatch & legacy `cross_0_5`)
    sp_c25 = {"active": True, "kind": "antonym", "slot_type": SELF_PAIR_SLOT_CROSS_2_5, "positions": [2, 3, 5, 6]}
    sp_c03 = {"active": True, "kind": "antonym", "slot_type": SELF_PAIR_SLOT_CROSS_0_3, "positions": [0, 1, 3, 4]}
    sp_legacy_05 = {"active": True, "kind": "antonym", "slot_type": "cross_0_5", "positions": [0, 1, 5, 6]}
    sp_inactive = {"active": False, "kind": "antonym", "slot_type": SELF_PAIR_SLOT_CROSS_2_5, "positions": [2, 3, 5, 6]}
    assert evaluate_pair_dangju(sp_c25, sp_c25) == (True, {2, 3, 5, 6})
    assert evaluate_pair_dangju(sp_c03, sp_c03) == (True, {0, 1, 3, 4})
    assert evaluate_pair_dangju(sp_c25, sp_c03) == (False, set())
    assert evaluate_pair_dangju(sp_c25, sp_legacy_05) == (False, set())
    assert evaluate_pair_dangju(sp_legacy_05, sp_legacy_05) == (False, set())
    assert evaluate_pair_dangju(sp_c25, sp_inactive) == (False, set())

    if not (MODELS_DIR / "upos_int8.onnx").is_file():
        pytest.skip("upos_int8.onnx not yet built")

    from cento.profile.profiler import LineProfiler

    prof = LineProfiler()
    scorer = CoupletScorer()

    # 1. Bug 1: Single-source-of-truth `self_pair`, zero false `當句對`, and symmetric `當句對` affinity ranking
    q_heren = prof.profile_line("何人左手作右字")
    assert q_heren.self_pair["active"] is True
    assert q_heren.self_pair["slot_type"] == SELF_PAIR_SLOT_CROSS_2_5

    for pseudo_line in ("先師當年末後句", "六一先生入後碑", "繫肘方書識是非", "曾讀前書笑古今"):
        p_ps = prof.profile_line(pseudo_line)
        assert p_ps.self_pair["active"] is False, pseudo_line
        assert p_ps.self_pair["slot_type"] == SELF_PAIR_SLOT_NONE, pseudo_line
        sp_delegated = detect_line_self_pair(p_ps.norm_text, p_ps.coarse_upos, p_ps.sem_masks)
        assert sp_delegated["active"] is False and sp_delegated["slot_type"] == SELF_PAIR_SLOT_NONE
        exp_ps = scorer.explain_pair(q_heren, p_ps, rerank_out={"s_syn": 0.90, "s_sem": 0.85})
        assert STYLE_DANGJU not in exp_ps["styles"], pseudo_line

    exp_xizhou = scorer.explain_pair(
        q_heren,
        prof.profile_line("繫肘方書識是非"),
        rerank_out={"s_syn": 0.956, "s_sem": 0.931},
    )
    assert STYLE_DANGJU not in exp_xizhou["styles"]

    for true_dj_line, rr_stub in (
        ("無騎北將服南官", {"s_syn": 0.700, "s_sem": 0.594}),
        ("不見前賢畏後生", {"s_syn": 0.702, "s_sem": 0.606}),
        ("莫似北客歌南風", {"s_syn": 0.878, "s_sem": 0.814}),
    ):
        p_dj = prof.profile_line(true_dj_line)
        assert p_dj.self_pair["active"] is True and p_dj.self_pair["slot_type"] == SELF_PAIR_SLOT_CROSS_2_5
        exp_dj = scorer.explain_pair(q_heren, p_dj, rerank_out=rr_stub)
        assert STYLE_DANGJU in exp_dj["styles"], true_dj_line
        assert exp_dj["total_score"] > exp_xizhou["total_score"], (
            f"{true_dj_line} ({exp_dj['total_score']}) failed to beat 繫肘方書識是非 ({exp_xizhou['total_score']})"
        )

    # 2. Bug 2: Tail-3 `3-char attributive NP (舊湖海)` vs `1+2 verbal/prep lead (困路岐/葬洛陽)` gate
    q_shijun = prof.profile_line("使君家世旧湖海")
    assert list(q_shijun.segments) == ["2-2-3"]
    assert q_shijun.words[-1]["text_trad"] == "舊湖海" and q_shijun.words[-1]["structure_trad"] == "偏正"

    for vo_tail_line in ("白首儒生困路岐", "熊耳宗師葬洛陽"):
        exp_vo = scorer.explain_pair(
            q_shijun,
            prof.profile_line(vo_tail_line),
            rerank_out={"s_syn": 0.962, "s_sem": 0.952},
        )
        assert STYLE_GONGDUI not in exp_vo["styles"], vo_tail_line
        assert STYLE_KUANDUI in exp_vo["styles"], vo_tail_line
        assert exp_vo["char_grid"][4]["upos_match"] is False, vo_tail_line

    # 5-char tail-3 `[2:5]` attributive NP (`古少林`) vs `1+2` VO (`葬洛陽`) must also downgrade to `寬對`
    up_5_np = _mk_line(
        "家世舊湖海",
        (1, 2, 2, 1, 2),
        (0, 0, 3, 0, 0),
        (32, 4, 32768, 2, 2),
        role="up",
    )
    dn_5_vo = _mk_line(
        "儒生困路岐",
        (1, 1, 2, 2, 1),
        (0, 0, 2, 0, 0),
        (256, 256, 32768, 2, 2),
        role="down",
    )
    exp_5_split = scorer.explain_pair(up_5_np, dn_5_vo, rerank_out={"s_syn": 0.95, "s_sem": 0.93})
    assert STYLE_GONGDUI not in exp_5_split["styles"]
    assert exp_5_split["char_grid"][2]["upos_match"] is False

    # 3. Bug 3: `砌下落梅如雪亂` simile verb-object (`如雪 = VERB / 動賓`) & `檻前輕浪帶鷗來` `工對`
    q_qixia = prof.profile_line("砌下落梅如雪亂")
    ruxue_w = next(w for w in q_qixia.words if w["text_trad"] == "如雪")
    assert ruxue_w["upos"] == "VERB" and ruxue_w["structure_trad"] == "動賓"
    exp_jianqian = scorer.explain_pair(
        q_qixia,
        prof.profile_line("檻前輕浪帶鷗來"),
        rerank_out={"s_syn": 0.97, "s_sem": 0.94},
    )
    assert exp_jianqian["tier"] == "T0"
    assert exp_jianqian["defects"] == []
    assert all(c["upos_match_level"] == "exact" for c in exp_jianqian["char_grid"])
    assert exp_jianqian["total_score"] >= 0.90

    # 4. Bug 4: Lianmian vs `ADV+VERB` gate, removal of `borrow_hits` low-sem masking, and homophone borrow cap
    q_xiehou = prof.profile_line("邂逅孤豚笑肥牛")
    assert [q_xiehou.chars[0].upos, q_xiehou.chars[1].upos] == ["VERB", "VERB"]
    assert q_xiehou.words[0]["structure_trad"] == WORD_STRUCTURE_LIANMIAN_TRAD
    assert q_xiehou.words[0]["structure_simp"] == WORD_STRUCTURE_LIANMIAN_SIMP
    assert "天文" not in q_xiehou.chars[6].sem_classes

    exp_xingkan = scorer.explain_pair(
        q_xiehou,
        prof.profile_line("行看勁氣噓長虹"),
        rerank_out={"s_syn": 0.92, "s_sem": 0.88},
    )
    assert STYLE_GONGDUI not in exp_xingkan["styles"]
    assert STYLE_KUANDUI in exp_xingkan["styles"]

    exp_yining = scorer.explain_pair(
        q_xiehou,
        prof.profile_line("已凝重露資清氣"),
        rerank_out={"s_syn": 0.357, "s_sem": 0.269},
    )
    assert STYLE_GONGDUI not in exp_yining["styles"]
    assert exp_yining["styles"] == [STYLE_KUANDUI, STYLE_JIEDUI]
    assert exp_yining["s_sem"] < 0.45  # Model low s_sem=0.269 is NEVER masked to 0.979 by `露` borrow!

    # Cross-domain homophone borrows (`珠→朱`, `楊→羊`, `鴻→紅`) remain `寬對 + 借對` even at high model scores
    for u_hb, d_hb in (
        ("馬驕珠汗落", "胡舞白題斜"),
        ("廚人具雞黍", "稚子摘楊梅"),
        ("談笑有鴻儒", "往來無白丁"),
    ):
        exp_hb = scorer.explain_pair(
            prof.profile_line(u_hb),
            prof.profile_line(d_hb),
            rerank_out={"s_syn": 0.96, "s_sem": 0.94, "p_anti": 0.82 if u_hb == "談笑有鴻儒" else 0.05},
        )
        assert STYLE_GONGDUI not in exp_hb["styles"], (u_hb, d_hb)
        assert STYLE_KUANDUI in exp_hb["styles"] and STYLE_JIEDUI in exp_hb["styles"], (u_hb, d_hb)

    # Same-character polysemy borrow (`白首` literal color vs `青山`) with clean syntax, aligned nominal domains & high s_sem CAN win `工對`
    up_poly = _mk_line(
        "白首戀松竹",
        (2, 2, 2, 1, 2),
        (3, 0, 2, 0, 0),
        (SEM_BIT_HUMAN_BODY, SEM_BIT_HUMAN_BODY, 32768, SEM_BIT_FLORA, SEM_BIT_FLORA),
        role="up",
    )
    dn_poly = _mk_line(
        "青山多桂蘭",
        (1, 1, 1, 2, 1),
        (3, 0, 2, 0, 0),
        (SEM_BIT_COLOR_LIGHT, SEM_BIT_GEOGRAPHY, 32768, SEM_BIT_FLORA, SEM_BIT_FLORA),
        role="down",
    )
    exp_poly = scorer.explain_pair(up_poly, dn_poly, rerank_out={"s_syn": 0.95, "s_sem": 0.90})
    assert STYLE_GONGDUI in exp_poly["styles"] and STYLE_JIEDUI in exp_poly["styles"]

    # 5. Bug 5: `0x7FFF` (`SEM_BIT_EMOTION_SENSE`) & tail-2 modifier exemption (`山光悅鳥性 / 潭影空人心` + 7-char `i == 5`)
    exp_shanguang = scorer.explain_pair(
        prof.profile_line("山光悅鳥性"),
        prof.profile_line("潭影空人心"),
        rerank_out={"s_syn": 0.962, "s_sem": 0.933},
    )
    assert STYLE_GONGDUI in exp_shanguang["styles"]
    assert exp_shanguang["char_grid"][4]["sem_match"] is True
    assert exp_shanguang["char_grid"][4]["relation_tag"] == "#"

    # 7-char `2-2-1-2` tail-2 (`i == 5`) with `SEM_BIT_EMOTION_SENSE` head noun (`鳥性 / 人心`)
    up_7_emo = {
        **_mk_line(
            "松風清曉悅鳥性",
            (1, 1, 1, 2, 2, 2, 2),
            (0, 0, 3, 0, 2, 0, 0),
            (SEM_BIT_FLORA, SEM_BIT_ASTRONOMY, SEM_BIT_COLOR_LIGHT, SEM_BIT_SEASON_TIME, 32768, SEM_BIT_FAUNA, SEM_BIT_EMOTION_SENSE),
            role="up",
        ),
        "rhythm_id": 8,
    }
    dn_7_emo = {
        **_mk_line(
            "竹露寒秋空人心",
            (2, 2, 1, 1, 1, 1, 1),
            (0, 0, 3, 0, 2, 0, 0),
            (SEM_BIT_FLORA, SEM_BIT_ASTRONOMY, SEM_BIT_ACTION_STATE | SEM_BIT_SEASON_TIME, SEM_BIT_SEASON_TIME, 32768, SEM_BIT_HUMAN_BODY, SEM_BIT_EMOTION_SENSE | SEM_BIT_HUMAN_BODY),
            role="down",
        ),
        "rhythm_id": 8,
    }
    exp_7_emo = scorer.explain_pair(up_7_emo, dn_7_emo, rerank_out={"s_syn": 0.95, "s_sem": 0.91})
    assert STYLE_GONGDUI in exp_7_emo["styles"]



