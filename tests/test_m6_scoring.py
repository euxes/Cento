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


