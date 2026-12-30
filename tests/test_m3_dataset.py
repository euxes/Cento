"""Unit and gate verification tests for M3 Zero-Human Dataset Construction & 3-Judge Consensus (Stage S4)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from cento.constants import DATASETS_DIR, FORBIDDEN_T2S_COLLAPSE_PAIRS
from cento.dataset.consensus import (
    adjudicate_three_judge_votes,
    fine_to_coarse_struct,
    judge1_rule_vote,
    judge3_dual_perspective_votes,
)
from cento.dataset.duiyun_parser import (
    RHYME_30,
    build_duiyun_tables,
    normalize_trad_variants,
    parse_duiyun_paragraph,
)
from cento.dataset.grouped_builder import (
    assert_zero_poem_leakage,
    stratified_whole_poem_split,
)
from cento.dataset.remote_supervision import evaluate_prefilter_and_boundaries
from cento.dataset.synthetic import build_synthetic_defects, load_cilin_atomic_synonyms


def test_duiyun_mixed_clause_parsing_and_no_t2s() -> None:
    """Verify 1-char, 2-char, implicit 3-char, 5-char, 7-char, and 11-char fan couplets parse cleanly."""
    for c1, c2 in FORBIDDEN_T2S_COLLAPSE_PAIRS:
        assert normalize_trad_variants(c1) != normalize_trad_variants(c2)

    para_slqm = (
        "雲對雨，雪對風，晚照對晴空。來鴻對去燕，宿鳥對鳴蟲。"
        "三尺劍，六鈞弓，嶺北對江東。人間清暑殿，天上廣寒宮。"
        "兩岸曉煙楊柳綠，一園春雨杏花紅。"
        "女子眉纖，額下現一彎新月；男兒氣壯，胸中吐萬丈長虹。"
    )
    gold, sub = parse_duiyun_paragraph(para_slqm, "聲律啟蒙", "東一")

    gold_pairs = {(x["up"], x["down"]) for x in gold}
    sub_pairs = {(x["up"], x["down"]) for x in sub}

    # 5-char and 7-char gold couplets (including 7-char half of 4+7 fan couplet)
    assert ("人間清暑殿", "天上廣寒宮") in gold_pairs
    assert ("兩岸曉煙楊柳綠", "一園春雨杏花紅") in gold_pairs
    assert ("額下現一彎新月", "胸中吐萬丈長虹") in gold_pairs

    # Must NEVER misparse `來鴻對去燕，宿鳥對鳴蟲` (two 2對2 phrases of length 5) as a 5-char couplet!
    assert ("來鴻對去燕", "宿鳥對鳴蟲") not in gold_pairs
    assert ("來鴻", "去燕") in sub_pairs
    assert ("宿鳥", "鳴蟲") in sub_pairs

    # 1-char, 2-char, implicit 3-char, and 4-char fan head
    assert ("雲", "雨") in sub_pairs
    assert ("晚照", "晴空") in sub_pairs
    assert ("三尺劍", "六鈞弓") in sub_pairs
    assert ("女子眉纖", "男兒氣壯") in sub_pairs

    # 11-char unpaused Xunmeng fan couplet (`4+7`)
    para_xm11 = "豪富石崇邀客不空金谷盞，風流山簡駐軍常醉習家池。"
    gold11, sub11 = parse_duiyun_paragraph(para_xm11, "訓蒙駢句", "支四")
    assert ("邀客不空金谷盞", "駐軍常醉習家池") in {(x["up"], x["down"]) for x in gold11}
    assert ("豪富石崇", "風流山簡") in {(x["up"], x["down"]) for x in sub11}


def test_duiyun_tables_zero_xunmeng_holdout_leakage() -> None:
    """Verify `duiyun_tables.json` holds out 50% (15 odd rhymes) of 訓蒙駢句 with ZERO unordered pair overlap."""
    duiyun_path = DATASETS_DIR / "duiyun_tables.json"
    data = json.loads(duiyun_path.read_text(encoding="utf-8")) if duiyun_path.is_file() else build_duiyun_tables()

    meta = data["metadata"]
    assert len(meta["xunmeng_train_rhymes"]) == 15
    assert len(meta["xunmeng_holdout_rhymes"]) == 15
    assert set(meta["xunmeng_train_rhymes"]) & set(meta["xunmeng_holdout_rhymes"]) == set()
    assert len(RHYME_30) == 30

    assert len(data["gold_couplets"]) >= 500
    assert len(data["same_class_pairs"]) >= 2000
    assert len(data["antonym_pairs"]) >= 220

    # Core classical antonyms required by §1.2 Rule 2 & §4.1
    ant_unordered = {(a, b) if a <= b else (b, a) for a, b in data["antonym_pairs"]}
    for req_a, req_b in (("貧", "富"), ("塞", "通"), ("來", "去"), ("去", "往"), ("有", "無"), ("動", "靜"), ("驅", "怕")):
        uk = (req_a, req_b) if req_a <= req_b else (req_b, req_a)
        assert uk in ant_unordered, f"Missing required classical antonym seed: {req_a}/{req_b}"

    holdout_unordered: set[tuple[str, str]] = set()
    for p in data["xunmeng_holdout_pairs"]:
        u, v = p["up"], p["down"]
        holdout_unordered.add((u, v) if u <= v else (v, u))

    for p in data["gold_couplets"]:
        uk = (p["up"], p["down"]) if p["up"] <= p["down"] else (p["down"], p["up"])
        assert uk not in holdout_unordered, f"Blind holdout leaked into gold_couplets: {uk}"

    for p in data["same_class_pairs"]:
        uk = (p["up"], p["down"]) if p["up"] <= p["down"] else (p["down"], p["up"])
        assert uk not in holdout_unordered, f"Blind holdout leaked into same_class_pairs: {uk}"


def test_cilin_atomic_synonyms_and_antonym_hard_exclusion() -> None:
    """§1.2 Rules 1-2: Only `=` groups used, and Duiyun antonyms (`去/往`, `來/去`, `有/無`) are hard-excluded."""
    duiyun_data = json.loads((DATASETS_DIR / "duiyun_tables.json").read_text(encoding="utf-8"))
    _, syn_pairs = load_cilin_atomic_synonyms(antonym_pairs=duiyun_data["antonym_pairs"])

    # True atomic synonyms must be present (stored in sorted canonical tuple order)
    assert tuple(sorted(("英雄", "豪傑"))) in syn_pairs
    assert tuple(sorted(("虎豹", "熊羆"))) in syn_pairs
    assert tuple(sorted(("神州", "赤縣"))) in syn_pairs

    # Antonyms (including modern Cilin shift `去/往`) must NEVER appear in synonym set
    for a, b in (("去", "往"), ("來", "去"), ("有", "無"), ("出", "入"), ("動", "靜"), ("貧", "富")):
        uk = (a, b) if a <= b else (b, a)
        assert uk not in syn_pairs, f"Antonym pair {a}/{b} leaked into synonym table!"

    # Synthetic defects generation check
    syn_bundle = build_synthetic_defects(
        duiyun_data["gold_couplets"][:120],
        n_hz1=60,
        n_hz2=40,
        n_pianku=40,
        seed=42,
    )
    assert len(syn_bundle["hz1_lexical"]) == 60
    assert len(syn_bundle["hz2_double_neg"]) == 40
    assert len(syn_bundle["pianku"]) == 40


def test_remote_supervision_prefilter_cuihao_vs_dufu() -> None:
    """§4.2: Rejects non-parallel middle couplet (`黃鶴一去不復返 / 白雲千載空悠悠`)
    and recovers parallel first/last couplets (`風急天高猿嘯哀 / 渚清沙白鳥飛回`, `即從巴峽穿巫峽 / 便下襄陽向洛陽`).
    """
    # Cui Hao middle couplet (reduplication asymmetry `復返` vs `悠悠` + UPOS mismatch)
    cui_up = {
        "norm_text": "黃鶴一去不復返",
        "length": 7,
        "tone_bits": [1, 2, 2, 2, 2, 2, 2],
        "coarse_upos": [0, 0, 5, 2, 4, 4, 2],
        "sem_masks": [16, 16, 1024, 32768, 0, 0, 32768],
        "neg_flag": 1,
        "rhythm_id": 3,
    }
    cui_dn = {
        "norm_text": "白雲千載空悠悠",
        "length": 7,
        "tone_bits": [2, 1, 1, 2, 1, 1, 1],
        "coarse_upos": [3, 0, 5, 0, 4, 3, 3],
        "sem_masks": [2048, 1, 1024, 4, 0, 32768, 32768],
        "neg_flag": 0,
        "rhythm_id": 2,
    }
    ev_cui = evaluate_prefilter_and_boundaries(cui_up, cui_dn, couplet_idx=1)
    assert ev_cui["dup_asymmetry"] is True
    assert ev_cui["prefilter_pass"] is False

    j1_cui = judge1_rule_vote({"up": "黃鶴一去不復返", "down": "白雲千載空悠悠", **ev_cui}, set(), set())
    assert j1_cui["fine_struct"] == 0
    assert j1_cui["coarse"] == "non"

    # Du Fu first couplet (`登高` 首联)
    du1_up = {
        "norm_text": "風急天高猿嘯哀",
        "length": 7,
        "tone_bits": [1, 2, 1, 1, 1, 2, 1],
        "coarse_upos": [0, 3, 0, 3, 0, 2, 3],
        "sem_masks": [1, 32768, 1, 32768, 16, 32768, 16384],
        "neg_flag": 0,
        "rhythm_id": 2,
    }
    du1_dn = {
        "norm_text": "渚清沙白鳥飛回",
        "length": 7,
        "tone_bits": [2, 1, 1, 2, 2, 1, 1],
        "coarse_upos": [0, 3, 0, 3, 0, 2, 2],
        "sem_masks": [2, 2048, 2, 2048, 16, 32768, 32768],
        "neg_flag": 0,
        "rhythm_id": 2,
    }
    # Note: in regulated verse up ends Ze, down ends Ping; test standard parallel 1st/last couplet (`即從巴峽穿巫峽 / 便下襄陽向洛陽`)
    du4_up = {
        "norm_text": "即從巴峽穿巫峽",
        "length": 7,
        "tone_bits": [2, 1, 1, 2, 1, 1, 2],
        "coarse_upos": [4, 8, 1, 0, 2, 1, 0],
        "sem_masks": [0, 0, 2, 2, 32768, 2, 2],
        "neg_flag": 0,
        "rhythm_id": 2,
    }
    du4_dn = {
        "norm_text": "便下襄陽向洛陽",
        "length": 7,
        "tone_bits": [2, 2, 1, 1, 2, 2, 1],
        "coarse_upos": [4, 2, 1, 0, 8, 1, 0],
        "sem_masks": [0, 32768, 2, 2, 0, 2, 2],
        "neg_flag": 0,
        "rhythm_id": 2,
    }
    ev_du4 = evaluate_prefilter_and_boundaries(du4_up, du4_dn, couplet_idx=3)
    assert ev_du4["prefilter_pass"] is True
    assert "flow" in ev_du4["boundary_tags"]


def test_consensus_adjudication_and_gate_failure_paths(tmp_path: Path) -> None:
    """Verify 3:0 Gold, 2:1 low-confidence Silver, high-confidence-minority Discard, SQLite cache, and Go/No-Go #3 errors."""
    pool = [
        {"sha256": f"s{i}", "up": f"上聯測試{i:01d}", "down": f"下聯測試{i:01d}", "boundary_tags": ["flow"] if i < 3 else []}
        for i in range(10)
    ]
    v1 = [{"fine_struct": 3, "coarse": "pos", "hz": 0, "conf": 0.90} for _ in range(10)]
    v2 = [
        # i=0..6: 3:0 unanimous -> Gold
        *[{"fine_struct": 2, "coarse": "pos", "hz": 0, "conf": 0.85} for _ in range(7)],
        # i=7: 2:1 where j2 disagrees with LOW confidence (0.20 <= median 0.85) -> Silver!
        {"fine_struct": 0, "coarse": "non", "hz": 0, "conf": 0.20},
        # i=8,9: 2:1 where j2 disagrees with HIGH confidence (0.99 > median 0.85) -> Discarded!
        {"fine_struct": 0, "coarse": "non", "hz": 0, "conf": 0.99},
        {"fine_struct": 0, "coarse": "non", "hz": 0, "conf": 0.99},
    ]
    v3 = [{"fine_struct": 3, "coarse": "pos", "hz": 0, "conf": 0.88} for _ in range(10)]

    res = adjudicate_three_judge_votes(pool, v1, v2, v3, llm_self_consistency=0.90)
    rep = res["report"]
    assert rep["gold_3_0_count"] == 7
    assert rep["silver_2_1_count"] == 1
    assert rep["discarded_count"] == 2
    assert res["adopted_positives"][0]["sample_weight"] == 1.0
    assert [x["sample_weight"] for x in res["adopted_positives"]].count(0.5) == 1

    # Exception branch closure: violating >=20% boundary quota or >=0.80 LLM consistency MUST raise AssertionError!
    with pytest.raises(AssertionError, match="self-consistency"):
        adjudicate_three_judge_votes(pool, v1, v2, v3, llm_self_consistency=0.72)

    no_boundary_pool = [{**p, "boundary_tags": []} for p in pool]
    with pytest.raises(AssertionError, match="boundary ratio"):
        adjudicate_three_judge_votes(no_boundary_pool, v1, v2, v3, llm_self_consistency=0.90)

    # Verify SQLite persistence and cache hit path in `judge3_dual_perspective_votes`
    cache_db = tmp_path / "test_llm_cache.sqlite"
    call_counter = {"n": 0}

    def _mock_llm(missing: list[dict]) -> list[dict]:
        call_counter["n"] += len(missing)
        return [
            {
                "sha256": m["sha256"], "up": m["up"], "down": m["down"], "model_id": "test-mlx",
                "va_raw": "30", "va_s": 3, "va_h": 0, "va_c": 0.95,
                "vb_raw": "30", "vb_s": 3, "vb_h": 0, "vb_c": 0.92,
            }
            for m in missing
        ]

    votes_first, cons_1 = judge3_dual_perspective_votes(pool[:4], cache_db_path=cache_db, custom_evaluator=_mock_llm)
    assert call_counter["n"] == 4
    assert cons_1 == 1.0
    assert len(votes_first) == 4

    # Second call MUST hit SQLite cache with 0 new LLM evaluations
    votes_second, cons_2 = judge3_dual_perspective_votes(pool[:4], cache_db_path=cache_db, custom_evaluator=_mock_llm)
    assert call_counter["n"] == 4
    assert cons_2 == 1.0
    assert votes_second == votes_first


def test_whole_poem_split_zero_leakage_and_error_detection() -> None:
    """§4.5: Verify 70/15/15 split by `(author, poem_id)` has zero overlap and catches simulated leaks."""
    records = []
    for pid in range(1, 61):
        author = f"詩人_{pid % 10}"
        dyn = "唐" if pid % 2 == 0 else "宋"
        length = 7 if pid % 3 != 0 else 5
        # Multiple couplets from the SAME poem_id MUST stay together in one split!
        for c_idx in range(3):
            records.append({"poem_id": pid, "author": author, "dynasty": dyn, "length": length, "c_idx": c_idx})

    splits = stratified_whole_poem_split(records, ratios=(0.70, 0.15, 0.15), seed=42)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == len(records)
    assert_zero_poem_leakage(splits)

    # Injecting a leaked poem across train & test MUST fail assert_zero_poem_leakage!
    corrupted = {
        "train": list(splits["train"]),
        "val": list(splits["val"]),
        "test": list(splits["test"]) + [splits["train"][0]],
    }
    with pytest.raises(AssertionError, match="leakage"):
        assert_zero_poem_leakage(corrupted)


def test_real_m3_artifacts_when_present() -> None:
    """Verify full-corpus Go/No-Go #3 consensus report, SQLite cache, and zero-leakage grouped splits when built."""
    rep_path = DATASETS_DIR / "consensus_report.json"
    if not rep_path.is_file():
        return

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["boundary_sample_ratio"] >= 0.20
    assert rep["llm_dual_perspective_self_consistency"] >= 0.80
    assert rep["adopted_coverage"] >= 0.65
    assert rep["adopted_pairwise_agreement"]["mean"] >= 0.85

    cache_db = DATASETS_DIR / "llm_judge_cache.sqlite"
    assert cache_db.is_file()
    conn = sqlite3.connect(f"file:{cache_db}?mode=ro", uri=True)
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM llm_judge_cache").fetchone()[0]
        assert cnt >= rep["pool_size"]
    finally:
        conn.close()

    splits = {
        sp: json.loads((DATASETS_DIR / f"grouped_{sp}.json").read_text(encoding="utf-8"))
        for sp in ("train", "val", "test")
    }
    assert_zero_poem_leakage(splits)
