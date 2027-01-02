"""Comprehensive tests for Issue #11 §8 1,000-query external generalization dataset & blind evaluation harness."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any, AsyncIterator

import pytest

from cento.constants import (
    CORPUS_DB_PATH,
    DATASETS_DIR,
    DEFECT_FULL_HEZHANG,
    EXTERNAL_DATA_DIR,
    PROCESSED_DATA_DIR,
    STYLE_FANDUI,
    STYLE_GONGDUI,
    STYLE_JIEDUI,
    STYLE_KUANDUI,
)
from cento.corpus.normalizer import is_pure_cjk_hanzi, normalize_traditional, strip_inline_notes
from cento.profile.rhyme import PingshuiRhymeTable, normalize_trad_variants
from scripts.build_external_eval_1000 import (
    DEFAULT_OUT_JSONL,
    DEFAULT_OUT_MANIFEST,
    REQUIRED_DATASET_FILES,
    build_external_eval_1000,
    collect_forbidden_dataset_lines,
    sha256_file,
)
from scripts.run_external_eval import (
    BLIND_JUDGE_JSON_SCHEMA,
    FORBIDDEN_BLIND_LEAK_KEYS,
    aggregate_blind_judgments,
    compute_cohens_kappa,
    compute_ndcg_at_k,
    compute_spearman_rho,
    load_eval_queries,
    main as run_eval_cli_main,
    run_engine_evaluation,
)

FROZEN_EXPECTED_SHA256 = "81b7195a258db251529b55dee0519a2cfb116a881de5dadf0adb8ac780d2102f"
_CLAUSE_SPLIT_RE = re.compile(r"[，。？！；、,.;?!:：\r\n\s\u3000]+")

_HAS_FULL_DATA = (
    DEFAULT_OUT_JSONL.is_file()
    and DEFAULT_OUT_MANIFEST.is_file()
    and CORPUS_DB_PATH.is_file()
    and (EXTERNAL_DATA_DIR / "chinese-poetry" / "全唐诗" / "唐诗三百首.json").is_file()
    and all((DATASETS_DIR / fn).is_file() for fn in REQUIRED_DATASET_FILES)
)


# ---------------------------------------------------------------------------
# 1. Frozen 1,000-Query External Generalization Dataset Invariants
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_FULL_DATA, reason="Local processed datasets / external corpora not present")
def test_eval_queries_1000_counts_ratios_and_cjk_validity() -> None:
    manifest = json.loads(DEFAULT_OUT_MANIFEST.read_text(encoding="utf-8"))
    actual_sha = sha256_file(DEFAULT_OUT_JSONL)
    assert actual_sha == manifest["sha256"] == FROZEN_EXPECTED_SHA256

    rows = [
        json.loads(line)
        for line in DEFAULT_OUT_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1000
    assert len({r["id"] for r in rows}) == 1000
    assert len({r["line_trad"] for r in rows}) == 1000

    rhyme = PingshuiRhymeTable(corpus_db_path=CORPUS_DB_PATH)

    by_source = Counter(r["source"] for r in rows)
    by_len = Counter(r["length"] for r in rows)
    by_tail = Counter(r["tail_tone"] for r in rows)
    by_stratum = Counter(r["stratum"] for r in rows)
    by_feat = Counter(r["tail_feature"] for r in rows)

    assert by_source == {"tang300_non_parallel": 500, "song_ci": 500}
    assert by_len == {5: 500, 7: 500}
    assert by_tail == {"P": 500, "Z": 500}
    assert by_stratum == {
        "tang300_non_parallel_5_P": 125,
        "tang300_non_parallel_5_Z": 125,
        "tang300_non_parallel_7_P": 125,
        "tang300_non_parallel_7_Z": 125,
        "song_ci_5_P": 125,
        "song_ci_5_Z": 125,
        "song_ci_7_P": 125,
        "song_ci_7_Z": 125,
    }

    # Phonological tail coverage: Ru-sheng, dual-reading, and modal particles must all be represented
    assert by_feat["ru_sheng"] >= 100
    assert by_feat["dual_reading"] >= 80
    assert by_feat["particle"] >= 15

    # Song Ci OOD vs in_corpus coverage
    song_ood = sum(1 for r in rows if r["source"] == "song_ci" and r["in_corpus"] is False)
    song_inc = sum(1 for r in rows if r["source"] == "song_ci" and r["in_corpus"] is True)
    assert song_ood == 400
    assert song_inc == 100

    # Prefix `--limit 100` must remain evenly stratified across all 8 strata and include OOD lines
    prefix_100 = rows[:100]
    prefix_strata = Counter(r["stratum"] for r in prefix_100)
    assert len(prefix_strata) == 8
    assert all(12 <= cnt <= 13 for cnt in prefix_strata.values())
    assert sum(1 for r in prefix_100 if not r["in_corpus"]) >= 30

    # Every single line must be pure CJK, Canonical Traditional invariant, and match Pingshui tail tone
    for r in rows:
        txt = r["line_trad"]
        assert isinstance(r["in_corpus"], bool)
        assert len(txt) == r["length"] in (5, 7)
        assert is_pure_cjk_hanzi(txt), f"Non-CJK char in {r}"
        assert normalize_trad_variants(txt) == txt
        assert normalize_traditional(txt) == txt
        _, _, resolved_tail, _, _ = rhyme.disambiguate_line_tones(txt)
        assert resolved_tail == r["tail_tone"]


@pytest.mark.skipif(not _HAS_FULL_DATA, reason="Local processed datasets / external corpora not present")
def test_eval_queries_1000_zero_leakage_and_excludes_lvshi_inner_couplets() -> None:
    rows = [
        json.loads(line)
        for line in DEFAULT_OUT_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_norm_set = {normalize_trad_variants(r["line_trad"]) for r in rows}

    # 1. Strictly 0% overlap against all 5 protected dataset files
    forbidden_set, file_stats = collect_forbidden_dataset_lines(
        DATASETS_DIR,
        include_regression_anchors=True,
    )
    assert set(file_stats.keys()) == set(REQUIRED_DATASET_FILES)
    overlap = eval_norm_set & forbidden_set
    assert not overlap, f"Zero-leakage violated! Overlapping lines: {sorted(overlap)[:10]}"

    # 2. Strictly exclude inner regulated couplets [2, 3] and [4, 5] of 8-line poems in 唐诗三百首
    tang300_path = EXTERNAL_DATA_DIR / "chinese-poetry" / "全唐诗" / "唐诗三百首.json"
    poems = json.loads(tang300_path.read_text(encoding="utf-8"))

    inner_only_lines: set[str] = set()
    allowed_non_inner_lines: set[str] = set()
    for poem in poems:
        tags = set(str(t) for t in (poem.get("tags") or ()))
        paras = [str(p).strip() for p in (poem.get("paragraphs") or ()) if p and str(p).strip()]
        stripped = strip_inline_notes("\n".join(paras)).strip()
        clauses = [cl for cl in _CLAUSE_SPLIT_RE.split(stripped) if cl]
        n = len(clauses)
        if n == 0:
            continue
        is_uniform_57 = len({len(c) for c in clauses}) == 1 and len(clauses[0]) in (5, 7)
        has_lv = any(("律诗" in t or "排律" in t) for t in tags)

        for idx, cl in enumerate(clauses):
            norm_cl = normalize_trad_variants(normalize_traditional(cl))
            if (n == 8 and is_uniform_57 and idx in (2, 3, 4, 5)) or (has_lv and n >= 8 and 2 <= idx <= n - 3):
                inner_only_lines.add(norm_cl)
            elif not (has_lv and n < 8):
                allowed_non_inner_lines.add(norm_cl)

    pure_inner_regulated = inner_only_lines - allowed_non_inner_lines
    tang_eval_lines = {normalize_trad_variants(r["line_trad"]) for r in rows if r["source"] == "tang300_non_parallel"}
    assert not (tang_eval_lines & pure_inner_regulated), "Regulated inner couplet lines leaked into Tang300 non-parallel slice!"


@pytest.mark.skipif(not _HAS_FULL_DATA, reason="Local processed datasets / external corpora not present")
def test_build_external_eval_1000_sha256_determinism(tmp_path: Path) -> None:
    rebuilt_jsonl = tmp_path / "rebuilt_eval_1000.jsonl"
    rebuilt_manifest = tmp_path / "rebuilt_eval_1000.manifest.json"

    manifest = build_external_eval_1000(
        out_jsonl_path=rebuilt_jsonl,
        out_manifest_path=rebuilt_manifest,
    )
    assert manifest["sha256"] == FROZEN_EXPECTED_SHA256
    assert sha256_file(rebuilt_jsonl) == FROZEN_EXPECTED_SHA256
    assert rebuilt_jsonl.read_bytes() == DEFAULT_OUT_JSONL.read_bytes()


def test_build_external_eval_error_paths(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Required dataset file missing"):
        collect_forbidden_dataset_lines(tmp_path)

    with pytest.raises(ValueError, match="song_ci_in_corpus_per_bucket"):
        build_external_eval_1000(
            out_jsonl_path=tmp_path / "x.jsonl",
            out_manifest_path=tmp_path / "x.manifest.json",
            song_ci_in_corpus_per_bucket=200,
        )


# ---------------------------------------------------------------------------
# 2. Blind Export Sanitization, Shuffling & Offline Judgment Aggregation
# ---------------------------------------------------------------------------


class _DeterministicStubEngine:
    """Zero-network deterministic stub engine exercising Top-10 + extra `>=0.85` & defect auditing."""

    degraded_mode = False

    def __init__(self, *, inject_high_score_hard_defect: bool = False) -> None:
        self.inject_high_score_hard_defect = inject_high_score_hard_defect
        self._retriever = type("_StubRetriever", (), {"ccpoem_encoder": object(), "quota_c": 40})()

    async def warmup(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def stream_search(self, raw_query: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        L = len(raw_query)
        partner_base = "清風明月夜" if L == 5 else "清風明月滿江樓"
        yield (
            "profile",
            {
                "norm_text": raw_query,
                "inferred_role": "up",
                "target_bucket": f"{L}_P",
                "segments": ["2-3"] if L == 5 else ["2-2-3"],
                "latency_ms": 1.25,
            },
        )
        yield (
            "recall",
            {
                "count": 14,
                "target_bucket": f"{L}_P",
                "channel_counts": {"A": 12, "B": 2},
                "latency_ms": 2.50,
            },
        )

        # Build 13 ranked candidates:
        #   ranks 1..10: scores 0.96 down to 0.78
        #   rank 11: score 0.84 (< 0.85 -> MUST NOT be in extra_high_score)
        #   rank 12: score 0.88 (>= 0.85 -> MUST be captured in extra_high_score)
        #   rank 13: score 0.86 (>= 0.85 -> MUST be captured in extra_high_score)
        scores = [0.96, 0.93, 0.91, 0.89, 0.87, 0.84, 0.82, 0.80, 0.79, 0.78, 0.84, 0.88, 0.86]
        cands: list[dict[str, Any]] = []
        glyphs = "一二三四五六七八九十百千萬"
        for idx, sc in enumerate(scores):
            cand_line = glyphs[idx] + partner_base[1:]
            styles = [STYLE_GONGDUI] if idx in (0, 1, 7) else [STYLE_KUANDUI]
            if idx == 2:
                styles.append(STYLE_JIEDUI)
            if idx == 3:
                styles.append(STYLE_FANDUI)
            defects: list[str] = []
            if self.inject_high_score_hard_defect and idx == 1:
                defects.append(DEFECT_FULL_HEZHANG)
            cands.append(
                {
                    "line_id": 10000 + idx,
                    "poem_id": 500 + idx,
                    "candidate_role": "down",
                    "text_trad": cand_line,
                    "up_text_trad": raw_query,
                    "down_text_trad": cand_line,
                    "author": "杜甫",
                    "dynasty": "唐",
                    "title": "秋興",
                    "total_score": sc,
                    "s_syn": sc,
                    "s_sem": sc - 0.02,
                    "topo_bonus": 0.0,
                    "delta_sum": 0.85 if defects else 0.0,
                    "bonus_anti": 0.05 if STYLE_FANDUI in styles else 0.0,
                    "tier": "T0" if idx < 6 else "T1",
                    "styles": styles,
                    "styles_trad": ["工對" if s == STYLE_GONGDUI else s for s in styles],
                    "defects": defects,
                    "defects_trad": defects,
                    "tri_layer": {"form_trad": "內部系統解釋文本絕不可洩漏"},
                }
            )

        yield (
            "rerank",
            {
                "degraded": False,
                "degrade_reason": None,
                "latency_ms": 8.75,
                "candidates": cands,
            },
        )


def _write_sample_queries(path: Path) -> Path:
    sample_queries = [
        {
            "id": "q_0001",
            "source": "tang300_non_parallel",
            "dynasty": "唐",
            "line_trad": "花間一壺酒",
            "length": 5,
            "tail_tone": "Z",
            "in_corpus": True,
            "stratum": "tang300_non_parallel_5_Z",
        },
        {
            "id": "q_0002",
            "source": "song_ci",
            "dynasty": "宋",
            "line_trad": "洞簫清吹最關情",
            "length": 7,
            "tail_tone": "P",
            "in_corpus": False,
            "stratum": "song_ci_7_P",
        },
    ]
    path.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in sample_queries) + "\n",
        encoding="utf-8",
    )
    return path


def test_run_external_eval_blind_sanitization_shuffling_and_defect_audit(tmp_path: Path) -> None:
    q_file = _write_sample_queries(tmp_path / "queries.jsonl")
    out_dir = tmp_path / "run_clean"

    summary = run_engine_evaluation(
        queries_path=q_file,
        out_dir=out_dir,
        seed=2027,
        engine=_DeterministicStubEngine(inject_high_score_hard_defect=False),
    )

    assert summary["metadata"]["evaluated_queries"] == 2
    # Per query: 10 top10 + 2 extra_high_score (ranks 12 & 13; rank 11 with 0.84 excluded) = 12 * 2 = 24
    assert summary["metadata"]["blind_items_exported"] == 24
    assert summary["overall"]["scores"]["extra_high_score_candidates"] == 4
    assert summary["overall"]["high_score_hard_defects"]["hard_defect_count"] == 0
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.md").is_file()

    blind_lines = (out_dir / "blind_judge_items.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(blind_lines) == 24
    blind_items = [json.loads(line) for line in blind_lines]
    key_payload = json.loads((out_dir / "blind_judge_key.json").read_text(encoding="utf-8"))
    key_map = key_payload["items"]
    assert len(key_map) == 24

    for item in blind_items:
        # Zero leakage of system internal scores, ranks, IDs, tags, or tri-layer explanations
        assert not (set(item.keys()) & FORBIDDEN_BLIND_LEAK_KEYS)
        serialized = json.dumps(item, ensure_ascii=False)
        assert "內部系統解釋文本絕不可洩漏" not in serialized
        assert "total_score" not in serialized
        assert "orig_rank" not in serialized
        assert "10000" not in serialized
        assert item["judge_prompt"]["response_json_schema"] == BLIND_JUDGE_JSON_SCHEMA
        assert "《联律通则》" in item["judge_prompt"]["system"]
        assert "F/S/ρ" in item["judge_prompt"]["system"]

    # Verify shuffling broke monotonic orig_rank order while preserving 1-to-1 bijection in key_map
    q1_orig_ranks = [
        key_map[it["blind_item_id"]]["orig_rank"]
        for it in blind_items
        if it["query_id"] == "q_0001"
    ]
    assert sorted(q1_orig_ranks) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13]
    assert q1_orig_ranks != sorted(q1_orig_ranks), "Candidates were not shuffled!"

    # Verify high-score hard defect detection when injected
    out_defect_dir = tmp_path / "run_defect"
    defect_summary = run_engine_evaluation(
        queries_path=q_file,
        out_dir=out_defect_dir,
        seed=2027,
        engine=_DeterministicStubEngine(inject_high_score_hard_defect=True),
    )
    assert defect_summary["overall"]["high_score_hard_defects"]["hard_defect_count"] == 2
    assert len(defect_summary["high_score_hard_defect_cases"]) == 2


def test_offline_aggregate_judgments_exact_metrics_and_agreement(tmp_path: Path) -> None:
    q_file = _write_sample_queries(tmp_path / "queries.jsonl")
    out_dir = tmp_path / "run_agg"
    run_engine_evaluation(
        queries_path=q_file,
        out_dir=out_dir,
        seed=99,
        engine=_DeterministicStubEngine(),
    )

    key_payload = json.loads((out_dir / "blind_judge_key.json").read_text(encoding="utf-8"))
    items_map: dict[str, dict[str, Any]] = key_payload["items"]

    # Assign deterministic dual-judge grades based on (query_id, orig_rank):
    # q_0001: rank 1 -> grade 3 (pass), rank 8 (score=0.80, Gongdui!) -> grade 0 (catastrophic FP via Gongdui),
    #         rank 12 (score=0.88, extra_high_score) -> grade 0 (catastrophic FP via >=0.85), others -> grade 2
    # q_0002: rank 1 -> grade 1 (Jiedui variant: not >=2 pass, but >=1 acceptable), rank 2 -> grade 3, others -> grade 2
    judgment_rows: list[str] = []
    for blind_id, meta in sorted(items_map.items()):
        qid = meta["query_id"]
        rk = int(meta["orig_rank"])
        if qid == "q_0001":
            if rk == 1:
                ga, gb, rel, hd = 3, 3, "正对", "无"
            elif rk in (8, 12):
                ga, gb, rel, hd = 0, 0, "合掌", "全句合掌"
            elif rk == 3:
                ga, gb, rel, hd = 2, 1, "借对", "无"
            else:
                ga, gb, rel, hd = 2, 2, "正对", "无"
        else:
            if rk == 1:
                ga, gb, rel, hd = 1, 1, "借对", "无"
            elif rk == 2:
                ga, gb, rel, hd = 3, 3, "正对", "无"
            elif rk == 4:
                ga, gb, rel, hd = 3, 2, "反对", "无"
            else:
                ga, gb, rel, hd = 2, 2, "正对", "无"

        judgment_rows.append(
            json.dumps(
                {
                    "blind_item_id": blind_id,
                    "judge_id": "judge_a",
                    "grade": ga,
                    "semantic_relation": rel,
                    "hard_defect": hd,
                },
                ensure_ascii=False,
            )
        )
        judgment_rows.append(
            json.dumps(
                {
                    "blind_item_id": blind_id,
                    "judge_id": "judge_b",
                    "grade": gb,
                    "semantic_relation": rel,
                    "hard_defect": hd,
                },
                ensure_ascii=False,
            )
        )

    j_file = tmp_path / "judgments.jsonl"
    j_file.write_text("\n".join(judgment_rows) + "\n", encoding="utf-8")

    # Invoke via CLI entrypoint to verify `--aggregate-judgments` end-to-end
    rc = run_eval_cli_main(
        [
            "--out-dir",
            str(out_dir),
            "--aggregate-judgments",
            str(j_file),
        ]
    )
    assert rc == 0

    agg = json.loads((out_dir / "judgment_summary.json").read_text(encoding="utf-8"))
    ov = agg["overall"]

    # Top-1: q_0001 has grade 3 (pass), q_0002 has grade 1 (fails >=2, passes >=1)
    assert ov["top1_evaluated"] == 2
    assert ov["top1_pass_rate"] == 0.5
    assert ov["top1_acceptable_rate_ge1"] == 1.0

    # High-score (>=0.85) or Gongdui per query:
    # ranks 1..5 (>=0.87), rank 8 (0.80 but Gongdui), ranks 12..13 (0.88, 0.86) => 8 per query => 16 total.
    # Catastrophic FPs: q_0001 rank 8 & rank 12 => 2 / 16 = 0.125
    assert ov["high_or_gongdui_evaluated"] == 16
    assert ov["catastrophic_fp_count"] == 2
    assert ov["catastrophic_fp_rate"] == 0.125

    # Hand-verify nDCG@10 across the two queries:
    # q_0001 consensus grades for ranks 1..10: [3, 2, 1, 2, 2, 2, 2, 0, 2, 2], ideal pool has one 3 and nine 2s
    q1_ndcg = compute_ndcg_at_k([3, 2, 1, 2, 2, 2, 2, 0, 2, 2], [3, 2, 1, 2, 2, 2, 2, 0, 2, 2, 0, 2], k=10)
    # q_0002 consensus grades for ranks 1..10: [1, 3, 2, 2, 2, 2, 2, 2, 2, 2], ideal pool has one 3 and ten 2s
    q2_ndcg = compute_ndcg_at_k([1, 3, 2, 2, 2, 2, 2, 2, 2, 2], [1, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], k=10)
    assert math.isclose(ov["ndcg_at_10"], round((q1_ndcg + q2_ndcg) / 2.0, 4), abs_tol=1e-4)

    agree = agg["inter_judge_agreement"]
    assert agree["judge_ids"] == ["judge_a", "judge_b"]
    assert 0.70 < agree["cohens_kappa"] < 1.0
    assert agree["weighted_cohens_kappa"] > agree["cohens_kappa"]
    assert 0.75 < agree["spearman_rho"] < 1.0
    assert (out_dir / "judgment_report.md").is_file()


def test_metrics_degenerate_and_error_branches(tmp_path: Path) -> None:
    # Constant vector edge cases: zero division must never occur
    assert compute_cohens_kappa([2, 2, 2], [2, 2, 2]) == 1.0
    assert compute_cohens_kappa([], []) == 0.0
    assert compute_spearman_rho([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) == 0.0
    assert compute_spearman_rho([1.0], [1.0]) == 0.0
    assert compute_ndcg_at_k([0.0, 0.0], [0.0, 0.0], k=10) == 0.0

    with pytest.raises(ValueError, match="Mismatched"):
        compute_cohens_kappa([1, 2], [1])
    with pytest.raises(ValueError, match="Mismatched"):
        compute_spearman_rho([1.0, 2.0], [1.0])

    # Query loader error branches
    q_valid = _write_sample_queries(tmp_path / "valid_q.jsonl")
    with pytest.raises(ValueError, match="--limit must be a positive integer"):
        load_eval_queries(q_valid, limit=0)
    with pytest.raises(FileNotFoundError):
        load_eval_queries(tmp_path / "missing_q.jsonl")

    bad_q = tmp_path / "bad_q.jsonl"
    bad_q.write_text('{"id":"q1","line_trad":"非五七言"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="must be 5/7 pure CJK Hanzi"):
        load_eval_queries(bad_q)

    empty_q = tmp_path / "empty_q.jsonl"
    empty_q.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No evaluation queries found"):
        load_eval_queries(empty_q)

    # Judgment aggregation error & null/invalid input branches
    key_file = tmp_path / "blind_judge_key.json"
    key_file.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "items": {
                    "blind_q1_00": {
                        "blind_item_id": "blind_q1_00",
                        "query_id": "q1",
                        "source": "song_ci",
                        "length": 5,
                        "tail_tone": "P",
                        "in_corpus": False,
                        "stratum": "song_ci_5_P",
                        "orig_rank": 1,
                        "total_score": 0.91,
                        "styles": [STYLE_GONGDUI],
                        "defects": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        aggregate_blind_judgments(tmp_path / "nope.jsonl", blind_key_path=key_file)
    with pytest.raises(FileNotFoundError):
        aggregate_blind_judgments(q_valid, blind_key_path=tmp_path / "missing_key.json")

    # 1. Empty / whitespace-only judgment file
    j_empty = tmp_path / "j_empty.jsonl"
    j_empty.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="zero valid judgment entries"):
        aggregate_blind_judgments(j_empty, blind_key_path=key_file)

    # 2. Malformed JSON
    j_malformed = tmp_path / "j_malformed.jsonl"
    j_malformed.write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        aggregate_blind_judgments(j_malformed, blind_key_path=key_file)

    # 3. Unknown blind_item_id
    j_unknown = tmp_path / "j_unknown.jsonl"
    j_unknown.write_text('{"blind_item_id":"blind_unknown_99","grade":2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown `blind_item_id`"):
        aggregate_blind_judgments(j_unknown, blind_key_path=key_file)

    # 4. Null, boolean (`True` is `int` subclass in Python!), string, and out-of-range grades
    for bad_grade in (None, True, False, "2", 4, -1):
        j_bad_grade = tmp_path / "j_bad_grade.jsonl"
        j_bad_grade.write_text(
            json.dumps({"blind_item_id": "blind_q1_00", "grade": bad_grade}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="grade"):
            aggregate_blind_judgments(j_bad_grade, blind_key_path=key_file)

    # 5. Duplicate vote from the same judge_id on the same blind_item_id
    j_dup = tmp_path / "j_dup.jsonl"
    j_dup.write_text(
        '{"blind_item_id":"blind_q1_00","judge_id":"j1","grade":2}\n'
        '{"blind_item_id":"blind_q1_00","judge_id":"j1","grade":3}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate judgment"):
        aggregate_blind_judgments(j_dup, blind_key_path=key_file)
