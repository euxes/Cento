#!/usr/bin/env python3
"""Offline external generalization evaluation & blind-judge harness (Issue #11 §8).

Modes:
1. Local engine evaluation + blind-judge export (default):
   `python scripts/run_external_eval.py --queries data/processed/eval/eval_queries_1000.jsonl --limit 100 --out-dir data/processed/eval/runs/v0.5.0`
   - Runs local `CentoEngine` with an isolated empty feedback store (zero mutation of user feedback).
   - Collects `Top-10` candidates plus any `rank > 10` high-score candidates with `total_score >= 0.85`.
   - Emits deterministic `summary.json` and `report.md` sliced by length (5/7), source (`tang300_non_parallel`/`song_ci`),
     and corpus membership (`in_corpus`/`ood`), auditing latency, score quantiles, style/tier ratios, and high-score hard defects.
   - Exports strictly sanitized & randomly shuffled `blind_judge_items.jsonl` (hiding all system scores, ranks,
     style/defect tags, and explanations, paired with a 《联律通则》 + F/S/ρ 3-2-1-0 JSON schema prompt) and
     mapping file `blind_judge_key.json`.
2. Offline judgment aggregation (`--aggregate-judgments <jsonl>`):
   `python scripts/run_external_eval.py --out-dir data/processed/eval/runs/v0.5.0 --aggregate-judgments judgments.jsonl`
   - Strictly offline (NEVER makes any network or paid LLM API calls).
   - Computes Top-1 pass rate, Top-10 good rate, nDCG@10 (3-2-1-0 exponential gain matching M5),
     `catastrophic_fp_rate` (system score >= 0.85 or `工对` judged 0 / defective), inter-judge Cohen's kappa
     (exact, quadratic weighted, binary pass) and Spearman's rho, plus tag agreement and per-slice breakdowns.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cento
from cento.constants import (
    BUCKETS_DIR,
    CORPUS_DB_PATH,
    DATASETS_DIR,
    DEFECT_CROSS_POS_REPEAT,
    DEFECT_FULL_HEZHANG,
    DEFECT_PARTIAL_YIZHONG,
    DEFECT_PIANKU,
    DEFECT_SAME_POS_REPEAT,
    DEFECT_SUSPECT_HEZHANG,
    DEFECT_TAGS,
    DEFECT_TOPO_MISMATCH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    STYLE_DANGJU,
    STYLE_FANDUI,
    STYLE_GONGDUI,
    STYLE_JIEDUI,
    STYLE_KUANDUI,
    STYLE_LIUSHUI,
    STYLE_TAGS,
    STYLE_WUQING,
    TAG_DISPLAY_TRAD,
    TIERS,
    VALID_LENGTHS,
    WEIGHTS_JSON_PATH,
)
from cento.corpus.normalizer import is_pure_cjk_hanzi

DEFAULT_QUERIES_PATH: Path = PROCESSED_DATA_DIR / "eval" / "eval_queries_1000.jsonl"
DEFAULT_OUT_DIR: Path = PROCESSED_DATA_DIR / "eval" / "runs" / "latest"
DEFAULT_HIGH_SCORE_THRESHOLD: float = 0.85

# Hard structural/coreference defects that must NEVER appear on high-score (`>=0.85`) or `工对` candidates
HARD_DEFECT_CODES: frozenset[str] = frozenset(
    {
        DEFECT_FULL_HEZHANG,
        DEFECT_SAME_POS_REPEAT,
        DEFECT_TOPO_MISMATCH,
    }
)

FORBIDDEN_BLIND_LEAK_KEYS: frozenset[str] = frozenset(
    {
        "total_score",
        "s_syn",
        "s_sem",
        "topo_bonus",
        "delta_sum",
        "bonus_anti",
        "tier",
        "tier_gamma",
        "styles",
        "styles_trad",
        "defects",
        "defects_trad",
        "defect_details",
        "tri_layer",
        "char_grid",
        "orig_rank",
        "rank",
        "line_id",
        "poem_id",
        "selection_reason",
    }
)

BLIND_JUDGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "grade",
        "semantic_relation",
        "form_alignment",
        "reading_mode",
        "hard_defect",
        "mismatch_positions",
        "rationale",
    ],
    "properties": {
        "grade": {
            "type": "integer",
            "enum": [0, 1, 2, 3],
            "description": "3=工对(严式对仗/优质反对), 2=宽对(词性短语相称、节奏平仄协调), 1=借对或流水对等变格成对, 0=散行非对仗或犯合掌/重字/结构失对硬病",
        },
        "semantic_relation": {
            "type": "string",
            "enum": ["正对", "反对", "流水对", "借对", "无情对", "合掌", "非对"],
        },
        "form_alignment": {
            "type": "object",
            "additionalProperties": False,
            "required": ["pos_parity", "phrase_isomorphic", "rhythm_tonal_ok", "repeat_clean"],
            "properties": {
                "pos_parity": {"type": "string", "enum": ["严对", "通对", "失对"]},
                "phrase_isomorphic": {"type": "boolean"},
                "rhythm_tonal_ok": {"type": "boolean"},
                "repeat_clean": {"type": "boolean"},
            },
        },
        "reading_mode": {
            "type": "string",
            "enum": ["常读", "同字多义借对", "异门谐音借对", "不合理强借"],
        },
        "hard_defect": {
            "type": "string",
            "enum": ["无", "全句合掌", "同位重字", "单侧未应重字", "词性结构失对", "失替失对"],
        },
        "mismatch_positions": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 6},
        },
        "rationale": {
            "type": "string",
            "maxLength": 160,
        },
    },
}

BLIND_JUDGE_SYSTEM_PROMPT: str = (
    "你是古典诗学与格律联律独立盲审裁判。请严格依据《联律通则》与古典集句 F/S/ρ（形式句法对齐 F、"
    "意象语义联结 S、声律平仄与重字病检 ρ）标准，仅凭上下联纯文本独立评定对仗等级，严禁受单句熟语流畅度偏置影响。\n"
    "评定准则：\n"
    "1. 形式对齐 (F)：核查上下联逐字词品（名词细类、谓词、虚词）、短语构式（如 2-2-3 三字定中名物不得与 2-2-1-2 动宾领字混判工对；"
    "联绵词不可拆训；对称当句自对须拍位一致）及句内叠字/复字回环守恒（单侧复字未应属硬病）。\n"
    "2. 语义关系 (S)：区分正对、反对（反义相成佳格）、一意顺承流水对、中古音义受控借对（异门谐音借对最高判宽对/借对，不得判工对）、"
    "全句同义改写或正反双否定同义之『合掌』（硬病，判 grade=0）。\n"
    "3. 声律与重字 (ρ)：上仄尾、下平尾，二四六节奏点平仄相对；非虚词（之其而於于乎者也哉焉矣之外）联间同位重字属硬病。\n"
    "4. 四级打分 (grade)：3=工对；2=宽对；1=变格成对（合理借对/顺承流水对/微瑕可通）；0=散行非对仗或犯合掌/重字/构式严重失对硬病。\n"
    "请严格按给定 JSON Schema 输出唯一 JSON 对象，不要输出任何额外文本。"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def load_eval_queries(queries_path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load and validate frozen evaluation queries from JSONL."""
    qpath = Path(queries_path)
    if not qpath.is_file():
        raise FileNotFoundError(f"Evaluation queries file not found: {qpath}")
    if limit is not None and limit <= 0:
        raise ValueError(f"--limit must be a positive integer, got {limit}")

    raw_text = qpath.read_text(encoding="utf-8")
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in {qpath}:{line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object in {qpath}:{line_no}, got {type(obj).__name__}")

        qid = str(obj.get("id") or f"q_{line_no:04d}").strip()
        line_trad = str(obj.get("line_trad") or "").strip()
        if len(line_trad) not in VALID_LENGTHS or not is_pure_cjk_hanzi(line_trad):
            raise ValueError(
                f"Invalid `line_trad` at {qpath}:{line_no} ({qid!r}): {line_trad!r} must be 5/7 pure CJK Hanzi"
            )
        norm_rec = dict(obj)
        norm_rec["id"] = qid
        norm_rec["line_trad"] = line_trad
        norm_rec["length"] = int(obj.get("length") or len(line_trad))
        norm_rec["source"] = str(obj.get("source") or "unknown")
        norm_rec["tail_tone"] = str(obj.get("tail_tone") or "unknown")
        norm_rec["in_corpus"] = bool(obj.get("in_corpus", False))
        norm_rec["stratum"] = str(
            obj.get("stratum") or f"{norm_rec['source']}_{norm_rec['length']}_{norm_rec['tail_tone']}"
        )
        records.append(norm_rec)
        if limit is not None and len(records) >= limit:
            break

    if not records:
        raise ValueError(f"No evaluation queries found in {qpath}")
    return records


def select_eval_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 10,
    high_score_threshold: float = DEFAULT_HIGH_SCORE_THRESHOLD,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract `Top-K` plus any `rank > K` candidates with `total_score >= high_score_threshold`."""
    top_items: list[dict[str, Any]] = []
    extra_high: list[dict[str, Any]] = []

    for idx, raw_cand in enumerate(candidates):
        orig_rank = idx + 1
        score = float(raw_cand.get("total_score", 0.0))
        compact = {
            "orig_rank": orig_rank,
            "selection_reason": "top10" if orig_rank <= top_k else "extra_high_score",
            "line_id": int(raw_cand.get("line_id", -1)),
            "poem_id": int(raw_cand.get("poem_id", -1)),
            "candidate_role": str(raw_cand.get("candidate_role", "")),
            "text_trad": str(raw_cand.get("text_trad", "")),
            "up_text_trad": str(raw_cand.get("up_text_trad", "")),
            "down_text_trad": str(raw_cand.get("down_text_trad", "")),
            "author": str(raw_cand.get("author", "")),
            "dynasty": str(raw_cand.get("dynasty", "")),
            "title": str(raw_cand.get("title", "")),
            "total_score": round(score, 6),
            "s_syn": round(float(raw_cand.get("s_syn", 0.0)), 6),
            "s_sem": round(float(raw_cand.get("s_sem", 0.0)), 6),
            "topo_bonus": round(float(raw_cand.get("topo_bonus", 0.0)), 6),
            "delta_sum": round(float(raw_cand.get("delta_sum", 0.0)), 6),
            "bonus_anti": round(float(raw_cand.get("bonus_anti", 0.0)), 6),
            "tier": str(raw_cand.get("tier", "T3")),
            "styles": [str(s) for s in (raw_cand.get("styles") or ())],
            "styles_trad": [str(s) for s in (raw_cand.get("styles_trad") or ())],
            "defects": [str(d) for d in (raw_cand.get("defects") or ())],
            "defects_trad": [str(d) for d in (raw_cand.get("defects_trad") or ())],
            "is_same_poem": bool(raw_cand.get("is_same_poem", False)),
            "is_origin_couplet": bool(raw_cand.get("is_origin_couplet", False)),
        }
        if orig_rank <= top_k:
            top_items.append(compact)
        elif score >= high_score_threshold:
            extra_high.append(compact)

    return top_items, extra_high


def build_blind_judge_package(
    query_eval_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build strictly sanitized & randomly shuffled `blind_judge_items` and mapping `blind_judge_key`."""
    rng = random.Random(seed)
    blind_items: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}

    for qrec in query_eval_records:
        qid = str(qrec["query_id"])
        pooled: list[dict[str, Any]] = list(qrec.get("top10") or []) + list(qrec.get("extra_high_score") or [])
        if not pooled:
            continue

        indices = list(range(len(pooled)))
        if len(indices) > 1:
            rng.shuffle(indices)
            # Ensure deterministic non-identity order whenever >=2 items exist so positional bias is broken
            if indices == list(range(len(pooled))):
                indices = indices[1:] + indices[:1]

        for shuffled_slot, src_idx in enumerate(indices):
            cand = pooled[src_idx]
            blind_id = f"blind_{qid}_{shuffled_slot:02d}"
            up_text = str(cand["up_text_trad"])
            down_text = str(cand["down_text_trad"])

            user_prompt = (
                f"请独立盲评以下古诗集句对联（五七言正体原文），并严格输出符合 Schema 的 JSON：\n"
                f"上联：{up_text}\n"
                f"下联：{down_text}"
            )
            blind_item: dict[str, Any] = {
                "blind_item_id": blind_id,
                "query_id": qid,
                "shuffled_slot": shuffled_slot,
                "length": int(qrec["length"]),
                "up_text": up_text,
                "down_text": down_text,
                "judge_prompt": {
                    "system": BLIND_JUDGE_SYSTEM_PROMPT,
                    "user": user_prompt,
                    "response_json_schema": BLIND_JUDGE_JSON_SCHEMA,
                },
            }

            leaked_keys = set(blind_item.keys()) & FORBIDDEN_BLIND_LEAK_KEYS
            if leaked_keys:
                raise AssertionError(f"Security breach: leaked keys in blind item: {leaked_keys}")

            blind_items.append(blind_item)
            key_map[blind_id] = {
                "blind_item_id": blind_id,
                "query_id": qid,
                "query_line_trad": str(qrec["line_trad"]),
                "source": str(qrec["source"]),
                "length": int(qrec["length"]),
                "tail_tone": str(qrec["tail_tone"]),
                "in_corpus": bool(qrec["in_corpus"]),
                "stratum": str(qrec["stratum"]),
                "shuffled_slot": shuffled_slot,
                "orig_rank": int(cand["orig_rank"]),
                "selection_reason": str(cand["selection_reason"]),
                "line_id": int(cand["line_id"]),
                "poem_id": int(cand["poem_id"]),
                "candidate_text_trad": str(cand["text_trad"]),
                "up_text_trad": up_text,
                "down_text_trad": down_text,
                "total_score": float(cand["total_score"]),
                "s_syn": float(cand["s_syn"]),
                "s_sem": float(cand["s_sem"]),
                "tier": str(cand["tier"]),
                "styles": list(cand["styles"]),
                "defects": list(cand["defects"]),
            }

    key_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "shuffle_seed": seed,
        "total_blind_items": len(blind_items),
        "response_json_schema": BLIND_JUDGE_JSON_SCHEMA,
        "items": key_map,
    }
    return blind_items, key_payload


def _summarize_slice(
    records: Sequence[Mapping[str, Any]],
    *,
    high_score_threshold: float = DEFAULT_HIGH_SCORE_THRESHOLD,
) -> dict[str, Any]:
    n_q = len(records)
    if n_q == 0:
        return {"query_count": 0}

    wall_ms = sorted(float(r["wall_ms"]) for r in records)
    rerank_ms = sorted(float(r["rerank_ms"]) for r in records)
    degraded_cnt = sum(1 for r in records if r.get("degraded"))

    top1_scores: list[float] = []
    top10_scores: list[float] = []
    top1_styles: Counter[str] = Counter()
    top10_styles: Counter[str] = Counter()
    top10_tiers: Counter[str] = Counter()
    top10_defects: Counter[str] = Counter()

    top1_cnt = 0
    top10_cnt = 0
    extra_high_cnt = 0
    high_or_gongdui_cnt = 0
    high_hard_defect_cnt = 0

    for rec in records:
        t10 = list(rec.get("top10") or [])
        ex = list(rec.get("extra_high_score") or [])
        extra_high_cnt += len(ex)

        if t10:
            c1 = t10[0]
            top1_cnt += 1
            top1_scores.append(float(c1["total_score"]))
            for st in c1.get("styles") or ():
                top1_styles[str(st)] += 1

        for cand in t10:
            top10_cnt += 1
            top10_scores.append(float(cand["total_score"]))
            top10_tiers[str(cand.get("tier", "T3"))] += 1
            for st in cand.get("styles") or ():
                top10_styles[str(st)] += 1
            for df in cand.get("defects") or ():
                top10_defects[str(df)] += 1

        for cand in t10 + ex:
            sc = float(cand["total_score"])
            styles_set = set(cand.get("styles") or ())
            defects_set = set(cand.get("defects") or ())
            if sc >= high_score_threshold or STYLE_GONGDUI in styles_set:
                high_or_gongdui_cnt += 1
                if defects_set & HARD_DEFECT_CODES:
                    high_hard_defect_cnt += 1

    top1_scores_sorted = sorted(top1_scores)
    top10_scores_sorted = sorted(top10_scores)

    return {
        "query_count": n_q,
        "queries_with_results": top1_cnt,
        "degraded_count": degraded_cnt,
        "latency_ms": {
            "p50": round(_percentile(wall_ms, 50), 2),
            "p95": round(_percentile(wall_ms, 95), 2),
            "max": round(max(wall_ms), 2),
            "mean": round(statistics.fmean(wall_ms), 2),
            "rerank_p50": round(_percentile(rerank_ms, 50), 2),
            "rerank_p95": round(_percentile(rerank_ms, 95), 2),
        },
        "scores": {
            "top1_mean": round(statistics.fmean(top1_scores_sorted), 4) if top1_scores_sorted else 0.0,
            "top1_p10": round(_percentile(top1_scores_sorted, 10), 4),
            "top1_p50": round(_percentile(top1_scores_sorted, 50), 4),
            "top1_p90": round(_percentile(top1_scores_sorted, 90), 4),
            "top1_ge_threshold_rate": (
                round(sum(1 for s in top1_scores_sorted if s >= high_score_threshold) / top1_cnt, 4)
                if top1_cnt
                else 0.0
            ),
            "top10_mean": round(statistics.fmean(top10_scores_sorted), 4) if top10_scores_sorted else 0.0,
            "top10_p50": round(_percentile(top10_scores_sorted, 50), 4),
            "top10_ge_threshold_rate": (
                round(sum(1 for s in top10_scores_sorted if s >= high_score_threshold) / top10_cnt, 4)
                if top10_cnt
                else 0.0
            ),
            "extra_high_score_candidates": extra_high_cnt,
        },
        "top1_style_rates": {
            st: round(top1_styles[st] / max(1, top1_cnt), 4) for st in STYLE_TAGS
        },
        "top10_style_rates": {
            st: round(top10_styles[st] / max(1, top10_cnt), 4) for st in STYLE_TAGS
        },
        "top10_tier_rates": {
            tr: round(top10_tiers[tr] / max(1, top10_cnt), 4) for tr in TIERS
        },
        "top10_defect_counts": {
            df: int(top10_defects[df]) for df in DEFECT_TAGS
        },
        "high_score_hard_defects": {
            "evaluated_candidates": high_or_gongdui_cnt,
            "hard_defect_count": high_hard_defect_cnt,
            "hard_defect_rate": (
                round(high_hard_defect_cnt / high_or_gongdui_cnt, 6) if high_or_gongdui_cnt else 0.0
            ),
        },
    }


def render_eval_markdown_report(summary: Mapping[str, Any]) -> str:
    """Format `summary.json` into a human-readable Markdown report."""
    meta = summary["metadata"]
    ov = summary["overall"]
    slices = summary["slices"]

    lines: list[str] = [
        "# Cento 外部泛化测试集离线评测报告",
        "",
        f"- **引擎版本**：`v{meta['cento_version']}`（降级模式：`{meta['engine_degraded_mode']}`，C 通道启用：`{meta['channel_c_enabled']}`）",
        f"- **测试集文件**：`{meta['queries_path']}`（SHA256: `{meta['queries_sha256'][:16]}...`）",
        f"- **评测条数**：`{meta['evaluated_queries']}`（高分附加阈值：`total_score >= {meta['high_score_threshold']}`，盲评条目数：`{meta['blind_items_exported']}`）",
        "",
        "## 1. 全局与分片核心指标对照",
        "",
        "| 分片 | Query 数 | 延迟 p50 / p95 (ms) | Top-1 均分 / p50 | Top-1 工對 / 寬對 | Top-10 借對 / 當句對 / 反對 | 高分或工對硬病签数 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    row_specs: list[tuple[str, Mapping[str, Any]]] = [("全局 (Overall)", ov)]
    for k, label in (("5", "五言 (5-char)"), ("7", "七言 (7-char)")):
        if slices["by_length"].get(k, {}).get("query_count", 0) > 0:
            row_specs.append((label, slices["by_length"][k]))
    for k, label in (
        ("tang300_non_parallel", "唐诗三百首非对仗"),
        ("song_ci", "公版全宋词"),
    ):
        if slices["by_source"].get(k, {}).get("query_count", 0) > 0:
            row_specs.append((label, slices["by_source"][k]))
    for k, label in (("in_corpus", "库内 (in_corpus)"), ("ood", "库外泛化 (OOD)")):
        if slices["by_corpus"].get(k, {}).get("query_count", 0) > 0:
            row_specs.append((label, slices["by_corpus"][k]))

    for label, st in row_specs:
        lat = st["latency_ms"]
        sc = st["scores"]
        s1 = st["top1_style_rates"]
        s10 = st["top10_style_rates"]
        hd = st["high_score_hard_defects"]
        lines.append(
            f"| {label} | {st['query_count']} | {lat['p50']:.1f} / {lat['p95']:.1f} | "
            f"{sc['top1_mean']:.4f} / {sc['top1_p50']:.4f} | "
            f"{s1[STYLE_GONGDUI]:.1%} / {s1[STYLE_KUANDUI]:.1%} | "
            f"{s10[STYLE_JIEDUI]:.1%} / {s10[STYLE_DANGJU]:.1%} / {s10[STYLE_FANDUI]:.1%} | "
            f"{hd['hard_defect_count']} / {hd['evaluated_candidates']} ({hd['hard_defect_rate']:.2%}) |"
        )

    lines.extend(
        [
            "",
            "## 2. Top-10 声律档位与病签分布（全局）",
            "",
            "- **声律档位占比**："
            + "，".join(f"`{t}`: {ov['top10_tier_rates'][t]:.1%}" for t in TIERS),
            "- **体签占比 (Top-10)**："
            + "，".join(
                f"`{TAG_DISPLAY_TRAD.get(st, st)}`: {ov['top10_style_rates'][st]:.1%}" for st in STYLE_TAGS
            ),
            "- **病签检出计数 (Top-10)**："
            + "，".join(
                f"`{TAG_DISPLAY_TRAD.get(df, df)}`: {ov['top10_defect_counts'][df]}" for df in DEFECT_TAGS
            ),
            "",
            "## 3. 高分/工對硬病签审计（门禁目标：0 检出）",
            "",
        ]
    )

    cases = summary.get("high_score_hard_defect_cases") or []
    if not cases:
        lines.append("- **通过**：全部 `total_score >= 0.85` 及标为 `工對` 的候选中，硬病签（全句合掌、聯間同位重字、未應重字）检出数为 **0**。")
    else:
        lines.append(f"- **告警**：共检出 **{len(cases)}** 条高分/工對硬病签候选（展示前 20 条）：")
        for item in cases[:20]:
            lines.append(
                f"  - `{item['query_id']}` #{item['orig_rank']} `{item['up_text_trad']} ／ {item['down_text_trad']}` "
                f"score={item['total_score']:.4f} styles={item['styles']} defects={item['defects']}"
            )

    lines.extend(
        [
            "",
            "## 4. 严格盲评导出包说明",
            "",
            "- 盲评提示包：`blind_judge_items.jsonl`（已隐藏全部系统分数、原排名、`line_id`、体签/病签与解释，并按固定随机种子打乱候选顺序）。",
            "- 还原密钥表：`blind_judge_key.json`（离线回填盲评结果后执行 `--aggregate-judgments <judgments.jsonl>` 计算 Top-1 合格率、nDCG@10、`catastrophic_fp_rate`、Cohen's κ 与 Spearman ρ）。",
            "",
        ]
    )
    return "\n".join(lines)


async def _evaluate_queries_async(
    engine: Any,
    queries: Sequence[Mapping[str, Any]],
    *,
    high_score_threshold: float = DEFAULT_HIGH_SCORE_THRESHOLD,
    warmup: bool = True,
) -> list[dict[str, Any]]:
    if warmup and hasattr(engine, "warmup") and callable(engine.warmup):
        await engine.warmup()
    if hasattr(engine, "search_cache") and hasattr(engine.search_cache, "clear"):
        engine.search_cache.clear()

    records: list[dict[str, Any]] = []
    for q in queries:
        qid = str(q["id"])
        qtext = str(q["line_trad"])
        t0 = time.perf_counter()

        profile_ev: dict[str, Any] = {}
        recall_ev: dict[str, Any] = {}
        rerank_ev: dict[str, Any] = {}

        async for ev_name, payload in engine.stream_search(qtext):
            if ev_name == "profile":
                profile_ev = payload
            elif ev_name == "recall":
                recall_ev = payload
            elif ev_name == "rerank":
                rerank_ev = payload

        wall_ms = (time.perf_counter() - t0) * 1000.0
        all_cands = list(rerank_ev.get("candidates") or [])
        top10, extra_high = select_eval_candidates(
            all_cands,
            top_k=10,
            high_score_threshold=high_score_threshold,
        )

        records.append(
            {
                "query_id": qid,
                "line_trad": qtext,
                "source": str(q["source"]),
                "dynasty": str(q.get("dynasty", "")),
                "length": int(q["length"]),
                "tail_tone": str(q["tail_tone"]),
                "tail_feature": str(q.get("tail_feature", "")),
                "in_corpus": bool(q["in_corpus"]),
                "stratum": str(q["stratum"]),
                "inferred_role": str(profile_ev.get("inferred_role", "")),
                "target_bucket": str(recall_ev.get("target_bucket") or profile_ev.get("target_bucket") or ""),
                "segments": list(profile_ev.get("segments") or []),
                "self_pair": profile_ev.get("self_pair"),
                "recall_count": int(recall_ev.get("count", 0)),
                "channel_counts": dict(recall_ev.get("channel_counts") or {}),
                "degraded": bool(rerank_ev.get("degraded", False)),
                "degrade_reason": rerank_ev.get("degrade_reason"),
                "profile_ms": round(float(profile_ev.get("latency_ms", 0.0)), 2),
                "recall_ms": round(float(recall_ev.get("latency_ms", 0.0)), 2),
                "rerank_ms": round(float(rerank_ev.get("latency_ms", 0.0)), 2),
                "wall_ms": round(wall_ms, 2),
                "top10": top10,
                "extra_high_score": extra_high,
            }
        )
    return records


def run_engine_evaluation(
    *,
    queries_path: Path = DEFAULT_QUERIES_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    limit: int | None = None,
    high_score_threshold: float = DEFAULT_HIGH_SCORE_THRESHOLD,
    seed: int = 42,
    disable_channel_c: bool = False,
    engine: Any | None = None,
    engine_factory: Callable[[Path], Any] | None = None,
    db_path: Path | None = None,
    weights_path: Path | None = None,
    buckets_dir: Path | None = None,
    models_dir: Path | None = None,
    datasets_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute local search evaluation, emit deterministic reports, and export blind-judge bundle."""
    if not (0.0 < high_score_threshold <= 1.0):
        raise ValueError(f"high_score_threshold must be in (0, 1], got {high_score_threshold}")

    queries = load_eval_queries(queries_path, limit=limit)
    queries_sha = sha256_file(Path(queries_path))
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    owns_engine = engine is None
    with tempfile.TemporaryDirectory(prefix="cento_eval_fb_") as tmp_fb_dir:
        isolated_fb_db = Path(tmp_fb_dir) / "empty_feedback.sqlite"
        if engine is None:
            if engine_factory is not None:
                active_engine = engine_factory(isolated_fb_db)
            else:
                from cento.server.engine import CentoEngine

                active_engine = CentoEngine(
                    db_path=db_path or CORPUS_DB_PATH,
                    weights_path=weights_path or WEIGHTS_JSON_PATH,
                    buckets_dir=buckets_dir or BUCKETS_DIR,
                    models_dir=models_dir or MODELS_DIR,
                    datasets_dir=datasets_dir or DATASETS_DIR,
                    feedback_db_path=isolated_fb_db,
                )
        else:
            active_engine = engine

        try:
            retriever = getattr(active_engine, "_retriever", None)
            if disable_channel_c and retriever is not None:
                if hasattr(retriever, "ccpoem_encoder"):
                    retriever.ccpoem_encoder = None
                if hasattr(retriever, "quota_c"):
                    retriever.quota_c = 0

            channel_c_enabled = bool(
                retriever is not None and getattr(retriever, "ccpoem_encoder", None) is not None
            )
            degraded_mode = bool(getattr(active_engine, "degraded_mode", False))

            eval_records = asyncio.run(
                _evaluate_queries_async(
                    active_engine,
                    queries,
                    high_score_threshold=high_score_threshold,
                    warmup=owns_engine,
                )
            )
        finally:
            if owns_engine and hasattr(active_engine, "close") and callable(active_engine.close):
                active_engine.close()

    # Collect high-score or Gongdui hard-defect cases for explicit audit
    hard_defect_cases: list[dict[str, Any]] = []
    for qrec in eval_records:
        for cand in list(qrec["top10"]) + list(qrec["extra_high_score"]):
            sc = float(cand["total_score"])
            styles_set = set(cand.get("styles") or ())
            defects_set = set(cand.get("defects") or ())
            if (sc >= high_score_threshold or STYLE_GONGDUI in styles_set) and (defects_set & HARD_DEFECT_CODES):
                hard_defect_cases.append(
                    {
                        "query_id": qrec["query_id"],
                        "orig_rank": cand["orig_rank"],
                        "line_id": cand["line_id"],
                        "up_text_trad": cand["up_text_trad"],
                        "down_text_trad": cand["down_text_trad"],
                        "total_score": sc,
                        "styles": cand["styles"],
                        "defects": cand["defects"],
                    }
                )

    blind_items, blind_key = build_blind_judge_package(eval_records, seed=seed)

    # Slice breakdowns
    by_length = {
        str(L): _summarize_slice([r for r in eval_records if r["length"] == L], high_score_threshold=high_score_threshold)
        for L in VALID_LENGTHS
    }
    sources_present = sorted({str(r["source"]) for r in eval_records})
    by_source = {
        src: _summarize_slice([r for r in eval_records if r["source"] == src], high_score_threshold=high_score_threshold)
        for src in sources_present
    }
    by_corpus = {
        "in_corpus": _summarize_slice([r for r in eval_records if r["in_corpus"]], high_score_threshold=high_score_threshold),
        "ood": _summarize_slice([r for r in eval_records if not r["in_corpus"]], high_score_threshold=high_score_threshold),
    }
    strata_present = sorted({str(r["stratum"]) for r in eval_records})
    by_stratum = {
        st: _summarize_slice([r for r in eval_records if r["stratum"] == st], high_score_threshold=high_score_threshold)
        for st in strata_present
    }

    summary: dict[str, Any] = {
        "metadata": {
            "cento_version": getattr(cento, "__version__", "unknown"),
            "timestamp_unix": round(time.time(), 3),
            "queries_path": str(queries_path),
            "queries_sha256": queries_sha,
            "evaluated_queries": len(eval_records),
            "high_score_threshold": high_score_threshold,
            "shuffle_seed": seed,
            "engine_degraded_mode": degraded_mode,
            "channel_c_enabled": channel_c_enabled,
            "blind_items_exported": len(blind_items),
        },
        "overall": _summarize_slice(eval_records, high_score_threshold=high_score_threshold),
        "slices": {
            "by_length": by_length,
            "by_source": by_source,
            "by_corpus": by_corpus,
            "by_stratum": by_stratum,
        },
        "high_score_hard_defect_cases": hard_defect_cases,
    }

    # Write deterministic artifacts
    (target_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (target_dir / "report.md").write_text(
        render_eval_markdown_report(summary),
        encoding="utf-8",
    )
    (target_dir / "eval_candidates.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in eval_records) + "\n",
        encoding="utf-8",
    )
    (target_dir / "blind_judge_items.jsonl").write_text(
        (
            "\n".join(json.dumps(it, ensure_ascii=False, separators=(",", ":")) for it in blind_items) + "\n"
            if blind_items
            else ""
        ),
        encoding="utf-8",
    )
    (target_dir / "blind_judge_key.json").write_text(
        json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


# ---------------------------------------------------------------------------
# Offline Blind Judgment Aggregation (`--aggregate-judgments`)
# ---------------------------------------------------------------------------


def _dcg_at_k(grades: Sequence[float], k: int = 10) -> float:
    sliced = list(grades[:k])
    if not sliced:
        return 0.0
    total = 0.0
    for idx, rel in enumerate(sliced):
        gain = (2.0 ** float(rel)) - 1.0
        discount = math.log2(idx + 2.0)
        total += gain / discount
    return total


def compute_ndcg_at_k(ordered_grades: Sequence[float], ideal_pool_grades: Sequence[float], k: int = 10) -> float:
    dcg = _dcg_at_k(ordered_grades, k=k)
    ideal_sorted = sorted((float(g) for g in ideal_pool_grades), reverse=True)
    idcg = _dcg_at_k(ideal_sorted, k=k)
    return (dcg / idcg) if idcg > 1e-9 else 0.0


def compute_cohens_kappa(
    y1: Sequence[int],
    y2: Sequence[int],
    *,
    categories: Sequence[int] = (0, 1, 2, 3),
    quadratic_weights: bool = False,
) -> float:
    """Compute unweighted or quadratic-weighted Cohen's kappa over paired integer ratings."""
    if len(y1) != len(y2):
        raise ValueError(f"Mismatched rating vector lengths: {len(y1)} != {len(y2)}")
    n = len(y1)
    if n == 0:
        return 0.0

    cats = list(categories)
    k = len(cats)
    cat_to_idx = {c: i for i, c in enumerate(cats)}

    conf = [[0.0 for _ in range(k)] for _ in range(k)]
    for a, b in zip(y1, y2):
        conf[cat_to_idx[a]][cat_to_idx[b]] += 1.0

    row_sums = [sum(conf[i]) for i in range(k)]
    col_sums = [sum(conf[i][j] for i in range(k)) for j in range(k)]
    max_dist_sq = float((k - 1) ** 2) if k > 1 else 1.0

    obs_disagree = 0.0
    exp_disagree = 0.0
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            w = (((i - j) ** 2) / max_dist_sq) if quadratic_weights else 1.0
            obs_disagree += w * (conf[i][j] / n)
            exp_disagree += w * ((row_sums[i] * col_sums[j]) / (n * n))

    if exp_disagree <= 1e-12:
        return 1.0 if obs_disagree <= 1e-12 else 0.0
    return float(1.0 - (obs_disagree / exp_disagree))


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for pos in range(i, j + 1):
            ranks[indexed[pos][0]] = avg_rank
        i = j + 1
    return ranks


def compute_spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute tie-aware Spearman rank correlation coefficient without scipy dependency."""
    if len(x) != len(y):
        raise ValueError(f"Mismatched vector lengths for Spearman rho: {len(x)} != {len(y)}")
    n = len(x)
    if n < 2:
        return 0.0

    rx = _average_ranks(x)
    ry = _average_ranks(y)
    mx = sum(rx) / n
    my = sum(ry) / n

    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    denom = math.sqrt(vx * vy)
    if denom <= 1e-12:
        return 0.0
    return float(max(-1.0, min(1.0, cov / denom)))


def _validate_grade(raw_grade: Any, *, location: str) -> int:
    if isinstance(raw_grade, bool) or not isinstance(raw_grade, int):
        raise ValueError(f"Invalid `grade` at {location}: expected integer in {{0,1,2,3}}, got {raw_grade!r}")
    if raw_grade not in (0, 1, 2, 3):
        raise ValueError(f"Out-of-range `grade` at {location}: expected 0..3, got {raw_grade}")
    return raw_grade


def _parse_single_vote(
    vote_obj: Mapping[str, Any],
    *,
    default_judge_id: str,
    location: str,
) -> dict[str, Any]:
    judge_id = str(vote_obj.get("judge_id") or default_judge_id).strip()
    if not judge_id:
        raise ValueError(f"Empty `judge_id` at {location}")
    grade = _validate_grade(vote_obj.get("grade"), location=location)
    sem_rel = str(vote_obj.get("semantic_relation") or "").strip()
    hard_defect = str(vote_obj.get("hard_defect") or "无").strip()
    is_defective = bool(
        grade == 0
        or (hard_defect and hard_defect != "无")
        or sem_rel in ("合掌", "非对")
    )
    return {
        "judge_id": judge_id,
        "grade": grade,
        "semantic_relation": sem_rel,
        "hard_defect": hard_defect,
        "reading_mode": str(vote_obj.get("reading_mode") or "").strip(),
        "is_defective": is_defective,
    }


def load_blind_judgments(
    judgments_path: Path,
    *,
    valid_blind_ids: set[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Parse and strictly validate external blind judgment JSONL (`blind_item_id -> judge_id -> vote`)."""
    jpath = Path(judgments_path)
    if not jpath.is_file():
        raise FileNotFoundError(f"Judgments JSONL file not found: {jpath}")

    raw_text = jpath.read_text(encoding="utf-8")
    by_item: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    parsed_rows = 0

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        loc = f"{jpath}:{line_no}"
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON at {loc}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {loc}, got {type(obj).__name__}")

        blind_id = obj.get("blind_item_id")
        if not isinstance(blind_id, str) or not blind_id.strip():
            raise ValueError(f"Missing or invalid `blind_item_id` at {loc}")
        blind_id = blind_id.strip()
        if blind_id not in valid_blind_ids:
            raise ValueError(f"Unknown `blind_item_id` {blind_id!r} at {loc} (not present in blind_judge_key.json)")

        if "judgments" in obj:
            nested = obj["judgments"]
            if not isinstance(nested, list) or not nested:
                raise ValueError(f"`judgments` must be a non-empty list at {loc}")
            for v_idx, v_obj in enumerate(nested):
                if not isinstance(v_obj, dict):
                    raise ValueError(f"Expected dict inside `judgments[{v_idx}]` at {loc}")
                vote = _parse_single_vote(v_obj, default_judge_id=f"judge_{v_idx + 1}", location=f"{loc}[{v_idx}]")
                jid = vote["judge_id"]
                if jid in by_item[blind_id]:
                    raise ValueError(f"Duplicate judgment for ({blind_id!r}, {jid!r}) at {loc}")
                by_item[blind_id][jid] = vote
                parsed_rows += 1
        else:
            vote = _parse_single_vote(obj, default_judge_id="default", location=loc)
            jid = vote["judge_id"]
            if jid in by_item[blind_id]:
                raise ValueError(f"Duplicate judgment for ({blind_id!r}, {jid!r}) at {loc}")
            by_item[blind_id][jid] = vote
            parsed_rows += 1

    if parsed_rows == 0 or not by_item:
        raise ValueError(f"Judgments file {jpath} contains zero valid judgment entries")

    return dict(by_item)


def _adjudicate_item_votes(votes_by_judge: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    votes = list(votes_by_judge.values())
    grades = [int(v["grade"]) for v in votes]
    mean_grade = sum(grades) / len(grades)

    # Majority vote; tie breaks conservatively toward floor(mean_grade + 1e-9)
    cnt = Counter(grades)
    top_freq = max(cnt.values())
    winners = [g for g, f in cnt.items() if f == top_freq]
    if len(winners) == 1:
        consensus_grade = winners[0]
    else:
        consensus_grade = int(math.floor(mean_grade + 1e-9))

    defect_votes = sum(1 for v in votes if v["is_defective"])
    consensus_defective = bool(consensus_grade == 0 or (defect_votes * 2 >= len(votes)))
    if consensus_defective and consensus_grade > 0 and all(v["is_defective"] for v in votes):
        consensus_grade = 0

    rel_counter = Counter(str(v["semantic_relation"]) for v in votes if v.get("semantic_relation"))
    consensus_rel = rel_counter.most_common(1)[0][0] if rel_counter else ""

    hd_counter = Counter(
        str(v["hard_defect"]) for v in votes if v.get("hard_defect") and v.get("hard_defect") != "无"
    )
    consensus_hd = hd_counter.most_common(1)[0][0] if hd_counter else "无"

    return {
        "judge_count": len(votes),
        "grades_by_judge": {jid: int(v["grade"]) for jid, v in sorted(votes_by_judge.items())},
        "mean_grade": round(mean_grade, 4),
        "consensus_grade": int(consensus_grade),
        "consensus_defective": consensus_defective,
        "consensus_relation": consensus_rel,
        "consensus_hard_defect": consensus_hd,
    }


def _compute_judged_slice_metrics(
    judged_items: Sequence[Mapping[str, Any]],
    *,
    high_score_threshold: float = DEFAULT_HIGH_SCORE_THRESHOLD,
) -> dict[str, Any]:
    if not judged_items:
        return {"judged_queries": 0, "judged_candidates": 0}

    by_query: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for it in judged_items:
        by_query[str(it["query_id"])].append(it)

    top1_total = 0
    top1_pass_ge2 = 0
    top1_accept_ge1 = 0
    top10_total = 0
    top10_good_ge2 = 0
    ndcg10_list: list[float] = []

    for qid, q_items in sorted(by_query.items()):
        q_sorted = sorted(q_items, key=lambda x: int(x["orig_rank"]))
        top1_cands = [x for x in q_sorted if int(x["orig_rank"]) == 1]
        if top1_cands:
            c1 = top1_cands[0]
            top1_total += 1
            if int(c1["consensus_grade"]) >= 2 and not bool(c1["consensus_defective"]):
                top1_pass_ge2 += 1
            if int(c1["consensus_grade"]) >= 1 and not bool(c1["consensus_defective"]):
                top1_accept_ge1 += 1

        top10_cands = [x for x in q_sorted if int(x["orig_rank"]) <= 10]
        for c in top10_cands:
            top10_total += 1
            if int(c["consensus_grade"]) >= 2 and not bool(c["consensus_defective"]):
                top10_good_ge2 += 1

        if top10_cands:
            ordered_grades = [
                0.0 if bool(c["consensus_defective"]) else float(c["consensus_grade"])
                for c in top10_cands
            ]
            ideal_pool = [
                0.0 if bool(c["consensus_defective"]) else float(c["consensus_grade"])
                for c in q_sorted
            ]
            ndcg10_list.append(compute_ndcg_at_k(ordered_grades, ideal_pool, k=10))

    high_or_gong_total = 0
    catastrophic_fp_cnt = 0
    for it in judged_items:
        sc = float(it["total_score"])
        styles_set = set(it.get("styles") or ())
        if sc >= high_score_threshold or STYLE_GONGDUI in styles_set:
            high_or_gong_total += 1
            if int(it["consensus_grade"]) == 0 or bool(it["consensus_defective"]):
                catastrophic_fp_cnt += 1

    return {
        "judged_queries": len(by_query),
        "judged_candidates": len(judged_items),
        "top1_evaluated": top1_total,
        "top1_pass_rate": round(top1_pass_ge2 / top1_total, 4) if top1_total else 0.0,
        "top1_acceptable_rate_ge1": round(top1_accept_ge1 / top1_total, 4) if top1_total else 0.0,
        "top10_good_rate": round(top10_good_ge2 / top10_total, 4) if top10_total else 0.0,
        "ndcg_at_10": round(statistics.fmean(ndcg10_list), 4) if ndcg10_list else 0.0,
        "high_or_gongdui_evaluated": high_or_gong_total,
        "catastrophic_fp_count": catastrophic_fp_cnt,
        "catastrophic_fp_rate": (
            round(catastrophic_fp_cnt / high_or_gong_total, 4) if high_or_gong_total else 0.0
        ),
    }


def aggregate_blind_judgments(
    judgments_path: Path,
    *,
    blind_key_path: Path,
    out_dir: Path | None = None,
    high_score_threshold: float = DEFAULT_HIGH_SCORE_THRESHOLD,
) -> dict[str, Any]:
    """Aggregate external blind judgments offline against `blind_judge_key.json`."""
    kpath = Path(blind_key_path)
    if not kpath.is_file():
        raise FileNotFoundError(f"Blind judge mapping key file not found: {kpath}")

    key_payload = json.loads(kpath.read_text(encoding="utf-8"))
    items_map = key_payload.get("items")
    if not isinstance(items_map, dict) or not items_map:
        raise ValueError(f"Invalid or empty `items` mapping in {kpath}")

    raw_votes = load_blind_judgments(judgments_path, valid_blind_ids=set(items_map.keys()))

    merged_items: list[dict[str, Any]] = []
    all_judge_ids: set[str] = set()

    for blind_id in sorted(raw_votes.keys()):
        votes_for_id = raw_votes[blind_id]
        all_judge_ids.update(votes_for_id.keys())
        adj = _adjudicate_item_votes(votes_for_id)
        meta = dict(items_map[blind_id])
        meta.update(adj)
        merged_items.append(meta)

    sorted_judges = sorted(all_judge_ids)
    pairwise_agreements: list[dict[str, Any]] = []
    for i in range(len(sorted_judges)):
        for j in range(i + 1, len(sorted_judges)):
            ja, jb = sorted_judges[i], sorted_judges[j]
            shared = [
                it
                for it in merged_items
                if ja in it["grades_by_judge"] and jb in it["grades_by_judge"]
            ]
            if not shared:
                continue
            ya = [int(it["grades_by_judge"][ja]) for it in shared]
            yb = [int(it["grades_by_judge"][jb]) for it in shared]
            ya_bin = [1 if g >= 2 else 0 for g in ya]
            yb_bin = [1 if g >= 2 else 0 for g in yb]
            pairwise_agreements.append(
                {
                    "pair": f"{ja}_vs_{jb}",
                    "shared_items": len(shared),
                    "cohens_kappa": round(compute_cohens_kappa(ya, yb, categories=(0, 1, 2, 3)), 4),
                    "weighted_cohens_kappa": round(
                        compute_cohens_kappa(ya, yb, categories=(0, 1, 2, 3), quadratic_weights=True), 4
                    ),
                    "binary_pass_kappa": round(compute_cohens_kappa(ya_bin, yb_bin, categories=(0, 1)), 4),
                    "spearman_rho": round(
                        compute_spearman_rho([float(v) for v in ya], [float(v) for v in yb]), 4
                    ),
                }
            )

    if pairwise_agreements:
        inter_judge_summary: dict[str, Any] = {
            "judge_ids": sorted_judges,
            "judge_count": len(sorted_judges),
            "cohens_kappa": round(statistics.fmean(p["cohens_kappa"] for p in pairwise_agreements), 4),
            "weighted_cohens_kappa": round(
                statistics.fmean(p["weighted_cohens_kappa"] for p in pairwise_agreements), 4
            ),
            "binary_pass_kappa": round(statistics.fmean(p["binary_pass_kappa"] for p in pairwise_agreements), 4),
            "spearman_rho": round(statistics.fmean(p["spearman_rho"] for p in pairwise_agreements), 4),
            "pairwise": pairwise_agreements,
        }
    else:
        inter_judge_summary = {
            "judge_ids": sorted_judges,
            "judge_count": len(sorted_judges),
            "cohens_kappa": None,
            "weighted_cohens_kappa": None,
            "binary_pass_kappa": None,
            "spearman_rho": None,
            "pairwise": [],
        }

    sys_scores = [float(it["total_score"]) for it in merged_items]
    judge_means = [float(it["mean_grade"]) for it in merged_items]
    sys_vs_judge_spearman = round(compute_spearman_rho(sys_scores, judge_means), 4)

    # Tag-level agreement checks (Issue #11 §8.2 #4)
    gong_items = [it for it in merged_items if STYLE_GONGDUI in set(it.get("styles") or ())]
    jiedui_items = [it for it in merged_items if STYLE_JIEDUI in set(it.get("styles") or ())]
    fandui_items = [it for it in merged_items if STYLE_FANDUI in set(it.get("styles") or ())]
    hezhang_items = [it for it in merged_items if DEFECT_FULL_HEZHANG in set(it.get("defects") or ())]

    tag_agreement = {
        "gongdui_pass_ge2_rate": (
            round(
                sum(1 for it in gong_items if it["consensus_grade"] >= 2 and not it["consensus_defective"])
                / len(gong_items),
                4,
            )
            if gong_items
            else None
        ),
        "gongdui_strict_eq3_rate": (
            round(sum(1 for it in gong_items if it["consensus_grade"] == 3) / len(gong_items), 4)
            if gong_items
            else None
        ),
        "jiedui_accepted_ge1_rate": (
            round(
                sum(1 for it in jiedui_items if it["consensus_grade"] >= 1 and not it["consensus_defective"])
                / len(jiedui_items),
                4,
            )
            if jiedui_items
            else None
        ),
        "fandui_relation_match_rate": (
            round(sum(1 for it in fandui_items if it["consensus_relation"] == "反对") / len(fandui_items), 4)
            if fandui_items
            else None
        ),
        "hezhang_defect_match_rate": (
            round(
                sum(
                    1
                    for it in hezhang_items
                    if it["consensus_relation"] == "合掌" or it["consensus_hard_defect"] == "全句合掌"
                )
                / len(hezhang_items),
                4,
            )
            if hezhang_items
            else None
        ),
    }

    overall_metrics = _compute_judged_slice_metrics(merged_items, high_score_threshold=high_score_threshold)
    slices = {
        "by_length": {
            str(L): _compute_judged_slice_metrics(
                [it for it in merged_items if int(it["length"]) == L],
                high_score_threshold=high_score_threshold,
            )
            for L in VALID_LENGTHS
        },
        "by_source": {
            src: _compute_judged_slice_metrics(
                [it for it in merged_items if str(it["source"]) == src],
                high_score_threshold=high_score_threshold,
            )
            for src in sorted({str(it["source"]) for it in merged_items})
        },
        "by_corpus": {
            "in_corpus": _compute_judged_slice_metrics(
                [it for it in merged_items if bool(it["in_corpus"])],
                high_score_threshold=high_score_threshold,
            ),
            "ood": _compute_judged_slice_metrics(
                [it for it in merged_items if not bool(it["in_corpus"])],
                high_score_threshold=high_score_threshold,
            ),
        },
    }

    result: dict[str, Any] = {
        "metadata": {
            "judgments_path": str(judgments_path),
            "judgments_sha256": sha256_file(Path(judgments_path)),
            "blind_key_path": str(blind_key_path),
            "high_score_threshold": high_score_threshold,
            "total_blind_items_in_key": len(items_map),
            "judged_blind_items": len(merged_items),
            "coverage_rate": round(len(merged_items) / len(items_map), 4),
        },
        "overall": overall_metrics,
        "inter_judge_agreement": inter_judge_summary,
        "system_vs_judge_spearman": sys_vs_judge_spearman,
        "tag_agreement": tag_agreement,
        "slices": slices,
    }

    target_out = Path(out_dir) if out_dir is not None else kpath.parent
    target_out.mkdir(parents=True, exist_ok=True)
    (target_out / "judgment_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    md_lines = [
        "# Cento 外部盲评离线聚合报告",
        "",
        f"- **盲评覆盖度**：`{len(merged_items)} / {len(items_map)}` ({result['metadata']['coverage_rate']:.1%})",
        f"- **Top-1 合格率 (`grade >= 2` 无硬病)**：`{overall_metrics['top1_pass_rate']:.2%}`（含变格 `>=1`：`{overall_metrics['top1_acceptable_rate_ge1']:.2%}`）",
        f"- **Top-10 优良率**：`{overall_metrics['top10_good_rate']:.2%}` | **nDCG@10**：`{overall_metrics['ndcg_at_10']:.4f}`",
        f"- **高分误判率 (`catastrophic_fp_rate`)**：`{overall_metrics['catastrophic_fp_rate']:.2%}` ({overall_metrics['catastrophic_fp_count']} / {overall_metrics['high_or_gongdui_evaluated']})",
        f"- **系统总分 vs 盲评均分 Spearman ρ**：`{sys_vs_judge_spearman:.4f}`",
        f"- **多裁判一致性**：Cohen's κ = `{inter_judge_summary['cohens_kappa']}`，加权 κ_w = `{inter_judge_summary['weighted_cohens_kappa']}`，Spearman ρ = `{inter_judge_summary['spearman_rho']}`",
        "",
    ]
    (target_out / "judgment_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Cento external generalization evaluation & offline blind-judge pipeline (Issue #11 §8)."
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=DEFAULT_QUERIES_PATH,
        help=f"Input evaluation queries JSONL (default: {DEFAULT_QUERIES_PATH})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N queries (interleaved strata keep prefix balanced)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output run directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--high-score-threshold",
        type=float,
        default=DEFAULT_HIGH_SCORE_THRESHOLD,
        help="Score threshold for extra rank > 10 candidates and catastrophic FP audit (default: 0.85)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for blind candidate shuffling")
    parser.add_argument(
        "--disable-channel-c",
        action="store_true",
        help="Disable optional BERT-CCPoem C-channel ANN recall (`C=0` quickstart mode)",
    )
    parser.add_argument(
        "--aggregate-judgments",
        type=Path,
        default=None,
        help="Offline aggregation mode: path to completed blind judgment JSONL (zero external API calls)",
    )
    parser.add_argument(
        "--blind-key",
        type=Path,
        default=None,
        help="Path to blind_judge_key.json for --aggregate-judgments (default: <out-dir>/blind_judge_key.json)",
    )
    parser.add_argument("--db", type=Path, default=None, help="Optional override for corpus.sqlite")
    parser.add_argument("--weights", type=Path, default=None, help="Optional override for config/weights.json")
    parser.add_argument("--buckets-dir", type=Path, default=None, help="Optional override for buckets dir")
    parser.add_argument("--models-dir", type=Path, default=None, help="Optional override for models dir")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.aggregate_judgments is not None:
        key_path = args.blind_key if args.blind_key is not None else (Path(args.out_dir) / "blind_judge_key.json")
        agg = aggregate_blind_judgments(
            args.aggregate_judgments,
            blind_key_path=key_path,
            out_dir=args.out_dir,
            high_score_threshold=args.high_score_threshold,
        )
        print(
            json.dumps(
                {
                    "mode": "aggregate_judgments",
                    "out_dir": str(args.out_dir),
                    "overall": agg["overall"],
                    "inter_judge_agreement": agg["inter_judge_agreement"],
                    "system_vs_judge_spearman": agg["system_vs_judge_spearman"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    summary = run_engine_evaluation(
        queries_path=args.queries,
        out_dir=args.out_dir,
        limit=args.limit,
        high_score_threshold=args.high_score_threshold,
        seed=args.seed,
        disable_channel_c=bool(args.disable_channel_c),
        db_path=args.db,
        weights_path=args.weights,
        buckets_dir=args.buckets_dir,
        models_dir=args.models_dir,
    )
    print(
        json.dumps(
            {
                "mode": "evaluate",
                "out_dir": str(args.out_dir),
                "metadata": summary["metadata"],
                "overall": summary["overall"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
