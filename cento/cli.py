"""Cento CLI entrypoint (`python -m cento.cli`) for M7 Hypercorn serving & load benchmarking."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import httpx
from hypercorn.asyncio import serve as hypercorn_serve
from hypercorn.config import Config as HypercornConfig

from cento.constants import BUCKETS_DIR, CORPUS_DB_PATH, FEEDBACK_DB_PATH, MODELS_DIR, WEIGHTS_JSON_PATH
from cento.server.app import DEFAULT_WEB_DIST_DIR, create_app
from cento.server.engine import CentoEngine, default_intra_op_threads
from cento.server.store import open_ro_connection

BENCH_SAMPLE_QUERIES: tuple[str, ...] = (
    "天馬來出月支窟",
    "中巴之東巴東山",
    "山光悅鳥性",
    "潭影空人心",
    "無邊落木蕭蕭下",
    "鳥鳴山更幽",
    "身無彩鳳雙飛翼",
    "即從巴峽穿巫峽",
    "兩個黃鸝鳴翠柳",
    "明月松間照",
    "大漠孤煙直",
    "星垂平野闊",
)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _load_diverse_bench_queries(db_path: Path, count: int) -> list[str]:
    """Sample `count` distinct 5/7-char queries from `corpus.sqlite` to defeat LRU cache inflation."""
    queries: list[str] = list(BENCH_SAMPLE_QUERIES)
    seen = set(queries)
    if db_path.is_file() and len(queries) < count:
        conn = open_ro_connection(db_path)
        try:
            total_row = conn.execute("SELECT MAX(line_id) AS max_id FROM lines").fetchone()
            max_id = int(total_row["max_id"] or 0) if total_row else 0
            if max_id > 0:
                step = max(1, max_id // (count * 2))
                probe_ids = list(range(17, max_id, step))[: count * 3]
                placeholders = ",".join("?" for _ in probe_ids)
                for row in conn.execute(
                    f"SELECT COALESCE(norm_text, text) AS t FROM lines WHERE line_id IN ({placeholders})",
                    probe_ids,
                ):
                    t = str(row["t"] or "")
                    if len(t) in (5, 7) and t not in seen:
                        seen.add(t)
                        queries.append(t)
                        if len(queries) >= count:
                            break
        finally:
            conn.close()
    return queries[:count] if len(queries) >= count else [
        queries[i % len(queries)] for i in range(count)
    ]


async def _run_serve(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    engine = CentoEngine(
        db_path=args.db,
        weights_path=args.weights,
        buckets_dir=args.buckets_dir,
        models_dir=args.models_dir,
        intra_op_num_threads=args.threads,
        rerank_concurrency=args.rerank_concurrency,
        rerank_timeout_sec=args.rerank_timeout,
    )
    app = create_app(
        engine=engine,
        dist_dir=args.dist_dir,
        warmup_on_start=not args.no_warmup,
    )

    h_cfg = HypercornConfig()
    h_cfg.bind = [f"{args.host}:{args.port}"]
    h_cfg.workers = 1  # Single-process async worker sharing memory-resident indexes (§8.1)
    h_cfg.keep_alive_timeout = 65.0
    h_cfg.graceful_timeout = 10.0
    h_cfg.accesslog = None if args.quiet else "-"
    h_cfg.errorlog = "-"

    logging.getLogger("cento.cli").info(
        "Starting Cento Hypercorn server on http://%s:%d (ONNX threads=%d, rerank_sem=%d)",
        args.host,
        args.port,
        engine.intra_op_threads,
        engine.rerank_concurrency,
    )
    await hypercorn_serve(app, h_cfg)
    return 0


async def _single_sse_probe(
    client: httpx.AsyncClient,
    url: str,
    query: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttfb_ms: float | None = None
    total_ms: float = 0.0
    degraded = False
    cand_count = 0
    events_seen: list[str] = []

    async with client.stream("POST", f"{url.rstrip('/')}/api/search", json={"query": query}) as resp:
        resp.raise_for_status()
        current_event = ""
        async for line in resp.aiter_lines():
            if ttfb_ms is None and line:
                ttfb_ms = (time.perf_counter() - t0) * 1000.0
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
                events_seen.append(current_event)
            elif line.startswith("data:") and current_event == "rerank":
                payload = json.loads(line.split(":", 1)[1].strip())
                degraded = bool(payload.get("degraded", False))
                cand_count = len(payload.get("candidates", []))

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ttfb_ms": ttfb_ms if ttfb_ms is not None else total_ms,
        "total_ms": total_ms,
        "degraded": degraded,
        "candidates": cand_count,
        "events": events_seen,
    }


async def _run_bench(args: argparse.Namespace) -> int:
    """Execute concurrent SSE load benchmark verifying §7 & §8.4 latency budgets."""
    concurrency = max(1, int(args.concurrency))
    total_requests = max(concurrency, int(args.requests))
    base_url = args.url.rstrip("/")
    queries = _load_diverse_bench_queries(Path(args.db), total_requests)

    sem = asyncio.Semaphore(concurrency)
    results: list[dict[str, Any]] = []

    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency * 2)
    async with httpx.AsyncClient(limits=limits, timeout=15.0) as client:
        health_resp = await client.get(f"{base_url}/healthz")
        health_resp.raise_for_status()
        health_before = health_resp.json()

        async def _worker(req_idx: int) -> None:
            q = queries[req_idx]
            async with sem:
                res = await _single_sse_probe(client, base_url, q)
                results.append(res)

        t_start = time.perf_counter()
        await asyncio.gather(*(_worker(i) for i in range(total_requests)))
        wall_sec = time.perf_counter() - t_start

        health_after = (await client.get(f"{base_url}/healthz")).json()

    ttfbs = sorted(float(r["ttfb_ms"]) for r in results)
    totals = sorted(float(r["total_ms"]) for r in results)
    degraded_cnt = sum(1 for r in results if r["degraded"])

    summary = {
        "concurrency": concurrency,
        "requests": total_requests,
        "distinct_queries": len(set(queries)),
        "wall_sec": round(wall_sec, 3),
        "rps": round(total_requests / max(wall_sec, 1e-6), 2),
        "ttfb_ms": {
            "p50": round(_percentile(ttfbs, 50), 2),
            "p95": round(_percentile(ttfbs, 95), 2),
            "max": round(max(ttfbs), 2),
            "mean": round(statistics.fmean(ttfbs), 2),
        },
        "full_rerank_ms": {
            "p50": round(_percentile(totals, 50), 2),
            "p95": round(_percentile(totals, 95), 2),
            "max": round(max(totals), 2),
            "mean": round(statistics.fmean(totals), 2),
        },
        "degraded_count": degraded_cnt,
        "rss_mb_before": health_before.get("rss_mb"),
        "rss_mb_after": health_after.get("rss_mb"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.strict:
        if summary["ttfb_ms"]["p95"] >= 150.0:
            print(f"FAIL: SSE TTFB p95 {summary['ttfb_ms']['p95']}ms >= 150ms", file=sys.stderr)
            return 1
        if summary["full_rerank_ms"]["p95"] >= 1200.0:
            print(
                f"FAIL: Full rerank p95 {summary['full_rerank_ms']['p95']}ms >= 1200ms",
                file=sys.stderr,
            )
            return 1
        if float(summary["rss_mb_after"] or 0.0) >= 2560.0:
            print(
                f"FAIL: Steady-state RSS {summary['rss_mb_after']} MB >= 2560.0 MB",
                file=sys.stderr,
            )
            return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    env_host = os.environ.get("CENTO_HOST", "0.0.0.0")
    env_port = int(os.environ.get("CENTO_PORT", "8000"))

    parser = argparse.ArgumentParser(prog="cento", description="Cento Classical Poetry Couplet Server CLI")
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Start Quart + Hypercorn single-process async SSE server")
    p_serve.add_argument("--host", default=env_host, help=f"Bind host (default: {env_host})")
    p_serve.add_argument("--port", type=int, default=env_port, help=f"Bind port (default: {env_port})")
    p_serve.add_argument("--db", default=None, help="Path to read-only corpus.sqlite")
    p_serve.add_argument("--weights", default=None, help="Path to config/weights.json")
    p_serve.add_argument("--buckets-dir", default=None, help="Path to 4-bucket index dir")
    p_serve.add_argument("--models-dir", default=None, help="Path to ONNX INT8 models dir")
    p_serve.add_argument("--dist-dir", default=str(DEFAULT_WEB_DIST_DIR), help="Path to web/dist static assets")
    p_serve.add_argument(
        "--threads",
        type=int,
        default=default_intra_op_threads(),
        help="ONNX Runtime intra_op_num_threads (default: max(1, cpu_count // 2))",
    )
    p_serve.add_argument("--rerank-concurrency", type=int, default=2, help="Rerank semaphore limit (default: 2)")
    p_serve.add_argument("--rerank-timeout", type=float, default=1.5, help="Semaphore timeout seconds (default: 1.5)")
    p_serve.add_argument("--no-warmup", action="store_true", help="Skip startup warmup")
    p_serve.add_argument("--quiet", action="store_true", help="Disable per-request access logs")
    p_serve.add_argument("--debug", action="store_true", help="Enable debug logging")

    p_bench = sub.add_parser("bench", help="Run 10-concurrency SSE TTFB & p95 latency benchmark")
    p_bench.add_argument("--url", default=f"http://127.0.0.1:{env_port}", help="Running Cento server URL")
    p_bench.add_argument("--db", default=str(CORPUS_DB_PATH), help="Path to corpus.sqlite for diverse sampling")
    p_bench.add_argument("--concurrency", type=int, default=10, help="Concurrent SSE streams (default: 10)")
    p_bench.add_argument("--requests", type=int, default=60, help="Total search requests (default: 60)")
    p_bench.add_argument("--strict", action="store_true", help="Exit non-zero if p95 >= 1.2s or TTFB >= 150ms")

    p_fb = sub.add_parser("feedback-tune", help="Calibrate weights & export hard negatives from user feedback.sqlite")
    p_fb.add_argument("--feedback-db", default=str(FEEDBACK_DB_PATH), help="Path to feedback.sqlite")
    p_fb.add_argument("--db", default=str(CORPUS_DB_PATH), help="Path to read-only corpus.sqlite")
    p_fb.add_argument("--models-dir", default=str(MODELS_DIR), help="Path to ONNX models dir")
    p_fb.add_argument("--output-weights", default=None, help="Optional target weights.json path")
    p_fb.add_argument("--hard-negatives-out", default=None, help="Output JSON path for hard negatives")
    p_fb.add_argument("--trials", type=int, default=80, help="Optuna trial budget (default: 80)")
    p_fb.add_argument("--apply", action="store_true", help="Write calibrated weights directly to config/weights.json")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args or raw_args[0].startswith("-"):
        raw_args = ["serve", *raw_args]
    args = parser.parse_args(raw_args)

    if args.command == "bench":
        return asyncio.run(_run_bench(args))
    if args.command == "feedback-tune":
        from cento.scoring.feedback_tuner import run_feedback_tuning

        report = run_feedback_tuning(
            feedback_db_path=args.feedback_db,
            corpus_db_path=args.db,
            models_dir=args.models_dir,
            output_weights_path=args.output_weights,
            hard_negatives_out=args.hard_negatives_out,
            n_trials=args.trials,
            apply_weights=bool(args.apply),
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    return asyncio.run(_run_serve(args))


if __name__ == "__main__":
    raise SystemExit(main())
