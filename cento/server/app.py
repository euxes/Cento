"""Quart HTTP & Server-Sent Events (SSE) application (`cento/server/app.py`).

Endpoints (§8.2):
- `POST /api/search` (`text/event-stream`): 3-stage SSE stream (`profile` -> `recall` -> `rerank`)
- `GET /api/explain?up=...&down=...`: Dual-line Free Couplet Evaluator (with tail-tone critique)
- `GET /api/line/<line_id>`: Full source poem context, highlighted line, Yingkui Lvsui & variants
- `GET /api/weights`: Calibration parameters & slider domains (`config/weights.json`)
- `GET /healthz` and `GET /api/stats`: RSS MB, warmup status, 4-bucket counts, cache hit rates, corpus totals
- Static SPA serving from `web/dist/` with pre-compressed `.br` / `.gz` content negotiation.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import json
import logging
import mimetypes
from pathlib import Path
from typing import Any

from quart import Quart, Response, jsonify, request, stream_with_context

from cento.constants import PROJECT_ROOT
from cento.server.engine import CentoEngine
from cento.server.schemas import ValidationError, validate_couplet_pair, validate_poem_line
from cento.server.store import close_connections, fetch_line_detail

logger = logging.getLogger("cento.server.app")

DEFAULT_WEB_DIST_DIR: Path = PROJECT_ROOT / "web" / "dist"

_EXPLICIT_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".png": "image/png",
    ".webp": "image/webp",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
    ".wasm": "application/wasm",
}


def _guess_mime_type(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    if ext in _EXPLICIT_MIME_TYPES:
        return _EXPLICIT_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(file_path))
    return guessed or "application/octet-stream"


def _json_error(code: str, message: str, status_code: int, detail: dict[str, Any] | None = None) -> Response:
    resp = jsonify(
        {
            "error": code,
            "message": message,
            "detail": detail or {},
        }
    )
    resp.status_code = status_code
    return resp


def _format_sse_frame(event_name: str, payload: dict[str, Any]) -> bytes:
    compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_name}\ndata: {compact}\n\n".encode("utf-8")


def _serve_static_file(target_file: Path, *, immutable: bool = False, no_cache: bool = False) -> Response:
    """Serve `target_file`, negotiating pre-compressed `.br` or `.gz` siblings when available."""
    accept_enc = request.headers.get("Accept-Encoding", "")
    accepted_tokens = {
        tok.split(";", 1)[0].strip().lower()
        for tok in accept_enc.split(",")
        if tok.strip()
    }

    chosen_path = target_file
    content_encoding: str | None = None

    br_candidate = Path(f"{target_file}.br")
    gz_candidate = Path(f"{target_file}.gz")

    if "br" in accepted_tokens and br_candidate.is_file():
        chosen_path = br_candidate
        content_encoding = "br"
    elif "gzip" in accepted_tokens and gz_candidate.is_file():
        chosen_path = gz_candidate
        content_encoding = "gzip"

    body = chosen_path.read_bytes()
    mime_type = _guess_mime_type(target_file)

    if no_cache:
        cache_control = "no-cache"
    elif immutable:
        cache_control = "public, max-age=31536000, immutable"
    else:
        cache_control = "public, max-age=3600"

    headers: dict[str, str] = {
        "Cache-Control": cache_control,
        "Vary": "Accept-Encoding",
        "X-Content-Type-Options": "nosniff",
    }
    if content_encoding is not None:
        headers["Content-Encoding"] = content_encoding

    return Response(body, status=200, content_type=mime_type, headers=headers)


def create_app(
    engine: CentoEngine | None = None,
    *,
    dist_dir: Path | str | None = None,
    warmup_on_start: bool = True,
    **engine_kwargs: Any,
) -> Quart:
    """Create and configure the Cento Quart application."""
    app = Quart(__name__, static_folder=None)
    app.config["JSON_AS_ASCII"] = False
    app.config["RESPONSE_TIMEOUT"] = 60

    resolved_dist = Path(dist_dir).resolve() if dist_dir is not None else DEFAULT_WEB_DIST_DIR.resolve()
    state: dict[str, Any] = {"engine": engine}

    def _get_engine() -> CentoEngine:
        eng: CentoEngine | None = state.get("engine")
        if eng is None:
            eng = CentoEngine(**engine_kwargs)
            state["engine"] = eng
        return eng

    @app.before_serving
    async def _startup() -> None:
        eng = _get_engine()
        if warmup_on_start and not eng.warmed_up:
            await eng.warmup()

    @app.after_serving
    async def _shutdown() -> None:
        eng: CentoEngine | None = state.get("engine")
        if eng is not None:
            eng.close()
        close_connections()

    @app.after_request
    async def _attach_cors_headers(resp: Response) -> Response:
        resp.headers.setdefault("Access-Control-Allow-Origin", "*")
        resp.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        resp.headers.setdefault("Access-Control-Allow-Headers", "Content-Type, Accept")
        resp.headers.setdefault("Access-Control-Expose-Headers", "X-Cento-Degraded")
        return resp

    @app.errorhandler(ValidationError)
    async def _handle_validation_error(err: ValidationError) -> Response:
        return _json_error(err.code, err.message, err.status_code, err.detail)

    # ------------------------------------------------------------------
    # API Routes
    # ------------------------------------------------------------------

    @app.route("/api/<path:_any>", methods=["OPTIONS"])
    async def api_cors_preflight(_any: str) -> Response:
        return Response(b"", status=204)

    @app.post("/api/search")
    async def api_search() -> Response:
        payload = await request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _json_error(
                "invalid_json",
                "請求體必須為合法 JSON 對象（需包含 query 字串）",
                400,
            )

        raw_query = payload.get("query")
        flip_role = payload.get("flip_role", False)
        strict_topo = payload.get("strict_topo", False)
        if not isinstance(flip_role, bool):
            return _json_error(
                "invalid_type",
                "欄位 flip_role 必須為布爾值",
                400,
                {"field": "flip_role"},
            )
        if not isinstance(strict_topo, bool):
            return _json_error(
                "invalid_type",
                "欄位 strict_topo 必須為布爾值",
                400,
                {"field": "strict_topo"},
            )

        # Synchronous validation BEFORE starting 200 SSE stream so bad input yields clean HTTP 400
        clean_query = validate_poem_line(raw_query, field_name="query")
        eng = _get_engine()

        @stream_with_context
        async def _sse_generator() -> AsyncIterator[bytes]:
            async for event_name, event_payload in eng.stream_search(
                clean_query,
                flip_role=flip_role,
                strict_topo=strict_topo,
            ):
                yield _format_sse_frame(event_name, event_payload)

        headers = {
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        }
        if eng.degraded_mode:
            headers["X-Cento-Degraded"] = "true"

        resp = Response(
            _sse_generator(),
            status=200,
            content_type="text/event-stream; charset=utf-8",
            headers=headers,
        )
        resp.timeout = None  # Managed explicitly by engine timeout & client disconnect
        return resp

    @app.get("/api/explain")
    async def api_explain() -> Response:
        raw_up = request.args.get("up")
        raw_down = request.args.get("down")
        if raw_up is None or raw_down is None:
            missing = [k for k, v in (("up", raw_up), ("down", raw_down)) if v is None]
            return _json_error(
                "missing_parameter",
                "自由評聯需同時提供 up（上聯）與 down（下聯）查詢參數",
                400,
                {"missing": missing},
            )

        validate_couplet_pair(raw_up, raw_down)
        eng = _get_engine()
        result = await eng.explain_couplet(raw_up, raw_down)

        resp = jsonify(result)
        resp.status_code = 200
        if result.get("degraded"):
            resp.headers["X-Cento-Degraded"] = "true"
        return resp

    @app.get("/api/line/<raw_line_id>")
    async def api_line_detail(raw_line_id: str) -> Response:
        stripped = raw_line_id.strip()
        if not stripped.lstrip("-").isdigit():
            return _json_error(
                "invalid_line_id",
                f"無效的詩句編號: {raw_line_id!r}",
                400,
                {"line_id": raw_line_id},
            )
        line_id = int(stripped)
        if line_id < 0:
            return _json_error(
                "not_found",
                f"未找到詩句 line_id={line_id}",
                404,
                {"line_id": line_id},
            )

        eng = _get_engine()
        detail = await asyncio.to_thread(fetch_line_detail, line_id, eng.db_path)
        if detail is None:
            return _json_error(
                "not_found",
                f"未找到詩句 line_id={line_id}",
                404,
                {"line_id": line_id},
            )
        return jsonify(detail)

    @app.get("/api/weights")
    async def api_weights() -> Response:
        eng = _get_engine()
        payload = await asyncio.to_thread(eng.get_weights_payload)
        return jsonify(payload)

    @app.get("/api/feedback")
    async def api_get_feedback() -> Response:
        raw_query = request.args.get("query")
        eng = _get_engine()
        if raw_query is None or not raw_query.strip():
            stats = await asyncio.to_thread(eng.feedback_store.global_stats)
            return jsonify({"global_stats": stats})
        flip_role = request.args.get("flip_role", "false").lower() in ("1", "true", "yes")
        data = await asyncio.to_thread(
            eng.get_query_feedback_sync,
            raw_query,
            flip_role=flip_role,
        )
        return jsonify(data)

    @app.post("/api/feedback")
    async def api_post_feedback() -> Response:
        payload = await request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _json_error(
                "invalid_json",
                "請求體必須為合法 JSON 對象",
                400,
            )
        flip_role = payload.get("flip_role", False)
        if not isinstance(flip_role, bool):
            return _json_error(
                "invalid_type",
                "欄位 flip_role 必須為布爾值",
                400,
                {"field": "flip_role"},
            )
        eng = _get_engine()
        result = await asyncio.to_thread(
            eng.record_feedback_sync,
            raw_query=payload.get("query"),
            flip_role=flip_role,
            candidate_line_id=payload.get("candidate_line_id"),
            candidate_trad=payload.get("candidate_trad"),
            verdict=payload.get("verdict"),
            reason=payload.get("reason"),
            note=payload.get("note", ""),
        )
        return jsonify(result)

    @app.delete("/api/feedback")
    async def api_delete_feedback() -> Response:
        raw_query = request.args.get("query")
        if raw_query is None:
            payload = await request.get_json(silent=True)
            if isinstance(payload, dict):
                raw_query = payload.get("query")
        if raw_query is None:
            return _json_error(
                "missing_parameter",
                "重置評聯反饋需提供 query 參數",
                400,
                {"missing": ["query"]},
            )
        flip_arg = request.args.get("flip_role")
        flip_val: bool | None = None
        if flip_arg is not None:
            flip_val = flip_arg.lower() in ("1", "true", "yes")
        eng = _get_engine()
        result = await asyncio.to_thread(
            eng.clear_query_feedback_sync,
            raw_query,
            flip_role=flip_val,
        )
        return jsonify(result)

    @app.get("/healthz")
    async def healthz() -> Response:
        eng = _get_engine()
        snapshot = await asyncio.to_thread(eng.stats_snapshot)
        return jsonify(snapshot)

    @app.get("/api/stats")
    async def api_stats() -> Response:
        eng = _get_engine()
        snapshot = await asyncio.to_thread(eng.stats_snapshot)
        return jsonify(snapshot)

    @app.route("/api/<path:unknown_api>", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def api_not_found(unknown_api: str) -> Response:
        return _json_error(
            "endpoint_not_found",
            f"未知的 API 路徑: /api/{unknown_api}",
            404,
            {"path": f"/api/{unknown_api}"},
        )

    # ------------------------------------------------------------------
    # Static WebUI Assets (`web/dist/` with `.br` / `.gz` support)
    # ------------------------------------------------------------------

    @app.get("/")
    async def serve_index() -> Response:
        index_html = resolved_dist / "index.html"
        if not index_html.is_file():
            return _json_error(
                "frontend_not_built",
                "前端靜態資源尚未構建（缺少 web/dist/index.html）",
                503,
                {"dist_dir": str(resolved_dist)},
            )
        return await asyncio.to_thread(_serve_static_file, index_html, no_cache=True)

    @app.get("/<path:rel_path>")
    async def serve_static_or_spa(rel_path: str) -> Response:
        if not resolved_dist.is_dir():
            return _json_error(
                "frontend_not_built",
                "前端靜態資源目錄不存在",
                404,
                {"path": rel_path},
            )

        try:
            candidate = (resolved_dist / rel_path).resolve()
            is_inside = candidate.is_relative_to(resolved_dist)
        except ValueError:
            is_inside = False

        if not is_inside:
            return _json_error("not_found", "資源不存在", 404, {"path": rel_path})

        if candidate.is_file():
            in_assets = "assets" in candidate.relative_to(resolved_dist).parts
            is_html = candidate.suffix.lower() == ".html"
            return await asyncio.to_thread(
                _serve_static_file,
                candidate,
                immutable=in_assets and not is_html,
                no_cache=is_html,
            )

        # If path has an explicit file extension (e.g. missing `.js`/`.css`), return clean 404
        if Path(rel_path).suffix:
            return _json_error("asset_not_found", f"靜態資源不存在: {rel_path}", 404, {"path": rel_path})

        # SPA history-mode fallback -> `index.html`
        index_html = resolved_dist / "index.html"
        if index_html.is_file():
            return await asyncio.to_thread(_serve_static_file, index_html, no_cache=True)
        return _json_error("not_found", "頁面不存在", 404, {"path": rel_path})

    app.extensions["cento_get_engine"] = _get_engine
    return app


# Module-level lazy ASGI instance (`hypercorn cento.server.app:app --workers 1`)
# Zero I/O at import time; `CentoEngine` initializes and warms up inside `@app.before_serving`.
app: Quart = create_app()


if __name__ == "__main__":
    from cento.cli import main as _cli_main

    raise SystemExit(_cli_main())
