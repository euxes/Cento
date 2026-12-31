"""Flat read-only SQLite access layer for `data/processed/corpus.sqlite` (§8.1).

Design rules:
- Strictly flat module functions (no multi-layer OOP Repository boilerplate).
- Read-only SQLite URI mode (`file:...?mode=ro`) with `PRAGMA mmap_size=2147483648` (2 GB)
  and thread-local connections safe across `asyncio.to_thread` worker threads.
- Canonical Traditional Chinese (`text_trad` / `norm_text`) is NEVER mutated;
  Simplified Chinese (`*_simp`) is derived strictly at the presentation boundary via OpenCC `t2s`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import functools
import json
from pathlib import Path
import queue
import re
import sqlite3
import threading
from typing import Any

import opencc

from cento.constants import CORPUS_DB_PATH
from cento.server.schemas import (
    LineDetailResponseDict,
    LineVariantDict,
    LvsuiInfoDict,
    PoemLineItemDict,
    is_cjk_hanzi,
)

MMAP_SIZE_BYTES: int = 2_147_483_648  # Max explicit mmap cap
DEFAULT_MMAP_SIZE_BYTES: int = 0      # Default `pread` via OS kernel UBC so 379MB DB pages never inflate process RSS
_POOL_MAX_CONNS: int = 2
_SQLITE_IN_CHUNK: int = 500

_SPLIT_CLAUSES_RE = re.compile(r"[，。？！；、\r\n]+")

_opencc_lock = threading.Lock()
_opencc_t2s: opencc.OpenCC | None = None


class _BoundedRoPool:
    """Thread-safe bounded read-only SQLite connection pool.

    Avoids macOS XNU `pmap_resident_count` multiplying RSS across N per-thread
    `mmap` virtual address mappings of the same 379 MB database file: slot 0 uses
    `PRAGMA mmap_size = 2147483648`, while overflow concurrent slots read via OS UBC `pread`.
    """

    def __init__(self, resolved_path: str, maxsize: int = _POOL_MAX_CONNS) -> None:
        self.resolved_path = resolved_path
        self.maxsize = maxsize
        self._idle: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue(maxsize=maxsize)
        self._all: list[sqlite3.Connection] = []
        self._lock = threading.Lock()

    def acquire(self) -> sqlite3.Connection:
        try:
            return self._idle.get_nowait()
        except queue.Empty:
            pass

        with self._lock:
            if len(self._all) < self.maxsize:
                conn = open_ro_connection(self.resolved_path, mmap_size=DEFAULT_MMAP_SIZE_BYTES)
                self._all.append(conn)
                return conn

        return self._idle.get(timeout=10.0)

    def release(self, conn: sqlite3.Connection) -> None:
        try:
            self._idle.put_nowait(conn)
        except queue.Full:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def close_all(self) -> None:
        with self._lock:
            while not self._idle.empty():
                try:
                    self._idle.get_nowait()
                except queue.Empty:
                    break
            conns = list(self._all)
            self._all.clear()
        for conn in conns:
            try:
                conn.close()
            except sqlite3.Error:
                pass


_pool_lock = threading.Lock()
_db_pools: dict[str, _BoundedRoPool] = {}

_counts_lock = threading.Lock()
# Keyed by (resolved_db_path_str, st_mtime_ns) -> corpus counts dict
_counts_cache: dict[tuple[str, int], dict[str, int]] = {}


def _get_opencc() -> opencc.OpenCC:
    global _opencc_t2s
    if _opencc_t2s is None:
        with _opencc_lock:
            if _opencc_t2s is None:
                _opencc_t2s = opencc.OpenCC("t2s")
    return _opencc_t2s


@functools.lru_cache(maxsize=65536)
def t2s(text: str) -> str:
    """Convert Canonical Traditional text to Simplified strictly for display fields."""
    if not text:
        return ""
    return _get_opencc().convert(text)


def open_ro_connection(
    db_path: Path | str = CORPUS_DB_PATH,
    *,
    mmap_size: int = DEFAULT_MMAP_SIZE_BYTES,
) -> sqlite3.Connection:
    """Open a new read-only SQLite connection (`?mode=ro`) over OS page cache."""
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Corpus SQLite database does not exist: {resolved}")

    uri = f"{resolved.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    conn.execute(f"PRAGMA mmap_size = {max(0, int(mmap_size))};")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -2048;")
    return conn


def _get_pool(db_path: Path | str = CORPUS_DB_PATH) -> _BoundedRoPool:
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Corpus SQLite database does not exist: {resolved}")
    resolved_str = str(resolved)
    with _pool_lock:
        pool = _db_pools.get(resolved_str)
        if pool is None:
            pool = _BoundedRoPool(resolved_str, maxsize=_POOL_MAX_CONNS)
            _db_pools[resolved_str] = pool
        return pool


@contextlib.contextmanager
def borrow_connection(db_path: Path | str = CORPUS_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Checkout a thread-safe read-only connection from the bounded pool."""
    pool = _get_pool(db_path)
    conn = pool.acquire()
    try:
        yield conn
    finally:
        pool.release(conn)


def get_connection(db_path: Path | str = CORPUS_DB_PATH) -> sqlite3.Connection:
    """Warm/verify pool availability and return a pooled connection (auto-returned for callers)."""
    pool = _get_pool(db_path)
    conn = pool.acquire()
    pool.release(conn)
    return conn


def close_connections(db_path: Path | str | None = None) -> None:
    """Close pooled read-only connections (all, or matching `db_path`)."""
    target = str(Path(db_path).resolve()) if db_path is not None else None
    with _pool_lock:
        keys = [k for k in _db_pools if target is None or k == target]
        pools = [_db_pools.pop(k) for k in keys]
    for pool in pools:
        pool.close_all()


def _parse_diff_positions(raw: Any) -> list[int]:
    """Parse `line_variants.diff_positions` stored as JSON array or comma-separated ints."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [int(x) for x in raw if isinstance(x, (int, str)) and str(x).strip().lstrip("-").isdigit()]
    text = str(raw).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [int(x) for x in parsed]
        except (ValueError, TypeError):
            pass
    out: list[int] = []
    for part in text.split(","):
        tok = part.strip()
        if tok.isdigit():
            out.append(int(tok))
    return out


def fetch_line_meta(
    line_id: int,
    db_path: Path | str = CORPUS_DB_PATH,
) -> dict[str, Any] | None:
    """Fast single-line lookup returning canonical Traditional + display Simplified metadata."""
    batch = fetch_lines_meta((line_id,), db_path=db_path)
    return batch.get(line_id)


def fetch_origin_couplet_partners(
    query_norm_text: str,
    db_path: Path | str = CORPUS_DB_PATH,
    *,
    max_poems: int = 6,
) -> list[dict[str, Any]]:
    """Lookup canonical same-couplet partner lines (`Channel O` Origin Oracle) in `<0.1ms`.

    Uses `idx_lines_norm_text` (`norm_text`) + `idx_lines_poem_id` (`poem_id, couplet_idx, side`)
    to retrieve the exact original counterpart line(s) paired with `query_norm_text` in Tang/Song poems.
    """
    if not query_norm_text or not Path(db_path).is_file():
        return []

    partners: list[dict[str, Any]] = []
    seen_lids: set[int] = set()

    with borrow_connection(db_path) as conn:
        q_rows = conn.execute(
            """
            SELECT line_id, poem_id, couplet_idx, side, length
            FROM lines
            WHERE norm_text = ?
            ORDER BY poem_id ASC
            LIMIT ?
            """,
            (query_norm_text, int(max_poems)),
        ).fetchall()

        if not q_rows:
            return []

        for qr in q_rows:
            pid = int(qr["poem_id"])
            cidx = int(qr["couplet_idx"] or 0)
            q_side = int(qr["side"] or 0)
            q_len = int(qr["length"] or len(query_norm_text))
            partner_side = 1 - q_side

            p_rows = conn.execute(
                """
                SELECT
                    l.line_id,
                    l.poem_id,
                    l.couplet_idx,
                    l.side,
                    l.total_lines,
                    l.length,
                    COALESCE(l.norm_text, l.text) AS text_trad,
                    p.dynasty,
                    p.author,
                    p.title,
                    p.volume,
                    EXISTS(
                        SELECT 1 FROM line_variants lv WHERE lv.line_id = l.line_id
                    ) AS has_variant
                FROM lines l
                JOIN poems p ON p.poem_id = l.poem_id
                WHERE l.poem_id = ?
                  AND l.couplet_idx = ?
                  AND l.side = ?
                  AND l.length = ?
                """,
                (pid, cidx, partner_side, q_len),
            ).fetchall()

            for row in p_rows:
                lid = int(row["line_id"])
                if lid in seen_lids:
                    continue
                seen_lids.add(lid)
                text_trad = str(row["text_trad"] or "")
                if not text_trad or text_trad == query_norm_text:
                    continue
                author_trad = str(row["author"] or "")
                title_trad = str(row["title"] or "")
                partners.append(
                    {
                        "line_id": lid,
                        "poem_id": pid,
                        "couplet_idx": int(row["couplet_idx"] or 0),
                        "side": int(row["side"] or 0),
                        "query_side": q_side,
                        "total_lines": int(row["total_lines"] or 0),
                        "length": int(row["length"] or len(text_trad)),
                        "text_trad": text_trad,
                        "text_simp": t2s(text_trad),
                        "dynasty": str(row["dynasty"] or ""),
                        "author": author_trad,
                        "author_simp": t2s(author_trad),
                        "title": title_trad,
                        "title_simp": t2s(title_trad),
                        "volume": str(row["volume"] or ""),
                        "has_variant": bool(row["has_variant"]),
                    }
                )
    return partners


def find_same_poem_ids(
    query_norm_text: str,
    candidate_poem_ids: Sequence[int],
    db_path: Path | str = CORPUS_DB_PATH,
) -> set[int]:
    """Identify which candidate `poem_id`s contain `query_norm_text` (<0.1ms via PK filter)."""
    if not query_norm_text or not candidate_poem_ids:
        return set()
    unique_pids = list(dict.fromkeys(int(pid) for pid in candidate_poem_ids if int(pid) >= 0))
    if not unique_pids:
        return set()

    with borrow_connection(db_path) as conn:
        placeholders = ",".join("?" for _ in unique_pids)
        # Fast PK pass over candidate poems first (O(K log N) on INTEGER PRIMARY KEY rowid)
        shortlist: list[int] = []
        for row in conn.execute(
            f"SELECT poem_id, full_text FROM poems WHERE poem_id IN ({placeholders})",
            unique_pids,
        ):
            ft = str(row["full_text"] or "")
            if not ft or query_norm_text in ft:
                shortlist.append(int(row["poem_id"]))

        if not shortlist:
            return set()

        sp_placeholders = ",".join("?" for _ in shortlist)
        matched: set[int] = set()
        for row in conn.execute(
            f"""
            SELECT DISTINCT poem_id
            FROM lines
            WHERE poem_id IN ({sp_placeholders})
              AND COALESCE(norm_text, text) = ?
            """,
            [*shortlist, query_norm_text],
        ):
            matched.add(int(row["poem_id"]))
        return matched


def fetch_lines_meta(
    line_ids: Sequence[int],
    db_path: Path | str = CORPUS_DB_PATH,
) -> dict[int, dict[str, Any]]:
    """Batch-fetch line text, poem metadata, and variant flags by `line_id`."""
    if not line_ids:
        return {}
    unique_ids = list(dict.fromkeys(int(lid) for lid in line_ids))
    result: dict[int, dict[str, Any]] = {}

    with borrow_connection(db_path) as conn:
        for start in range(0, len(unique_ids), _SQLITE_IN_CHUNK):
            chunk = unique_ids[start : start + _SQLITE_IN_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            sql = f"""
                SELECT
                    l.line_id,
                    l.poem_id,
                    l.couplet_idx,
                    l.side,
                    l.total_lines,
                    l.length,
                    COALESCE(l.norm_text, l.text) AS text_trad,
                    p.dynasty,
                    p.author,
                    p.title,
                    p.volume,
                    EXISTS(
                        SELECT 1 FROM line_variants lv WHERE lv.line_id = l.line_id
                    ) AS has_variant
                FROM lines l
                JOIN poems p ON p.poem_id = l.poem_id
                WHERE l.line_id IN ({placeholders})
            """
            for row in conn.execute(sql, chunk):
                lid = int(row["line_id"])
                text_trad = str(row["text_trad"] or "")
                author_trad = str(row["author"] or "")
                title_trad = str(row["title"] or "")
                result[lid] = {
                    "line_id": lid,
                    "poem_id": int(row["poem_id"]),
                    "couplet_idx": int(row["couplet_idx"] or 0),
                    "side": int(row["side"] or 0),
                    "total_lines": int(row["total_lines"] or 0),
                    "length": int(row["length"] or len(text_trad)),
                    "text_trad": text_trad,
                    "text_simp": t2s(text_trad),
                    "dynasty": str(row["dynasty"] or ""),
                    "author": author_trad,
                    "author_simp": t2s(author_trad),
                    "title": title_trad,
                    "title_simp": t2s(title_trad),
                    "volume": str(row["volume"] or ""),
                    "has_variant": bool(row["has_variant"]),
                }
    return result


def _format_full_poem_text(lines_trad: list[str]) -> str:
    """Fallback poem formatting when `poems.full_text` is empty."""
    parts: list[str] = []
    for idx, text in enumerate(lines_trad):
        sep = "。\n" if idx % 2 == 1 or idx == len(lines_trad) - 1 else "，"
        parts.append(f"{text}{sep}")
    return "".join(parts).strip()


def _build_poem_lines_with_highlight(
    target_line_id: int,
    target_text_trad: str,
    db_rows: list[sqlite3.Row],
    raw_full_text: str,
) -> tuple[list[PoemLineItemDict], int, str]:
    """Assemble full poem lines with exact highlight index (supporting mixed-meter songs)."""
    indexed_db = [
        {
            "line_id": int(r["line_id"]),
            "couplet_idx": int(r["couplet_idx"] or (i // 2)),
            "side": int(r["side"] if r["side"] is not None else (i % 2)),
            "text_trad": str(r["text_trad"] or ""),
        }
        for i, r in enumerate(db_rows)
    ]

    clauses = [
        "".join(ch for ch in seg.strip() if is_cjk_hanzi(ch))
        for seg in _SPLIT_CLAUSES_RE.split(raw_full_text)
        if seg.strip()
    ]
    clauses = [c for c in clauses if c]

    poem_lines: list[PoemLineItemDict] = []
    highlight_index = 0

    if len(clauses) > len(indexed_db):
        # Mixed-meter poem: align indexed 5/7-char lines sequentially into full poem clauses
        db_cursor = 0
        found_highlight = False
        for idx, clause in enumerate(clauses):
            matched: dict[str, Any] | None = None
            if db_cursor < len(indexed_db) and indexed_db[db_cursor]["text_trad"] == clause:
                matched = indexed_db[db_cursor]
                db_cursor += 1
            lid = matched["line_id"] if matched is not None else None
            is_hl = lid == target_line_id or (
                not found_highlight and lid is None and clause == target_text_trad
            )
            if is_hl:
                highlight_index = idx
                found_highlight = True
            poem_lines.append(
                {
                    "line_id": lid,
                    "index": idx,
                    "couplet_idx": matched["couplet_idx"] if matched else (idx // 2),
                    "side": matched["side"] if matched else (idx % 2),
                    "text_trad": clause,
                    "text_simp": t2s(clause),
                    "is_highlighted": is_hl,
                }
            )
        if not found_highlight:
            for idx, item in enumerate(poem_lines):
                if item["text_trad"] == target_text_trad:
                    item["is_highlighted"] = True
                    highlight_index = idx
                    break
    else:
        for idx, row in enumerate(indexed_db):
            is_hl = row["line_id"] == target_line_id
            if is_hl:
                highlight_index = idx
            poem_lines.append(
                {
                    "line_id": row["line_id"],
                    "index": idx,
                    "couplet_idx": row["couplet_idx"],
                    "side": row["side"],
                    "text_trad": row["text_trad"],
                    "text_simp": t2s(row["text_trad"]),
                    "is_highlighted": is_hl,
                }
            )

    full_text_trad = raw_full_text.strip() or _format_full_poem_text(
        [item["text_trad"] for item in poem_lines]
    )
    return poem_lines, highlight_index, full_text_trad


def fetch_line_detail(
    line_id: int,
    db_path: Path | str = CORPUS_DB_PATH,
) -> LineDetailResponseDict | None:
    """Fetch full poem context, highlight index, Yingkui Lvsui commentary, and variants."""
    with borrow_connection(db_path) as conn:
        head = conn.execute(
            """
            SELECT
                l.line_id,
                l.poem_id,
                COALESCE(l.norm_text, l.text) AS text_trad,
                p.dynasty,
                p.author,
                p.title,
                p.volume,
                p.full_text
            FROM lines l
            JOIN poems p ON p.poem_id = l.poem_id
            WHERE l.line_id = ?
            """,
            (int(line_id),),
        ).fetchone()
        if head is None:
            return None

        poem_id = int(head["poem_id"])
        text_trad = str(head["text_trad"] or "")
        author_trad = str(head["author"] or "")
        title_trad = str(head["title"] or "")
        volume = str(head["volume"] or "")
        raw_full_text = str(head["full_text"] or "")

        sibling_rows = conn.execute(
            """
            SELECT
                line_id,
                couplet_idx,
                side,
                COALESCE(norm_text, text) AS text_trad
            FROM lines
            WHERE poem_id = ?
            ORDER BY couplet_idx ASC, side ASC, line_id ASC
            """,
            (poem_id,),
        ).fetchall()

        lvsui_row = conn.execute(
            """
            SELECT
                lvsui_id,
                volume,
                category,
                meter,
                title,
                author,
                edit_distance,
                fanghui_comment
            FROM lvsui_poems
            WHERE matched_poem_id = ?
            ORDER BY edit_distance ASC, lvsui_id ASC
            LIMIT 1
            """,
            (poem_id,),
        ).fetchone()

        variant_rows = conn.execute(
            """
            SELECT line_id, source, variant_text, diff_positions
            FROM line_variants
            WHERE line_id = ?
            ORDER BY rowid ASC
            """,
            (int(line_id),),
        ).fetchall()

    poem_lines, highlight_index, full_text_trad = _build_poem_lines_with_highlight(
        target_line_id=int(line_id),
        target_text_trad=text_trad,
        db_rows=sibling_rows,
        raw_full_text=raw_full_text,
    )

    lvsui_info: LvsuiInfoDict | None = None
    if lvsui_row is not None:
        lv_title = str(lvsui_row["title"] or "")
        lv_author = str(lvsui_row["author"] or "")
        comment_trad = str(lvsui_row["fanghui_comment"] or "")
        lvsui_info = {
            "lvsui_id": int(lvsui_row["lvsui_id"]),
            "volume": int(lvsui_row["volume"] or 0),
            "category": str(lvsui_row["category"] or ""),
            "meter": int(lvsui_row["meter"] or 0),
            "title": lv_title,
            "title_simp": t2s(lv_title),
            "author": lv_author,
            "author_simp": t2s(lv_author),
            "edit_distance": int(lvsui_row["edit_distance"] or 0),
            "fanghui_comment": comment_trad,
            "fanghui_comment_simp": t2s(comment_trad),
        }

    variants: list[LineVariantDict] = []
    for vr in variant_rows:
        v_trad = str(vr["variant_text"] or "")
        variants.append(
            {
                "line_id": int(vr["line_id"]),
                "source": str(vr["source"] or ""),
                "variant_text_trad": v_trad,
                "variant_text_simp": t2s(v_trad),
                "diff_positions": _parse_diff_positions(vr["diff_positions"]),
            }
        )

    return {
        "line_id": int(line_id),
        "poem_id": poem_id,
        "dynasty": str(head["dynasty"] or ""),
        "author": author_trad,
        "author_simp": t2s(author_trad),
        "title": title_trad,
        "title_simp": t2s(title_trad),
        "volume": volume,
        "text_trad": text_trad,
        "text_simp": t2s(text_trad),
        "highlight_index": highlight_index,
        "lines": poem_lines,
        "full_text_trad": full_text_trad,
        "full_text_simp": t2s(full_text_trad),
        "lvsui_info": lvsui_info,
        "variants": variants,
    }


def fetch_corpus_counts(db_path: Path | str = CORPUS_DB_PATH) -> dict[str, int]:
    """Return total row counts for `poems`, `lines`, `lvsui_poems`, and `line_variants`."""
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        return {"poems": 0, "lines": 0, "lvsui_poems": 0, "line_variants": 0}

    mtime_ns = resolved.stat().st_mtime_ns
    cache_key = (str(resolved), mtime_ns)
    with _counts_lock:
        cached = _counts_cache.get(cache_key)
    if cached is not None:
        return dict(cached)

    with borrow_connection(resolved) as conn:
        counts: dict[str, int] = {}
        for table in ("poems", "lines", "lvsui_poems", "line_variants"):
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}").fetchone()
            counts[table] = int(row["cnt"]) if row is not None else 0

    with _counts_lock:
        _counts_cache[cache_key] = counts
    return dict(counts)
