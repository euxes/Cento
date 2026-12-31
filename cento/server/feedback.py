"""Persistent Poetic Feedback Store & Real-Time Bucket Rescan Compiler (`cento/server/feedback.py`).

Isolates user judgments (`佳對` positive prototypes & `失對` negative critiques with poetic reasons)
in `data/feedback/feedback.sqlite` (WAL mode), strictly separated from read-only `corpus.sqlite`.

Compiles accumulated per-query feedback into vectorized `feedback_spec` dictionaries consumed
directly by `BucketScanner.scan_dual_transform` (<8ms full-bucket constrained rescan) and M6
post-rerank filtering.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Literal, Mapping, Sequence

from cento.constants import (
    COARSE_UPOS_TO_ID,
    FEEDBACK_DB_PATH,
    FUNCTION_UPOS_IDS,
)
from cento.server.schemas import ValidationError, validate_poem_line
from cento.server.store import t2s

FeedbackVerdict = Literal["up", "down", "clear"]
FeedbackReason = Literal[
    "good_match",
    "topo_mismatch",
    "syntax_mismatch",
    "char_repeat",
    "meaning_mismatch",
]

VALID_VERDICTS: frozenset[str] = frozenset({"up", "down", "clear"})
VALID_REASONS: frozenset[str] = frozenset(
    {
        "good_match",
        "topo_mismatch",
        "syntax_mismatch",
        "char_repeat",
        "meaning_mismatch",
    }
)

REASON_LABELS_TRAD: dict[str, str] = {
    "good_match": "佳對標尺",
    "topo_mismatch": "未應重字",
    "syntax_mismatch": "句式不合",
    "char_repeat": "重字意重",
    "meaning_mismatch": "詞意未洽",
}

REASON_LABELS_SIMP: dict[str, str] = {
    "good_match": "佳对标尺",
    "topo_mismatch": "未应重字",
    "syntax_mismatch": "句式不合",
    "char_repeat": "重字意重",
    "meaning_mismatch": "词意未洽",
}


class FeedbackStore:
    """Thread-safe SQLite store for interactive poetic relevance feedback."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else FEEDBACK_DB_PATH
        self._lock = threading.Lock()
        self._initialized = False
        self._known_queries: frozenset[tuple[str, str]] = frozenset()
        self._known_query_texts: frozenset[str] = frozenset()
        self._cached_fp: tuple[tuple[int, int, int] | None, tuple[int, int, int] | None] | None = None

    @staticmethod
    def _stat_sig(path: Path) -> tuple[int, int, int] | None:
        try:
            st = path.stat()
            return (st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _db_fingerprint(self) -> tuple[tuple[int, int, int] | None, tuple[int, int, int] | None]:
        return (
            self._stat_sig(self.db_path),
            self._stat_sig(Path(f"{self.db_path}-wal")),
        )

    def _refresh_index_locked(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT DISTINCT query_trad, query_role FROM feedback_events"
        ).fetchall()
        pairs = frozenset((str(r[0]), str(r[1])) for r in rows)
        self._known_queries = pairs
        self._known_query_texts = frozenset(qt for qt, _ in pairs)

    def _connect(self, *, init_wal: bool = False) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if init_wal:
            conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def ensure_schema(self) -> None:
        cur_fp = self._db_fingerprint()
        if self._initialized and cur_fp[0] is not None and cur_fp == self._cached_fp:
            return
        with self._lock:
            cur_fp = self._db_fingerprint()
            if self._initialized and cur_fp[0] is not None and cur_fp == self._cached_fp:
                return
            prev_main_ino = self._cached_fp[0][0] if (self._cached_fp and self._cached_fp[0]) else None
            cur_main_ino = cur_fp[0][0] if cur_fp[0] else None
            need_ddl = (not self._initialized) or (cur_main_ino is None) or (cur_main_ino != prev_main_ino)
            conn = self._connect(init_wal=need_ddl)
            try:
                if need_ddl:
                    with conn:
                        conn.execute(
                            """
                            CREATE TABLE IF NOT EXISTS feedback_events (
                                id INTEGER PRIMARY KEY AUTOINCREMENT,
                                query_trad TEXT NOT NULL,
                                query_role TEXT NOT NULL CHECK(query_role IN ('up', 'down')),
                                candidate_line_id INTEGER NOT NULL,
                                candidate_trad TEXT NOT NULL,
                                verdict TEXT NOT NULL CHECK(verdict IN ('up', 'down')),
                                reason TEXT NOT NULL,
                                cand_upos_json TEXT NOT NULL DEFAULT '[]',
                                cand_sem_json TEXT NOT NULL DEFAULT '[]',
                                note TEXT NOT NULL DEFAULT '',
                                created_at REAL NOT NULL,
                                updated_at REAL NOT NULL,
                                UNIQUE(query_trad, query_role, candidate_line_id)
                            );
                            """
                        )
                        conn.execute(
                            """
                            CREATE INDEX IF NOT EXISTS idx_feedback_query
                            ON feedback_events(query_trad, query_role);
                            """
                        )
                self._refresh_index_locked(conn)
                self._initialized = True
            finally:
                conn.close()
            self._cached_fp = self._db_fingerprint()

    def record_feedback(
        self,
        *,
        query_trad: str,
        query_role: str,
        candidate_line_id: int,
        candidate_trad: str,
        verdict: str,
        reason: str | None = None,
        cand_coarse_upos: Sequence[int] = (),
        cand_sem_masks: Sequence[int] = (),
        note: str = "",
    ) -> dict[str, Any]:
        """Insert, update, or clear (`verdict == 'clear'`) a user feedback judgment."""
        clean_q = validate_poem_line(query_trad, field_name="query")
        if query_role not in ("up", "down"):
            raise ValidationError(
                "invalid_role",
                f"query_role 必須為 'up' 或 'down'，當前為 {query_role!r}",
                detail={"field": "query_role"},
            )
        if not isinstance(candidate_line_id, int) or isinstance(candidate_line_id, bool) or candidate_line_id < 0:
            raise ValidationError(
                "invalid_line_id",
                f"candidate_line_id 必須為非負整數，當前為 {candidate_line_id!r}",
                detail={"field": "candidate_line_id"},
            )
        if verdict not in VALID_VERDICTS:
            raise ValidationError(
                "invalid_verdict",
                f"verdict 必須為 'up'、'down' 或 'clear'，當前為 {verdict!r}",
                detail={"field": "verdict"},
            )

        self.ensure_schema()

        if verdict == "clear":
            with self._lock:
                conn = self._connect()
                try:
                    with conn:
                        cur = conn.execute(
                            """
                            DELETE FROM feedback_events
                            WHERE query_trad = ? AND query_role = ? AND candidate_line_id = ?
                            """,
                            (clean_q, query_role, int(candidate_line_id)),
                        )
                        removed = cur.rowcount
                    if removed > 0:
                        self._refresh_index_locked(conn)
                finally:
                    conn.close()
                self._cached_fp = self._db_fingerprint()
            return {
                "action": "cleared",
                "removed": removed,
                "query_trad": clean_q,
                "query_role": query_role,
                "candidate_line_id": int(candidate_line_id),
            }

        clean_cand = validate_poem_line(candidate_trad, field_name="candidate_trad")
        if len(clean_cand) != len(clean_q):
            raise ValidationError(
                "length_mismatch",
                "候選句字數必須與查詢句一致",
                detail={"query_length": len(clean_q), "candidate_length": len(clean_cand)},
            )

        eff_reason = reason or ("good_match" if verdict == "up" else "syntax_mismatch")
        if eff_reason not in VALID_REASONS:
            raise ValidationError(
                "invalid_reason",
                f"不合法的反饋原因標籤: {eff_reason!r}",
                detail={"field": "reason", "allowed": sorted(VALID_REASONS)},
            )
        if verdict == "up":
            eff_reason = "good_match"

        now = time.time()
        upos_json = json.dumps([int(x) for x in cand_coarse_upos], separators=(",", ":"))
        sem_json = json.dumps([int(x) for x in cand_sem_masks], separators=(",", ":"))
        clean_note = str(note or "").strip()[:200]

        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO feedback_events (
                            query_trad, query_role, candidate_line_id, candidate_trad,
                            verdict, reason, cand_upos_json, cand_sem_json, note,
                            created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(query_trad, query_role, candidate_line_id) DO UPDATE SET
                            candidate_trad = excluded.candidate_trad,
                            verdict = excluded.verdict,
                            reason = excluded.reason,
                            cand_upos_json = CASE
                                WHEN excluded.cand_upos_json != '[]' THEN excluded.cand_upos_json
                                ELSE feedback_events.cand_upos_json
                            END,
                            cand_sem_json = CASE
                                WHEN excluded.cand_sem_json != '[]' THEN excluded.cand_sem_json
                                ELSE feedback_events.cand_sem_json
                            END,
                            note = excluded.note,
                            updated_at = excluded.updated_at
                        """,
                        (
                            clean_q,
                            query_role,
                            int(candidate_line_id),
                            clean_cand,
                            verdict,
                            eff_reason,
                            upos_json,
                            sem_json,
                            clean_note,
                            now,
                            now,
                        ),
                    )
                self._refresh_index_locked(conn)
            finally:
                conn.close()
            self._cached_fp = self._db_fingerprint()

        return {
            "action": "recorded",
            "query_trad": clean_q,
            "query_role": query_role,
            "candidate_line_id": int(candidate_line_id),
            "candidate_trad": clean_cand,
            "verdict": verdict,
            "reason": eff_reason,
            "reason_label_trad": REASON_LABELS_TRAD[eff_reason],
            "reason_label_simp": REASON_LABELS_SIMP[eff_reason],
        }

    def list_query_feedback(
        self,
        query_trad: str,
        query_role: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all stored feedback records for `query_trad` (and optional `query_role`)."""
        if not self.db_path.is_file():
            return []
        self.ensure_schema()
        known_pairs = self._known_queries
        known_texts = self._known_query_texts
        if query_role in ("up", "down"):
            if (query_trad, query_role) not in known_pairs:
                return []
        elif query_trad not in known_texts:
            return []
        conn = self._connect()
        try:
            if query_role in ("up", "down"):
                rows = conn.execute(
                    """
                    SELECT * FROM feedback_events
                    WHERE query_trad = ? AND query_role = ?
                    ORDER BY updated_at DESC, id DESC
                    """,
                    (query_trad, query_role),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM feedback_events
                    WHERE query_trad = ?
                    ORDER BY updated_at DESC, id DESC
                    """,
                    (query_trad,),
                ).fetchall()
        finally:
            conn.close()

        out: list[dict[str, Any]] = []
        for r in rows:
            reason = str(r["reason"])
            out.append(
                {
                    "id": int(r["id"]),
                    "query_trad": str(r["query_trad"]),
                    "query_role": str(r["query_role"]),
                    "candidate_line_id": int(r["candidate_line_id"]),
                    "candidate_trad": str(r["candidate_trad"]),
                    "verdict": str(r["verdict"]),
                    "reason": reason,
                    "reason_label_trad": REASON_LABELS_TRAD.get(reason, reason),
                    "reason_label_simp": REASON_LABELS_SIMP.get(reason, reason),
                    "cand_coarse_upos": json.loads(str(r["cand_upos_json"] or "[]")),
                    "cand_sem_masks": json.loads(str(r["cand_sem_json"] or "[]")),
                    "note": str(r["note"] or ""),
                    "updated_at": float(r["updated_at"]),
                }
            )
        return out

    def clear_query_feedback(self, query_trad: str, query_role: str | None = None) -> int:
        """Delete all feedback entries for `query_trad` (and optional `query_role`)."""
        if not self.db_path.is_file():
            return 0
        self.ensure_schema()
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    if query_role in ("up", "down"):
                        cur = conn.execute(
                            "DELETE FROM feedback_events WHERE query_trad = ? AND query_role = ?",
                            (query_trad, query_role),
                        )
                    else:
                        cur = conn.execute(
                            "DELETE FROM feedback_events WHERE query_trad = ?",
                            (query_trad,),
                        )
                    deleted = int(cur.rowcount)
                if deleted > 0:
                    self._refresh_index_locked(conn)
            finally:
                conn.close()
            self._cached_fp = self._db_fingerprint()
            return deleted

    def list_all_events(self) -> list[dict[str, Any]]:
        """Export all persisted feedback rows for offline Optuna & Hard-Negative tuning."""
        if not self.db_path.is_file():
            return []
        self.ensure_schema()
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM feedback_events ORDER BY query_trad ASC, updated_at DESC"
            ).fetchall()
        finally:
            conn.close()

        return [
            {
                "id": int(r["id"]),
                "query_trad": str(r["query_trad"]),
                "query_role": str(r["query_role"]),
                "candidate_line_id": int(r["candidate_line_id"]),
                "candidate_trad": str(r["candidate_trad"]),
                "verdict": str(r["verdict"]),
                "reason": str(r["reason"]),
                "cand_coarse_upos": json.loads(str(r["cand_upos_json"] or "[]")),
                "cand_sem_masks": json.loads(str(r["cand_sem_json"] or "[]")),
                "note": str(r["note"] or ""),
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]

    def global_stats(self) -> dict[str, int]:
        """Return lightweight counts of stored positive/negative feedback records."""
        if not self.db_path.is_file():
            return {"total": 0, "positive": 0, "negative": 0, "queries": 0}
        self.ensure_schema()
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN verdict = 'up' THEN 1 ELSE 0 END) AS pos,
                    SUM(CASE WHEN verdict = 'down' THEN 1 ELSE 0 END) AS neg,
                    COUNT(DISTINCT query_trad) AS queries
                FROM feedback_events
                """
            ).fetchone()
        finally:
            conn.close()
        if not row:
            return {"total": 0, "positive": 0, "negative": 0, "queries": 0}
        return {
            "total": int(row["total"] or 0),
            "positive": int(row["pos"] or 0),
            "negative": int(row["neg"] or 0),
            "queries": int(row["queries"] or 0),
        }


def compile_feedback_spec(
    events: Sequence[Mapping[str, Any]],
    q_prof: Any,
    *,
    force_strict_topo: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Compile per-query feedback records into a vectorized `BucketScanner` spec & UI summary."""
    q_upos = tuple(int(x) for x in getattr(q_prof, "coarse_upos", ()))
    q_sems = tuple(int(x) for x in getattr(q_prof, "sem_masks", ()))
    q_topo = int(getattr(q_prof, "intra_topo_id", 0))
    L = int(getattr(q_prof, "length", len(q_upos)))

    pos_ids: set[int] = set()
    exclude_ids: set[int] = set()
    pos_prototypes: list[dict[str, Any]] = []
    neg_upos_penalties: list[dict[str, Any]] = []
    neg_sem_penalties: list[dict[str, Any]] = []
    strict_topo = bool(force_strict_topo and q_topo != 0)
    strict_no_repeat = False

    positive_items: list[dict[str, Any]] = []
    dismissed_items: list[dict[str, Any]] = []

    for ev in events:
        lid = int(ev["candidate_line_id"])
        verdict = str(ev["verdict"])
        reason = str(ev["reason"])
        c_upos = [int(x) for x in (ev.get("cand_coarse_upos") or ())]
        c_sems = [int(x) for x in (ev.get("cand_sem_masks") or ())]

        cand_trad = str(ev["candidate_trad"])
        if verdict == "up":
            pos_ids.add(lid)
            positive_items.append(
                {
                    "line_id": lid,
                    "text_trad": cand_trad,
                    "text_simp": t2s(cand_trad),
                    "reason": reason,
                    "reason_label_trad": REASON_LABELS_TRAD.get(reason, "佳對標尺"),
                    "reason_label_simp": REASON_LABELS_SIMP.get(reason, "佳对标尺"),
                }
            )
            if len(c_upos) >= L:
                pos_prototypes.append(
                    {
                        "coarse_upos": c_upos[:L],
                        "sem_masks": c_sems[:L] if len(c_sems) >= L else [0] * L,
                        "weight": 0.38,
                    }
                )
        elif verdict == "down":
            exclude_ids.add(lid)
            dismissed_items.append(
                {
                    "line_id": lid,
                    "text_trad": cand_trad,
                    "text_simp": t2s(cand_trad),
                    "reason": reason,
                    "reason_label_trad": REASON_LABELS_TRAD.get(reason, reason),
                    "reason_label_simp": REASON_LABELS_SIMP.get(reason, reason),
                }
            )
            if reason == "topo_mismatch" and q_topo != 0:
                strict_topo = True
            elif reason == "char_repeat":
                strict_no_repeat = True
            elif reason == "syntax_mismatch" and len(c_upos) >= L and len(q_upos) >= L:
                for pos_i in range(L):
                    cu = c_upos[pos_i]
                    qu = q_upos[pos_i]
                    if cu != qu and not (cu in FUNCTION_UPOS_IDS and qu in FUNCTION_UPOS_IDS):
                        neg_upos_penalties.append(
                            {"pos": pos_i, "upos_id": cu, "penalty": 0.52}
                        )
            elif reason == "meaning_mismatch" and len(c_sems) >= L and len(q_sems) >= L:
                for pos_i in range(L):
                    cm = int(c_sems[pos_i])
                    qm = int(q_sems[pos_i])
                    if cm != 0 and (cm & qm) == 0:
                        neg_sem_penalties.append({"pos": pos_i, "sem_mask": cm})

    has_user_feedback = bool(pos_ids or exclude_ids)
    summary: dict[str, Any] = {
        "active": has_user_feedback,
        "positive_count": len(pos_ids),
        "negative_count": len(exclude_ids),
        "strict_topo": strict_topo,
        "strict_no_repeat": strict_no_repeat,
        "positive_line_ids": sorted(pos_ids),
        "excluded_line_ids": sorted(exclude_ids),
        "positive_items": positive_items,
        "dismissed_items": dismissed_items,
    }

    if not (has_user_feedback or strict_topo):
        return None, summary

    spec: dict[str, Any] = {
        "strict_topo": strict_topo,
        "strict_no_repeat": strict_no_repeat,
        "pos_prototypes": pos_prototypes[:3],
        "neg_upos_penalties": neg_upos_penalties[:14],
        "neg_sem_penalties": neg_sem_penalties[:14],
        "exclude_line_ids": exclude_ids,
        "positive_line_ids": pos_ids,
    }
    return spec, summary
