"""Comprehensive unit & ASGI integration test suite for M7 Service Layer (`cento/server/`).

Covers:
1. Flat read-only SQLite `store.py` (`mode=ro`, 2GB mmap, write rejection, thread safety,
   strict Traditional source preservation vs `t2s` display fields, Yingkui Lvsui & variants,
   mixed-meter poem highlight alignment, same-poem detection).
2. Input validation & all negative 400/404 HTTP error paths (empty, 4/6/8-char, punctuation,
   internal spaces, ASCII/digits, missing-char box `□`, mismatched explain lengths, missing line_id).
3. `POST /api/search` 3-stage SSE stream (`profile` -> `recall` -> `rerank`), role flipping,
   same-poem `is_same_poem` flagging, Hezhang bottom-sinking, and isomorphic composite score formula.
4. `GET /api/explain` dual-line evaluator including `失对/同平仄尾` tail-tone diagnostic flag.
5. ONNX Runtime thread alignment (`max(1, cpu_count // 2)`), bounded `LRUCache` sizes (50,000 / 2,000),
   `Semaphore(2)` timeout graceful degradation (`degraded: true`), and missing-ONNX fallback.
6. SSE client mid-stream disconnect (`CancelledError` / `GeneratorExit`) immediate cleanup & zero leak.
7. Static `web/dist/` serving with `.br` / `.gz` content negotiation, cache headers, and path traversal block.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

import pytest

from cento.constants import (
    DEFECT_FULL_HEZHANG,
    STYLE_FANDUI,
    STYLE_GONGDUI,
    STYLE_KUANDUI,
    TIER_GAMMAS,
    TONE_BIT_BOTH,
    TONE_BIT_P,
    TONE_BIT_Z,
)
from cento.server.app import create_app
from cento.server.engine import (
    PROFILE_CACHE_MAXSIZE,
    SEARCH_CACHE_MAXSIZE,
    CentoEngine,
    build_ort_session_options,
    default_intra_op_threads,
    get_process_rss_mb,
)
from cento.server.schemas import compute_composite_score
from cento.server.store import (
    MMAP_SIZE_BYTES,
    close_connections,
    fetch_corpus_counts,
    fetch_line_detail,
    fetch_lines_meta,
    find_same_poem_ids,
    open_ro_connection,
    t2s,
)

# ---------------------------------------------------------------------------
# Deterministic Test Corpus & Lightweight Test Doubles
# ---------------------------------------------------------------------------


def _build_sample_sqlite(db_file: Path) -> Path:
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        CREATE TABLE poems (
            poem_id INTEGER PRIMARY KEY,
            dynasty TEXT,
            author TEXT,
            title TEXT,
            volume TEXT,
            full_text TEXT,
            sha1 TEXT UNIQUE
        );
        CREATE TABLE lines (
            line_id INTEGER PRIMARY KEY,
            poem_id INTEGER,
            couplet_idx INTEGER,
            side INTEGER,
            total_lines INTEGER,
            length INTEGER,
            text TEXT,
            norm_text TEXT
        );
        CREATE INDEX idx_lines_poem_id ON lines(poem_id);
        CREATE TABLE lvsui_poems (
            lvsui_id INTEGER PRIMARY KEY,
            volume INTEGER,
            category TEXT,
            meter INTEGER,
            title TEXT,
            author TEXT,
            raw_text TEXT,
            matched_poem_id INTEGER,
            edit_distance INTEGER,
            fanghui_comment TEXT
        );
        CREATE TABLE line_variants (
            line_id INTEGER,
            source TEXT,
            variant_text TEXT,
            diff_positions TEXT
        );
        CREATE INDEX idx_variants_line_id ON line_variants(line_id);
        """
    )

    poems = [
        (
            1,
            "唐",
            "崔顥",
            "黃鶴樓",
            "卷130",
            "昔人已乘黃鶴去，此地空餘黃鶴樓。黃鶴一去不復返，白雲千載空悠悠。",
            "sha1_huanghelou",
        ),
        (
            2,
            "唐",
            "杜甫",
            "登高",
            "卷229",
            "風急天高猿嘯哀，渚清沙白鳥飛回。無邊落木蕭蕭下，不盡長江滾滾來。",
            "sha1_denggao",
        ),
        (
            3,
            "唐",
            "韋應物",
            "送褚校書歸舊山歌",
            "卷194",
            "春風飲餞灞陵原，石門雲雪歸山遠。",
            "sha1_weiyingwu",
        ),
        (
            4,
            "唐",
            "李商隱",
            "無題",
            "卷539",
            "身無彩鳳雙飛翼，心有靈犀一點通。",
            "sha1_lishangyin",
        ),
        (
            5,
            "唐",
            "王維",
            "山居秋暝",
            "卷126",
            "空山新雨後，天氣晚來秋。明月松間照，清泉石上流。",
            "sha1_wangwei",
        ),
        (
            6,
            "唐",
            "佚名",
            "天馬歌",
            "卷020",
            "太一況，天馬下，天馬來出月支窟，背為虎文龍翼骨。",
            "sha1_tianma_mixed",
        ),
    ]
    conn.executemany("INSERT INTO poems VALUES (?, ?, ?, ?, ?, ?, ?)", poems)

    lines = [
        (0, 1, 0, 0, 4, 7, "昔人已乘黃鶴去", "昔人已乘黃鶴去"),
        (1, 1, 0, 1, 4, 7, "此地空餘黃鶴樓", "此地空餘黃鶴樓"),
        (2, 1, 1, 0, 4, 7, "黃鶴一去不復返", "黃鶴一去不復返"),
        (3, 1, 1, 1, 4, 7, "白雲千載空悠悠", "白雲千載空悠悠"),
        (4, 2, 0, 0, 4, 7, "風急天高猿嘯哀", "風急天高猿嘯哀"),
        (5, 2, 0, 1, 4, 7, "渚清沙白鳥飛回", "渚清沙白鳥飛回"),
        (6, 2, 1, 0, 4, 7, "無邊落木蕭蕭下", "無邊落木蕭蕭下"),
        (7, 2, 1, 1, 4, 7, "不盡長江滾滾來", "不盡長江滾滾來"),
        (8, 3, 0, 0, 2, 7, "春風飲餞灞陵原", "春風飲餞灞陵原"),
        (9, 4, 0, 0, 2, 7, "身無彩鳳雙飛翼", "身無彩鳳雙飛翼"),
        (10, 4, 0, 1, 2, 7, "心有靈犀一點通", "心有靈犀一點通"),
        (11, 5, 1, 0, 4, 5, "明月松間照", "明月松間照"),
        (12, 5, 1, 1, 4, 5, "清泉石上流", "清泉石上流"),
        (13, 6, 1, 0, 4, 7, "天馬來出月支窟", "天馬來出月支窟"),
        (14, 6, 1, 1, 4, 7, "背為虎文龍翼骨", "背為虎文龍翼骨"),
    ]
    conn.executemany("INSERT INTO lines VALUES (?, ?, ?, ?, ?, ?, ?, ?)", lines)

    conn.execute(
        """
        INSERT INTO lvsui_poems VALUES (
            101, 1, '登覽類', 7, '黃鶴樓', '崔顥',
            '昔人已乘白雲去此地空餘黃鶴樓黃鶴一去不復返白雲千載空悠悠',
            1, 2, '方回批曰：此詩氣格高古，律詩中之神品也。'
        )
        """
    )
    conn.execute(
        """
        INSERT INTO line_variants VALUES (
            0, '瀛奎律髓(四庫全書本)', '昔人已乘白雲去', '[4, 5]'
        )
        """
    )
    conn.commit()
    conn.close()
    return db_file


_PING_TAILS = frozenset("樓悠哀回來原通秋流山天羆陽幽稀心")
_AMBIG_TAILS = frozenset("過看醒重")
_SIMP_TO_TRAD_MAP = {
    "天马来出月支窟": "天馬來出月支窟",
    "白云千载空悠悠": "白雲千載空悠悠",
    "无边落木萧萧下": "無邊落木蕭蕭下",
}


@dataclass
class _StubChar:
    char_trad: str
    char_simp: str
    tone: str
    upos: str
    sem_classes: list[str]


@dataclass
class _StubLineProfile:
    query_raw: str
    norm_text: str
    text_simp: str
    length: int
    inferred_role: str
    target_bucket: str
    can_flip_role: bool
    ambiguous_simp_notes: list[str]
    rhythm_str: str
    rhythm_id: int
    intra_topo_id: int
    tone_bits: tuple[int, ...]
    coarse_upos: tuple[int, ...]
    sem_masks: tuple[int, ...]
    func_mask: int
    has_neg_polarity: bool
    neg_flag: int
    chars: tuple[_StubChar, ...]


class _StubProfiler:
    def profile_line(self, raw_query: str, flip_role: bool = False) -> _StubLineProfile:
        notes: list[str] = []
        norm = _SIMP_TO_TRAD_MAP.get(raw_query, raw_query)
        if "云" in raw_query and "雲" in norm:
            notes.append("「云」依句法消歧為「雲」")

        L = len(norm)
        tail_ch = norm[-1]
        can_flip = tail_ch in _AMBIG_TAILS
        if tail_ch in _AMBIG_TAILS:
            tail_bit = TONE_BIT_BOTH
            base_role = "up"
        elif tail_ch in _PING_TAILS:
            tail_bit = TONE_BIT_P
            base_role = "down"
        else:
            tail_bit = TONE_BIT_Z
            base_role = "up"

        role = ("down" if base_role == "up" else "up") if flip_role else base_role
        bucket = f"{L}_{'P' if role == 'up' else 'Z'}"

        tone_bits: list[int] = []
        chars: list[_StubChar] = []
        for idx, ch in enumerate(norm):
            tb = tail_bit if idx == L - 1 else (TONE_BIT_P if idx % 2 == 0 else TONE_BIT_Z)
            t_str = "A" if tb == 3 else ("P" if tb == 1 else "Z")
            tone_bits.append(tb)
            chars.append(
                _StubChar(
                    char_trad=ch,
                    char_simp=t2s(ch),
                    tone=t_str,
                    upos="VERB" if idx == 2 else "NOUN",
                    sem_classes=["地理山川"] if idx >= L - 2 else ["天文"],
                )
            )

        has_neg = any(c in norm for c in ("無", "不", "莫"))
        return _StubLineProfile(
            query_raw=raw_query,
            norm_text=norm,
            text_simp=t2s(norm),
            length=L,
            inferred_role=role,
            target_bucket=bucket,
            can_flip_role=can_flip,
            ambiguous_simp_notes=notes,
            rhythm_str="2-2-1" if L == 5 else "2-2-2-1",
            rhythm_id=1,
            intra_topo_id=2 if len(set(norm)) < L else 0,
            tone_bits=tuple(tone_bits),
            coarse_upos=tuple(2 if i == 2 else 0 for i in range(L)),
            sem_masks=tuple((1 << 1) if i >= L - 2 else (1 << 0) for i in range(L)),
            func_mask=0,
            has_neg_polarity=has_neg,
            neg_flag=int(has_neg),
            chars=tuple(chars),
        )


@dataclass
class _StubRecallCand:
    line_id: int
    poem_id: int
    recall_score: float
    ccpoem_cos: float
    channels: list[str]
    tone_bits: tuple[int, ...]
    coarse_upos: tuple[int, ...]
    sem_masks: tuple[int, ...]
    rhythm_id: int = 1
    intra_topo_id: int = 0
    neg_flag: int = 0


@dataclass
class _StubRecallBatch:
    target_bucket: str
    latency_ms: float
    channel_counts: dict[str, int]
    candidates: list[_StubRecallCand]


class _StubRetriever:
    def __init__(self) -> None:
        self.last_feedback_spec: dict[str, Any] | None = None

    def bucket_counts(self) -> dict[str, int]:
        return {"5_P": 2, "5_Z": 2, "7_P": 7, "7_Z": 6}

    def retrieve(self, q_prof: Any, feedback_spec: dict[str, Any] | None = None) -> _StubRecallBatch:
        self.last_feedback_spec = feedback_spec
        bucket = q_prof.target_bucket
        if bucket == "7_P":
            cands = [
                _StubRecallCand(8, 3, 9.4, 0.42, ["A"], (1, 1, 2, 2, 2, 1, 1), (0, 0, 2, 2, 0, 0, 0), (1, 1, 2, 2, 2, 2, 2)),
                _StubRecallCand(7, 2, 8.9, 0.55, ["A", "C"], (2, 2, 1, 1, 2, 2, 1), (0, 0, 0, 0, 2, 2, 2), (1, 1, 2, 2, 2, 2, 2), intra_topo_id=2),
                _StubRecallCand(10, 4, 8.1, 0.91, ["C"], (1, 2, 1, 1, 2, 2, 1), (0, 2, 0, 0, 0, 0, 2), (1, 1, 2, 2, 2, 2, 2)),
            ]
        elif bucket == "7_Z":
            cands = [
                _StubRecallCand(13, 6, 9.1, 0.38, ["A"], (1, 2, 1, 2, 2, 1, 2), (0, 0, 2, 2, 0, 0, 0), (1, 1, 2, 2, 2, 2, 2)),
                _StubRecallCand(6, 2, 8.7, 0.50, ["A"], (1, 1, 2, 2, 1, 1, 2), (0, 0, 0, 0, 2, 2, 2), (1, 1, 2, 2, 2, 2, 2), intra_topo_id=2),
            ]
        elif bucket == "5_P":
            cands = [
                _StubRecallCand(12, 5, 9.2, 0.61, ["A", "C"], (1, 1, 2, 2, 1), (0, 0, 0, 0, 2), (1, 1, 2, 2, 2)),
            ]
        else:
            cands = [
                _StubRecallCand(11, 5, 9.0, 0.60, ["A"], (1, 2, 1, 1, 2), (0, 0, 0, 0, 2), (1, 1, 2, 2, 2)),
            ]
        if feedback_spec:
            excl = set(feedback_spec.get("exclude_line_ids") or ())
            if excl:
                cands = [c for c in cands if c.line_id not in excl]
            if feedback_spec.get("strict_topo") and getattr(q_prof, "intra_topo_id", 0) != 0:
                cands = [c for c in cands if c.intra_topo_id != 0]
        return _StubRecallBatch(
            target_bucket=bucket,
            latency_ms=1.2,
            channel_counts={"A": len(cands), "B": 0, "C": 1 if cands else 0},
            candidates=cands,
        )


class _StubReranker:
    def __init__(self, delay_sec: float = 0.0) -> None:
        self.delay_sec = delay_sec
        self.calls = 0

    def score_pairs(
        self,
        q_prof: Any,
        cand_profs: list[Any],
        ccpoem_cos: list[float] | None = None,
    ) -> list[dict[str, float]]:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        self.calls += 1
        out: list[dict[str, float]] = []
        for idx, cand in enumerate(cand_profs):
            # Verify SQLite enrichment succeeded before neural reranker runs!
            assert cand.norm_text, "Candidate passed to OnnxReranker must carry norm_text"
            is_top = cand.line_id == 8
            is_hz = cand.line_id == 8 and q_prof.norm_text == "昔人已乘黃鶴去"
            out.append(
                {
                    "s_syn": 0.94 if is_top else max(0.35, 0.58 - 0.05 * idx),
                    "s_sem": 0.91 if is_top else max(0.30, 0.52 - 0.05 * idx),
                    "p_hezhang": 0.90 if is_hz else 0.05,
                    "p_local_dup": 0.02,
                    "p_pianku": 0.01,
                    "p_anti": 0.85 if ("無" in q_prof.norm_text and "有" in cand.norm_text) else 0.05,
                    "p_flow": 0.10,
                    "p_borrow": 0.05,
                }
            )
        return out

    def score_couplet(
        self,
        up_prof: Any,
        down_prof: Any,
        ccpoem_cos: float = 0.0,
    ) -> dict[str, float]:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        self.calls += 1
        is_anti = ("無" in up_prof.norm_text and "有" in down_prof.norm_text)
        return {
            "s_syn": 0.95,
            "s_sem": 0.90,
            "p_hezhang": 0.04,
            "p_local_dup": 0.02,
            "p_pianku": 0.01,
            "p_anti": 0.92 if is_anti else 0.05,
            "p_flow": 0.08,
            "p_borrow": 0.03,
        }


class _StubScorer:
    def score_candidates(
        self,
        q_prof: Any,
        candidates: list[Any],
        rerank_outputs: list[dict[str, float]] | None = None,
        weights_override: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        w = weights_override or {"alpha": 0.45, "w_t": 0.5, "w_d": 1.0, "w_b": 0.08, "beta_topo": 0.08}
        results: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            rr = rerank_outputs[idx] if rerank_outputs is not None else None
            s_syn = rr["s_syn"] if rr else 0.72 - 0.03 * idx
            s_sem = rr["s_sem"] if rr else 0.68 - 0.03 * idx
            tier = "T3" if cand.line_id == 8 else "T0"
            tier_gamma = TIER_GAMMAS[tier]
            topo_valid = (q_prof.intra_topo_id != 0 and q_prof.intra_topo_id == cand.intra_topo_id)
            topo_bonus = float(w["beta_topo"]) if topo_valid else 0.0

            defects: list[str] = []
            delta_sum = 0.0
            if rr and rr["p_hezhang"] >= 0.72:
                defects.append(DEFECT_FULL_HEZHANG)
                delta_sum = 0.85

            styles = [STYLE_GONGDUI if s_sem >= 0.85 else STYLE_KUANDUI]
            bonus_anti = float(rr["p_anti"]) if (rr and rr["p_anti"] > 0.5) else 0.0
            if bonus_anti > 0:
                styles.append(STYLE_FANDUI)

            results.append(
                {
                    "line_id": cand.line_id,
                    "poem_id": cand.poem_id,
                    "s_syn": s_syn,
                    "s_sem": s_sem,
                    "topo_bonus": topo_bonus,
                    "intra_topo_valid": topo_valid,
                    "tier": tier,
                    "tier_gamma": tier_gamma,
                    "delta_sum": delta_sum,
                    "bonus_anti": bonus_anti,
                    "styles": styles,
                    "defects": defects,
                }
            )
        return results

    def explain_pair(
        self,
        up_prof: Any,
        down_prof: Any,
        rerank_out: dict[str, float] | None = None,
        ccpoem_cos: float = 0.0,
        weights_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        s_syn = rerank_out["s_syn"] if rerank_out else 0.76
        s_sem = rerank_out["s_sem"] if rerank_out else 0.74
        bonus_anti = float(rerank_out["p_anti"]) if (rerank_out and rerank_out["p_anti"] > 0.5) else 0.0
        styles = [STYLE_GONGDUI]
        if bonus_anti > 0:
            styles.append(STYLE_FANDUI)
        return {
            "s_syn": s_syn,
            "s_sem": s_sem,
            "topo_bonus": 0.0,
            "intra_topo_valid": False,
            "tier": "T0",
            "tier_gamma": 1.0,
            "delta_sum": 0.0,
            "bonus_anti": bonus_anti,
            "styles": styles,
            "defects": [],
            "diagnostics": ["句法節奏逐位對齊"],
        }


def _parse_sse_body(raw_bytes: bytes) -> list[tuple[str, dict[str, Any]]]:
    text = raw_bytes.decode("utf-8")
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                ev_data = line.split(":", 1)[1].strip()
        assert ev_name and ev_data, f"Malformed SSE frame: {block!r}"
        events.append((ev_name, json.loads(ev_data)))
    return events


@pytest.fixture()
def sample_db(tmp_path: Path) -> Path:
    db_file = _build_sample_sqlite(tmp_path / "corpus.sqlite")
    yield db_file
    close_connections(db_file)


@pytest.fixture()
def sample_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)

    index_html = "<!doctype html><html><head><title>Cento</title></head><body>集句</body></html>"
    (dist / "index.html").write_text(index_html, encoding="utf-8")

    js_raw = b"console.log('cento-classical-ui');\n"
    (assets / "index-a1b2c3.js").write_bytes(js_raw)
    (assets / "index-a1b2c3.js.gz").write_bytes(gzip.compress(js_raw))
    (assets / "index-a1b2c3.js.br").write_bytes(b"BROTLI_PRECOMPRESSED_BYTES")
    return dist


@pytest.fixture()
def test_engine(sample_db: Path) -> CentoEngine:
    return CentoEngine(
        db_path=sample_db,
        feedback_db_path=sample_db.parent / "feedback.sqlite",
        profiler=_StubProfiler(),
        retriever=_StubRetriever(),
        reranker=_StubReranker(),
        scorer=_StubScorer(),
    )


# ---------------------------------------------------------------------------
# 1. Read-Only SQLite Store & Traditional/Simplified Presentation Isolation
# ---------------------------------------------------------------------------


def test_store_readonly_mmap_and_missing_db_raises(
    sample_db: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    missing = tmp_path / "does_not_exist.sqlite"
    with pytest.raises(FileNotFoundError):
        open_ro_connection(missing)
    assert not missing.exists(), "mode=ro must NEVER create an empty SQLite file"

    # Corrupt SQLite DB triggers `sqlite3.Error` warning in `_lookup_corpus_line_id` (never silently swallowed)
    corrupt_db = tmp_path / "corrupt.sqlite"
    corrupt_db.write_bytes(b"NOT_A_VALID_SQLITE_HEADER_BYTES")
    bad_eng = CentoEngine(
        db_path=corrupt_db,
        feedback_db_path=tmp_path / "fb_corrupt.sqlite",
        profiler=_StubProfiler(),
        retriever=_StubRetriever(),
        reranker=_StubReranker(),
        scorer=_StubScorer(),
    )
    try:
        with caplog.at_level("WARNING", logger="cento.server.engine"):
            assert bad_eng._lookup_corpus_line_id("山光悅鳥性") is None
        assert any("SQLite canonical line_id lookup failed" in rec.message for rec in caplog.records)
    finally:
        close_connections(corrupt_db)

    conn = open_ro_connection(sample_db)
    try:
        qo = conn.execute("PRAGMA query_only;").fetchone()[0]
        assert int(qo) == 1
        default_mmap = conn.execute("PRAGMA mmap_size;").fetchone()[0]
        assert int(default_mmap) == 0

        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM lines WHERE line_id = 0")
    finally:
        conn.close()

    conn_mmap = open_ro_connection(sample_db, mmap_size=MMAP_SIZE_BYTES)
    try:
        mmap_val = conn_mmap.execute("PRAGMA mmap_size;").fetchone()[0]
        # macOS libsqlite3 clamps 2 GiB (0x80000000) to SQLITE_MAX_MMAP_SIZE (0x7FFF0000 = 2,147,418,112)
        assert 2_000_000_000 <= int(mmap_val) <= MMAP_SIZE_BYTES
    finally:
        conn_mmap.close()


def test_store_strict_traditional_preservation_and_thread_safety(sample_db: Path) -> None:
    meta = fetch_lines_meta([0, 3, 8], db_path=sample_db)
    # Canonical Traditional NEVER collapses 雲->云 or 餞->饯
    assert meta[3]["text_trad"] == "白雲千載空悠悠"
    assert meta[3]["text_simp"] == "白云千载空悠悠"
    assert meta[8]["text_trad"] == "春風飲餞灞陵原"
    assert meta[8]["text_simp"] == "春风饮饯灞陵原"
    assert meta[0]["has_variant"] is True
    assert meta[3]["has_variant"] is False

    # Verify thread-safe pooled connections across 8 concurrent worker threads
    def _worker(lid: int) -> str:
        detail = fetch_line_detail(lid, db_path=sample_db)
        assert detail is not None
        return detail["text_trad"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        outs = list(pool.map(_worker, [0, 3, 6, 7, 8, 13, 0, 3] * 4))
    assert outs[0] == "昔人已乘黃鶴去"
    assert outs[1] == "白雲千載空悠悠"


def test_store_line_detail_lvsui_variants_and_mixed_meter_highlight(sample_db: Path) -> None:
    # Regulated poem with Yingkui Lvsui Fang Hui commentary + Siku textual variant
    d0 = fetch_line_detail(0, db_path=sample_db)
    assert d0 is not None
    assert d0["highlight_index"] == 0
    assert d0["lines"][0]["is_highlighted"] is True
    assert d0["lvsui_info"] is not None
    assert d0["lvsui_info"]["volume"] == 1
    assert "方回批曰" in d0["lvsui_info"]["fanghui_comment"]
    assert "神品" in d0["lvsui_info"]["fanghui_comment_simp"]
    assert len(d0["variants"]) == 1
    assert d0["variants"][0]["variant_text_trad"] == "昔人已乘白雲去"
    assert d0["variants"][0]["variant_text_simp"] == "昔人已乘白云去"
    assert d0["variants"][0]["diff_positions"] == [4, 5]

    # Mixed-meter song (`太一況，天馬下，天馬來出月支窟，背為虎文龍翼骨。`)
    d13 = fetch_line_detail(13, db_path=sample_db)
    assert d13 is not None
    assert len(d13["lines"]) == 4
    assert d13["highlight_index"] == 2
    assert d13["lines"][2]["text_trad"] == "天馬來出月支窟"
    assert d13["lines"][2]["is_highlighted"] is True
    assert d13["lvsui_info"] is None

    # Same-poem detection via fast PK lookup
    same_pids = find_same_poem_ids("無邊落木蕭蕭下", [1, 2, 3, 4], db_path=sample_db)
    assert same_pids == {2}

    counts = fetch_corpus_counts(sample_db)
    assert counts == {"poems": 6, "lines": 15, "lvsui_poems": 1, "line_variants": 1}


# ---------------------------------------------------------------------------
# 2. Validation & Negative Error Paths (400 / 404 — Zero Swallowed Errors)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_search_and_explain_negative_inputs_return_400(
    test_engine: CentoEngine,
    sample_dist: Path,
) -> None:
    app = create_app(engine=test_engine, dist_dir=sample_dist, warmup_on_start=False)
    client = app.test_client()

    bad_search_payloads: list[tuple[Any, str]] = [
        ({"query": ""}, "empty_query"),
        ({"query": "   "}, "empty_query"),
        ({"query": "山光悅鳥"}, "invalid_length"),         # 4 chars
        ({"query": "山光悅鳥性潭"}, "invalid_length"),     # 6 chars
        ({"query": "天馬來出月支窟原"}, "invalid_length"), # 8 chars
        ({"query": "山光，悅鳥性"}, "non_hanzi"),          # Chinese punctuation
        ({"query": "天馬來出月支窟。"}, "non_hanzi"),      # Trailing period
        ({"query": "山光 悅鳥性"}, "non_hanzi"),           # Internal space
        ({"query": "abcde"}, "non_hanzi"),                 # ASCII letters
        ({"query": "12345"}, "non_hanzi"),                 # Digits
        ({"query": "山光□鳥性"}, "non_hanzi"),             # Missing-char box □
        ({"query": 12345}, "invalid_type"),
        ({"query": "山光悅鳥性", "flip_role": "yes"}, "invalid_type"),
    ]
    for body, expected_code in bad_search_payloads:
        resp = await client.post("/api/search", json=body)
        assert resp.status_code == 400, f"Expected 400 for {body!r}, got {resp.status_code}"
        err = await resp.get_json()
        assert err["error"] == expected_code

    # Malformed non-JSON body
    raw_resp = await client.post(
        "/api/search",
        data="not-json",
        headers={"Content-Type": "application/json"},
    )
    assert raw_resp.status_code == 400
    assert (await raw_resp.get_json())["error"] == "invalid_json"

    # `/api/explain` invalid parameters
    r_missing = await client.get("/api/explain", query_string={"up": "山光悅鳥性"})
    assert r_missing.status_code == 400
    assert (await r_missing.get_json())["error"] == "missing_parameter"

    r_mismatch = await client.get(
        "/api/explain",
        query_string={"up": "山光悅鳥性", "down": "春風飲餞灞陵原"},
    )
    assert r_mismatch.status_code == 400
    assert (await r_mismatch.get_json())["error"] == "length_mismatch"

    r_punct = await client.get(
        "/api/explain",
        query_string={"up": "山光，鳥性", "down": "潭影空人心"},
    )
    assert r_punct.status_code == 400
    assert (await r_punct.get_json())["error"] == "non_hanzi"

    # `/api/line/<id>` missing & invalid IDs
    r_404 = await client.get("/api/line/999999")
    assert r_404.status_code == 404
    assert (await r_404.get_json())["error"] == "not_found"

    r_neg = await client.get("/api/line/-7")
    assert r_neg.status_code == 404

    r_nan = await client.get("/api/line/notanumber")
    assert r_nan.status_code == 400
    assert (await r_nan.get_json())["error"] == "invalid_line_id"

    # Unknown API endpoint returns JSON 404
    r_unknown = await client.get("/api/nonexistent")
    assert r_unknown.status_code == 404
    assert (await r_unknown.get_json())["error"] == "endpoint_not_found"


# ---------------------------------------------------------------------------
# 3. SSE Search Flow, Same-Poem Detection, Isomorphic Formula & Cache Hit Rate
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_search_sse_three_events_and_isomorphic_formula(
    test_engine: CentoEngine,
    sample_dist: Path,
) -> None:
    app = create_app(engine=test_engine, dist_dir=sample_dist, warmup_on_start=False)
    client = app.test_client()

    # Query in Simplified Chinese -> normalized to Canonical Traditional
    resp = await client.post("/api/search", json={"query": "天马来出月支窟"})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["Content-Type"]

    events = _parse_sse_body(await resp.get_data())
    assert [e[0] for e in events] == ["profile", "recall", "rerank"]

    prof_ev = events[0][1]
    assert prof_ev["query_raw"] == "天马来出月支窟"
    assert prof_ev["norm_text"] == "天馬來出月支窟"
    assert prof_ev["text_simp"] == "天马来出月支窟"
    assert prof_ev["inferred_role"] == "up"
    assert prof_ev["target_bucket"] == "7_P"
    assert len(prof_ev["chars"]) == 7
    assert prof_ev["chars"][-1]["char_trad"] == "窟"
    assert prof_ev["chars"][-1]["tone_symbol"] == "●"

    rec_ev = events[1][1]
    assert rec_ev["count"] == 3
    assert rec_ev["preview_top10"][0]["text_trad"] == "春風飲餞灞陵原"

    rr_ev = events[2][1]
    assert rr_ev["degraded"] is False
    w = rr_ev["weights"]
    cands = rr_ev["candidates"]
    assert len(cands) == 3
    top = cands[0]
    assert top["text_trad"] == "春風飲餞灞陵原"
    assert top["text_simp"] == "春风饮饯灞陵原"
    assert top["up_text_trad"] == "天馬來出月支窟"
    assert top["down_text_trad"] == "春風飲餞灞陵原"
    assert top["tier"] == "T3"
    assert len(top["char_grid"]) == 7

    # Verify exact isomorphic formula equality between backend and client slider math
    for c in cands:
        expected = compute_composite_score(
            c["s_syn"],
            c["s_sem"],
            c["topo_bonus"],
            c["tier_gamma"],
            c["delta_sum"],
            c["bonus_anti"],
            alpha=w["alpha"],
            w_t=w["w_t"],
            w_d=w["w_d"],
            w_b=w["w_b"],
        )
        assert abs(c["total_score"] - expected) < 1e-5

    # Query `無邊落木蕭蕭下` -> verify `不盡長江滾滾來` is flagged `is_same_poem=True`
    resp2 = await client.post("/api/search", json={"query": "無邊落木蕭蕭下"})
    ev2 = _parse_sse_body(await resp2.get_data())
    cands2 = ev2[2][1]["candidates"]
    by_text = {c["text_trad"]: c for c in cands2}
    assert by_text["不盡長江滾滾來"]["is_same_poem"] is True
    assert by_text["春風飲餞灞陵原"]["is_same_poem"] is False
    assert by_text["不盡長江滾滾來"]["topo_bonus"] > 0.0

    # Repeat first query -> verify search LRUCache hit increments
    await client.post("/api/search", json={"query": "天马来出月支窟"})
    stats_resp = await client.get("/api/stats")
    stats = await stats_resp.get_json()
    assert stats["caches"]["search"]["hits"] >= 1
    assert stats["caches"]["profile"]["maxsize"] == PROFILE_CACHE_MAXSIZE
    assert stats["caches"]["search"]["maxsize"] == SEARCH_CACHE_MAXSIZE


# ---------------------------------------------------------------------------
# 4. Dual-Line Free Couplet Evaluator (`/api/explain`) & Tail-Tone Diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_explain_valid_and_invalid_tail_tone_critique(
    test_engine: CentoEngine,
    sample_dist: Path,
) -> None:
    app = create_app(engine=test_engine, dist_dir=sample_dist, warmup_on_start=False)
    client = app.test_client()

    # Valid 上仄下平 couplet (`翼` Ze, `通` Ping)
    ok_resp = await client.get(
        "/api/explain",
        query_string={"up": "身無彩鳳雙飛翼", "down": "心有靈犀一點通"},
    )
    assert ok_resp.status_code == 200
    ok_data = await ok_resp.get_json()
    assert ok_data["tail_tone_valid"] is True
    assert ok_data["roles_reversed"] is False
    assert ok_data["tail_diagnostic"] is None
    assert "反对" in ok_data["styles"]
    assert "反對" in ok_data["styles_trad"]
    assert ok_data["bonus_anti"] > 0.0
    assert ok_data["total_score"] <= 1.0
    assert len(ok_data["char_grid"]) == 7

    # Reversed roles (`上平下仄`: Ping-tail in `up`, Ze-tail in `down`) -> `roles_reversed=True`!
    rev_resp = await client.get(
        "/api/explain",
        query_string={"up": "心有靈犀一點通", "down": "身無彩鳳雙飛翼"},
    )
    assert rev_resp.status_code == 200
    rev_data = await rev_resp.get_json()
    assert rev_data["tail_tone_valid"] is False
    assert rev_data["roles_reversed"] is True
    assert rev_data["tail_diagnostic"] is not None
    assert any(k in rev_data["tail_diagnostic"] for k in ("反置", "颠倒", "顛倒", "互換", "互换"))

    # Same Ping-tail couplet (`原` Ping, `來` Ping) -> reports `失对/同平仄尾` diagnostic, `roles_reversed=False`!
    bad_tail = await client.get(
        "/api/explain",
        query_string={"up": "春風飲餞灞陵原", "down": "不盡長江滾滾來"},
    )
    assert bad_tail.status_code == 200
    bad_data = await bad_tail.get_json()
    assert bad_data["tail_tone_valid"] is False
    assert bad_data["roles_reversed"] is False
    assert bad_data["tail_diagnostic"] is not None
    assert "失对/同平仄尾" in bad_data["tail_diagnostic"]
    assert any("失对/同平仄尾" in d for d in bad_data["diagnostics"])


# ---------------------------------------------------------------------------
# 5. ONNX Thread Alignment, Semaphore Timeout Degradation & Missing Model Fallback
# ---------------------------------------------------------------------------


def test_onnx_thread_alignment_and_concurrent_sqlite_pool_safety(
    sample_db: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    half_cores = max(1, (os.cpu_count() or 4) // 2)
    thr = default_intra_op_threads()
    assert thr == half_cores
    opts = build_ort_session_options()
    assert opts.intra_op_num_threads == thr
    assert opts.inter_op_num_threads == 1
    assert opts.enable_cpu_mem_arena is False
    assert opts.enable_mem_pattern is False

    # Regression for #80 [P0]: 12 concurrent worker threads mixing `_lookup_corpus_line` & `fetch_lines_meta`
    # over the 2-slot `_BoundedRoPool` MUST NEVER trigger SQLite `API misuse` or drop canonical lookups!
    eng = CentoEngine(
        db_path=sample_db,
        profiler=_StubProfiler(),
        retriever=_StubRetriever(),
        reranker=None,
        scorer=_StubScorer(),
    )
    caplog.set_level(logging.WARNING, logger="cento.server.engine")
    caplog.clear()

    def _hammer(i: int) -> tuple[int | None, str | None, int]:
        meta = fetch_lines_meta([0, 1, 4, 8, 13], db_path=sample_db)
        target = "春風飲餞灞陵原" if (i % 2 == 0) else "天馬來出月支窟"
        res = eng._lookup_corpus_line(target)
        return (res[0] if res else None, res[1] if res else None, len(meta))

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_hammer, range(240)))

    assert caplog.records == [], f"Unexpected SQLite concurrency warnings: {[r.message for r in caplog.records]}"
    for i, (lid, ntxt, mlen) in enumerate(results):
        expected_lid = 8 if (i % 2 == 0) else 13
        assert lid == expected_lid
        assert mlen == 5
    eng.close()


@pytest.mark.asyncio
async def test_rerank_semaphore_timeout_graceful_degradation(sample_db: Path, sample_dist: Path) -> None:
    # Configure Semaphore(2) with 60ms timeout and a 220ms slow reranker
    slow_reranker = _StubReranker(delay_sec=0.22)
    eng = CentoEngine(
        db_path=sample_db,
        profiler=_StubProfiler(),
        retriever=_StubRetriever(),
        reranker=slow_reranker,
        scorer=_StubScorer(),
        rerank_concurrency=2,
        rerank_timeout_sec=0.06,
    )
    app = create_app(engine=eng, dist_dir=sample_dist, warmup_on_start=False)
    client = app.test_client()

    queries = [
        "天馬來出月支窟",
        "無邊落木蕭蕭下",
        "身無彩鳳雙飛翼",
        "黃鶴一去不復返",
    ]
    responses = await asyncio.gather(
        *(client.post("/api/search", json={"query": q}) for q in queries)
    )
    rerank_events = [_parse_sse_body(await r.get_data())[2][1] for r in responses]

    normal_cnt = sum(1 for ev in rerank_events if not ev["degraded"])
    degraded_cnt = sum(1 for ev in rerank_events if ev["degraded"])
    assert normal_cnt == 2
    assert degraded_cnt == 2
    for ev in rerank_events:
        assert len(ev["candidates"]) > 0
        if ev["degraded"]:
            assert ev["degrade_reason"] == "semaphore_timeout"

    # Verify degraded responses did NOT poison the search cache: subsequent request recovers!
    degraded_idx = next(i for i, ev in enumerate(rerank_events) if ev["degraded"])
    retry_resp = await client.post("/api/search", json={"query": queries[degraded_idx]})
    retry_rr = _parse_sse_body(await retry_resp.get_data())[2][1]
    assert retry_rr["degraded"] is False


@pytest.mark.asyncio
async def test_missing_reranker_onnx_graceful_fallback(
    sample_db: Path,
    sample_dist: Path,
    tmp_path: Path,
) -> None:
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    eng = CentoEngine(
        db_path=sample_db,
        models_dir=empty_models,
        profiler=_StubProfiler(),
        retriever=_StubRetriever(),
        scorer=_StubScorer(),
        allow_missing_reranker=True,
    )
    assert eng.degraded_mode is True

    app = create_app(engine=eng, dist_dir=sample_dist, warmup_on_start=False)
    client = app.test_client()

    exp_resp = await client.get(
        "/api/explain",
        query_string={"up": "身無彩鳳雙飛翼", "down": "心有靈犀一點通"},
    )
    assert exp_resp.status_code == 200
    assert exp_resp.headers.get("X-Cento-Degraded") == "true"
    exp_json = await exp_resp.get_json()
    assert exp_json["degraded"] is True
    assert exp_json["degrade_reason"] == "reranker_model_missing"

    hz = await (await client.get("/healthz")).get_json()
    assert hz["status"] == "degraded"
    assert hz["degraded_mode"] is True


# ---------------------------------------------------------------------------
# 6. SSE Client Mid-Stream Disconnect Cancellation & Cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_client_disconnect_aborts_downstream_rerank(sample_db: Path) -> None:
    reranker = _StubReranker(delay_sec=0.05)
    eng = CentoEngine(
        db_path=sample_db,
        profiler=_StubProfiler(),
        retriever=_StubRetriever(),
        reranker=reranker,
        scorer=_StubScorer(),
    )

    gen = eng.stream_search("天馬來出月支窟")
    first_event, first_payload = await anext(gen)
    assert first_event == "profile"
    assert first_payload["norm_text"] == "天馬來出月支窟"

    # Simulate client aborting SSE stream right after receiving `event: profile`
    await gen.aclose()

    assert eng.cancelled_streams == 1
    assert reranker.calls == 0, "Aborted SSE stream must not execute downstream ONNX reranker"
    assert eng._rerank_sem._value == eng.rerank_concurrency


# ---------------------------------------------------------------------------
# 7. Weights, Healthz RSS Sanity, and Static `.br` / `.gz` Asset Negotiation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_weights_healthz_and_precompressed_static_assets(
    test_engine: CentoEngine,
    sample_dist: Path,
) -> None:
    await test_engine.warmup()
    app = create_app(engine=test_engine, dist_dir=sample_dist, warmup_on_start=False)
    client = app.test_client()

    # `/api/weights`
    w_resp = await client.get("/api/weights")
    assert w_resp.status_code == 200
    w_json = await w_resp.get_json()
    assert "alpha" in w_json and "sliders" in w_json
    assert set(w_json["sliders"].keys()) == {"alpha", "w_t", "w_d"}

    # `/healthz` RSS MB sanity check (guards against macOS ru_maxrss byte-vs-KB x1024 bug)
    rss = get_process_rss_mb()
    assert 5.0 < rss < 4000.0
    hz = await (await client.get("/healthz")).get_json()
    assert hz["status"] == "ok"
    assert hz["warmed_up"] is True
    assert hz["buckets"]["7_P"] == 7

    # Static `index.html` (`no-cache`)
    idx_resp = await client.get("/")
    assert idx_resp.status_code == 200
    assert "text/html" in idx_resp.headers["Content-Type"]
    assert idx_resp.headers["Cache-Control"] == "no-cache"
    assert "集句" in (await idx_resp.get_data()).decode("utf-8")

    # Pre-compressed Brotli `.br` negotiation + immutable cache header
    br_resp = await client.get(
        "/assets/index-a1b2c3.js",
        headers={"Accept-Encoding": "gzip, deflate, br"},
    )
    assert br_resp.status_code == 200
    assert br_resp.headers.get("Content-Encoding") == "br"
    assert "text/javascript" in br_resp.headers["Content-Type"]
    assert "immutable" in br_resp.headers["Cache-Control"]
    assert br_resp.headers.get("Vary") == "Accept-Encoding"
    assert await br_resp.get_data() == b"BROTLI_PRECOMPRESSED_BYTES"

    # Pre-compressed Gzip `.gz` negotiation
    gz_resp = await client.get(
        "/assets/index-a1b2c3.js",
        headers={"Accept-Encoding": "gzip"},
    )
    assert gz_resp.status_code == 200
    assert gz_resp.headers.get("Content-Encoding") == "gzip"
    assert gzip.decompress(await gz_resp.get_data()) == b"console.log('cento-classical-ui');\n"

    # Uncompressed fallback when no Accept-Encoding sent
    plain_resp = await client.get("/assets/index-a1b2c3.js", headers={"Accept-Encoding": "identity"})
    assert plain_resp.status_code == 200
    assert "Content-Encoding" not in plain_resp.headers
    assert await plain_resp.get_data() == b"console.log('cento-classical-ui');\n"

    # Missing asset with extension returns clean 404 (not SPA HTML fallback)
    miss_asset = await client.get("/assets/does-not-exist.js")
    assert miss_asset.status_code == 404

    # Directory traversal attempt blocked cleanly
    trav = await client.get("/..%2F..%2Fpyproject.toml")
    assert trav.status_code == 404


# ---------------------------------------------------------------------------
# 8. Ping-Tail Query Slot Orientation, Role Flipping & Hezhang Bottom-Sinking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ping_tail_slot_orientation_role_flip_and_hezhang_sinking(
    test_engine: CentoEngine,
    sample_dist: Path,
) -> None:
    app = create_app(engine=test_engine, dist_dir=sample_dist, warmup_on_start=False)
    client = app.test_client()

    # 1) Ping-tail query (`中巴之東巴東山` -> `inferred_role == "down"`, seeks `7_Z` upper line)
    resp_down = await client.post("/api/search", json={"query": "中巴之東巴東山"})
    assert resp_down.status_code == 200
    ev_down = _parse_sse_body(await resp_down.get_data())
    assert ev_down[0][1]["inferred_role"] == "down"
    assert ev_down[0][1]["target_bucket"] == "7_Z"

    cands_down = ev_down[2][1]["candidates"]
    assert len(cands_down) >= 1
    c0 = cands_down[0]
    assert c0["candidate_role"] == "up"
    # Upper slot MUST be the Ze-tail candidate; lower slot MUST be the Ping-tail query!
    assert c0["up_text_trad"] == c0["text_trad"]
    assert c0["down_text_trad"] == "中巴之東巴東山"
    assert c0["char_grid"][0]["up_char_trad"] == c0["text_trad"][0]
    assert c0["char_grid"][0]["down_char_trad"] == "中"

    # 2) Dual-reading tail char (`看`) exposes `can_flip_role=True`, and `flip_role=True` flips bucket
    r_base = await client.post("/api/search", json={"query": "獨上高樓看", "flip_role": False})
    ev_base = _parse_sse_body(await r_base.get_data())
    assert ev_base[0][1]["can_flip_role"] is True
    assert ev_base[0][1]["inferred_role"] == "up"
    assert ev_base[0][1]["target_bucket"] == "5_P"

    r_flip = await client.post("/api/search", json={"query": "獨上高樓看", "flip_role": True})
    ev_flip = _parse_sse_body(await r_flip.get_data())
    assert ev_flip[0][1]["role_flipped"] is True
    assert ev_flip[0][1]["inferred_role"] == "down"
    assert ev_flip[0][1]["target_bucket"] == "5_Z"

    # 3) Query triggering `全句合掌` on highest-structure candidate (line_id=8) -> strictly sinks to last!
    #    Meanwhile `Channel O` Origin Oracle guarantees canonical partner `此地空餘黃鶴樓` (line_id=1) is recalled!
    r_hz = await client.post("/api/search", json={"query": "昔人已乘黃鶴去"})
    rr_hz = _parse_sse_body(await r_hz.get_data())[2][1]
    cands_hz = rr_hz["candidates"]
    assert len(cands_hz) == 4
    assert any(c["text_trad"] == "此地空餘黃鶴樓" and c.get("is_origin_couplet") is True for c in cands_hz)
    assert any(c["text_trad"] == "此地空餘黃鶴樓" for c in rr_hz.get("origin_couplets", []))
    assert cands_hz[-1]["line_id"] == 8
    assert DEFECT_FULL_HEZHANG in cands_hz[-1]["defects"]
    assert all(DEFECT_FULL_HEZHANG not in c["defects"] for c in cands_hz[:-1])


@pytest.mark.asyncio
async def test_feedback_api_lifecycle_rescan_and_validation_errors(
    test_engine: CentoEngine,
    sample_dist: Path,
) -> None:
    app = create_app(engine=test_engine, dist_dir=sample_dist, warmup_on_start=False)
    client = app.test_client()

    # 1) Negative validation branches (zero swallowed errors)
    r_bad_json = await client.post("/api/feedback", data="not-json", headers={"Content-Type": "text/plain"})
    assert r_bad_json.status_code == 400

    for bad_payload in (
        {"query": "天馬來出月支窟", "candidate_line_id": -1, "candidate_trad": "春風飲餞灞陵原", "verdict": "up"},
        {"query": "天馬來出月支窟", "candidate_line_id": "abc", "candidate_trad": "春風飲餞灞陵原", "verdict": "up"},
        {"query": "天馬來出月支窟", "candidate_line_id": 8, "candidate_trad": "春風飲餞灞陵原", "verdict": "invalid"},
        {"query": "天馬來出月支窟", "candidate_line_id": 8, "candidate_trad": "春風飲餞灞陵原", "verdict": ["up"]},
        {"query": "天馬來出月支窟", "candidate_line_id": 8, "candidate_trad": "非七言句", "verdict": "down"},
        {"query": "天馬來出月支窟", "candidate_line_id": 8, "candidate_trad": "春風飲餞，灞陵原", "verdict": "down"},
        {"query": "天馬來出月支窟", "candidate_line_id": 8, "candidate_trad": 12345, "verdict": "down"},
        {"query": "天馬來出月支窟", "candidate_line_id": 8, "candidate_trad": "春風飲餞灞陵原", "verdict": "down", "reason": "unknown_tag"},
        {"query": "天馬來出月支窟", "candidate_line_id": 8, "candidate_trad": "春風飲餞灞陵原", "verdict": "down", "reason": 999},
        {"query": "天馬來出月支窟", "candidate_line_id": 8, "candidate_trad": "潭影空人心", "verdict": "down", "reason": "syntax_mismatch"},
        {"query": "天馬來出月支窟", "flip_role": "bad", "candidate_line_id": 8, "candidate_trad": "春風飲餞灞陵原", "verdict": "up"},
    ):
        r_err = await client.post("/api/feedback", json=bad_payload)
        assert r_err.status_code == 400, f"Expected 400 for {bad_payload}, got {r_err.status_code}"

    r_del_missing = await client.delete("/api/feedback")
    assert r_del_missing.status_code == 400

    r_bad_strict = await client.post("/api/search", json={"query": "天馬來出月支窟", "strict_topo": "nope"})
    assert r_bad_strict.status_code == 400

    # 2) Positive benchmark (`verdict='up'`) -> stored in isolated `feedback.sqlite` and reflected in `/api/search`
    r_up = await client.post(
        "/api/feedback",
        json={
            "query": "天马来出月支窟",
            "candidate_line_id": 8,
            "candidate_trad": "春風飲餞灞陵原",
            "verdict": "up",
        },
    )
    assert r_up.status_code == 200
    b_up = await r_up.get_json()
    assert b_up["action"] == "recorded"
    assert b_up["feedback_summary"]["positive_count"] == 1

    r_get = await client.get("/api/feedback", query_string={"query": "天馬來出月支窟"})
    assert r_get.status_code == 200
    b_get = await r_get.get_json()
    assert len(b_get["items"]) == 1
    assert b_get["global_stats"]["positive"] == 1

    r_search_up = await client.post("/api/search", json={"query": "天馬來出月支窟"})
    rr_up = _parse_sse_body(await r_search_up.get_data())[2][1]
    assert rr_up["feedback_summary"]["active"] is True
    c8 = next(c for c in rr_up["candidates"] if c["line_id"] == 8)
    assert c8["feedback_verdict"] == "up"

    # 3) Negative critique (`verdict='down'`) -> excludes dismissed line_id on subsequent rescan
    r_down = await client.post(
        "/api/feedback",
        json={
            "query": "天馬來出月支窟",
            "candidate_line_id": 7,
            "candidate_trad": "心有靈犀一點通",
            "verdict": "down",
            "reason": "syntax_mismatch",
        },
    )
    assert r_down.status_code == 200
    r_search_dn = await client.post("/api/search", json={"query": "天馬來出月支窟"})
    rr_dn = _parse_sse_body(await r_search_dn.get_data())[2][1]
    assert all(c["line_id"] != 7 for c in rr_dn["candidates"])
    assert test_engine._retriever.last_feedback_spec is not None
    assert 7 in test_engine._retriever.last_feedback_spec["exclude_line_ids"]
    dm7 = next(d for d in rr_dn["feedback_summary"]["dismissed_items"] if d["line_id"] == 7)
    assert dm7["text_simp"] == "心有灵犀一点通"

    # 4) Undo single item (`verdict='clear'`) & full query reset (`DELETE /api/feedback`)
    r_undo = await client.post(
        "/api/feedback",
        json={
            "query": "天馬來出月支窟",
            "candidate_line_id": 7,
            "verdict": "clear",
        },
    )
    assert r_undo.status_code == 200
    assert (await r_undo.get_json())["feedback_summary"]["negative_count"] == 0

    r_reset = await client.delete("/api/feedback", query_string={"query": "天馬來出月支窟"})
    assert r_reset.status_code == 200
    assert (await r_reset.get_json())["feedback_summary"]["active"] is False

    # 5) [P1-8] Public `strict_topo=True` WITHOUT user feedback keeps `feedback_summary.active == False`
    #    while passing `strict_topo` to retriever and isolating `search_cache` keys cleanly!
    r_st_off = await client.post("/api/search", json={"query": "中巴之東巴東山", "strict_topo": False})
    rr_st_off = _parse_sse_body(await r_st_off.get_data())[2][1]
    assert rr_st_off["feedback_summary"]["active"] is False

    hits_before = test_engine.search_cache.stats()["hits"]
    r_st_on1 = await client.post("/api/search", json={"query": "中巴之東巴東山", "strict_topo": True})
    rr_st_on1 = _parse_sse_body(await r_st_on1.get_data())[2][1]
    assert rr_st_on1["feedback_summary"]["active"] is False
    assert rr_st_on1["feedback_summary"]["strict_topo"] is True
    assert test_engine._retriever.last_feedback_spec is not None
    assert test_engine._retriever.last_feedback_spec["strict_topo"] is True
    assert len(rr_st_on1["candidates"]) < len(rr_st_off["candidates"])  # non-topo line_id=13 filtered out!

    r_st_on2 = await client.post("/api/search", json={"query": "中巴之東巴東山", "strict_topo": True})
    rr_st_on2 = _parse_sse_body(await r_st_on2.get_data())[2][1]
    assert test_engine.search_cache.stats()["hits"] == hits_before + 1
    assert len(rr_st_on2["candidates"]) == len(rr_st_on1["candidates"])

    # 6) [R2-P1-1] Cross-handle WAL writes & file unlink/recreate MUST invalidate `_known_queries` cache!
    from cento.server.feedback import FeedbackStore

    ext_store = FeedbackStore(test_engine.feedback_store.db_path)
    ext_store.record_feedback(
        query_trad="中巴之東巴東山",
        query_role="down",
        candidate_line_id=6,
        candidate_trad="身無彩鳳雙飛翼",
        verdict="up",
    )
    assert len(test_engine.feedback_store.list_query_feedback("中巴之東巴東山", "down")) == 1
    assert len(test_engine.feedback_store.list_query_feedback("中巴之東巴東山")) == 1

    # Unlink & recreate DB at identical path via external handle -> existing handle sees fresh records
    for suffix in ("", "-wal", "-shm"):
        Path(f"{test_engine.feedback_store.db_path}{suffix}").unlink(missing_ok=True)
    recreated = FeedbackStore(test_engine.feedback_store.db_path)
    recreated.record_feedback(
        query_trad="昔人已乘黃鶴去",
        query_role="up",
        candidate_line_id=8,
        candidate_trad="春風飲餞灞陵原",
        verdict="down",
        reason="syntax_mismatch",
    )
    assert test_engine.feedback_store.list_query_feedback("中巴之東巴東山", "down") == []
    assert len(test_engine.feedback_store.list_query_feedback("昔人已乘黃鶴去", "up")) == 1
    test_engine.feedback_store.clear_query_feedback("昔人已乘黃鶴去")


# ---------------------------------------------------------------------------
# 9. Real Corpus SQLite Integration Check (runs automatically when S1 DB exists)
# ---------------------------------------------------------------------------


def test_real_corpus_sqlite_readonly_probe_when_available() -> None:
    from cento.constants import CORPUS_DB_PATH

    if not CORPUS_DB_PATH.is_file():
        pytest.skip("Real corpus.sqlite not yet built")

    counts = fetch_corpus_counts(CORPUS_DB_PATH)
    if counts["lines"] == 0:
        pytest.skip("corpus.sqlite is currently being populated")

    conn = open_ro_connection(CORPUS_DB_PATH)
    row = conn.execute(
        "SELECT line_id, poem_id, norm_text FROM lines WHERE norm_text = ? LIMIT 1",
        ("春風飲餞灞陵原",),
    ).fetchone()
    if row is not None:
        lid = int(row["line_id"])
        detail = fetch_line_detail(lid, db_path=CORPUS_DB_PATH)
        assert detail is not None
        assert detail["text_trad"] == "春風飲餞灞陵原"
        assert detail["text_simp"] == "春风饮饯灞陵原"
        assert detail["lines"][detail["highlight_index"]]["is_highlighted"] is True

    lv_row = conn.execute(
        """
        SELECT l.line_id
        FROM lvsui_poems lv
        JOIN lines l ON l.poem_id = lv.matched_poem_id
        WHERE lv.matched_poem_id IS NOT NULL
        LIMIT 1
        """
    ).fetchone()
    if lv_row is not None:
        lv_detail = fetch_line_detail(int(lv_row["line_id"]), db_path=CORPUS_DB_PATH)
        assert lv_detail is not None
        assert lv_detail["lvsui_info"] is not None


@pytest.mark.asyncio
async def test_real_fullstack_engine_anchors_when_available() -> None:
    import gc
    import sys

    from cento.constants import BUCKETS_DIR, CORPUS_DB_PATH, MODELS_DIR

    required = [
        CORPUS_DB_PATH,
        MODELS_DIR / "upos_int8.onnx",
        MODELS_DIR / "reranker_int8.onnx",
        BUCKETS_DIR / "7_P_records.npy",
    ]
    if not all(p.is_file() for p in required):
        pytest.skip("Full S1-S6 production artifacts not all present on disk")

    gc.collect()
    rss_before = get_process_rss_mb()
    eng = CentoEngine(allow_missing_reranker=False)
    try:
        await eng.warmup()
        snap = eng.stats_snapshot()
        assert snap["status"] == "ok"
        assert snap["degraded_mode"] is False
        if "torch" not in sys.modules:
            assert snap["rss_mb"] < 2560.0, f"Resident RSS {snap['rss_mb']} MB exceeds 2.5 GiB budget"
        else:
            # In full-suite `make test`, earlier offline M5 tests loaded PyTorch into the shared pytest runner
            engine_rss_delta = snap["rss_mb"] - rss_before
            assert engine_rss_delta < 2450.0, f"CentoEngine RSS delta {engine_rss_delta:.1f} MB exceeds budget"

        app = create_app(engine=eng, warmup_on_start=False)
        client = app.test_client()

        resp = await client.post("/api/search", json={"query": "天马来出月支窟"})
        assert resp.status_code == 200
        events = _parse_sse_body(await resp.get_data())
        assert [e[0] for e in events] == ["profile", "recall", "rerank"]
        rr = events[2][1]
        assert rr["degraded"] is False
        cross_poem = [c for c in rr["candidates"] if not c["is_same_poem"]]
        top10_texts = [c["text_trad"] for c in cross_poem[:10]]
        assert "春風飲餞灞陵原" in top10_texts, f"Expected 春風飲餞灞陵原 in Top-10, got {top10_texts}"
        target_card = next(c for c in cross_poem[:10] if c["text_trad"] == "春風飲餞灞陵原")
        assert target_card["tier"] == "T3"
        assert target_card["defects"] == []

        # Regression A: `中巴之东巴东山` -> `負秦況有秦有司` MUST rank #1, non-repeating lines carry `未应重字`,
        # and non-parallel quatrain opening line `江水開闢流其間` (0.087) is excluded from `origin_couplets`!
        r_zb = await client.post("/api/search", json={"query": "中巴之东巴东山"})
        rr_zb = _parse_sse_body(await r_zb.get_data())[2][1]
        assert rr_zb["topo_summary"]["has_query_topo"] is True
        assert rr_zb["origin_couplets"] == []
        cross_zb = [c for c in rr_zb["candidates"] if not c["is_same_poem"]]
        assert cross_zb[0]["text_trad"] == "負秦況有秦有司", f"Expected 負秦況有秦有司 at #1, got {[c['text_trad'] for c in cross_zb[:5]]}"
        assert cross_zb[0]["intra_topo_valid"] is True and cross_zb[0]["defects"] == []
        for non_topo in [c for c in cross_zb if not c["intra_topo_valid"]]:
            assert "未应重字" in non_topo["defects"]
            assert STYLE_GONGDUI not in non_topo["styles"]

        # Regression B: `高人以饮为忙事` <-> `浮世除诗尽强名` bidirectional `origin_couplets` 100% present!
        r_gm1 = await client.post("/api/search", json={"query": "高人以饮为忙事"})
        rr_gm1 = _parse_sse_body(await r_gm1.get_data())[2][1]
        assert any(c["text_trad"] == "浮世除詩盡強名" for c in rr_gm1["origin_couplets"])
        assert any(c["text_trad"] == "浮世除詩盡強名" and c["is_same_poem"] for c in rr_gm1["candidates"])

        r_gm2 = await client.post("/api/search", json={"query": "浮世除诗尽强名"})
        rr_gm2 = _parse_sse_body(await r_gm2.get_data())[2][1]
        assert any(c["text_trad"] == "高人以飲為忙事" for c in rr_gm2["origin_couplets"])
        assert any(c["text_trad"] == "高人以飲為忙事" and c["is_same_poem"] for c in rr_gm2["candidates"])

        # Regression C: `对酒当歌歌不成` -> Origin `行樂及時時已晚` recalled; `不 == 不` collisions penalized (not clean #1!)
        r_dj = await client.post("/api/search", json={"query": "对酒当歌歌不成"})
        rr_dj = _parse_sse_body(await r_dj.get_data())[2][1]
        assert any(c["text_trad"] == "行樂及時時已晚" for c in rr_dj["origin_couplets"])
        cross_dj = [c for c in rr_dj["candidates"] if not c["is_same_poem"]]
        assert cross_dj[0]["text_trad"][5] != "不", f"Top-1 collided on 不==不: {cross_dj[0]['text_trad']}"
        assert cross_dj[0]["defects"] == []

        # Regression D ([P1-1]): `急管韻朱絃` preserves canonical `絃` and hits `Channel O` partner `清歌凝白雪`
        r_jg = await client.post("/api/search", json={"query": "急管韻朱絃"})
        rr_jg = _parse_sse_body(await r_jg.get_data())[2][1]
        assert any(c["text_trad"] == "清歌凝白雪" for c in rr_jg["origin_couplets"])

        # Regression E (Issue #5 & R2 [P1-3]): `<= 1.0` score cap, particle-tail conservation,
        # and stateless COLD-CACHE `<1e-4` `/api/explain` vs `/api/search` parity (both explain-first & search-first)!
        eng.search_cache.clear()
        eng.profile_cache.clear()
        ex_cold_first = await (
            await client.get(
                "/api/explain",
                query_string={"up": "暮年作吏寧長策", "down": "浮世除詩盡強名"},
            )
        ).get_json()
        for q_bi in ("浮世除詩盡強名", "暮年作吏寧長策"):
            eng.search_cache.clear()
            r_bi = await client.post("/api/search", json={"query": q_bi})
            cands_bi = _parse_sse_body(await r_bi.get_data())[2][1]["candidates"]
            partner_txt = "暮年作吏寧長策" if q_bi == "浮世除詩盡強名" else "浮世除詩盡強名"
            hit_bi = next(c for c in cands_bi if c["text_trad"] == partner_txt)
            assert abs(float(hit_bi["total_score"]) - float(ex_cold_first["total_score"])) < 1e-4
            assert hit_bi["styles"] == ex_cold_first["styles"]
            assert hit_bi["defects"] == ex_cold_first["defects"]

        for q_check in ("鴉啼影亂天將暮", "流水落花春去也", "山光悅鳥性", "花明月暗籠輕霧", "天马来出月支窟"):
            r_chk = await client.post("/api/search", json={"query": q_check})
            ev_chk = _parse_sse_body(await r_chk.get_data())
            cands_chk = ev_chk[2][1]["candidates"]
            assert all(0.0 < float(c["total_score"]) <= 1.0 for c in cands_chk)
            top_c = next(c for c in cands_chk if not c["is_same_poem"])
            # Clear caches before `/api/explain` to prove strictly stateless cold-cache parity
            # (including `烟波回想洞庭山` where `s2t` converts `烟` -> `煙` unless canonical glyph is synced)!
            eng.search_cache.clear()
            eng.profile_cache.clear()
            ex_resp = await client.get(
                "/api/explain",
                query_string={"up": top_c["up_text_trad"], "down": top_c["down_text_trad"]},
            )
            ex_json = await ex_resp.get_json()
            assert abs(float(top_c["total_score"]) - float(ex_json["total_score"])) < 1e-4
            assert top_c["styles"] == ex_json["styles"]
            assert top_c["defects"] == ex_json["defects"]
            assert ex_json["roles_reversed"] is False

        # Regression F (R3 `s2t` classical glyph variant parity):
        # 1) `天馬來出月支窟 / 烟波回想洞庭山` (in-corpus `烟` vs OpenCC `煙`, both Trad & Simp explain)
        r_tm = await client.post("/api/search", json={"query": "天馬來出月支窟"})
        cands_tm = _parse_sse_body(await r_tm.get_data())[2][1]["candidates"]
        yanbo_card = next(c for c in cands_tm if c["text_trad"] == "烟波回想洞庭山")
        for up_q, dn_q in (
            ("天馬來出月支窟", "烟波回想洞庭山"),
            ("天马来出月支窟", "烟波回想洞庭山"),
            ("天馬來出月支窟", "煙波回想洞庭山"),
        ):
            eng.search_cache.clear()
            eng.profile_cache.clear()
            ex_yb = await (
                await client.get("/api/explain", query_string={"up": up_q, "down": dn_q})
            ).get_json()
            assert abs(float(yanbo_card["total_score"]) - float(ex_yb["total_score"])) < 1e-4
            assert yanbo_card["styles"] == ex_yb["styles"]
            assert yanbo_card["defects"] == ex_yb["defects"]
            assert ex_yb["down_text_trad"] == "烟波回想洞庭山"

        # 2) Simplified `花明月暗笼轻雾 / 烟淡烟浓远近秋` (`烟` -> `煙` variant fallback) & `个里灵山处处通` (`里` -> `裏`)
        eng.search_cache.clear()
        eng.profile_cache.clear()
        ex_hm_simp = await (
            await client.get(
                "/api/explain",
                query_string={"up": "花明月暗笼轻雾", "down": "烟淡烟浓远近秋"},
            )
        ).get_json()
        eng.search_cache.clear()
        eng.profile_cache.clear()
        ex_hm_trad = await (
            await client.get(
                "/api/explain",
                query_string={"up": "花明月暗籠輕霧", "down": "烟淡烟濃遠近秋"},
            )
        ).get_json()
        assert abs(float(ex_hm_simp["total_score"]) - float(ex_hm_trad["total_score"])) < 1e-4
        assert ex_hm_simp["styles"] == ex_hm_trad["styles"]
        assert ex_hm_simp["defects"] == ex_hm_trad["defects"] == ["未应重字"]
        assert STYLE_GONGDUI not in ex_hm_simp["styles"]
        assert ex_hm_simp["down_text_trad"] == "烟淡烟濃遠近秋"

        r_yd_rev = await client.post("/api/search", json={"query": "烟淡烟浓远近秋"})
        cands_yd_rev = _parse_sse_body(await r_yd_rev.get_data())[2][1]["candidates"]
        hm_in_rev = next((c for c in cands_yd_rev if c["text_trad"] == "花明月暗籠輕霧"), None)
        if hm_in_rev is not None:
            assert abs(float(hm_in_rev["total_score"]) - float(ex_hm_simp["total_score"])) < 1e-4
            assert hm_in_rev["styles"] == ex_hm_simp["styles"]
            assert hm_in_rev["defects"] == ex_hm_simp["defects"]

        eng.profile_cache.clear()
        geli_prof, geli_ev = eng._profile_sync("个里灵山处处通", False)
        assert geli_prof.norm_text == "個裏靈山處處通"
        assert geli_ev["norm_text"] == "個裏靈山處處通"

        # Regression G (v0.4.0 JSON contract closure: `words/segments/self_pair`, `origin_is_parallel`,
        # `defect_details`, `tri_layer`, `upos_match_level/label`, and cold-cache search-vs-explain parity):
        r_hhl = await client.post("/api/search", json={"query": "黃鶴一去不復返"})
        ev_hhl = _parse_sse_body(await r_hhl.get_data())
        prof_hhl = ev_hhl[0][1]
        assert "words" in prof_hhl and "segments" in prof_hhl and "self_pair" in prof_hhl
        rr_hhl = ev_hhl[2][1]
        orig_hhl = next(o for o in rr_hhl["origin_couplets"] if o["text_trad"] == "白雲千載空悠悠")
        assert orig_hhl["origin_is_parallel"] is False
        assert any(d["code"] == "未应重字" for d in orig_hhl["defect_details"])
        assert "tri_layer" in orig_hhl and orig_hhl["tri_layer"]["form_trad"]

        r_parallel_orig = await client.post("/api/search", json={"query": "高人以飲為忙事"})
        rr_par = _parse_sse_body(await r_parallel_orig.get_data())[2][1]
        orig_par = next(o for o in rr_par["origin_couplets"] if o["text_trad"] == "浮世除詩盡強名")
        assert orig_par["origin_is_parallel"] is True

        eng.search_cache.clear()
        eng.profile_cache.clear()
        r_bieyi = await client.post("/api/search", json={"query": "別易會難無可奈"})
        ev_bieyi = _parse_sse_body(await r_bieyi.get_data())
        assert ev_bieyi[0][1]["self_pair"]["active"] is True
        c_lvjian = next(c for c in ev_bieyi[2][1]["candidates"] if c["text_trad"] == "履堅抱節有誰如")
        assert "反对" not in c_lvjian["styles"]
        assert c_lvjian["bonus_anti"] == 0.0
        assert "当句对" in c_lvjian["styles"]

        eng.search_cache.clear()
        eng.profile_cache.clear()
        ex_bieyi = await (
            await client.get(
                "/api/explain",
                query_string={"up": "別易會難無可奈", "down": "履堅抱節有誰如"},
            )
        ).get_json()
        assert ex_bieyi["up_profile"]["words"] == ev_bieyi[0][1]["words"]
        assert ex_bieyi["up_profile"]["segments"] == ev_bieyi[0][1]["segments"]
        assert ex_bieyi["up_profile"]["self_pair"] == ev_bieyi[0][1]["self_pair"]
        assert abs(float(c_lvjian["total_score"]) - float(ex_bieyi["total_score"])) < 1e-4
        assert c_lvjian["styles"] == ex_bieyi["styles"]
        assert [g["upos_match_label_trad"] for g in c_lvjian["char_grid"]] == [
            g["upos_match_label_trad"] for g in ex_bieyi["char_grid"]
        ]

        # Regression H (v0.5.0 Issue #10 & #11 Black-Box API Verification in Full `C=40` AND Quickstart `C=0` Modes):
        async def _assert_v050_blackbox_cases(active_client: Any, active_eng: CentoEngine, mode_label: str) -> None:
            active_eng.search_cache.clear()
            active_eng.profile_cache.clear()

            # 1) Bug 5: `GET /api/explain?up=山光悅鳥性&down=潭影空人心` -> `工對`
            ex_sg = await (
                await active_client.get("/api/explain", query_string={"up": "山光悅鳥性", "down": "潭影空人心"})
            ).get_json()
            assert "工对" in ex_sg["styles"] and "工對" in ex_sg["styles_trad"], f"[{mode_label}] 山光悅鳥性 lost 工對"

            # 2) Bug 1: `POST /api/search {"query": "何人左手作右字"}`
            r_hr = await active_client.post("/api/search", json={"query": "何人左手作右字"})
            ev_hr = _parse_sse_body(await r_hr.get_data())
            assert ev_hr[0][1]["self_pair"]["active"] is True
            assert ev_hr[0][1]["self_pair"].get("slot_type") == "cross_2_5"
            cross_hr = [c for c in ev_hr[2][1]["candidates"] if not c["is_same_poem"]]
            hr_by_txt = {c["text_trad"]: c for c in cross_hr}

            for bad_sp in ("先師當年末後句", "六一先生入後碑", "繫肘方書識是非", "曾讀前書笑古今"):
                if bad_sp in hr_by_txt:
                    assert "当句对" not in hr_by_txt[bad_sp]["styles"], f"[{mode_label}] {bad_sp} got false 當句對"

            ex_xizhou = await (
                await active_client.get("/api/explain", query_string={"up": "何人左手作右字", "down": "繫肘方書識是非"})
            ).get_json()
            assert "当句对" not in ex_xizhou["styles"]
            xizhou_score = (
                float(hr_by_txt["繫肘方書識是非"]["total_score"])
                if "繫肘方書識是非" in hr_by_txt
                else float(ex_xizhou["total_score"])
            )
            for true_sp in ("無騎北將服南官", "不見前賢畏後生", "莫似北客歌南風"):
                assert true_sp in hr_by_txt, f"[{mode_label}] {true_sp} not recalled for 何人左手作右字"
                assert "当句对" in hr_by_txt[true_sp]["styles"], f"[{mode_label}] {true_sp} missing 當句對"
                assert float(hr_by_txt[true_sp]["total_score"]) > xizhou_score, (
                    f"[{mode_label}] {true_sp} ({hr_by_txt[true_sp]['total_score']}) <= 繫肘 ({xizhou_score})"
                )

            # 3) Bug 2: `POST /api/search {"query": "使君家世旧湖海"}`
            r_sj = await active_client.post("/api/search", json={"query": "使君家世旧湖海"})
            ev_sj = _parse_sse_body(await r_sj.get_data())
            assert ev_sj[0][1]["segments"] == ["2-2-3"], f"[{mode_label}] segments={ev_sj[0][1]['segments']}"
            cross_sj = [c for c in ev_sj[2][1]["candidates"] if not c["is_same_poem"]]
            sj_by_txt = {c["text_trad"]: c for c in cross_sj}
            if "白首儒生困路岐" in sj_by_txt:
                assert "工对" not in sj_by_txt["白首儒生困路岐"]["styles"]
            ex_bs = await (
                await active_client.get("/api/explain", query_string={"up": "使君家世舊湖海", "down": "白首儒生困路岐"})
            ).get_json()
            assert "工对" not in ex_bs["styles"] and "宽对" in ex_bs["styles"]
            top5_sj_attr = [
                c
                for c in cross_sj[:5]
                if c["char_grid"][4]["down_upos"] in ("ADJ", "NOUN", "PROPN")
                and c["char_grid"][5]["down_upos"] in ("NOUN", "PROPN")
                and c["char_grid"][6]["down_upos"] in ("NOUN", "PROPN")
            ]
            assert len(top5_sj_attr) >= 1, (
                f"[{mode_label}] No true 2-2-3 attributive NP in Top-5: {[c['text_trad'] for c in cross_sj[:5]]}"
            )

            # 4) Bug 3: `砌下落梅如雪乱 -> 檻前輕浪帶鷗來` in Top-5 & `尋章摘句老鵰蟲 -> 撥草瞻風尋劍客` in Top-100
            r_qx = await active_client.post("/api/search", json={"query": "砌下落梅如雪乱"})
            ev_qx = _parse_sse_body(await r_qx.get_data())
            ruxue_word = next(w for w in ev_qx[0][1]["words"] if w["text_trad"] == "如雪")
            assert ruxue_word["upos"] == "VERB" and ruxue_word["structure_trad"] == "動賓"
            cross_qx = [c for c in ev_qx[2][1]["candidates"] if not c["is_same_poem"]]
            top5_qx_texts = [c["text_trad"] for c in cross_qx[:5]]
            assert "檻前輕浪帶鷗來" in top5_qx_texts, f"[{mode_label}] Top-5 missed 檻前輕浪帶鷗來: {top5_qx_texts}"
            jq_card = next(c for c in cross_qx[:5] if c["text_trad"] == "檻前輕浪帶鷗來")
            active_eng.search_cache.clear()
            active_eng.profile_cache.clear()
            ex_jq = await (
                await active_client.get("/api/explain", query_string={"up": "砌下落梅如雪亂", "down": "檻前輕浪帶鷗來"})
            ).get_json()
            assert abs(float(jq_card["total_score"]) - float(ex_jq["total_score"])) < 1e-4
            assert jq_card["styles"] == ex_jq["styles"]

            r_xz = await active_client.post("/api/search", json={"query": "尋章摘句老鵰蟲"})
            ev_xz = _parse_sse_body(await r_xz.get_data())
            cross_xz_texts = [c["text_trad"] for c in ev_xz[2][1]["candidates"] if not c["is_same_poem"]]
            assert "撥草瞻風尋劍客" in cross_xz_texts, f"[{mode_label}] Top-100 missed 撥草瞻風尋劍客"

            # 5) Bug 4: `POST /api/search {"query": "邂逅孤豚笑肥牛"}`
            r_xh = await active_client.post("/api/search", json={"query": "邂逅孤豚笑肥牛"})
            ev_xh = _parse_sse_body(await r_xh.get_data())
            p_xh = ev_xh[0][1]
            assert [p_xh["chars"][0]["upos"], p_xh["chars"][1]["upos"]] == ["VERB", "VERB"]
            assert p_xh["words"][0]["structure_trad"] == "聯綿"
            assert p_xh["words"][0]["structure_simp"] == "联绵"
            assert "天文" not in p_xh["chars"][6]["sem_classes"]
            cross_xh = [c for c in ev_xh[2][1]["candidates"] if not c["is_same_poem"]]
            assert cross_xh[0]["text_trad"] != "行看勁氣噓長虹", f"[{mode_label}] 行看勁氣噓長虹 ranked #1!"
            xh_by_txt = {c["text_trad"]: c for c in cross_xh}
            if "已凝重露資清氣" in xh_by_txt:
                assert "工对" not in xh_by_txt["已凝重露資清氣"]["styles"]
            ex_yn = await (
                await active_client.get("/api/explain", query_string={"up": "邂逅孤豚笑肥牛", "down": "已凝重露資清氣"})
            ).get_json()
            assert "工对" not in ex_yn["styles"]
            if "借对" in ex_yn["styles"]:
                assert "宽对" in ex_yn["styles"]

        await _assert_v050_blackbox_cases(client, eng, "C=40")

        # Close C=40 engine first to stay strictly within `<2.5 GiB` steady-state RSS, then verify `C=0` Quickstart!
        eng.close()
        from cento.recall.retriever import TriChannelRetriever

        ret_c0 = TriChannelRetriever(
            buckets_dir=BUCKETS_DIR,
            enable_channel_c=False,
            scanner_workers=2,
        )
        eng_c0 = CentoEngine(retriever=ret_c0, allow_missing_reranker=False)
        try:
            await eng_c0.warmup()
            app_c0 = create_app(engine=eng_c0, warmup_on_start=False)
            client_c0 = app_c0.test_client()
            await _assert_v050_blackbox_cases(client_c0, eng_c0, "C=0")
        finally:
            eng_c0.close()
    finally:
        eng.close()
        close_connections(CORPUS_DB_PATH)


