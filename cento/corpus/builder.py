"""SQLite corpus builder (`data/processed/corpus.sqlite`) for Stage S1 (§3.1, §3.2)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from cento.constants import CORPUS_DB_PATH, EXTERNAL_DATA_DIR, VALID_LENGTHS
from cento.corpus.lvsui import (
    MAX_ANCHOR_EDIT_DISTANCE,
    FiveGramPoemIndex,
    extract_lvsui_and_variants,
)
from cento.corpus.normalizer import (
    is_pure_cjk_hanzi,
    normalize_traditional,
    segment_poem_paragraphs,
    strip_inline_notes,
    verify_no_t2s_collapse,
)

SCHEMA_DDL = """
CREATE TABLE poems (
    poem_id INTEGER PRIMARY KEY,
    dynasty TEXT NOT NULL,
    author TEXT NOT NULL,
    title TEXT NOT NULL,
    volume TEXT NOT NULL,
    full_text TEXT NOT NULL,
    sha1 TEXT NOT NULL UNIQUE
);

CREATE TABLE lines (
    line_id INTEGER PRIMARY KEY,
    poem_id INTEGER NOT NULL,
    couplet_idx INTEGER NOT NULL,
    side INTEGER NOT NULL,
    total_lines INTEGER NOT NULL,
    length INTEGER NOT NULL,
    text TEXT NOT NULL,
    norm_text TEXT NOT NULL,
    FOREIGN KEY (poem_id) REFERENCES poems(poem_id)
);

CREATE TABLE lvsui_poems (
    lvsui_id INTEGER PRIMARY KEY,
    volume INTEGER NOT NULL,
    category TEXT NOT NULL,
    meter INTEGER NOT NULL,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    matched_poem_id INTEGER,
    edit_distance INTEGER,
    fanghui_comment TEXT NOT NULL,
    FOREIGN KEY (matched_poem_id) REFERENCES poems(poem_id)
);

CREATE TABLE line_variants (
    line_id INTEGER NOT NULL,
    source TEXT NOT NULL,
    variant_text TEXT NOT NULL,
    diff_positions TEXT NOT NULL,
    FOREIGN KEY (line_id) REFERENCES lines(line_id)
);
"""

INDEX_DDL = """
CREATE INDEX idx_poems_dynasty_author ON poems(dynasty, author);
CREATE INDEX idx_lines_poem_id ON lines(poem_id, couplet_idx, side);
CREATE INDEX idx_lines_norm_text ON lines(norm_text);
CREATE INDEX idx_lines_length ON lines(length);
CREATE INDEX idx_lvsui_matched_poem ON lvsui_poems(matched_poem_id, edit_distance);
CREATE INDEX idx_lvsui_volume ON lvsui_poems(volume);
CREATE INDEX idx_line_variants_line_id ON line_variants(line_id);
"""


@dataclass(frozen=True, slots=True)
class CorpusErratum:
    """Authoritative philological erratum correcting a known base-edition OCR error."""

    dynasty: str
    author: str
    title: str
    wrong_norm_line: str
    canonical_line: str
    source_note: str
    diff_positions: tuple[int, ...]


# Deterministic authoritative errata table (preserving `dedup_sha1` & contiguous `poem_id`/`line_id` invariant!)
CORPUS_ERRATA: tuple[CorpusErratum, ...] = (
    CorpusErratum(
        dynasty="唐",
        author="杜牧",
        title="湖南正初招李郢秀才",
        wrong_norm_line="一溪寒水淺深情",
        canonical_line="一溪寒水淺深清",
        source_note="全唐詩卷522校勘（底本訛作情）",
        diff_positions=(6,),
    ),
)

_ERRATA_BY_POEM: dict[tuple[str, str, str], tuple[CorpusErratum, ...]] = {}
for _err in CORPUS_ERRATA:
    _key = (_err.dynasty, _err.author, _err.title)
    _ERRATA_BY_POEM[_key] = (*_ERRATA_BY_POEM.get(_key, ()), _err)


@dataclass(slots=True)
class CorpusBuildStats:
    """Summary metrics from building `corpus.sqlite`."""

    tang_shards: int
    song_shards: int
    raw_poems_scanned: int
    duplicate_poems_dropped: int
    poems_inserted: int
    lines_inserted: int
    lines_5_char: int
    lines_7_char: int
    lvsui_total: int
    lvsui_matched: int
    lvsui_match_rate: float
    line_variants_inserted: int
    elapsed_sec: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _discover_shards(poetry_dir: Path, prefix: str) -> list[Path]:
    """Return deterministically ordered JSON shards `poet.{tang,song}.0..N.json`."""
    qts_dir = poetry_dir / "全唐诗"
    candidates = list(qts_dir.glob(f"{prefix}.*.json"))
    if not candidates:
        raise FileNotFoundError(f"No `{prefix}.*.json` shards found under {qts_dir}")

    def _shard_num(path: Path) -> int:
        parts = path.name.split(".")
        return int(parts[-2])

    return sorted(candidates, key=_shard_num)


def build_corpus_sqlite(
    db_path: Path = CORPUS_DB_PATH,
    poetry_dir: Path | None = None,
    lvsui_json_path: Path | None = None,
) -> CorpusBuildStats:
    """Build deterministic `data/processed/corpus.sqlite` and verify Stage S1 gates."""
    verify_no_t2s_collapse()
    t0 = time.perf_counter()

    resolved_poetry_dir = poetry_dir or (EXTERNAL_DATA_DIR / "chinese-poetry")
    resolved_lvsui_path = lvsui_json_path or (
        EXTERNAL_DATA_DIR / "lvsui" / "wikisource_lvsui_49vols.json"
    )

    tang_shards = _discover_shards(resolved_poetry_dir, "poet.tang")
    song_shards = _discover_shards(resolved_poetry_dir, "poet.song")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db_path = db_path.with_suffix(".sqlite.tmp")
    for stale in (
        tmp_db_path,
        Path(f"{tmp_db_path}-wal"),
        Path(f"{tmp_db_path}-shm"),
    ):
        if stale.exists():
            stale.unlink()

    conn = sqlite3.connect(str(tmp_db_path))
    try:
        # Use WAL + large page cache during bulk build
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -131072;")
        conn.executescript(SCHEMA_DDL)

        seen_sha1: set[str] = set()
        poem_index = FiveGramPoemIndex()

        raw_poems_scanned = 0
        duplicate_poems_dropped = 0
        poem_id = 0
        line_id = 0
        lines_5_char = 0
        lines_7_char = 0

        poem_batch: list[tuple[int, str, str, str, str, str, str]] = []
        line_batch: list[tuple[int, int, int, int, int, int, str, str]] = []
        errata_variants: list[tuple[int, str, str, str]] = []

        for dynasty, shards in (("唐", tang_shards), ("宋", song_shards)):
            for shard_path in shards:
                volume_tag = shard_path.stem  # e.g. "poet.tang.0"
                records = json.loads(shard_path.read_text(encoding="utf-8"))
                for item in records:
                    raw_poems_scanned += 1
                    raw_author = strip_inline_notes(str(item.get("author") or "")).strip()
                    norm_author = normalize_traditional(raw_author) or "佚名"

                    raw_title = strip_inline_notes(str(item.get("title") or "")).strip()
                    norm_title = normalize_traditional(raw_title) or "無題"

                    paragraphs = item.get("paragraphs") or []
                    if not isinstance(paragraphs, list):
                        continue

                    seg = segment_poem_paragraphs(paragraphs)
                    if seg is None:
                        continue

                    # Deduplicate by (norm_author, canonical_body) (§3.1 Rule 4) BEFORE applying errata
                    # so `dedup_sha1`, deduplication order, and all 2,576,960 `poem_id`/`line_id`s stay 100% invariant!
                    dedup_sha1 = hashlib.sha1(
                        f"{norm_author}\x00{seg.canonical_body}".encode("utf-8")
                    ).hexdigest()
                    if dedup_sha1 in seen_sha1:
                        duplicate_poems_dropped += 1
                        continue
                    seen_sha1.add(dedup_sha1)

                    poem_errata = _ERRATA_BY_POEM.get((dynasty, norm_author, norm_title), ())
                    line_errata_map: dict[str, CorpusErratum] = {
                        e.wrong_norm_line: e for e in poem_errata
                    }
                    poem_full_text = seg.full_text
                    if line_errata_map and any(sl.norm_text in line_errata_map for sl in seg.lines):
                        for sl in seg.lines:
                            err = line_errata_map.get(sl.norm_text)
                            if err is not None:
                                poem_full_text = poem_full_text.replace(sl.norm_text, err.canonical_line)
                                if sl.raw_text != sl.norm_text:
                                    poem_full_text = poem_full_text.replace(sl.raw_text, err.canonical_line)

                    cur_poem_id = poem_id
                    poem_id += 1
                    poem_batch.append(
                        (
                            cur_poem_id,
                            dynasty,
                            norm_author,
                            norm_title,
                            volume_tag,
                            poem_full_text,
                            dedup_sha1,
                        )
                    )

                    # Map original clause index -> assigned contiguous line_id for 5-gram indexing
                    slot_to_lid: dict[tuple[int, int], int] = {}
                    for sl in seg.lines:
                        cur_lid = line_id
                        line_id += 1
                        if sl.length == 5:
                            lines_5_char += 1
                        else:
                            lines_7_char += 1
                        slot_to_lid[(sl.couplet_idx, sl.side)] = cur_lid
                        err = line_errata_map.get(sl.norm_text)
                        if err is not None:
                            rec_raw = err.canonical_line
                            rec_norm = err.canonical_line
                            errata_variants.append(
                                (
                                    cur_lid,
                                    err.source_note,
                                    err.wrong_norm_line,
                                    json.dumps(list(err.diff_positions), separators=(",", ":")),
                                )
                            )
                        else:
                            rec_raw = sl.raw_text
                            rec_norm = sl.norm_text
                        line_batch.append(
                            (
                                cur_lid,
                                cur_poem_id,
                                sl.couplet_idx,
                                sl.side,
                                seg.total_lines,
                                sl.length,
                                rec_raw,
                                rec_norm,
                            )
                        )

                    # Feed all 5/7-char clauses (including rare 1-lacuna lines) into 5-gram poem index
                    raw_clauses = seg.canonical_body.split("\n")
                    if len(raw_clauses) >= 8:
                        clause_entries: list[tuple[int | None, str]] = []
                        for c_idx, c_txt in enumerate(raw_clauses):
                            if line_errata_map and c_txt in line_errata_map:
                                c_txt = line_errata_map[c_txt].canonical_line
                            if len(c_txt) in VALID_LENGTHS and (
                                is_pure_cjk_hanzi(c_txt)
                                or (
                                    c_txt.count("□") == 1
                                    and is_pure_cjk_hanzi(c_txt.replace("□", ""))
                                )
                            ):
                                lid_opt = slot_to_lid.get((c_idx // 2, c_idx % 2))
                                clause_entries.append((lid_opt, c_txt))
                        if len(clause_entries) >= 8:
                            poem_index.add_poem_clauses(
                                poem_id=cur_poem_id,
                                author=norm_author,
                                title=norm_title,
                                clause_entries=clause_entries,
                            )

                    if len(poem_batch) >= 10000:
                        with conn:
                            conn.executemany(
                                "INSERT INTO poems VALUES (?, ?, ?, ?, ?, ?, ?)",
                                poem_batch,
                            )
                            conn.executemany(
                                "INSERT INTO lines VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                line_batch,
                            )
                        poem_batch.clear()
                        line_batch.clear()

        if poem_batch or line_batch:
            with conn:
                if poem_batch:
                    conn.executemany(
                        "INSERT INTO poems VALUES (?, ?, ?, ?, ?, ?, ?)",
                        poem_batch,
                    )
                if line_batch:
                    conn.executemany(
                        "INSERT INTO lines VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        line_batch,
                    )
            poem_batch.clear()
            line_batch.clear()

        # Stage S1 Part 2: Yingkui Lvsui 49-volume anchoring & variant extraction (§3.2)
        lvsui_records, variant_records = extract_lvsui_and_variants(
            lvsui_json_path=resolved_lvsui_path,
            poem_index=poem_index,
            max_match_distance=MAX_ANCHOR_EDIT_DISTANCE,
        )

        with conn:
            conn.executemany(
                "INSERT INTO lvsui_poems VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        r.lvsui_id,
                        r.volume,
                        r.category,
                        r.meter,
                        r.title,
                        r.author,
                        r.raw_text,
                        r.matched_poem_id,
                        r.edit_distance,
                        r.fanghui_comment,
                    )
                    for r in lvsui_records
                ],
            )
            all_variant_rows = [
                (
                    v.line_id,
                    v.source,
                    v.variant_text,
                    v.diff_positions,
                )
                for v in variant_records
            ] + errata_variants
            conn.executemany(
                "INSERT INTO line_variants VALUES (?, ?, ?, ?)",
                all_variant_rows,
            )
            conn.executescript(INDEX_DDL)

        # Checkpoint WAL and switch final artifact to single-file DELETE journal mode so
        # `?mode=ro` URI connections & read-only Docker volume mounts (`:ro`) never fail on `-shm` creation!
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("PRAGMA journal_mode = DELETE;")
        conn.execute("ANALYZE;")
        conn.close()
    except Exception:
        conn.close()
        if tmp_db_path.exists():
            tmp_db_path.unlink()
        raise

    # Atomic replace into final path
    for stale_sidecar in (Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if stale_sidecar.exists():
            stale_sidecar.unlink()
    tmp_db_path.replace(db_path)

    lvsui_total = len(lvsui_records)
    lvsui_matched = sum(1 for r in lvsui_records if r.matched_poem_id is not None)
    match_rate = lvsui_matched / lvsui_total if lvsui_total else 0.0
    elapsed = time.perf_counter() - t0

    return CorpusBuildStats(
        tang_shards=len(tang_shards),
        song_shards=len(song_shards),
        raw_poems_scanned=raw_poems_scanned,
        duplicate_poems_dropped=duplicate_poems_dropped,
        poems_inserted=poem_id,
        lines_inserted=line_id,
        lines_5_char=lines_5_char,
        lines_7_char=lines_7_char,
        lvsui_total=lvsui_total,
        lvsui_matched=lvsui_matched,
        lvsui_match_rate=round(match_rate, 6),
        line_variants_inserted=len(variant_records) + len(errata_variants),
        elapsed_sec=round(elapsed, 2),
    )
