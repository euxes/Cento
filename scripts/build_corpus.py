#!/usr/bin/env python3
"""Stage S1 Corpus Builder entrypoint: builds `data/processed/corpus.sqlite` and verifies S1 gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cento.constants import CORPUS_DB_PATH
from cento.corpus.builder import build_corpus_sqlite


def main() -> int:
    print(f"[S1] Building Canonical Traditional corpus SQLite -> {CORPUS_DB_PATH} ...", flush=True)
    stats = build_corpus_sqlite(db_path=CORPUS_DB_PATH)
    print(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2), flush=True)

    # Hard Stage S1 Gate assertions (§3.2, §11)
    if not (2954 <= stats.lvsui_total <= 3074):
        raise SystemExit(
            f"[FAIL] Stage S1 Gate breached: lvsui_total={stats.lvsui_total} outside 3014±2% [2954, 3074]"
        )
    if stats.lvsui_match_rate < 0.90:
        raise SystemExit(
            f"[FAIL] Stage S1 Gate breached: lvsui_match_rate={stats.lvsui_match_rate:.4f} < 0.90"
        )
    if stats.lines_inserted < 2_500_000:
        raise SystemExit(
            f"[FAIL] Stage S1 Gate breached: lines_inserted={stats.lines_inserted} unexpectedly low"
        )

    print(
        f"[PASS] Stage S1 gates verified: {stats.poems_inserted:,} poems, "
        f"{stats.lines_inserted:,} lines, Lvsui {stats.lvsui_total} poems "
        f"(match rate {stats.lvsui_match_rate:.2%}, {stats.line_variants_inserted:,} line variants)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
