#!/usr/bin/env python3
"""End-to-end offline build orchestrator for Cento (Stages S1 -> S2 -> S3 -> S4 -> S5 -> S6 -> S8).

Each stage checks whether its target artifact is already built and skips unless `--force` is given.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cento.constants import (
    BUCKETS_DIR,
    CORPUS_DB_PATH,
    DATASETS_DIR,
    MODELS_DIR,
    PROFILES_DIR,
    WEIGHTS_JSON_PATH,
)


def _has_main_guard(py_file: Path) -> bool:
    return py_file.is_file() and "__main__" in py_file.read_text(encoding="utf-8")


def _run(cmd: list[str], cwd: Path = PROJECT_ROOT) -> None:
    print(f"[BUILD] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build all Cento offline artifacts and frontend bundle.")
    parser.add_argument("--force", action="store_true", help="Rebuild artifacts even if already present.")
    parser.add_argument("--stage", choices=["s1", "all"], default="all", help="Target stage to run.")
    args = parser.parse_args()

    py = sys.executable

    # Stage S1: Corpus & Yingkui Lvsui SQLite
    if args.force or not CORPUS_DB_PATH.is_file():
        _run([py, "scripts/build_corpus.py"])
    else:
        print(f"[OK] S1 corpus present: {CORPUS_DB_PATH}")

    if args.stage == "s1":
        return 0

    # Stage S2: M2 Linguistic Profiling (ONNX INT8 export + ~2.6M batch profiling)
    profile_batch = PROJECT_ROOT / "cento" / "profile" / "batch_build.py"
    profiles_ready = (PROFILES_DIR / "tone_bits.npy").is_file() or (
        PROFILES_DIR / "corpus_profiles.npz"
    ).is_file()
    if _has_main_guard(profile_batch) and (args.force or not profiles_ready):
        _run([py, "-m", "cento.profile.batch_build"])
    else:
        print("[OK] S2 corpus profiles check complete.")

    # Stage S3: M4 4-Bucket 32B Structural Arrays & BERT-CCPoem FAISS SQ8 Indexes
    retriever_mod = PROJECT_ROOT / "cento" / "recall" / "retriever.py"
    buckets_ready = any(BUCKETS_DIR.glob("*.npy")) and any(BUCKETS_DIR.glob("*.faiss"))
    if _has_main_guard(retriever_mod) and (args.force or not buckets_ready):
        _run([py, "-m", "cento.recall.retriever"])
    else:
        print("[OK] S3 4-bucket structural & FAISS indexes check complete.")

    # Stage S4: M3 Duiyun Gold Parser + 3-Judge Consensus + Query-Grouped 5-Tuple Dataset
    duiyun_mod = PROJECT_ROOT / "cento" / "dataset" / "duiyun_parser.py"
    if _has_main_guard(duiyun_mod) and (
        args.force or not (DATASETS_DIR / "duiyun_tables.json").is_file()
    ):
        _run([py, "-m", "cento.dataset.duiyun_parser"])

    for m3_step, marker_glob in (
        ("consensus", "*consensus*"),
        ("grouped_builder", "*train*"),
    ):
        step_file = PROJECT_ROOT / "cento" / "dataset" / f"{m3_step}.py"
        has_artifact = DATASETS_DIR.is_dir() and any(DATASETS_DIR.glob(marker_glob))
        if _has_main_guard(step_file) and (args.force or not has_artifact):
            _run([py, "-m", f"cento.dataset.{m3_step}"])
    print("[OK] S4 M3 dataset stage check complete.")

    # Stage S5: M5 Multi-Task Cross-Encoder Training + ONNX INT8 Export
    rerank_onnx = MODELS_DIR / "reranker_int8.onnx"
    train_mod = PROJECT_ROOT / "cento" / "rerank" / "train.py"
    export_mod = PROJECT_ROOT / "cento" / "rerank" / "export_onnx.py"
    rebuilt_s5 = False
    if args.force or not rerank_onnx.is_file():
        if _has_main_guard(train_mod):
            _run([py, "-m", "cento.rerank.train"])
            rebuilt_s5 = True
        if not rerank_onnx.is_file() and _has_main_guard(export_mod):
            _run([py, "-m", "cento.rerank.export_onnx"])
            rebuilt_s5 = True
    print("[OK] S5 reranker ONNX stage check complete.")

    # Stage S6: M6 Optuna Constrained Pairwise Calibration -> config/weights.json
    calib_mod = PROJECT_ROOT / "cento" / "scoring" / "calibrate.py"
    if args.force or rebuilt_s5 or not WEIGHTS_JSON_PATH.is_file():
        if _has_main_guard(calib_mod):
            _run([py, "-m", "cento.scoring.calibrate"])
    print(f"[OK] S6 calibration weights check complete: {WEIGHTS_JSON_PATH}")

    # Stage S8: M8 Frontend Vite Bundle -> web/dist/
    web_pkg = PROJECT_ROOT / "web" / "package.json"
    web_dist = PROJECT_ROOT / "web" / "dist" / "index.html"
    if web_pkg.is_file() and (args.force or not web_dist.is_file()):
        pnpm = shutil.which("pnpm") or "/opt/homebrew/bin/pnpm"
        if not (PROJECT_ROOT / "web" / "node_modules").is_dir():
            _run([pnpm, "install"], cwd=PROJECT_ROOT / "web")
        _run([pnpm, "run", "build"], cwd=PROJECT_ROOT / "web")
    else:
        print("[OK] S8 frontend bundle check complete.")

    print("[DONE] Cento build pipeline check completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
