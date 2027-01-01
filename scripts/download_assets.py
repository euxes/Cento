#!/usr/bin/env python3
"""Deterministic downloader & license compliance verifier for Cento external assets (§8.5, §9).

Compliance Rule (§9):
- Repository source code is licensed under GPL-3.0.
- All third-party corpora, lexicons, and academic model weights are fetched on demand into
  git-ignored `data/external/` and MUST NEVER be committed to Git or redistributed in commercial images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cento.constants import EXTERNAL_DATA_DIR

ACADEMIC_LICENSE_NOTICE = """================================================================================
Cento External Assets & Academic License Isolation Notice (TECHNICAL.md §9)
================================================================================
1. [MIT] chinese-poetry/chinese-poetry (全唐诗 58 shards, 全宋诗 255 shards, 蒙学/shenglvqimeng.json)
   URL: https://github.com/chinese-poetry/chinese-poetry
2. [Public Domain / CC-BY-SA] Wikisource Classical Texts (zh.wikisource.org/w/api.php)
   Pages: 瀛奎律髓_(四庫全書本)/卷01..卷49, 平水韻, 爾雅, 笠翁對韻, 訓蒙駢句
3. [Apache-2.0] Classical UPOS & Reranker Backbones (HuggingFace)
   Models: KoichiYasuoka/roberta-classical-chinese-base-upos, hfl/rbt3
4. [CC-BY-SA-4.0] Universal Dependencies Classical Chinese (UD_Classical_Chinese-Kyoto)
5. [Academic Research Only - Citation Required] THUNLP BERT-CCPoem (BERT_CCPoem_v1)
   Citation: THUNLP-AIPoet (Tsinghua University Natural Language Processing Lab).
   Fetched locally to `data/external/BERT_CCPoem_v1/`; strictly excluded from Git & Docker layers.
6. [Research License] HIT-IR-Lab Tongyici Cilin Extended (同义词词林扩展版)
   Fetched locally to `data/external/`; strictly excluded from Git & Docker layers.
7. [AGPL-3.0 - Offline Cold-Start Reference Only] wb14123/couplet-dataset
   Strictly isolated in `data/external/` if used offline; never committed or redistributed.
================================================================================"""

CHINESE_POETRY_REPO = "https://github.com/chinese-poetry/chinese-poetry.git"
WIKISOURCE_API = "https://zh.wikisource.org/w/api.php"
BERT_CCPOEM_URL = "https://thunlp.oss-cn-qingdao.aliyuncs.com/BERT_CCPoem_v1.zip"
USER_AGENT = "CentoCorpusBuilder/0.1 (Academic Poetics Research; +https://zh.wikisource.org)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_chinese_poetry(target_dir: Path, force: bool = False) -> dict[str, object]:
    """Shallow sparse-checkout of `全唐诗` and `蒙学` from `chinese-poetry/chinese-poetry`."""
    qts_dir = target_dir / "全唐诗"
    mengxue_file = target_dir / "蒙学" / "shenglvqimeng.json"

    tang_files = list(qts_dir.glob("poet.tang.*.json")) if qts_dir.is_dir() else []
    song_files = list(qts_dir.glob("poet.song.*.json")) if qts_dir.is_dir() else []

    if not force and len(tang_files) == 58 and len(song_files) == 255 and mengxue_file.is_file():
        print(f"[OK] chinese-poetry verified: 58 Tang shards, 255 Song shards, shenglvqimeng.json")
    else:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        if not (target_dir / ".git").is_dir():
            print(f"[DOWNLOAD] Sparse-cloning {CHINESE_POETRY_REPO} -> {target_dir} ...")
            subprocess.run(
                [
                    "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    CHINESE_POETRY_REPO, str(target_dir),
                ],
                check=True,
            )
        print("[DOWNLOAD] Checking out sparse folders `全唐诗` and `蒙学` ...")
        subprocess.run(
            ["git", "-C", str(target_dir), "sparse-checkout", "set", "全唐诗", "蒙学"],
            check=True,
        )
        tang_files = list(qts_dir.glob("poet.tang.*.json"))
        song_files = list(qts_dir.glob("poet.song.*.json"))

    if len(tang_files) != 58 or len(song_files) != 255 or not mengxue_file.is_file():
        raise RuntimeError(
            f"Incomplete chinese-poetry checkout: tang={len(tang_files)} (expected 58), "
            f"song={len(song_files)} (expected 255), shenglvqimeng={mengxue_file.is_file()}"
        )

    return {
        "tang_shards": len(tang_files),
        "song_shards": len(song_files),
        "shenglvqimeng_sha256": sha256_file(mengxue_file),
    }


def ensure_wikisource_lvsui(out_path: Path, force: bool = False) -> dict[str, object]:
    """Fetch all 49 volumes of `瀛奎律髓_(四庫全書本)/卷01..卷49` via Wikisource MediaWiki API."""
    if not force and out_path.is_file():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        vol_ok = all(
            (f"瀛奎律髓 (四庫全書本)/卷{i:02d}" in data or f"瀛奎律髓_(四庫全書本)/卷{i:02d}" in data)
            for i in range(1, 50)
        )
        if vol_ok:
            print(f"[OK] Wikisource Yingkui Lvsui 49 volumes verified: {out_path}")
            return {"volumes": 49, "sha256": sha256_file(out_path)}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    titles = ["瀛奎律髓_(四庫全書本)"] + [f"瀛奎律髓_(四庫全書本)/卷{i:02d}" for i in range(1, 50)]
    print(f"[DOWNLOAD] Fetching 49 volumes of 瀛奎律髓 (四庫全書本) from {WIKISOURCE_API} ...")
    resp = httpx.get(
        WIKISOURCE_API,
        params={
            "action": "query",
            "titles": "|".join(titles),
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "format": "json",
        },
        headers={"User-Agent": USER_AGENT},
        timeout=60.0,
    )
    resp.raise_for_status()
    pages = resp.json()["query"]["pages"]
    saved: dict[str, str] = {}
    for page in pages.values():
        title = page.get("title")
        revs = page.get("revisions")
        if title and revs:
            saved[title] = revs[0]["slots"]["main"]["*"]

    for i in range(1, 50):
        k1 = f"瀛奎律髓 (四庫全書本)/卷{i:02d}"
        k2 = f"瀛奎律髓_(四庫全書本)/卷{i:02d}"
        if k1 not in saved and k2 not in saved:
            raise RuntimeError(f"Failed to retrieve Wikisource volume {i:02d}")

    out_path.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"volumes": 49, "sha256": sha256_file(out_path)}


REQUIRED_BERT_CCPOEM_FILES: tuple[str, ...] = (
    "config.json",
    "pytorch_model.bin",
    "vocab.txt",
)


def _has_root_bert_ccpoem_files(target_dir: Path) -> tuple[bool, list[str]]:
    """Strictly verify all mandatory `BERT_CCPoem_v1` files exist directly at `target_dir` root."""
    if not target_dir.is_dir():
        return False, list(REQUIRED_BERT_CCPOEM_FILES)
    missing = [name for name in REQUIRED_BERT_CCPOEM_FILES if not (target_dir / name).is_file()]
    return len(missing) == 0, missing


def _normalize_bert_ccpoem_dir(target_dir: Path) -> None:
    """Flatten nested `BERT_CCPoem_v1/BERT_CCPoem_v1/` layouts into `target_dir` root and purge `__MACOSX/`."""
    if not target_dir.is_dir():
        return

    # 1. Purge macOS zip metadata folders and AppleDouble sidecar files
    for macosx_dir in sorted(target_dir.rglob("__MACOSX"), key=lambda p: len(p.parts), reverse=True):
        if macosx_dir.is_dir():
            shutil.rmtree(macosx_dir, ignore_errors=True)
    for junk in list(target_dir.rglob(".DS_Store")) + list(target_dir.rglob("._*")):
        if junk.is_file() or junk.is_symlink():
            junk.unlink(missing_ok=True)

    root_ok, _ = _has_root_bert_ccpoem_files(target_dir)
    if not root_ok:
        # Locate shallowest nested subdirectory containing the complete BERT_CCPoem_v1 checkpoint
        candidate_dirs: list[Path] = []
        for cfg_path in target_dir.rglob("config.json"):
            parent = cfg_path.parent
            if parent != target_dir and "__MACOSX" not in parent.parts:
                sub_ok, _ = _has_root_bert_ccpoem_files(parent)
                if sub_ok:
                    candidate_dirs.append(parent)
        candidate_dirs.sort(key=lambda p: (len(p.parts), str(p)))

        if candidate_dirs:
            nested_dir = candidate_dirs[0]
            staging_dir = target_dir / ".ccpoem_flatten_staging"
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            staging_dir.mkdir(parents=True, exist_ok=True)
            try:
                for item in list(nested_dir.iterdir()):
                    shutil.move(str(item), str(staging_dir / item.name))

                # Remove emptied nested directory chain up to `target_dir`
                cur = nested_dir
                while cur != target_dir and cur.is_dir():
                    try:
                        cur.rmdir()
                    except OSError:
                        break
                    cur = cur.parent

                for item in list(staging_dir.iterdir()):
                    dest = target_dir / item.name
                    if dest.exists():
                        if dest.is_dir() and not dest.is_symlink():
                            shutil.rmtree(dest)
                        else:
                            dest.unlink()
                    shutil.move(str(item), str(dest))
            finally:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)

    # Clean up any leftover empty nested `BERT_CCPoem_v1` directory after in-place repair
    nested_same_name = target_dir / target_dir.name
    if nested_same_name.is_dir():
        for junk in list(nested_same_name.rglob(".DS_Store")) + list(nested_same_name.rglob("._*")):
            junk.unlink(missing_ok=True)
        try:
            nested_same_name.rmdir()
        except OSError:
            pass


def ensure_bert_ccpoem(target_dir: Path, force: bool = False) -> dict[str, object]:
    """Ensure THUNLP `BERT_CCPoem_v1` academic weights exist directly under `target_dir` root."""
    _normalize_bert_ccpoem_dir(target_dir)
    root_ok, missing = _has_root_bert_ccpoem_files(target_dir)
    if not force and root_ok:
        print(f"[OK] BERT_CCPoem_v1 verified at {target_dir}")
        return {
            "vocab_sha256": sha256_file(target_dir / "vocab.txt"),
            "config_sha256": sha256_file(target_dir / "config.json"),
        }

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir.parent / "BERT_CCPoem_v1.zip"
    if force or not zip_path.is_file():
        print(f"[DOWNLOAD] Downloading {BERT_CCPOEM_URL} ...")
        with httpx.stream(
            "GET", BERT_CCPOEM_URL, headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=180.0
        ) as r:
            r.raise_for_status()
            with zip_path.open("wb") as f:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)

    print(f"[EXTRACT] Extracting {zip_path} -> {target_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    _normalize_bert_ccpoem_dir(target_dir)
    root_ok, missing = _has_root_bert_ccpoem_files(target_dir)
    if not root_ok:
        raise RuntimeError(
            f"BERT_CCPoem_v1 extraction/verification failed at {target_dir}: "
            f"missing root files {missing} (expected directly under {target_dir})"
        )
    return {
        "vocab_sha256": sha256_file(target_dir / "vocab.txt"),
        "config_sha256": sha256_file(target_dir / "config.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & verify Cento external academic assets.")
    parser.add_argument("--corpus-only", action="store_true", help="Only fetch S1 corpus & Lvsui sources.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if cached locally.")
    args = parser.parse_args()

    print(ACADEMIC_LICENSE_NOTICE, flush=True)
    EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {}
    manifest["chinese_poetry"] = ensure_chinese_poetry(
        EXTERNAL_DATA_DIR / "chinese-poetry", force=args.force
    )
    manifest["wikisource_lvsui"] = ensure_wikisource_lvsui(
        EXTERNAL_DATA_DIR / "lvsui" / "wikisource_lvsui_49vols.json", force=args.force
    )
    if not args.corpus_only:
        manifest["bert_ccpoem"] = ensure_bert_ccpoem(
            EXTERNAL_DATA_DIR / "BERT_CCPoem_v1", force=args.force
        )

    manifest_path = EXTERNAL_DATA_DIR / "asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Asset manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
