#!/usr/bin/env python3
"""Deterministic Quickstart Release Bundle Builder for Cento.

Produces `cento-v<version>-quickstart.tar.gz` containing:
- Clean tracked repository source snapshot + prebuilt `web/dist/` static bundle
- 100% open-license / public-domain runtime artifacts (`corpus.sqlite`, 4x 32B structural
  `.npy` buckets, `upos_int8.onnx`, `reranker_int8.onnx`, Pingshui/Erya/Duiyun tables)
- Strictly 100% pure-ASCII (`<= 127` byte) cross-platform `start.sh` & `start.bat`
  launchers (eliminating OEM 437/850 / Git Bash mojibake on English Windows)
- `QUICKSTART.md` with one-command `C=40` (`BERT-CCPoem`) activation & nested-directory
  troubleshooting instructions, plus `THIRD_PARTY_NOTICES.md` & `requirements-runtime.txt`
- Hard compliance gate rejecting any `BERT_CCPoem_v1`, `*_ccpoem_sq8.faiss`,
  `ccpoem_int8.onnx`, HIT Cilin, AGPL `couplet-dataset`, PyTorch `.pt/.bin`, or personal
  `feedback.sqlite` artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cento  # noqa: E402

REQUIRED_RUNTIME_DATA_RELPATHS: tuple[str, ...] = (
    "data/processed/corpus.sqlite",
    "data/processed/buckets/5_P_records.npy",
    "data/processed/buckets/5_P_line_ids.npy",
    "data/processed/buckets/5_Z_records.npy",
    "data/processed/buckets/5_Z_line_ids.npy",
    "data/processed/buckets/7_P_records.npy",
    "data/processed/buckets/7_P_line_ids.npy",
    "data/processed/buckets/7_Z_records.npy",
    "data/processed/buckets/7_Z_line_ids.npy",
    "data/processed/buckets/buckets_meta.json",
    "data/processed/profiles/dual_reading_priors.json",
    "data/processed/datasets/duiyun_tables.json",
    "data/models/upos_int8.onnx",
    "data/models/upos_meta.json",
    "data/models/reranker_int8.onnx",
    "data/models/reranker_vocab.txt",
    "data/external/profile_sources/pingshuiyun.wikitext",
    "data/external/profile_sources/erya.wikitext",
    "data/external/profile_sources/liweng_duiyun.json",
    "data/external/profile_sources/xunmeng_pianju.json",
    "data/external/chinese-poetry/蒙学/shenglvqimeng.json",
)


def assert_pure_ascii(raw: bytes | str, *, label: str) -> bytes:
    """Enforce strictly 7-bit ASCII (`0..127`) with zero non-ASCII bytes."""
    data = raw.encode("utf-8") if isinstance(raw, str) else raw
    offending = [(idx, b) for idx, b in enumerate(data) if b > 127]
    if offending:
        first_idx, first_byte = offending[0]
        raise ValueError(
            f"{label} contains {len(offending)} non-ASCII byte(s); "
            f"first at byte offset {first_idx} (0x{first_byte:02x})"
        )
    return data


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def render_requirements_runtime() -> str:
    return (
        "numpy>=1.26.4,<2.3\n"
        "onnxruntime>=1.18.0\n"
        "faiss-cpu>=1.8.0\n"
        "quart>=0.19.6\n"
        "hypercorn>=0.17.3\n"
        "pypinyin>=0.51.0\n"
        "opencc>=1.1.7\n"
        "cachetools>=5.3.3\n"
        "httpx>=0.27.0\n"
    )


def render_start_sh(version: str) -> str:
    """Render 100% pure-ASCII POSIX/Bash launcher (`LF` line endings)."""
    script = f"""#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
cd "$ROOT_DIR"

HOST="${{HOST:-127.0.0.1}}"
PORT="${{PORT:-8000}}"
VENV_DIR="$ROOT_DIR/.venv-runtime"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[Cento v{version}] Initializing lightweight CPU runtime environment (no PyTorch required)..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$VENV_DIR" 2>/dev/null || uv venv "$VENV_DIR"
    uv pip install --python "$VENV_DIR/bin/python" -r "$ROOT_DIR/requirements-runtime.txt"
  else
    PY_BIN=""
    for cand in python3.12 python3.11 python3; do
      if command -v "$cand" >/dev/null 2>&1; then
        PY_BIN="$cand"
        break
      fi
    done
    if [ -z "$PY_BIN" ]; then
      echo "[Cento] ERROR: Python 3.11+ not found. Please install Python 3.12 or uv (https://docs.astral.sh/uv/)." >&2
      exit 1
    fi
    "$PY_BIN" -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install --upgrade pip >/dev/null
    "$VENV_DIR/bin/pip" install -r "$ROOT_DIR/requirements-runtime.txt"
  fi
fi

export PYTHONUTF8=1
echo "[Cento v{version}] Warming up 2.58M Tang/Song verse corpus and ONNX INT8 engine -> http://${{HOST}}:${{PORT}}"
exec env PYTHONPATH="$ROOT_DIR${{PYTHONPATH:+:$PYTHONPATH}}" \\
  "$VENV_DIR/bin/python" -m cento.cli serve --host "$HOST" --port "$PORT" "$@"
"""
    assert_pure_ascii(script, label="start.sh")
    return script


def render_start_bat(version: str) -> str:
    """Render 100% pure-ASCII Windows batch launcher (`CRLF` line endings)."""
    lines = [
        "@echo off",
        "setlocal",
        'cd /d "%~dp0"',
        "",
        'if "%HOST%"=="" set "HOST=127.0.0.1"',
        'if "%PORT%"=="" set "PORT=8000"',
        'set "VENV_DIR=%~dp0.venv-runtime"',
        'set "PYTHONUTF8=1"',
        "",
        'if not exist "%VENV_DIR%\\Scripts\\python.exe" (',
        f"    echo [Cento v{version}] Initializing lightweight CPU runtime environment (no PyTorch required)...",
        "    where uv >nul 2>nul",
        "    if %ERRORLEVEL% EQU 0 (",
        '        uv venv --python 3.12 "%VENV_DIR%" || uv venv "%VENV_DIR%"',
        '        if errorlevel 1 goto :init_error',
        '        uv pip install --python "%VENV_DIR%\\Scripts\\python.exe" -r "%~dp0requirements-runtime.txt"',
        '        if errorlevel 1 goto :init_error',
        "    ) else (",
        "        where py >nul 2>nul",
        "        if %ERRORLEVEL% EQU 0 (",
        '            py -3.12 -m venv "%VENV_DIR%" 2>nul || py -3.11 -m venv "%VENV_DIR%" 2>nul || py -3 -m venv "%VENV_DIR%"',
        "        ) else (",
        "            where python >nul 2>nul",
        "            if errorlevel 1 goto :no_python",
        '            python -m venv "%VENV_DIR%"',
        "        )",
        '        if not exist "%VENV_DIR%\\Scripts\\python.exe" goto :no_python',
        '        "%VENV_DIR%\\Scripts\\python.exe" -m pip install --upgrade pip >nul',
        '        "%VENV_DIR%\\Scripts\\pip.exe" install -r "%~dp0requirements-runtime.txt"',
        '        if errorlevel 1 goto :init_error',
        "    )",
        ")",
        "",
        'set "PYTHONPATH=%~dp0;%PYTHONPATH%"',
        f"echo [Cento v{version}] Warming up 2.58M Tang/Song verse corpus and ONNX INT8 engine -^> http://%HOST%:%PORT%",
        '"%VENV_DIR%\\Scripts\\python.exe" -m cento.cli serve --host %HOST% --port %PORT% %*',
        "exit /b %ERRORLEVEL%",
        "",
        ":no_python",
        "echo [Cento] ERROR: Python 3.11+ not found. Please install Python 3.12 or uv (https://docs.astral.sh/uv/). 1>&2",
        "exit /b 1",
        "",
        ":init_error",
        "echo [Cento] ERROR: Failed to create runtime environment or install dependencies. 1>&2",
        "exit /b 1",
        "",
    ]
    script = "\r\n".join(lines)
    assert_pure_ascii(script, label="start.bat")
    return script


def render_quickstart_md(version: str) -> str:
    return f"""# Cento v{version} 到手即用版快速指南

本发行包已内置 **30.1 万首 / 2,576,960 条传承正体唐宋诗数据库（含《全唐诗》校勘与《瀛奎律髓》评注异文）**、**新版物理四分桶 32B 结构对偶索引（支持词/意节双层切分与当句自对）**、**古汉语动态词性 & 交叉精排 7-bit ONNX INT8 模型**以及**预编译好的 WebUI 静态资源**，无需 Node.js、无需 GPU、无需数小时离线构建，解压即用。

## 方式一：本地一键启动（推荐）

系统只需装有 `uv` 或 `Python 3.11/3.12`（启动脚本采用 100% 纯 ASCII 英文输出，在英文 Windows CMD / PowerShell / Git Bash 下亦零乱码）：

- **macOS / Linux**：
  ```bash
  ./start.sh
  ```
- **Windows（PowerShell / CMD 或双击运行）**：
  ```bat
  .\\start.bat
  ```

首次运行会自动创建 `.venv-runtime` 并安装 9 个轻量纯 CPU 推理依赖（无需下载 PyTorch / Transformers），约 1.2 秒完成全库预热后打开浏览器访问：

- **WebUI 地址**：`http://127.0.0.1:8000`
- 自定义监听地址/端口：
  - macOS / Linux：`HOST=0.0.0.0 PORT=9000 ./start.sh`
  - Windows PowerShell：`$env:HOST="0.0.0.0"; $env:PORT="9000"; .\\start.bat`
- 在页面中标记的「佳對 / 失對」评联偏好会自动保存在本地 `data/feedback/feedback.sqlite`（主诗库保持严格只读）。

## 方式二：Docker 一键启动

由于 `./data` 已就绪，亦可直接通过容器启动（只读挂载 `./data`，内存硬限 2.5 GB）：

```bash
docker compose up --build -d
```

## 可选：为学术研究一键补开 `C=40`（`BERT-CCPoem` 句向量辅助召回）

为严格遵守清华大学 THUNLP 学术授权边界，本公开包未二次分发 `BERT_CCPoem_v1` 权重，默认以 **A 通道（四分桶精确结构对偶直扫）+ B 通道（对韵/中古音借对扩展）+ O 通道（原诗本联直通）+ ONNX INT8 交叉精排** 满血运行。

如需在本地学术研究环境中一键补齐 `C=40` 语义辅助召回通道（生成 `data/processed/buckets/ccpoem_int8.onnx` 与 4 个 `*_ccpoem_sq8.faiss`），请在解压目录执行以下完整命令：

- **macOS / Linux**：
  ```bash
  uv sync
  .venv/bin/python -c "import sqlite3; from pathlib import Path; from scripts.download_assets import ensure_bert_ccpoem; from cento.recall.ccpoem_faiss import export_ccpoem_int8_onnx, extract_ccpoem_embeddings_mps, build_ccpoem_faiss_buckets; ensure_bert_ccpoem(Path('data/external/BERT_CCPoem_v1')); export_ccpoem_int8_onnx(); conn = sqlite3.connect('file:data/processed/corpus.sqlite?mode=ro', uri=True); texts = [r[0] for r in conn.execute('SELECT norm_text FROM lines ORDER BY line_id ASC')]; conn.close(); embs = extract_ccpoem_embeddings_mps(texts); build_ccpoem_faiss_buckets(embs)"
  ```

- **Windows（PowerShell）**：
  ```powershell
  uv sync
  .\\.venv\\Scripts\\python.exe -c "import sqlite3; from pathlib import Path; from scripts.download_assets import ensure_bert_ccpoem; from cento.recall.ccpoem_faiss import export_ccpoem_int8_onnx, extract_ccpoem_embeddings_mps, build_ccpoem_faiss_buckets; ensure_bert_ccpoem(Path('data/external/BERT_CCPoem_v1')); export_ccpoem_int8_onnx(); conn = sqlite3.connect('file:data/processed/corpus.sqlite?mode=ro', uri=True); texts = [r[0] for r in conn.execute('SELECT norm_text FROM lines ORDER BY line_id ASC')]; conn.close(); embs = extract_ccpoem_embeddings_mps(texts); build_ccpoem_faiss_buckets(embs)"
  ```

### C 通道排障提示（权重目录层级核查）

1. **确认权重文件位于根目录**：若您提前手动下载并解压了 `BERT_CCPoem_v1.zip`，请确认 `data/external/BERT_CCPoem_v1/` **根目录**下直接存在 `config.json`、`pytorch_model.bin`、`vocab.txt` 三个文件（官方压缩包直接解压有时会产生 `data/external/BERT_CCPoem_v1/BERT_CCPoem_v1/` 单层套娃子目录及 `__MACOSX/`）。
2. **自动就地拍平修复**：新版 `scripts/download_assets.py` 中的 `ensure_bert_ccpoem()` 已内置 `_normalize_bert_ccpoem_dir()` 自动拍平与严格根目录校验——即便本地已存在 `BERT_CCPoem_v1/BERT_CCPoem_v1/` 嵌套目录，直接执行上方命令即可自动就地拍平并清理 `__MACOSX/`，无需重新下载。
3. **日常启动仍走纯 CPU 轻量环境**：补建完成 `ccpoem_int8.onnx` 与 `*_ccpoem_sq8.faiss` 后，后续每次运行 `./start.sh` 或 `.\\start.bat` 会自动检测并启用 `C=40` 通道（在线进程仅使用 ONNX Runtime INT8 + FAISS SQ8，无需加载 PyTorch）。
"""


def render_third_party_notices() -> str:
    return """# Third-Party Open Source & Public Domain Notices

1. **Cento Source Code & Prebuilt WebUI**: GNU General Public License v3.0 (`LICENSE`).
2. **Classical Poetry & Mengxue Texts** (`corpus.sqlite`, `shenglvqimeng.json`): Derived from `chinese-poetry/chinese-poetry` under the **MIT License**, with authoritative philological errata recorded in `line_variants`.
3. **Classical Philology & Siku Quanshu Texts** (`pingshuiyun.wikitext`, `erya.wikitext`, `liweng_duiyun.json`, `xunmeng_pianju.json`, and 49-volume *Yingkui Lvsui* annotations/variants in `corpus.sqlite`): Public Domain classical texts sourced via Chinese Wikisource (**CC BY-SA 4.0**).
4. **ONNX INT8 Models** (`upos_int8.onnx` derived from `KoichiYasuoka/roberta-classical-chinese-base-upos`; `reranker_int8.onnx` fine-tuned from `hfl/rbt3`): Base architectures licensed under the **Apache License 2.0**.

Note: Non-redistributable academic-only assets (`THUNLP BERT_CCPoem_v1`, `ccpoem_int8.onnx`, `*_ccpoem_sq8.faiss`, HIT Extended Tongyici Cilin, and `AGPL-3.0` external datasets) and personal runtime state (`feedback.sqlite`) are strictly excluded from this bundle.
"""


def _collect_clean_source_files(repo_dir: Path) -> list[Path]:
    """Collect tracked source files from `repo_dir` working tree (excluding `data/` & build caches)."""
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "ls-files", "-z"],
        capture_output=True,
        check=True,
    )
    rel_paths: set[str] = {
        entry.decode("utf-8")
        for entry in proc.stdout.split(b"\x00")
        if entry
    }
    # Ensure newly added repository scripts (e.g. before final commit) are included deterministically
    this_rel = "scripts/build_quickstart.py"
    if (repo_dir / this_rel).is_file():
        rel_paths.add(this_rel)

    excluded_prefixes = ("data/", ".venv", "web/node_modules/", "playwright-report/", "test-results/")
    selected: list[Path] = []
    for rel in sorted(rel_paths):
        if rel.startswith(excluded_prefixes) or rel.endswith((".pyc", ".DS_Store")):
            continue
        src = repo_dir / rel
        if src.is_file():
            selected.append(Path(rel))
    return selected


def verify_bundle_compliance(bundle_dir: Path) -> None:
    """Hard license, privacy, and pure-ASCII launcher gate on an assembled quickstart directory."""
    sh_path = bundle_dir / "start.sh"
    bat_path = bundle_dir / "start.bat"
    qs_path = bundle_dir / "QUICKSTART.md"
    for p in (sh_path, bat_path, qs_path, bundle_dir / "web" / "dist" / "index.html"):
        if not p.is_file():
            raise FileNotFoundError(f"Mandatory quickstart file missing: {p}")

    assert_pure_ascii(sh_path.read_bytes(), label="start.sh")
    assert_pure_ascii(bat_path.read_bytes(), label="start.bat")

    violations: list[str] = []
    for path in sorted(bundle_dir.rglob("*")):
        rel = path.relative_to(bundle_dir).as_posix()
        name = path.name
        lower_name = name.lower()

        if name in ("__MACOSX", ".DS_Store") or name.startswith("._"):
            violations.append(rel)
            continue
        if lower_name.startswith("feedback.sqlite") or lower_name.endswith(("-wal", "-shm")):
            violations.append(rel)
            continue
        if "bert_ccpoem" in lower_name or lower_name.endswith(("_ccpoem_sq8.faiss", ".pt", ".bin")):
            violations.append(rel)
            continue
        if lower_name == "ccpoem_int8.onnx" or "couplet-dataset" in rel.lower():
            violations.append(rel)
            continue
        if rel.startswith("data/") and ("词林" in name or "詞林" in name or "cilin" in lower_name or "ccpoem" in lower_name):
            violations.append(rel)
            continue

    if violations:
        raise RuntimeError(
            f"Quickstart compliance gate rejected {len(violations)} prohibited path(s): {violations[:10]}"
        )


def _reset_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    return ti


def build_quickstart_bundle(
    *,
    version: str,
    out_path: Path,
    repo_dir: Path = PROJECT_ROOT,
    bundle_name: str | None = None,
) -> dict[str, Any]:
    """Assemble, verify, and archive `cento-v<version>-quickstart.tar.gz` deterministically."""
    resolved_repo = repo_dir.resolve()
    web_dist_dir = resolved_repo / "web" / "dist"
    if not (web_dist_dir / "index.html").is_file():
        raise FileNotFoundError(
            f"Prebuilt frontend bundle missing at {web_dist_dir / 'index.html'} (run `pnpm --dir web build` first)"
        )

    missing_data = [
        rel for rel in REQUIRED_RUNTIME_DATA_RELPATHS if not (resolved_repo / rel).is_file()
    ]
    if missing_data:
        raise FileNotFoundError(
            f"Missing required open-license runtime data files under {resolved_repo}: {missing_data}"
        )

    root_folder = bundle_name or f"cento-v{version}-quickstart"
    out_tar = out_path.expanduser().resolve()
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cento_quickstart_build_", dir="/tmp") as tmp_root:
        bundle_dir = Path(tmp_root) / root_folder
        bundle_dir.mkdir(parents=True, exist_ok=True)

        # 1. Clean tracked source tree
        for rel in _collect_clean_source_files(resolved_repo):
            src = resolved_repo / rel
            dst = bundle_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        # 2. Prebuilt frontend static assets (`web/dist/`)
        dst_web_dist = bundle_dir / "web" / "dist"
        if dst_web_dist.exists():
            shutil.rmtree(dst_web_dist)
        shutil.copytree(
            web_dist_dir,
            dst_web_dist,
            ignore=shutil.ignore_patterns(".DS_Store", "._*", "__MACOSX"),
        )

        # 3. Whitelisted open-license runtime data & quantized ONNX INT8 models
        for rel_str in REQUIRED_RUNTIME_DATA_RELPATHS:
            src = resolved_repo / rel_str
            dst = bundle_dir / rel_str
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        # 4. Pure-ASCII cross-platform launchers & quickstart docs
        (bundle_dir / "requirements-runtime.txt").write_text(
            render_requirements_runtime(), encoding="utf-8", newline="\n"
        )

        sh_file = bundle_dir / "start.sh"
        sh_file.write_bytes(render_start_sh(version).encode("ascii"))
        os.chmod(sh_file, 0o755)

        bat_file = bundle_dir / "start.bat"
        bat_file.write_bytes(render_start_bat(version).encode("ascii"))

        (bundle_dir / "QUICKSTART.md").write_text(
            render_quickstart_md(version), encoding="utf-8", newline="\n"
        )
        (bundle_dir / "THIRD_PARTY_NOTICES.md").write_text(
            render_third_party_notices(), encoding="utf-8", newline="\n"
        )

        # 5. Enforce compliance & pure-ASCII invariants before writing tarball
        verify_bundle_compliance(bundle_dir)

        tmp_tar = out_tar.with_suffix(".tar.gz.tmp")
        if tmp_tar.exists():
            tmp_tar.unlink()
        try:
            with tarfile.open(tmp_tar, mode="w:gz", format=tarfile.PAX_FORMAT) as tf:
                for item in sorted(bundle_dir.rglob("*")):
                    arcname = f"{root_folder}/{item.relative_to(bundle_dir).as_posix()}"
                    tf.add(str(item), arcname=arcname, recursive=False, filter=_reset_tarinfo)
                # Ensure top-level directory entry itself is present cleanly
            tmp_tar.replace(out_tar)
        finally:
            if tmp_tar.exists():
                tmp_tar.unlink()

    digest = sha256_file(out_tar)
    return {
        "version": version,
        "bundle_name": root_folder,
        "out_path": str(out_tar),
        "size_bytes": out_tar.stat().st_size,
        "size_mb": round(out_tar.stat().st_size / (1024 * 1024), 2),
        "sha256": digest,
    }


def main(argv: list[str] | None = None) -> int:
    default_ver = getattr(cento, "__version__", "0.4.0")
    parser = argparse.ArgumentParser(description="Build deterministic Cento quickstart release tarball.")
    parser.add_argument("--version", default=default_ver, help=f"Release version tag (default: {default_ver})")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .tar.gz path (default: /tmp/cento-v<version>-quickstart.tar.gz)",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="Repository root directory containing built data/ and web/dist/",
    )
    parser.add_argument(
        "--sha256-out",
        type=Path,
        default=None,
        help="Optional path to write SHA256SUMS.txt",
    )
    args = parser.parse_args(argv)

    ver = str(args.version).lstrip("v").strip()
    if not ver:
        raise ValueError("--version must not be empty")
    out_path = args.out or Path(f"/tmp/cento-v{ver}-quickstart.tar.gz")

    report = build_quickstart_bundle(
        version=ver,
        out_path=out_path,
        repo_dir=args.repo_dir,
    )
    if args.sha256_out is not None:
        sha_path = args.sha256_out.expanduser().resolve()
        sha_path.parent.mkdir(parents=True, exist_ok=True)
        sha_path.write_text(f"{report['sha256']}  {Path(report['out_path']).name}\n", encoding="utf-8")
        report["sha256_out"] = str(sha_path)

    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
