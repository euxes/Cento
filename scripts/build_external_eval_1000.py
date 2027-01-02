#!/usr/bin/env python3
"""Build the frozen 1,000-query public-domain external evaluation dataset (Issue #11 §8).

Constructs `data/processed/eval/eval_queries_1000.jsonl` and
`data/processed/eval/eval_queries_1000.manifest.json` with 100% zero overlap against
all training, validation, test, calibration, and duiyun rhyme-book datasets:
  - 500 non-parallel lines from `唐诗三百首.json` (250 5-char + 250 7-char; Ping/Ze 125/125 each;
    strictly excluding inner regulated couplets `[2, 3]` and `[4, 5]` on 8-line poems and
    all inner couplets `[2 .. n-3]` on regulated `排律`).
  - 500 classical Song Ci 5/7-char pure Hanzi lines from public-domain `chinese-poetry/宋词`
    (`ci.song.*.json`, avoiding modern copyrighted editions of 《宋词纪事》; 250 5-char + 250 7-char;
    Ping/Ze 125/125 each; retaining 80% out-of-corpus OOD lines + 20% in-corpus overlap lines
    with explicit `in_corpus: bool`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from typing import Any

import opencc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cento.constants import (
    CLAUSE_FINAL_PARTICLES,
    CORPUS_DB_PATH,
    DATASETS_DIR,
    EXTERNAL_DATA_DIR,
    HIGH_FREQ_RU_TAILS,
    PROCESSED_DATA_DIR,
    TONE_AMBIG,
    VALID_LENGTHS,
)
from cento.corpus.normalizer import is_pure_cjk_hanzi, normalize_traditional, strip_inline_notes
from cento.profile.rhyme import (
    AMBIGUOUS_SIMP_CHARS,
    PingshuiRhymeTable,
    normalize_query_to_trad,
    normalize_trad_variants,
    to_simplified_display,
)

DEFAULT_EVAL_DIR: Path = PROCESSED_DATA_DIR / "eval"
DEFAULT_OUT_JSONL: Path = DEFAULT_EVAL_DIR / "eval_queries_1000.jsonl"
DEFAULT_OUT_MANIFEST: Path = DEFAULT_EVAL_DIR / "eval_queries_1000.manifest.json"
DEFAULT_SEED: int = 20270102

REQUIRED_DATASET_FILES: tuple[str, ...] = (
    "grouped_train.json",
    "grouped_val.json",
    "grouped_test.json",
    "calibration_pairs.json",
    "duiyun_tables.json",
)

# Regression & benchmark anchor lines kept disjoint from external blind evaluation
EXTRA_REGRESSION_ANCHORS: tuple[str, ...] = (
    "天馬來出月支窟",
    "春風飲餞灞陵原",
    "中巴之東巴東山",
    "江水開闢流其間",
    "山光悅鳥性",
    "潭影空人心",
    "無邊落木蕭蕭下",
    "不盡長江滾滾來",
    "鳥鳴山更幽",
    "蟬噪林逾靜",
    "身無彩鳳雙飛翼",
    "心有靈犀一點通",
    "即從巴峽穿巫峽",
    "便下襄陽向洛陽",
    "兩個黃鸝鳴翠柳",
    "一行白鷺上青天",
    "明月松間照",
    "清泉石上流",
    "大漠孤煙直",
    "長河落日圓",
    "星垂平野闊",
    "月湧大江流",
    "何人左手作右字",
    "使君家世舊湖海",
    "砌下落梅如雪亂",
    "檻前輕浪帶鷗來",
    "尋章摘句老鵰蟲",
    "撥草瞻風尋劍客",
    "邂逅孤豚笑肥牛",
    "千里暮山重疊翠",
    "一溪寒水淺深清",
    "流水落花春去也",
    "花明月暗籠輕霧",
    "烟淡烟濃遠近秋",
    "欲窮千里目",
    "更上一層樓",
)

_CLAUSE_SPLIT_RE = re.compile(r"[，。？！；、,.;?!:：\r\n\s\u3000]+")
_SUB_FRAGMENT_SPLIT_RE = re.compile(r"[，。？！；、／/|,\s\u3000]+")
_CI_SHARD_RE = re.compile(r"^ci\.song\.(\d+)\.json$")
_SAFE_CONTEXT_DISAMBIG_SIMP: frozenset[str] = frozenset({"云", "后", "里", "叶", "只", "谷", "余"})

_T2S = opencc.OpenCC("t2s")
_S2T = opencc.OpenCC("s2t")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _det_hash_key(seed: int, namespace: str, text: str) -> str:
    return hashlib.sha256(f"{seed}:{namespace}:{text}".encode("utf-8")).hexdigest()


def _to_canonical_meta_trad(raw: str) -> str:
    cleaned = strip_inline_notes(raw).strip()
    if not cleaned:
        return ""
    converted = _S2T.convert(cleaned)
    return normalize_trad_variants(normalize_traditional(converted))


def collect_forbidden_dataset_lines(
    datasets_dir: Path = DATASETS_DIR,
    *,
    include_regression_anchors: bool = True,
) -> tuple[set[str], dict[str, dict[str, Any]]]:
    """Harvest every CJK string across the 5 protected dataset files under `normalize_trad_variants`."""
    forbidden: set[str] = set()
    file_stats: dict[str, dict[str, Any]] = {}

    def _register_text(raw: str) -> int:
        added = 0
        s = raw.strip()
        if not s or not any("\u3400" <= ch <= "\u9fff" for ch in s):
            return 0
        candidates = [s]
        if any( ch in s for ch in "，。？！；、／/|, \t\n\r\u3000" ):
            candidates.extend(seg for seg in _SUB_FRAGMENT_SPLIT_RE.split(s) if seg)
        for seg in candidates:
            v_raw = normalize_trad_variants(seg)
            v_trad = normalize_trad_variants(normalize_traditional(seg))
            for form in (v_raw, v_trad):
                if form and form not in forbidden:
                    forbidden.add(form)
                    added += 1
            if len(seg) in VALID_LENGTHS and is_pure_cjk_hanzi(seg):
                q_trad, _ = normalize_query_to_trad(seg)
                v_q = normalize_trad_variants(normalize_traditional(q_trad))
                if v_q and v_q not in forbidden:
                    forbidden.add(v_q)
                    added += 1
        return added

    for filename in REQUIRED_DATASET_FILES:
        fpath = Path(datasets_dir) / filename
        if not fpath.is_file():
            raise FileNotFoundError(f"Required dataset file missing for zero-leakage dedup: {fpath}")
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        before_cnt = len(forbidden)

        def _walk(node: Any) -> None:
            if isinstance(node, str):
                _register_text(node)
            elif isinstance(node, list):
                for elem in node:
                    _walk(elem)
            elif isinstance(node, dict):
                for val in node.values():
                    _walk(val)

        _walk(payload)
        file_stats[filename] = {
            "sha256": sha256_file(fpath),
            "new_unique_forms": len(forbidden) - before_cnt,
        }

    if include_regression_anchors:
        for anchor in EXTRA_REGRESSION_ANCHORS:
            _register_text(anchor)

    return forbidden, file_stats


def load_corpus_norm_lines(corpus_db_path: Path = CORPUS_DB_PATH) -> set[str]:
    """Load all normalized line forms (including recorded variants) from read-only `corpus.sqlite`."""
    db_path = Path(corpus_db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"Corpus SQLite database not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        lines: set[str] = {
            normalize_trad_variants(str(row[0]))
            for row in conn.execute("SELECT norm_text FROM lines")
            if row[0]
        }
        has_variants = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='line_variants'"
        ).fetchone()
        if has_variants:
            for row in conn.execute("SELECT variant_text FROM line_variants"):
                if row[0]:
                    lines.add(normalize_trad_variants(str(row[0])))
        return lines
    finally:
        conn.close()


def ensure_song_ci_shards(chinese_poetry_dir: Path) -> list[Path]:
    """Return numerically ordered `ci.song.<N>.json` shards, running `git sparse-checkout add 宋词` if needed."""
    cp_dir = Path(chinese_poetry_dir)
    if not cp_dir.is_dir():
        raise FileNotFoundError(f"chinese-poetry directory not found: {cp_dir}")

    ci_dir = cp_dir / "宋词"

    def _find_numeric_shards() -> list[Path]:
        if not ci_dir.is_dir():
            return []
        matched: list[tuple[int, Path]] = []
        for p in ci_dir.glob("ci.song.*.json"):
            m = _CI_SHARD_RE.match(p.name)
            if m:
                matched.append((int(m.group(1)), p))
        matched.sort(key=lambda item: item[0])
        return [p for _, p in matched]

    shards = _find_numeric_shards()
    if shards:
        return shards

    git_dir = cp_dir / ".git"
    if not git_dir.exists():
        raise FileNotFoundError(
            f"Missing `宋词/ci.song.*.json` under {cp_dir} and directory is not a git sparse-checkout."
        )

    proc = subprocess.run(
        ["git", "-C", str(cp_dir), "sparse-checkout", "add", "宋词"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to sparse-checkout `宋词` in {cp_dir} (exit={proc.returncode}): {proc.stderr.strip()}"
        )

    shards = _find_numeric_shards()
    if not shards:
        raise FileNotFoundError(f"`git sparse-checkout add 宋词` succeeded, but no `ci.song.<N>.json` found in {ci_dir}")
    return shards


def _classify_tail_feature(
    norm_line: str,
    raw_tones: tuple[str, ...],
    tail_tone: str,
    ru_chars: set[str],
) -> str:
    tail_ch = norm_line[-1]
    if tail_ch in CLAUSE_FINAL_PARTICLES:
        return "particle"
    if raw_tones[-1] == TONE_AMBIG:
        return "dual_reading"
    if tail_ch in ru_chars:
        return "ru_sheng"
    return "standard_ping" if tail_tone == "P" else "standard_ze"


def _infer_tang300_subgenre(tags: set[str], total_clauses: int, clause_idx: int, is_uniform_5_or_7: bool) -> str | None:
    """Return non-parallel subgenre label, or `None` if the line belongs to a regulated inner couplet."""
    has_lv_tag = any(("律诗" in t or "排律" in t) for t in tags)
    if has_lv_tag:
        if total_clauses < 8 or (total_clauses % 2 != 0):
            # Reject truncated regulated poems where couplet indices cannot be aligned safely
            return None
        if 2 <= clause_idx <= total_clauses - 3:
            return None
        return "律诗首联" if clause_idx in (0, 1) else "律诗尾联"

    # Guard against untagged 8-line regulated poems in 唐诗三百首 (e.g., 孟浩然《歲暮歸南山》, 杜甫《客至》《閣夜》)
    if total_clauses == 8 and is_uniform_5_or_7:
        if clause_idx in (2, 3, 4, 5):
            return None
        if "古诗" in "".join(tags) or "乐府" in "".join(tags):
            return "古体首尾联"
        return "律诗首联" if clause_idx in (0, 1) else "律诗尾联"

    if any("乐府" in t for t in tags):
        return "乐府"
    if any("绝句" in t for t in tags) or (total_clauses == 4 and is_uniform_5_or_7):
        return "绝句"
    return "古诗"


def extract_tang300_non_parallel_pool(
    tang300_path: Path,
    *,
    rhyme: PingshuiRhymeTable,
    forbidden_lines: set[str],
    corpus_lines: set[str],
    ru_chars: set[str],
) -> list[dict[str, Any]]:
    """Extract deduplicated 5/7-char non-parallel lines from `唐诗三百首.json`."""
    if not tang300_path.is_file():
        raise FileNotFoundError(f"Missing 唐诗三百首 source JSON: {tang300_path}")

    poems = json.loads(tang300_path.read_text(encoding="utf-8"))
    pool: list[dict[str, Any]] = []
    seen_lines: set[str] = set()

    for poem_idx, poem in enumerate(poems):
        tags = set(str(t) for t in (poem.get("tags") or ()))
        paragraphs = [str(p).strip() for p in (poem.get("paragraphs") or ()) if p and str(p).strip()]
        if not paragraphs:
            continue
        stripped = strip_inline_notes("\n".join(paragraphs)).strip()
        if not stripped:
            continue
        clauses = [cl for cl in _CLAUSE_SPLIT_RE.split(stripped) if cl]
        total_clauses = len(clauses)
        if total_clauses == 0:
            continue

        clause_lengths = {len(cl) for cl in clauses}
        is_uniform_5_or_7 = len(clause_lengths) == 1 and next(iter(clause_lengths)) in VALID_LENGTHS

        author_trad = normalize_trad_variants(normalize_traditional(str(poem.get("author") or "佚名").strip()))
        title_trad = normalize_trad_variants(normalize_traditional(str(poem.get("title") or "無題").strip()))
        work_key = f"tang300:{poem_idx}:{author_trad}:{title_trad}"

        for idx, orig_cl in enumerate(clauses):
            subgenre = _infer_tang300_subgenre(tags, total_clauses, idx, is_uniform_5_or_7)
            if subgenre is None:
                continue
            norm_line = normalize_trad_variants(normalize_traditional(orig_cl))
            if len(norm_line) not in VALID_LENGTHS or len(orig_cl) != len(norm_line):
                continue
            if not is_pure_cjk_hanzi(norm_line):
                continue
            if norm_line in forbidden_lines or norm_line in seen_lines:
                continue

            seen_lines.add(norm_line)
            raw_tones, _, tail_tone, _, _ = rhyme.disambiguate_line_tones(norm_line)
            tail_feat = _classify_tail_feature(norm_line, raw_tones, tail_tone, ru_chars)
            pool.append(
                {
                    "source": "tang300_non_parallel",
                    "dynasty": "唐",
                    "author": author_trad,
                    "title": title_trad,
                    "subgenre": subgenre,
                    "line_trad": norm_line,
                    "line_simp": to_simplified_display(norm_line),
                    "length": len(norm_line),
                    "tail_tone": tail_tone,
                    "tail_feature": tail_feat,
                    "in_corpus": norm_line in corpus_lines,
                    "work_key": work_key,
                }
            )

    return pool


def _build_unsafe_multi_simp_set(rhyme: PingshuiRhymeTable) -> set[str]:
    """Identify simplified characters that collapse multiple Pingshui traditional characters without context rules."""
    simp_to_trads: dict[str, set[str]] = {}
    for ch in rhyme.char_tone:
        sc = _T2S.convert(ch)
        simp_to_trads.setdefault(sc, set()).add(ch)
    multi = {sc for sc, trs in simp_to_trads.items() if len(trs) > 1} | set(AMBIGUOUS_SIMP_CHARS)
    return multi - _SAFE_CONTEXT_DISAMBIG_SIMP


def extract_song_ci_pool(
    ci_shards: list[Path],
    *,
    rhyme: PingshuiRhymeTable,
    forbidden_lines: set[str],
    already_seen_lines: set[str],
    corpus_lines: set[str],
    ru_chars: set[str],
) -> list[dict[str, Any]]:
    """Extract deduplicated 5/7-char Canonical Traditional lines from public-domain `ci.song.<N>.json`."""
    unsafe_multi_simp = _build_unsafe_multi_simp_set(rhyme)
    pool: list[dict[str, Any]] = []
    seen_lines: set[str] = set(already_seen_lines)

    for shard_path in ci_shards:
        entries = json.loads(shard_path.read_text(encoding="utf-8"))
        for item_idx, item in enumerate(entries):
            paragraphs = [str(p).strip() for p in (item.get("paragraphs") or ()) if p and str(p).strip()]
            if not paragraphs:
                continue
            stripped = strip_inline_notes("\n".join(paragraphs)).strip()
            if not stripped:
                continue

            raw_author = str(item.get("author") or "佚名").strip()
            raw_rhythmic = str(item.get("rhythmic") or item.get("title") or "無題").strip()
            author_trad = _to_canonical_meta_trad(raw_author) or "佚名"
            title_trad = _to_canonical_meta_trad(raw_rhythmic) or "無題"
            work_key = f"{shard_path.name}:{item_idx}:{author_trad}:{title_trad}"

            for orig_cl in _CLAUSE_SPLIT_RE.split(stripped):
                if not orig_cl or len(orig_cl) not in VALID_LENGTHS:
                    continue
                if not is_pure_cjk_hanzi(orig_cl):
                    continue

                trad_q, _ = normalize_query_to_trad(orig_cl)
                norm_line = normalize_trad_variants(normalize_traditional(trad_q))
                if len(norm_line) != len(orig_cl) or not is_pure_cjk_hanzi(norm_line):
                    continue
                if norm_line in forbidden_lines or norm_line in seen_lines:
                    continue

                in_corpus = norm_line in corpus_lines
                if not in_corpus and any(ch in unsafe_multi_simp for ch in orig_cl):
                    # Guarantee zero s2t editorial ambiguity on out-of-corpus Song Ci lines
                    continue

                raw_tones, _, tail_tone, _, low_confs = rhyme.disambiguate_line_tones(norm_line)
                if any(low_confs):
                    continue

                seen_lines.add(norm_line)
                tail_feat = _classify_tail_feature(norm_line, raw_tones, tail_tone, ru_chars)
                pool.append(
                    {
                        "source": "song_ci",
                        "dynasty": "宋",
                        "author": author_trad,
                        "title": title_trad,
                        "subgenre": "宋词",
                        "line_trad": norm_line,
                        "line_simp": to_simplified_display(norm_line),
                        "length": len(norm_line),
                        "tail_tone": tail_tone,
                        "tail_feature": tail_feat,
                        "in_corpus": in_corpus,
                        "work_key": work_key,
                    }
                )

    return pool


def _select_diverse_bucket(
    candidates: list[dict[str, Any]],
    target_count: int,
    *,
    seed: int,
    namespace: str,
    max_per_work: int,
    max_per_author: int | None,
    feature_quotas: dict[str, int],
) -> list[dict[str, Any]]:
    """Deterministically sample `target_count` items with phonological tail quotas and author/work diversity."""
    if len(candidates) < target_count:
        raise ValueError(
            f"Insufficient candidates in bucket {namespace}: need {target_count}, found {len(candidates)}"
        )

    ordered = sorted(
        candidates,
        key=lambda item: _det_hash_key(seed, namespace, str(item["line_trad"])),
    )

    selected: list[dict[str, Any]] = []
    selected_texts: set[str] = set()
    work_counts: Counter[str] = Counter()
    author_counts: Counter[str] = Counter()

    def _try_fill(pool_slice: list[dict[str, Any]], limit_add: int, enforce_caps: bool) -> int:
        added = 0
        for item in pool_slice:
            if added >= limit_add or len(selected) >= target_count:
                break
            txt = str(item["line_trad"])
            if txt in selected_texts:
                continue
            wk = str(item["work_key"])
            au = str(item["author"])
            if enforce_caps:
                if work_counts[wk] >= max_per_work:
                    continue
                if max_per_author is not None and author_counts[au] >= max_per_author:
                    continue
            selected.append(item)
            selected_texts.add(txt)
            work_counts[wk] += 1
            author_counts[au] += 1
            added += 1
        return added

    # Pass 1: Reserve phonological tail diversity (particle, dual_reading, ru_sheng)
    for feat_name, quota in feature_quotas.items():
        if quota <= 0:
            continue
        feat_items = [it for it in ordered if it["tail_feature"] == feat_name]
        _try_fill(feat_items, min(quota, len(feat_items)), enforce_caps=True)

    # Pass 2: Fill remaining slots respecting strict work/author diversity caps
    _try_fill(ordered, target_count - len(selected), enforce_caps=True)

    # Pass 3: Relax author cap first if needed (e.g. compact anthology buckets)
    if len(selected) < target_count and max_per_author is not None:
        for item in ordered:
            if len(selected) >= target_count:
                break
            txt = str(item["line_trad"])
            wk = str(item["work_key"])
            if txt not in selected_texts and work_counts[wk] < max_per_work + 1:
                selected.append(item)
                selected_texts.add(txt)
                work_counts[wk] += 1

    # Pass 4: Final deterministic fill without caps if still short
    if len(selected) < target_count:
        _try_fill(ordered, target_count - len(selected), enforce_caps=False)

    if len(selected) != target_count:
        raise RuntimeError(f"Bucket {namespace} selection yielded {len(selected)} != {target_count}")

    # Uniformly permute selected items deterministically so `--limit N` prefixes reflect true feature proportions
    selected.sort(key=lambda item: _det_hash_key(seed, f"{namespace}:final_order", str(item["line_trad"])))
    return selected


def build_external_eval_1000(
    *,
    out_jsonl_path: Path = DEFAULT_OUT_JSONL,
    out_manifest_path: Path = DEFAULT_OUT_MANIFEST,
    chinese_poetry_dir: Path = EXTERNAL_DATA_DIR / "chinese-poetry",
    datasets_dir: Path = DATASETS_DIR,
    corpus_db_path: Path = CORPUS_DB_PATH,
    seed: int = DEFAULT_SEED,
    song_ci_in_corpus_per_bucket: int = 25,
) -> dict[str, Any]:
    """Construct and write `eval_queries_1000.jsonl` + `eval_queries_1000.manifest.json`."""
    if not (0 <= song_ci_in_corpus_per_bucket <= 125):
        raise ValueError(f"song_ci_in_corpus_per_bucket must be in [0, 125], got {song_ci_in_corpus_per_bucket}")

    rhyme = PingshuiRhymeTable(corpus_db_path=corpus_db_path)
    ru_chars = {
        ch for ch, grps in rhyme.char_main_groups.items() if grps == {"入聲部"}
    } | set(HIGH_FREQ_RU_TAILS)

    forbidden_lines, dataset_stats = collect_forbidden_dataset_lines(datasets_dir)
    corpus_lines = load_corpus_norm_lines(corpus_db_path)

    tang300_path = Path(chinese_poetry_dir) / "全唐诗" / "唐诗三百首.json"
    tang_pool = extract_tang300_non_parallel_pool(
        tang300_path,
        rhyme=rhyme,
        forbidden_lines=forbidden_lines,
        corpus_lines=corpus_lines,
        ru_chars=ru_chars,
    )
    tang_seen = {str(it["line_trad"]) for it in tang_pool}

    ci_shards = ensure_song_ci_shards(chinese_poetry_dir)
    ci_pool = extract_song_ci_pool(
        ci_shards,
        rhyme=rhyme,
        forbidden_lines=forbidden_lines,
        already_seen_lines=tang_seen,
        corpus_lines=corpus_lines,
        ru_chars=ru_chars,
    )

    # Sample 4 Tang300 buckets: (5, P), (5, Z), (7, P), (7, Z) -> 125 each = 500
    tang_buckets: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for length in VALID_LENGTHS:
        for tail in ("P", "Z"):
            sub_pool = [it for it in tang_pool if it["length"] == length and it["tail_tone"] == tail]
            quotas = (
                {"particle": 3, "dual_reading": 15}
                if tail == "P"
                else {"particle": 3, "dual_reading": 12, "ru_sheng": 30}
            )
            tang_buckets[(length, tail)] = _select_diverse_bucket(
                sub_pool,
                125,
                seed=seed,
                namespace=f"tang300_{length}_{tail}",
                max_per_work=2,
                max_per_author=18,
                feature_quotas=quotas,
            )

    # Sample 4 Song Ci buckets: (5, P), (5, Z), (7, P), (7, Z) -> 125 each = 500
    # Each 125-line bucket has `125 - K` OOD lines + `K` in-corpus lines (default 100 OOD + 25 in_corpus)
    ci_buckets: dict[tuple[int, str], list[dict[str, Any]]] = {}
    ood_target = 125 - song_ci_in_corpus_per_bucket
    inc_target = song_ci_in_corpus_per_bucket

    for length in VALID_LENGTHS:
        for tail in ("P", "Z"):
            ood_pool = [
                it
                for it in ci_pool
                if it["length"] == length and it["tail_tone"] == tail and not it["in_corpus"]
            ]
            inc_pool = [
                it
                for it in ci_pool
                if it["length"] == length and it["tail_tone"] == tail and it["in_corpus"]
            ]
            ood_quotas = (
                {"particle": 4, "dual_reading": 14}
                if tail == "P"
                else {"particle": 5, "dual_reading": 12, "ru_sheng": 25}
            )
            inc_quotas = (
                {"particle": 1, "dual_reading": 4}
                if tail == "P"
                else {"particle": 1, "dual_reading": 3, "ru_sheng": 6}
            )
            picked_ood = (
                _select_diverse_bucket(
                    ood_pool,
                    ood_target,
                    seed=seed,
                    namespace=f"ci_ood_{length}_{tail}",
                    max_per_work=1,
                    max_per_author=3,
                    feature_quotas=ood_quotas,
                )
                if ood_target > 0
                else []
            )
            picked_inc = (
                _select_diverse_bucket(
                    inc_pool,
                    inc_target,
                    seed=seed,
                    namespace=f"ci_inc_{length}_{tail}",
                    max_per_work=1,
                    max_per_author=3,
                    feature_quotas=inc_quotas,
                )
                if inc_target > 0
                else []
            )
            # Interleave OOD and in_corpus deterministically so prefix `--limit N` slices stay representative
            merged_ci = sorted(
                picked_ood + picked_inc,
                key=lambda it: _det_hash_key(seed, f"ci_merge_{length}_{tail}", str(it["line_trad"])),
            )
            ci_buckets[(length, tail)] = merged_ci

    # Round-robin interleave all 8 strata so any `--limit N` prefix equally covers 5/7, Tang/Song, P/Z, and OOD!
    interleaved_order: list[tuple[str, dict[tuple[int, str], list[dict[str, Any]]], int, str]] = [
        ("tang300_non_parallel", tang_buckets, 5, "P"),
        ("song_ci", ci_buckets, 5, "P"),
        ("tang300_non_parallel", tang_buckets, 5, "Z"),
        ("song_ci", ci_buckets, 5, "Z"),
        ("tang300_non_parallel", tang_buckets, 7, "P"),
        ("song_ci", ci_buckets, 7, "P"),
        ("tang300_non_parallel", tang_buckets, 7, "Z"),
        ("song_ci", ci_buckets, 7, "Z"),
    ]

    records: list[dict[str, Any]] = []
    for slot_idx in range(125):
        for src_name, bmap, length, tail in interleaved_order:
            raw_item = bmap[(length, tail)][slot_idx]
            rec_id = f"ext1000_{len(records) + 1:04d}"
            stratum = f"{src_name}_{length}_{tail}"
            records.append(
                {
                    "id": rec_id,
                    "source": src_name,
                    "dynasty": raw_item["dynasty"],
                    "author": raw_item["author"],
                    "title": raw_item["title"],
                    "subgenre": raw_item["subgenre"],
                    "line_trad": raw_item["line_trad"],
                    "line_simp": raw_item["line_simp"],
                    "length": raw_item["length"],
                    "tail_tone": raw_item["tail_tone"],
                    "tail_feature": raw_item["tail_feature"],
                    "in_corpus": bool(raw_item["in_corpus"]),
                    "stratum": stratum,
                }
            )

    # Self-audit hard invariants before writing
    assert len(records) == 1000, f"Expected 1000 records, got {len(records)}"
    unique_lines = {r["line_trad"] for r in records}
    assert len(unique_lines) == 1000, f"Duplicate lines detected: {1000 - len(unique_lines)}"
    leaked = {normalize_trad_variants(r["line_trad"]) for r in records} & forbidden_lines
    assert not leaked, f"Detected {len(leaked)} leaked lines overlapping datasets!"

    jsonl_lines = [json.dumps(rec, ensure_ascii=False, separators=(",", ":")) for rec in records]
    jsonl_bytes = ("\n".join(jsonl_lines) + "\n").encode("utf-8")
    dataset_sha256 = sha256_bytes(jsonl_bytes)

    out_jsonl = Path(out_jsonl_path)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_bytes(jsonl_bytes)

    # Compute rich stratified counts for manifest
    by_source = Counter(r["source"] for r in records)
    by_length = Counter(str(r["length"]) for r in records)
    by_tail_tone = Counter(r["tail_tone"] for r in records)
    by_stratum = Counter(r["stratum"] for r in records)
    by_tail_feature = Counter(r["tail_feature"] for r in records)
    by_subgenre = Counter(r["subgenre"] for r in records)
    in_corpus_total = sum(1 for r in records if r["in_corpus"])
    song_ci_ood = sum(1 for r in records if r["source"] == "song_ci" and not r["in_corpus"])
    song_ci_in_corpus = sum(1 for r in records if r["source"] == "song_ci" and r["in_corpus"])
    tang_in_corpus = sum(1 for r in records if r["source"] == "tang300_non_parallel" and r["in_corpus"])

    manifest: dict[str, Any] = {
        "dataset_name": "cento_external_eval_1000",
        "version": "1.0.0",
        "seed": seed,
        "jsonl_file": out_jsonl.name,
        "sha256": dataset_sha256,
        "byte_size": len(jsonl_bytes),
        "total_queries": len(records),
        "license_note": (
            "100% public-domain classical texts from chinese-poetry (`全唐诗/唐诗三百首.json` and "
            "`宋词/ci.song.*.json`), avoiding copyrighted modern annotated editions of 《宋词纪事》."
        ),
        "sources": {
            "tang300_json": {
                "path": "data/external/chinese-poetry/全唐诗/唐诗三百首.json",
                "sha256": sha256_file(tang300_path),
                "candidate_pool_size": len(tang_pool),
            },
            "song_ci_shards": {
                "dir": "data/external/chinese-poetry/宋词",
                "shard_count": len(ci_shards),
                "first_shard": ci_shards[0].name,
                "last_shard": ci_shards[-1].name,
                "candidate_pool_size": len(ci_pool),
            },
        },
        "dedup_isolation": {
            "normalizer": "cento.profile.rhyme.normalize_trad_variants",
            "protected_files": dataset_stats,
            "total_forbidden_forms": len(forbidden_lines),
            "overlap_count": 0,
        },
        "counts": {
            "by_source": dict(sorted(by_source.items())),
            "by_length": dict(sorted(by_length.items())),
            "by_tail_tone": dict(sorted(by_tail_tone.items())),
            "by_stratum": dict(sorted(by_stratum.items())),
            "by_tail_feature": dict(sorted(by_tail_feature.items())),
            "by_subgenre": dict(sorted(by_subgenre.items())),
            "corpus_membership": {
                "in_corpus_total": in_corpus_total,
                "ood_total": len(records) - in_corpus_total,
                "tang300_in_corpus": tang_in_corpus,
                "tang300_ood": 500 - tang_in_corpus,
                "song_ci_in_corpus": song_ci_in_corpus,
                "song_ci_ood": song_ci_ood,
            },
            "distinct_authors": len({(r["dynasty"], r["author"]) for r in records}),
        },
    }

    out_manifest = Path(out_manifest_path)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the frozen 1,000-line external generalization evaluation dataset (Issue #11 §8)."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSONL, help="Output JSONL path")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Output manifest JSON path (default: alongside --out as <stem>.manifest.json)",
    )
    parser.add_argument(
        "--chinese-poetry-dir",
        type=Path,
        default=EXTERNAL_DATA_DIR / "chinese-poetry",
        help="Path to chinese-poetry repository",
    )
    parser.add_argument("--datasets-dir", type=Path, default=DATASETS_DIR, help="Path to data/processed/datasets")
    parser.add_argument("--corpus-db", type=Path, default=CORPUS_DB_PATH, help="Path to read-only corpus.sqlite")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic sampling seed")
    parser.add_argument(
        "--song-ci-in-corpus-per-bucket",
        type=int,
        default=25,
        help="In-corpus Song Ci lines per 125-line (length, tail_tone) bucket (remaining are OOD; default: 25 -> 80%% OOD)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    out_jsonl: Path = args.out
    out_manifest: Path = (
        args.manifest
        if args.manifest is not None
        else out_jsonl.with_name(f"{out_jsonl.stem}.manifest.json")
    )
    manifest = build_external_eval_1000(
        out_jsonl_path=out_jsonl,
        out_manifest_path=out_manifest,
        chinese_poetry_dir=args.chinese_poetry_dir,
        datasets_dir=args.datasets_dir,
        corpus_db_path=args.corpus_db,
        seed=args.seed,
        song_ci_in_corpus_per_bucket=args.song_ci_in_corpus_per_bucket,
    )
    print(
        json.dumps(
            {
                "jsonl_path": str(out_jsonl),
                "manifest_path": str(out_manifest),
                "sha256": manifest["sha256"],
                "total_queries": manifest["total_queries"],
                "counts": manifest["counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
