"""M7 Async Inference & Retrieval Orchestration Engine (`cento/server/engine.py`).

Integrates:
- M2 `LineProfiler` (`@profile-nlp`)
- M4 `TriChannelRetriever` (`@recall-index`)
- M5 `OnnxReranker` (`@train-rerank`)
- M6 `CoupletScorer` (`@recall-index`)
- Flat read-only SQLite `store.py`

Enforces (§8.1, §8.4):
- ONNX Runtime thread alignment: `intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)`
  paired with `asyncio.Semaphore(2)` around Cross-Encoder reranking.
- Graceful timeout degradation: if acquiring the rerank semaphore exceeds `1.5s` (or if
  `reranker_int8.onnx` is unavailable), falls back to recall + M6 deterministic rule
  scoring with `"degraded": True` (never failing or silently masking degradation).
- Bounded caches via `cachetools.LRUCache`: 50,000 query profiles and 2,000 search responses.
- Explicit `asyncio.CancelledError` cleanup inside the SSE generator so client disconnects
  immediately abort pending rerank work and release references.
"""

from __future__ import annotations

import asyncio
import copy
import ctypes
from dataclasses import replace as dc_replace
import gc
import inspect
import json
import logging
import os
import resource
import sqlite3
import sys
import threading
import time
import zlib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from cachetools import LRUCache
import numpy as np
import onnxruntime as ort

from cento.constants import (
    BITS_TO_TONE,
    BUCKETS,
    BUCKETS_DIR,
    COARSE_UPOS,
    COARSE_UPOS_LABELS_SIMP,
    COARSE_UPOS_LABELS_TRAD,
    CONFIG_DIR,
    CORPUS_DB_PATH,
    DATA_DIR,
    DATASETS_DIR,
    DEFECT_CROSS_POS_REPEAT,
    DEFECT_FULL_HEZHANG,
    DEFECT_PARTIAL_YIZHONG,
    DEFECT_SAME_POS_REPEAT,
    DEFECT_TOPO_MISMATCH,
    FEEDBACK_DB_PATH,
    FUNCTION_UPOS_IDS,
    MODELS_DIR,
    RERANK_TOP_K,
    SAME_POS_EXEMPT_PARTICLES,
    SEMANTIC_CLASSES,
    SEMANTIC_CLASSES_SIMP,
    SEMANTIC_SHORT_LABELS_SIMP,
    SEMANTIC_SHORT_LABELS_TRAD,
    TIER_GAMMAS,
    TONE_AMBIG,
    TONE_BIT_P,
    TONE_BIT_Z,
    TONE_PING,
    TONE_SYMBOLS,
    TONE_TO_BITS,
    TONE_ZE,
    WEIGHTS_JSON_PATH,
    WORD_STRUCTURE_LIANMIAN_TRAD,
)
from cento.scoring.defects import content_rep_groups, detect_line_self_pair, evaluate_intra_topology
from cento.scoring.scorer import is_origin_couplet_parallel
from cento.server.schemas import (
    RELATION_LABEL_SIMP_MAP,
    RELATION_LABEL_TRAD_MAP,
    CacheStatsDict,
    CharGridCellDict,
    ExplainResponseDict,
    HealthzResponseDict,
    ProfileCharDict,
    ProfileEventDict,
    RecallEventDict,
    RecallPreviewItemDict,
    RerankEventDict,
    ScoredCandidateDict,
    ValidationError,
    compute_composite_score,
    to_trad_tags,
    validate_couplet_pair,
    validate_poem_line,
)
from cento.server.feedback import FeedbackStore, compile_feedback_spec
from cento.server.store import (
    borrow_connection,
    fetch_corpus_counts,
    fetch_line_meta,
    fetch_lines_meta,
    fetch_origin_couplet_partners,
    find_same_poem_ids,
    get_connection,
    t2s,
)

logger = logging.getLogger("cento.server.engine")

PROFILE_CACHE_MAXSIZE: int = 50_000
SEARCH_CACHE_MAXSIZE: int = 2_000
DEFAULT_RERANK_CONCURRENCY: int = 2
DEFAULT_RERANK_TIMEOUT_SEC: float = 1.5
_RERANK_MICRO_BATCH: int = 32

# Classical orthographic & `s2t` round-trip glyph variants in `corpus.sqlite` (`idx_lines_norm_text`).
# Applied ONLY when neither exact `raw_query` nor `prof.norm_text` matches an in-corpus verse line.
_CORPUS_VARIANT_MAP: dict[str, tuple[str, ...]] = {
    "煙": ("烟",),
    "烟": ("煙",),
    "里": ("裏", "裡"),
    "裏": ("里", "裡"),
    "裡": ("裏", "里"),
    "閒": ("閑",),
    "閑": ("閒",),
    "峯": ("峰",),
    "峰": ("峯",),
    "巖": ("岩",),
    "岩": ("巖",),
    "溪": ("谿",),
    "谿": ("溪",),
    "妝": ("粧",),
    "粧": ("妝",),
    "卻": ("却",),
    "却": ("卻",),
    "遊": ("游",),
    "游": ("遊",),
    "荊": ("荆",),
    "荆": ("荊",),
    "嘆": ("歎",),
    "歎": ("嘆",),
    "跡": ("迹",),
    "迹": ("跡",),
    "腳": ("脚",),
    "脚": ("腳",),
    "飢": ("饑",),
    "饑": ("飢",),
    "迴": ("回",),
    "回": ("迴",),
    "才": ("纔",),
    "纔": ("才",),
    "牀": ("床",),
    "床": ("牀",),
    "瑤": ("瑶",),
    "瑶": ("瑤",),
    "彩": ("綵",),
    "綵": ("彩",),
    "徑": ("逕",),
    "逕": ("徑",),
    "樑": ("梁",),
    "杯": ("盃",),
    "盃": ("杯",),
    "沾": ("霑",),
    "霑": ("沾",),
    "採": ("采",),
    "采": ("採",),
    "淨": ("凈",),
    "凈": ("淨",),
    "棲": ("栖",),
    "栖": ("棲",),
    "雕": ("彫",),
    "彫": ("雕",),
    "修": ("脩",),
    "脩": ("修",),
    "決": ("决",),
    "决": ("決",),
    "逾": ("踰",),
    "踰": ("逾",),
    "嶽": ("岳",),
    "岳": ("嶽",),
    "潛": ("潜",),
    "潜": ("潛",),
    "絃": ("弦",),
    "弦": ("絃",),
    "昇": ("升",),
    "升": ("昇",),
    "鬥": ("斗",),
    "雲": ("云",),
    "佔": ("占",),
    "發": ("髮",),
    "鍾": ("鐘",),
    "徵": ("征",),
    "干": ("乾",),
    "幹": ("乾",),
    "餘": ("余",),
    "於": ("于",),
    "系": ("繫",),
    "並": ("并", "併"),
    "幾": ("几",),
    "須": ("鬚",),
    "卷": ("捲",),
    "臺": ("台",),
    "邨": ("村",),
    "村": ("邨",),
    "牕": ("窗",),
    "窗": ("牕",),
    "堦": ("階",),
    "階": ("堦",),
    "舩": ("船",),
    "船": ("舩",),
    "鴈": ("雁",),
    "雁": ("鴈",),
    "鷄": ("雞",),
    "雞": ("鷄",),
    "涙": ("淚",),
    "淚": ("涙",),
    "鈎": ("鉤",),
    "鉤": ("鈎",),
    "棹": ("櫂",),
    "櫂": ("棹",),
}


def _expand_corpus_glyph_variants(norm_text: str, max_variants: int = 32) -> list[str]:
    """Generate bounded (`<= max_variants`) classical glyph variants for indexed B-tree `IN (...)` lookup."""
    if not norm_text or not any(ch in _CORPUS_VARIANT_MAP for ch in norm_text):
        return []
    prefixes: list[str] = [""]
    for ch in norm_text:
        alts = _CORPUS_VARIANT_MAP.get(ch)
        if alts and len(prefixes) * (1 + len(alts)) <= max_variants:
            choices = (ch, *alts)
            prefixes = [p + c for p in prefixes for c in choices]
        else:
            prefixes = [p + ch for p in prefixes]
    return [cand for cand in prefixes if cand != norm_text]


def default_intra_op_threads() -> int:
    """Compute aligned ONNX Runtime intra-op thread count (`max(1, cores // 2)`)."""
    return max(1, (os.cpu_count() or 4) // 2)


def build_ort_session_options(intra_op_num_threads: int | None = None) -> ort.SessionOptions:
    """Build deterministic ONNX Runtime SessionOptions aligned with semaphore concurrency."""
    threads = intra_op_num_threads if intra_op_num_threads and intra_op_num_threads > 0 else default_intra_op_threads()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(threads)
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return opts


# ---------------------------------------------------------------------------
# Fast Cross-Platform Current Resident Memory (RSS MB)
# ---------------------------------------------------------------------------


class _MachTaskBasicInfo(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_max", ctypes.c_uint64),
        ("user_time", ctypes.c_uint64),
        ("system_time", ctypes.c_uint64),
        ("policy", ctypes.c_int32),
        ("suspend_count", ctypes.c_int32),
    ]


def get_process_rss_mb() -> float:
    """Return current process Resident Set Size in MiB without spawning subprocesses."""
    if sys.platform == "darwin":
        try:
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            mach_task_self = libc.mach_task_self
            mach_task_self.restype = ctypes.c_uint32
            info = _MachTaskBasicInfo()
            # MACH_TASK_BASIC_INFO = 20, count in natural_t (uint32) units
            count = ctypes.c_uint32(ctypes.sizeof(info) // ctypes.sizeof(ctypes.c_uint32))
            kr = libc.task_info(
                mach_task_self(),
                ctypes.c_int32(20),
                ctypes.byref(info),
                ctypes.byref(count),
            )
            if kr == 0 and info.resident_size > 0:
                return round(info.resident_size / (1024.0 * 1024.0), 2)
        except Exception:
            pass
        # Fallback: on macOS ru_maxrss is in BYTES
        ru_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(ru_bytes / (1024.0 * 1024.0), 2)

    # Linux: /proc/self/statm field 1 is resident pages
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            parts = statm.read_text(encoding="ascii").split()
            if len(parts) >= 2:
                page_size = os.sysconf("SC_PAGE_SIZE")
                return round((int(parts[1]) * page_size) / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    # Fallback: on Linux/BSD ru_maxrss is in KiB
    ru_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(ru_kb / 1024.0, 2)


# ---------------------------------------------------------------------------
# Thread-Safe Bounded LRU Cache Wrapper
# ---------------------------------------------------------------------------


class TrackedLRUCache:
    """Thread-safe wrapper over `cachetools.LRUCache` tracking hit/miss statistics."""

    def __init__(self, maxsize: int) -> None:
        self._cache: LRUCache[Any, Any] = LRUCache(maxsize=maxsize)
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @property
    def raw_cache(self) -> LRUCache[Any, Any]:
        return self._cache

    def get(self, key: Any) -> tuple[bool, Any]:
        with self._lock:
            if key in self._cache:
                self._hits += 1
                return True, self._cache[key]
            self._misses += 1
            return False, None

    def put(self, key: Any, value: Any) -> None:
        with self._lock:
            self._cache[key] = value

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> CacheStatsDict:
        with self._lock:
            total = self._hits + self._misses
            rate = (self._hits / total) if total > 0 else 0.0
            return {
                "size": len(self._cache),
                "maxsize": int(self._cache.maxsize),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(rate, 4),
            }


# ---------------------------------------------------------------------------
# Candidate Enrichment Proxy (bridges SQLite text/meta + M4 32B recall struct)
# ---------------------------------------------------------------------------


class _EnrichedCandidate:
    """Zero-copy view merging M4 `RecallCandidate` bitfields with SQLite text & poem metadata."""

    __slots__ = (
        "_raw",
        "_meta",
        "line_id",
        "poem_id",
        "norm_text",
        "text_trad",
        "text_simp",
        "author",
        "author_simp",
        "dynasty",
        "title",
        "title_simp",
        "has_variant",
        "length",
        "inferred_role",
        "recall_score",
        "ccpoem_cos",
        "channels",
        "is_same_poem",
        "is_origin_couplet",
    )

    def __init__(
        self,
        raw: Any,
        meta: dict[str, Any] | None,
        candidate_role: str,
    ) -> None:
        self._raw = raw
        self._meta = meta or {}
        self.line_id: int = int(getattr(raw, "line_id", self._meta.get("line_id", -1)))
        self.poem_id: int = int(self._meta.get("poem_id", getattr(raw, "poem_id", -1)))
        raw_text = getattr(raw, "norm_text", None) or getattr(raw, "text_trad", None) or ""
        text_trad = str(self._meta.get("text_trad") or raw_text)
        self.norm_text: str = text_trad
        self.text_trad: str = text_trad
        self.text_simp: str = str(self._meta.get("text_simp") or t2s(text_trad))
        self.author: str = str(self._meta.get("author") or getattr(raw, "author", ""))
        self.author_simp: str = str(self._meta.get("author_simp") or t2s(self.author))
        self.dynasty: str = str(self._meta.get("dynasty") or getattr(raw, "dynasty", ""))
        self.title: str = str(self._meta.get("title") or getattr(raw, "title", ""))
        self.title_simp: str = str(self._meta.get("title_simp") or t2s(self.title))
        self.has_variant: bool = bool(self._meta.get("has_variant", getattr(raw, "has_variant", False)))
        self.length: int = int(self._meta.get("length") or getattr(raw, "length", len(text_trad)))
        self.inferred_role: str = candidate_role
        self.recall_score: float = float(getattr(raw, "recall_score", 0.0))
        self.ccpoem_cos: float = float(getattr(raw, "ccpoem_cos", 0.0))
        raw_channels = getattr(raw, "channels", None)
        self.channels: list[str] = list(raw_channels) if raw_channels is not None else ["A"]
        self.is_same_poem: bool = bool(getattr(raw, "is_same_poem", False))
        self.is_origin_couplet: bool = bool(getattr(raw, "is_origin_couplet", False))

    @property
    def profile(self) -> Any:
        # Allows consumers reading either `cand.norm_text` or `cand.profile.norm_text`
        return self

    def __getattr__(self, name: str) -> Any:
        if hasattr(self._raw, name):
            return getattr(self._raw, name)
        inner_prof = getattr(self._raw, "profile", None)
        if inner_prof is not None and inner_prof is not self._raw and hasattr(inner_prof, name):
            return getattr(inner_prof, name)
        if isinstance(self._raw, dict) and name in self._raw:
            return self._raw[name]
        if name == "has_neg_polarity":
            return bool(getattr(self._raw, "neg_flag", 0))
        if name == "neg_flag":
            return int(bool(getattr(self._raw, "has_neg_polarity", False)))
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Profile & Grid Serialization Helpers
# ---------------------------------------------------------------------------


def _decode_sem_classes(mask: int) -> tuple[list[str], list[str]]:
    trad_list: list[str] = []
    simp_list: list[str] = []
    for bit in range(16):
        if mask & (1 << bit):
            trad_list.append(SEMANTIC_CLASSES[bit])
            simp_list.append(SEMANTIC_CLASSES_SIMP[bit])
    return trad_list, simp_list


def _short_sem_label(mask: int) -> tuple[str, str]:
    for bit in range(16):
        if mask & (1 << bit):
            return SEMANTIC_SHORT_LABELS_TRAD[bit], SEMANTIC_SHORT_LABELS_SIMP[bit]
    return "", ""


def _upos_info(upos_val: Any) -> tuple[str, str, str]:
    if isinstance(upos_val, (int, np.integer)):
        idx = int(upos_val)
        if 0 <= idx < len(COARSE_UPOS):
            return COARSE_UPOS[idx], COARSE_UPOS_LABELS_TRAD[idx], COARSE_UPOS_LABELS_SIMP[idx]
    tag = str(upos_val or "OTHER").upper()
    if tag in COARSE_UPOS:
        idx = COARSE_UPOS.index(tag)
        return tag, COARSE_UPOS_LABELS_TRAD[idx], COARSE_UPOS_LABELS_SIMP[idx]
    return tag, "其他", "其他"


def _tone_from_any(tone_val: Any, tone_bit_val: Any = None) -> tuple[str, str]:
    if isinstance(tone_val, str) and tone_val in TONE_SYMBOLS:
        return tone_val, TONE_SYMBOLS[tone_val]
    if tone_bit_val is not None:
        tb = int(tone_bit_val)
        t_str = BITS_TO_TONE.get(tb, TONE_AMBIG)
        return t_str, TONE_SYMBOLS[t_str]
    return TONE_AMBIG, TONE_SYMBOLS[TONE_AMBIG]


def _infer_word_structure_trad(sub_text: str, sub_upos: list[int]) -> str:
    """Infer classical word/phrase structure label (`偏正/主謂/動賓/並列/動補/數名/介賓/聯綿/領字/虛詞/單字`)."""
    n = len(sub_upos)
    if n <= 1:
        u0 = sub_upos[0] if sub_upos else 0
        if u0 in (4, 7, 8, 9):
            return "領字" if u0 in (4, 7, 8) else "虛詞"
        if u0 == 10:
            return "虛詞"
        return "單字"
    u0, u1 = sub_upos[0], sub_upos[1]
    if n == 2:
        from cento.profile.upos import CLASSICAL_LIANMIAN_UPOS

        if sub_text in CLASSICAL_LIANMIAN_UPOS:
            return WORD_STRUCTURE_LIANMIAN_TRAD
        if u0 == 5:
            return "數名"
        if u0 == 8 and u1 in (0, 1, 6):
            return "介賓"
        if u1 in (0, 1):
            if u0 in (0, 1, 3, 6):
                return "偏正"
            if u0 == 2:
                return "動賓"
        if u0 in (0, 1) and u1 in (2, 3):
            return "主謂"
        if u0 == 2 and u1 == 3:
            return "動補"
        if u0 == u1:
            return "並列"
        if u0 in (4, 7) and u1 in (2, 3):
            return "偏正"
    if n == 3:
        if u0 in (4, 7, 8):
            return "領字"
        if u0 == 5 and sub_upos[-1] in (0, 1):
            return "數名"
        if sub_upos[-1] in (0, 1) and u0 in (0, 1, 3):
            return "偏正"
        if u0 == 2 and sub_upos[-1] in (0, 1):
            return "動賓"
    return "偏正" if sub_upos[-1] in (0, 1) else "並列"


def _derive_fallback_profile_layers(
    norm_text: str,
    text_simp: str,
    upos_ids: list[int],
    sem_masks: list[int],
    rhythm_str: str,
    word_spans: Any,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Build deterministic `words`, `segments`, `self_pair` when `LineProfile` omits any of them."""
    L = len(norm_text)
    spans: list[tuple[int, int]] = []
    if word_spans:
        for sp in word_spans:
            if isinstance(sp, (tuple, list)) and len(sp) == 2:
                s_i, e_i = int(sp[0]), int(sp[1])
                if 0 <= s_i < e_i <= L:
                    spans.append((s_i, e_i))
    if not spans or sum(e - s for s, e in spans) != L:
        parts = [int(x) for x in rhythm_str.split("-") if x.isdigit()]
        if sum(parts) == L:
            cur = 0
            spans = []
            for st in parts:
                spans.append((cur, cur + st))
                cur += st
        else:
            spans = [(0, 2), (2, 4), (4, 5)] if L == 5 else [(0, 2), (2, 4), (4, 6), (6, 7)]

    words_out: list[dict[str, Any]] = []
    for s_i, e_i in spans:
        sub_t = norm_text[s_i:e_i]
        sub_s = text_simp[s_i:e_i] if len(text_simp) == L else t2s(sub_t)
        sub_u = [upos_ids[k] if k < len(upos_ids) else 0 for k in range(s_i, e_i)]
        head_u = sub_u[-1] if sub_u[-1] in (0, 1) and sub_u[0] != 2 else sub_u[0]
        u_code, u_lbl_t, u_lbl_s = _upos_info(head_u)
        struct_t = _infer_word_structure_trad(sub_t, sub_u)
        words_out.append(
            {
                "span": [s_i, e_i],
                "text_trad": sub_t,
                "text_simp": sub_s,
                "upos": u_code,
                "upos_label_trad": u_lbl_t,
                "upos_label_simp": u_lbl_s,
                "structure_trad": struct_t,
                "structure_simp": t2s(struct_t),
            }
        )

    macro_seg = "2-3" if L == 5 else "2-2-3"
    segments_out: list[str] = [macro_seg]
    if rhythm_str and rhythm_str not in segments_out:
        segments_out.append(rhythm_str)

    sp_calc = detect_line_self_pair(norm_text, upos_ids, sem_masks, word_spans=spans)
    self_pair_out: dict[str, Any] = {
        "active": bool(sp_calc["active"]),
        "kind": sp_calc["kind"],
        "slot_type": str(sp_calc.get("slot_type", "none")),
        "label_trad": str(sp_calc["label_trad"]),
        "label_simp": str(sp_calc["label_simp"]),
        "positions": [int(p) for p in sp_calc["positions"]],
        "is_vo_parallel": bool(sp_calc.get("is_vo_parallel", False)),
    }
    return words_out, segments_out, self_pair_out


def serialize_line_profile(
    prof: Any,
    *,
    query_raw: str,
    flip_role: bool,
    latency_ms: float,
) -> ProfileEventDict:
    """Normalize `LineProfile` into the canonical `ProfileEventDict` contract (preserving `words/segments/self_pair`)."""
    sse_native: dict[str, Any] = {}
    to_sse_fn = getattr(prof, "to_sse_dict", None)
    if callable(to_sse_fn):
        try:
            raw_sse = to_sse_fn()
            if isinstance(raw_sse, dict):
                sse_native = raw_sse
        except Exception:
            sse_native = {}

    norm_text = str(getattr(prof, "norm_text", "") or getattr(prof, "text_trad", "") or query_raw)
    text_simp = str(getattr(prof, "text_simp", "") or t2s(norm_text))
    length = int(getattr(prof, "length", len(norm_text)))
    inferred_role: Any = str(getattr(prof, "inferred_role", "up"))
    if inferred_role not in ("up", "down"):
        inferred_role = "up"

    default_bucket = f"{length}_{'P' if inferred_role == 'up' else 'Z'}"
    target_bucket: Any = str(getattr(prof, "target_bucket", default_bucket))
    can_flip_role = bool(getattr(prof, "can_flip_role", False))
    notes = [str(n) for n in (getattr(prof, "ambiguous_simp_notes", None) or [])]
    rhythm_str = str(getattr(prof, "rhythm_str", "") or ("2-2-1" if length == 5 else "2-2-2-1"))
    intra_topo_id = int(getattr(prof, "intra_topo_id", 0))

    if inferred_role == "up":
        role_label_trad = "仄尾 → 求下聯"
        role_label_simp = "仄尾 → 求下联"
    else:
        role_label_trad = "平尾 → 求上聯"
        role_label_simp = "平尾 → 求上联"

    raw_chars = getattr(prof, "chars", None)
    tone_bits_seq = getattr(prof, "tone_bits", ())
    upos_seq = getattr(prof, "coarse_upos", ())
    sem_seq = getattr(prof, "sem_masks", ())

    chars_out: list[ProfileCharDict] = []
    upos_id_list: list[int] = []
    sem_mask_list: list[int] = []
    for i, ch_trad in enumerate(norm_text):
        c_obj = raw_chars[i] if raw_chars and i < len(raw_chars) else None
        ch_t = str(getattr(c_obj, "char_trad", ch_trad)) if c_obj is not None else ch_trad
        ch_s = str(getattr(c_obj, "char_simp", "") or t2s(ch_t)) if c_obj is not None else t2s(ch_t)

        t_bit = tone_bits_seq[i] if i < len(tone_bits_seq) else None
        c_tone = getattr(c_obj, "tone", None) if c_obj is not None else None
        tone_code, tone_sym = _tone_from_any(c_tone, t_bit)

        raw_upos = (
            getattr(c_obj, "upos", None)
            if (c_obj is not None and getattr(c_obj, "upos", None) is not None)
            else (upos_seq[i] if i < len(upos_seq) else 0)
        )
        upos_code, upos_trad, upos_simp = _upos_info(raw_upos)
        u_id_i = COARSE_UPOS.index(upos_code) if upos_code in COARSE_UPOS else 11
        upos_id_list.append(u_id_i)

        mask_val = int(sem_seq[i]) if i < len(sem_seq) else 0
        sem_mask_list.append(mask_val)
        if c_obj is not None and getattr(c_obj, "sem_classes", None) is not None:
            sem_trad = [str(s) for s in getattr(c_obj, "sem_classes")]
            sem_simp = [t2s(s) for s in sem_trad]
        else:
            sem_trad, sem_simp = _decode_sem_classes(mask_val)

        chars_out.append(
            {
                "index": i,
                "char_trad": ch_t,
                "char_simp": ch_s,
                "tone": tone_code,  # type: ignore[typeddict-item]
                "tone_symbol": tone_sym,  # type: ignore[typeddict-item]
                "upos": upos_code,
                "upos_label_trad": upos_trad,
                "upos_label_simp": upos_simp,
                "sem_classes": sem_trad,
                "sem_classes_simp": sem_simp,
            }
        )

    raw_words = sse_native.get("words") if "words" in sse_native else getattr(prof, "words", None)
    raw_segments = sse_native.get("segments") if "segments" in sse_native else getattr(prof, "segments", None)
    raw_self_pair = sse_native.get("self_pair") if "self_pair" in sse_native else getattr(prof, "self_pair", None)

    fb_words: list[dict[str, Any]] | None = None
    fb_segments: list[str] | None = None
    fb_self_pair: dict[str, Any] | None = None
    if raw_words is None or raw_segments is None or raw_self_pair is None:
        fb_words, fb_segments, fb_self_pair = _derive_fallback_profile_layers(
            norm_text,
            text_simp,
            upos_id_list,
            sem_mask_list,
            rhythm_str,
            getattr(prof, "word_spans", None),
        )

    words_val = (
        [dict(w.to_dict() if hasattr(w, "to_dict") else w) for w in raw_words]
        if raw_words is not None
        else (fb_words or [])
    )
    segments_val = [str(s) for s in raw_segments] if raw_segments is not None else (fb_segments or [rhythm_str])
    if raw_self_pair is not None:
        sp_dict = dict(raw_self_pair.to_dict() if hasattr(raw_self_pair, "to_dict") else raw_self_pair)
    else:
        sp_dict = fb_self_pair or {
            "active": False,
            "kind": "none",
            "label_trad": "",
            "label_simp": "",
            "positions": [],
        }

    return {
        "query_raw": query_raw,
        "norm_text": norm_text,
        "text_trad": norm_text,
        "text_simp": text_simp,
        "length": length,
        "inferred_role": inferred_role,
        "role_flipped": bool(flip_role),
        "role_label_trad": role_label_trad,
        "role_label_simp": role_label_simp,
        "target_bucket": target_bucket,
        "can_flip_role": can_flip_role,
        "ambiguous_simp_notes": notes,
        "rhythm_str": rhythm_str,
        "intra_topo_id": intra_topo_id,
        "latency_ms": round(latency_ms, 2),
        "chars": chars_out,
        "words": words_val,  # type: ignore[typeddict-item]
        "segments": segments_val,
        "self_pair": sp_dict,  # type: ignore[typeddict-item]
    }


def _compute_fallback_repeat_conflicts(up_trad: str, down_trad: str) -> set[int]:
    """Compute 0-based repeat-conflict cell positions across same-pos, cross-pos, and unmatched intra-line repeats."""
    L = min(len(up_trad), len(down_trad))
    if L == 0:
        return set()
    conflicts: set[int] = set()
    topo_valid, _ = evaluate_intra_topology(up_trad[:L], down_trad[:L])
    if not topo_valid:
        u_rep = content_rep_groups(up_trad[:L])
        d_rep = content_rep_groups(down_trad[:L])
        if u_rep or d_rep:
            u_e = {(a, b) for g in u_rep for ia, a in enumerate(g) for b in g[ia + 1 :]}
            d_e = {(a, b) for g in d_rep for ia, a in enumerate(g) for b in g[ia + 1 :]}
            if u_e != d_e:
                for g in u_rep:
                    conflicts.update(g)
                for g in d_rep:
                    conflicts.update(g)
    same_set: set[int] = set()
    for i in range(L):
        if up_trad[i] == down_trad[i]:
            same_set.add(i)
            if up_trad[i] not in SAME_POS_EXEMPT_PARTICLES:
                conflicts.add(i)
    for i in range(L):
        ch = up_trad[i]
        if i not in same_set and ch not in SAME_POS_EXEMPT_PARTICLES:
            for j in range(L):
                if j not in same_set and down_trad[j] == ch:
                    conflicts.add(i)
                    conflicts.add(j)
    return conflicts


def _infer_upos_match_tier(
    u_code: str,
    d_code: str,
    upos_match_flag: bool,
) -> tuple[Literal["exact", "broad", "mismatch"], str, str]:
    if not upos_match_flag:
        return "mismatch", "—", "—"
    if u_code == d_code and u_code != "OTHER":
        return "exact", "詞性相稱", "词性相称"
    pair = (u_code, d_code)
    if pair in (("VERB", "ADJ"), ("ADJ", "VERB")):
        return "broad", "謂詞通對", "谓词通对"
    if pair in (("NOUN", "PROPN"), ("PROPN", "NOUN")):
        return "broad", "名物通對", "名物通对"
    if pair in (("AUX", "ADV"), ("ADV", "AUX")) or (
        u_code in ("PRON", "AUX", "ADP", "CONJ", "PART", "ADV")
        and d_code in ("PRON", "AUX", "ADP", "CONJ", "PART", "ADV")
    ):
        return "broad", "虛詞通對", "虚词通对"
    return "exact", "詞性相稱", "词性相称"


def _build_fallback_defect_details(
    defects: list[str],
    up_trad: str,
    down_trad: str,
) -> list[dict[str, Any]]:
    """Construct structured `defect_details` when running against lightweight test stub scorers."""
    if not defects:
        return []
    L = min(len(up_trad), len(down_trad))
    out: list[dict[str, Any]] = []
    for code in defects:
        if code == DEFECT_SAME_POS_REPEAT:
            pos_list = [i for i in range(L) if up_trad[i] == down_trad[i] and up_trad[i] not in SAME_POS_EXEMPT_PARTICLES]
            chars_t = "、".join(dict.fromkeys(up_trad[i] for i in pos_list))
            parts = [f"{up_trad[i]}（上{i + 1}/下{i + 1}）" for i in pos_list]
            badge_t = f"同位重字：{'、'.join(parts)}" if parts else "聯間同位重字"
            out.append(
                {
                    "code": code,
                    "badge_trad": badge_t,
                    "badge_simp": t2s(badge_t),
                    "chars_trad": chars_t,
                    "chars_simp": t2s(chars_t),
                    "up_positions": pos_list,
                    "down_positions": pos_list,
                }
            )
        elif code == DEFECT_CROSS_POS_REPEAT:
            same_idx = {i for i in range(L) if up_trad[i] == down_trad[i]}
            u_pos_all: list[int] = []
            d_pos_all: list[int] = []
            chars_list: list[str] = []
            parts = []
            for i in range(L):
                ch = up_trad[i]
                if i not in same_idx and ch not in SAME_POS_EXEMPT_PARTICLES and ch not in chars_list:
                    d_hits = [j for j in range(L) if j not in same_idx and down_trad[j] == ch]
                    if d_hits:
                        u_hits = [k for k in range(L) if k not in same_idx and up_trad[k] == ch]
                        chars_list.append(ch)
                        u_pos_all.extend(u_hits)
                        d_pos_all.extend(d_hits)
                        u_str = "、".join(str(x + 1) for x in u_hits)
                        d_str = "、".join(str(x + 1) for x in d_hits)
                        parts.append(f"{ch}（上{u_str}/下{d_str}）")
            chars_t = "、".join(chars_list)
            badge_t = f"異位重字：{'、'.join(parts)}" if parts else "聯間異位重字"
            out.append(
                {
                    "code": code,
                    "badge_trad": badge_t,
                    "badge_simp": t2s(badge_t),
                    "chars_trad": chars_t,
                    "chars_simp": t2s(chars_t),
                    "up_positions": sorted(set(u_pos_all)),
                    "down_positions": sorted(set(d_pos_all)),
                }
            )
        elif code == DEFECT_TOPO_MISMATCH:
            u_rep = content_rep_groups(up_trad[:L])
            d_rep = content_rep_groups(down_trad[:L])
            u_pos = sorted({i for g in u_rep for i in g})
            d_pos = sorted({i for g in d_rep for i in g})
            parts = [f"{up_trad[g[0]]}（上{'、'.join(str(x + 1) for x in g)}）" for g in u_rep] + [
                f"{down_trad[g[0]]}（下{'、'.join(str(x + 1) for x in g)}）" for g in d_rep
            ]
            chars_t = "、".join(dict.fromkeys([up_trad[g[0]] for g in u_rep] + [down_trad[g[0]] for g in d_rep]))
            badge_t = f"未應重字：{'、'.join(parts)}" if parts else "未應重字"
            out.append(
                {
                    "code": code,
                    "badge_trad": badge_t,
                    "badge_simp": t2s(badge_t),
                    "chars_trad": chars_t,
                    "chars_simp": t2s(chars_t),
                    "up_positions": u_pos,
                    "down_positions": d_pos,
                }
            )
        else:
            lbl_t = to_trad_tags([code])[0]
            out.append(
                {
                    "code": code,
                    "badge_trad": lbl_t,
                    "badge_simp": t2s(lbl_t),
                    "chars_trad": "",
                    "chars_simp": "",
                    "up_positions": [],
                    "down_positions": [],
                }
            )
    return out


def _build_fallback_tri_layer(
    styles: list[str],
    defects: list[str],
    tier: str,
    char_grid: list[CharGridCellDict],
) -> dict[str, Any]:
    """Build valid F/S/ρ `tri_layer` contract when running against lightweight test stub scorers."""
    L = len(char_grid)
    meter_t = "五言" if L == 5 else "七言"
    tone_t = "平仄節奏嚴整相對" if tier in ("T0", "T1") else "尾字平仄相諧"
    form_t = f"{meter_t}句式相應，{tone_t}。"
    if DEFECT_FULL_HEZHANG in defects:
        rel_t = "上下聯命題同指、核心實詞複沓，犯全句合掌之忌。"
    elif "反对" in styles:
        rel_t = "上下聯一正一反、相得益彰，以相反命題映襯見意。"
    elif "流水对" in styles:
        rel_t = "上下聯意脈順承遞進，一氣呵成。"
    elif "工对" in styles:
        rel_t = "上下聯平列對舉，名物門類切實相稱。"
    elif "宽对" in styles:
        rel_t = "上下聯平列相偶，意象大類相應。"
    else:
        rel_t = "上下聯以散行語氣相接。"
    read_t = "全聯各字皆依本句語境本義直讀成對。"
    return {
        "form_trad": form_t,
        "form_simp": t2s(form_t),
        "relation_trad": rel_t,
        "relation_simp": t2s(rel_t),
        "reading_trad": read_t,
        "reading_simp": t2s(read_t),
        "borrow_notes": [],
    }


def _build_fallback_char_grid(up_obj: Any, down_obj: Any) -> list[CharGridCellDict]:
    """Construct canonical `char_grid` from upper/lower profile bitfields when scorer omits it."""
    up_trad = str(getattr(up_obj, "norm_text", "") or getattr(up_obj, "text_trad", ""))
    down_trad = str(getattr(down_obj, "norm_text", "") or getattr(down_obj, "text_trad", ""))
    length = min(len(up_trad), len(down_trad))

    up_tones = getattr(up_obj, "tone_bits", ())
    down_tones = getattr(down_obj, "tone_bits", ())
    up_upos = getattr(up_obj, "coarse_upos", ())
    down_upos = getattr(down_obj, "coarse_upos", ())
    up_sems = getattr(up_obj, "sem_masks", ())
    down_sems = getattr(down_obj, "sem_masks", ())
    rep_conflicts = _compute_fallback_repeat_conflicts(up_trad, down_trad)

    grid: list[CharGridCellDict] = []
    for i in range(length):
        uc_t = up_trad[i]
        dc_t = down_trad[i]
        ut_bit = int(up_tones[i]) if i < len(up_tones) else 3
        dt_bit = int(down_tones[i]) if i < len(down_tones) else 3
        ut_code, ut_sym = _tone_from_any(None, ut_bit)
        dt_code, dt_sym = _tone_from_any(None, dt_bit)

        can_oppose = bool(((ut_bit & TONE_BIT_P) and (dt_bit & TONE_BIT_Z)) or ((ut_bit & TONE_BIT_Z) and (dt_bit & TONE_BIT_P)))
        if can_oppose:
            tone_rel: Any = "flexible" if (ut_bit == 3 or dt_bit == 3) else "match"
        else:
            tone_rel = "mismatch"

        u_code, u_lbl_t, u_lbl_s = _upos_info(up_upos[i] if i < len(up_upos) else 0)
        d_code, d_lbl_t, d_lbl_s = _upos_info(down_upos[i] if i < len(down_upos) else 0)
        u_mask = int(up_sems[i]) if i < len(up_sems) else 0
        d_mask = int(down_sems[i]) if i < len(down_sems) else 0
        u_sem_t, u_sem_s = _short_sem_label(u_mask)
        d_sem_t, d_sem_s = _short_sem_label(d_mask)

        up_disp_t = f"{u_lbl_t}·{u_sem_t}" if u_sem_t else u_lbl_t
        up_disp_s = f"{u_lbl_s}·{u_sem_s}" if u_sem_s else u_lbl_s
        dn_disp_t = f"{d_lbl_t}·{d_sem_t}" if d_sem_t else d_lbl_t
        dn_disp_s = f"{d_lbl_s}·{d_sem_s}" if d_sem_s else d_lbl_s

        sem_match = bool((u_mask & d_mask) != 0)
        upos_match = u_code == d_code or (u_code, d_code) in (
            ("VERB", "ADJ"), ("ADJ", "VERB"), ("NOUN", "PROPN"), ("PROPN", "NOUN"), ("AUX", "ADV"), ("ADV", "AUX")
        )
        u_level, u_match_t, u_match_s = _infer_upos_match_tier(u_code, d_code, upos_match)
        rel_tag = "#" if sem_match else ""

        grid.append(
            {
                "pos": i,
                "up_char_trad": uc_t,
                "up_char_simp": t2s(uc_t),
                "down_char_trad": dc_t,
                "down_char_simp": t2s(dc_t),
                "up_upos": u_code,
                "down_upos": d_code,
                "up_label_trad": up_disp_t,
                "up_label_simp": up_disp_s,
                "down_label_trad": dn_disp_t,
                "down_label_simp": dn_disp_s,
                "upos_match": upos_match,
                "upos_match_level": u_level,
                "upos_match_label_trad": u_match_t,  # type: ignore[typeddict-item]
                "upos_match_label_simp": u_match_s,  # type: ignore[typeddict-item]
                "repeat_conflict": i in rep_conflicts,
                "sem_match": sem_match,
                "up_tone": ut_code,
                "down_tone": dt_code,
                "up_tone_symbol": ut_sym,
                "down_tone_symbol": dt_sym,
                "tone_rel": tone_rel,
                "tone_match": can_oppose,
                "relation_tag": rel_tag,
                "relation_label_trad": RELATION_LABEL_TRAD_MAP.get(rel_tag, ""),
                "relation_label_simp": RELATION_LABEL_SIMP_MAP.get(rel_tag, ""),
            }
        )
    return grid


def _normalize_char_grid(
    raw_grid: Any,
    up_obj: Any,
    down_obj: Any,
) -> list[CharGridCellDict]:
    """Ensure every cell in `char_grid` satisfies `CharGridCellDict` completely."""
    if not raw_grid or not isinstance(raw_grid, list):
        return _build_fallback_char_grid(up_obj, down_obj)

    up_trad = str(getattr(up_obj, "norm_text", "") or getattr(up_obj, "text_trad", ""))
    down_trad = str(getattr(down_obj, "norm_text", "") or getattr(down_obj, "text_trad", ""))
    fallback_conflicts: set[int] | None = None

    out: list[CharGridCellDict] = []
    for idx, cell in enumerate(raw_grid):
        if not isinstance(cell, dict):
            return _build_fallback_char_grid(up_obj, down_obj)
        uc_t = str(cell.get("up_char_trad") or (up_trad[idx] if idx < len(up_trad) else ""))
        dc_t = str(cell.get("down_char_trad") or (down_trad[idx] if idx < len(down_trad) else ""))
        uc_s = str(cell.get("up_char_simp") or t2s(uc_t))
        dc_s = str(cell.get("down_char_simp") or t2s(dc_t))

        up_upos = str(cell.get("up_upos") or "OTHER")
        dn_upos = str(cell.get("down_upos") or "OTHER")

        up_lbl_t = str(cell.get("up_label_trad") or cell.get("up_tag") or cell.get("up_label") or up_upos)
        dn_lbl_t = str(cell.get("down_label_trad") or cell.get("down_tag") or cell.get("down_label") or dn_upos)
        up_lbl_s = str(cell.get("up_label_simp") or t2s(up_lbl_t))
        dn_lbl_s = str(cell.get("down_label_simp") or t2s(dn_lbl_t))

        ut_sym = str(cell.get("up_tone_symbol") or TONE_SYMBOLS.get(str(cell.get("up_tone", "A")), "◎"))
        dt_sym = str(cell.get("down_tone_symbol") or TONE_SYMBOLS.get(str(cell.get("down_tone", "A")), "◎"))
        ut_code = str(cell.get("up_tone") or ("P" if ut_sym == "○" else "Z" if ut_sym == "●" else "A"))
        dt_code = str(cell.get("down_tone") or ("P" if dt_sym == "○" else "Z" if dt_sym == "●" else "A"))

        raw_rel = str(cell.get("tone_rel") or "")
        if raw_rel in ("match", "opposed", "relative", "ok", "True", "true"):
            tone_rel: Any = "match"
            tone_match = True
        elif raw_rel == "flexible":
            tone_rel = "flexible"
            tone_match = True
        elif raw_rel in ("mismatch", "same", "fail", "False", "false"):
            tone_rel = "mismatch"
            tone_match = False
        else:
            tone_match = bool(cell.get("tone_match", ut_sym != dt_sym or "◎" in (ut_sym, dt_sym)))
            tone_rel = "match" if tone_match else "mismatch"

        upos_match_val = bool(cell.get("upos_match", up_upos == dn_upos))
        raw_u_level = cell.get("upos_match_level")
        raw_u_lbl_t = cell.get("upos_match_label_trad")
        raw_u_lbl_s = cell.get("upos_match_label_simp")
        if raw_u_level in ("exact", "broad", "mismatch") and raw_u_lbl_t and raw_u_lbl_s:
            u_level = raw_u_level
            u_match_t = str(raw_u_lbl_t)
            u_match_s = str(raw_u_lbl_s)
        else:
            u_level, u_match_t, u_match_s = _infer_upos_match_tier(up_upos, dn_upos, upos_match_val)

        if "repeat_conflict" in cell:
            rep_conf = bool(cell["repeat_conflict"])
        else:
            if fallback_conflicts is None:
                fallback_conflicts = _compute_fallback_repeat_conflicts(up_trad, down_trad)
            rep_conf = idx in fallback_conflicts

        rel_tag = str(cell.get("relation_tag") or "")
        out.append(
            {
                "pos": int(cell.get("pos", idx)),
                "up_char_trad": uc_t,
                "up_char_simp": uc_s,
                "down_char_trad": dc_t,
                "down_char_simp": dc_s,
                "up_upos": up_upos,
                "down_upos": dn_upos,
                "up_label_trad": up_lbl_t,
                "up_label_simp": up_lbl_s,
                "down_label_trad": dn_lbl_t,
                "down_label_simp": dn_lbl_s,
                "upos_match": upos_match_val,
                "upos_match_level": u_level,  # type: ignore[typeddict-item]
                "upos_match_label_trad": u_match_t,  # type: ignore[typeddict-item]
                "upos_match_label_simp": u_match_s,  # type: ignore[typeddict-item]
                "repeat_conflict": rep_conf,
                "sem_match": bool(cell.get("sem_match", rel_tag in ("#", "="))),
                "up_tone": ut_code,
                "down_tone": dt_code,
                "up_tone_symbol": ut_sym,
                "down_tone_symbol": dt_sym,
                "tone_rel": tone_rel,
                "tone_match": bool(cell.get("tone_match", tone_match)),
                "relation_tag": rel_tag,
                "relation_label_trad": str(
                    cell.get("relation_label_trad") or RELATION_LABEL_TRAD_MAP.get(rel_tag, rel_tag)
                ),
                "relation_label_simp": str(
                    cell.get("relation_label_simp") or RELATION_LABEL_SIMP_MAP.get(rel_tag, t2s(rel_tag))
                ),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Main Orchestration Engine
# ---------------------------------------------------------------------------


class CentoEngine:
    """Async service orchestration engine for M7 SSE retrieval and dual-line evaluation."""

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        weights_path: Path | str | None = None,
        buckets_dir: Path | str | None = None,
        models_dir: Path | str | None = None,
        datasets_dir: Path | str | None = None,
        feedback_db_path: Path | str | None = None,
        profiler: Any | None = None,
        retriever: Any | None = None,
        reranker: Any | None = None,
        scorer: Any | None = None,
        allow_missing_reranker: bool = True,
        intra_op_num_threads: int | None = None,
        rerank_concurrency: int = DEFAULT_RERANK_CONCURRENCY,
        rerank_timeout_sec: float = DEFAULT_RERANK_TIMEOUT_SEC,
    ) -> None:
        base_data = Path(os.environ.get("CENTO_DATA_DIR") or DATA_DIR)
        base_cfg = Path(os.environ.get("CENTO_CONFIG_DIR") or CONFIG_DIR)

        self.db_path = Path(db_path) if db_path is not None else (base_data / "processed" / "corpus.sqlite")
        self.weights_path = Path(weights_path) if weights_path is not None else (base_cfg / "weights.json")
        self.buckets_dir = Path(buckets_dir) if buckets_dir is not None else (base_data / "processed" / "buckets")
        self.models_dir = Path(models_dir) if models_dir is not None else (base_data / "models")
        self.datasets_dir = Path(datasets_dir) if datasets_dir is not None else (base_data / "processed" / "datasets")
        resolved_fb_db = Path(
            feedback_db_path
            or os.environ.get("CENTO_FEEDBACK_DB")
            or (base_data / "feedback" / "feedback.sqlite")
        )
        self.feedback_store = FeedbackStore(resolved_fb_db)

        self.intra_op_threads: int = (
            int(intra_op_num_threads)
            if intra_op_num_threads and intra_op_num_threads > 0
            else default_intra_op_threads()
        )
        os.environ.setdefault("OMP_NUM_THREADS", str(self.intra_op_threads))

        self.rerank_concurrency: int = max(1, int(rerank_concurrency))
        self.rerank_timeout_sec: float = float(rerank_timeout_sec)
        self._rerank_sem = asyncio.Semaphore(self.rerank_concurrency)

        self.profile_cache = TrackedLRUCache(maxsize=PROFILE_CACHE_MAXSIZE)
        self.search_cache = TrackedLRUCache(maxsize=SEARCH_CACHE_MAXSIZE)

        self._started_at = time.monotonic()
        self.warmed_up: bool = False
        self.cancelled_streams: int = 0
        self.timeout_degradations: int = 0

        self._weights_mtime_ns: int = (
            self.weights_path.stat().st_mtime_ns if self.weights_path.is_file() else 0
        )
        self._weights_data = self._load_weights_file()

        self._profiler = profiler if profiler is not None else self._init_default_profiler()
        self._profiler_accepts_flip = self._check_param(self._profiler.profile_line, "flip_role")
        self._profiler_accepts_force_tone = self._check_param(self._profiler.profile_line, "force_tail_tone")

        self._retriever = retriever if retriever is not None else self._init_default_retriever()
        self._scorer = scorer if scorer is not None else self._init_default_scorer()

        self._reranker_unavailable_reason: str | None = None
        if reranker is not None:
            self._reranker = reranker
        else:
            self._reranker = self._init_default_reranker(allow_missing=allow_missing_reranker)

    @staticmethod
    def _check_param(fn: Any, param_name: str) -> bool:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        if param_name in sig.parameters:
            return True
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )

    def _load_weights_file(self) -> dict[str, Any]:
        if self.weights_path.is_file():
            data = json.loads(self.weights_path.read_text(encoding="utf-8"))
        else:
            data = {}
        tier_gammas = dict(TIER_GAMMAS)
        if isinstance(data.get("tier_gammas"), dict):
            for k, v in data["tier_gammas"].items():
                tier_gammas[str(k)] = float(v)
        else:
            for t in ("T0", "T1", "T2", "T3"):
                if f"gamma_{t}" in data:
                    tier_gammas[t] = float(data[f"gamma_{t}"])

        alpha = float(data.get("alpha", 0.45))
        w_t = float(data.get("w_t", 0.50))
        w_d = float(data.get("w_d", 1.00))
        w_b = float(data.get("w_b", 0.08))
        beta_topo = float(data.get("beta_topo", 0.08))

        sliders = data.get("sliders") or {
            "alpha": {"label": "義類嚴寬", "min": 0.0, "max": 1.0, "step": 0.01, "default": alpha},
            "w_t": {"label": "聲律約束", "min": 0.0, "max": 2.0, "step": 0.05, "default": w_t},
            "w_d": {"label": "疵病懲罰", "min": 0.0, "max": 2.0, "step": 0.05, "default": w_d},
        }
        merged = dict(data)
        merged.update(
            {
                "alpha": alpha,
                "w_t": w_t,
                "w_d": w_d,
                "w_b": w_b,
                "beta_topo": beta_topo,
                "tier_gammas": tier_gammas,
                "sliders": sliders,
            }
        )
        return merged

    def _refresh_weights_if_changed(self) -> None:
        if not self.weights_path.is_file():
            return
        mtime_ns = self.weights_path.stat().st_mtime_ns
        if mtime_ns != self._weights_mtime_ns:
            self._weights_mtime_ns = mtime_ns
            self._weights_data = self._load_weights_file()
            reload_fn = getattr(self._scorer, "reload_weights", None)
            if callable(reload_fn):
                reload_fn(self.weights_path)
            self.search_cache.clear()

    def get_weights_payload(self) -> dict[str, Any]:
        """Return full `weights.json` payload (re-reading if calibrated file changed on disk)."""
        self._refresh_weights_if_changed()
        return copy.deepcopy(self._weights_data)

    def _active_formula_weights(self) -> dict[str, Any]:
        self._refresh_weights_if_changed()
        w = self._weights_data
        return {
            "alpha": float(w["alpha"]),
            "w_t": float(w["w_t"]),
            "w_d": float(w["w_d"]),
            "w_b": float(w["w_b"]),
            "beta_topo": float(w["beta_topo"]),
            "tier_gammas": dict(w["tier_gammas"]),
        }

    def _init_default_profiler(self) -> Any:
        from cento.profile.profiler import LineProfiler
        from cento.profile.upos import ClassicalUposTagger, export_upos_int8_onnx

        onnx_path = self.models_dir / "upos_int8.onnx"
        meta_path = onnx_path.with_name("upos_meta.json")
        if not onnx_path.is_file() or not meta_path.is_file():
            export_upos_int8_onnx(onnx_output_path=onnx_path, meta_output_path=meta_path)

        lean_tagger = ClassicalUposTagger(
            onnx_path=onnx_path,
            meta_path=meta_path,
            intra_op_num_threads=self.intra_op_threads,
        )

        kwargs: dict[str, Any] = {"onnx_path": onnx_path, "upos_tagger": lean_tagger}
        if self._check_param(LineProfiler.__init__, "corpus_db_path") and self.db_path.is_file():
            kwargs["corpus_db_path"] = self.db_path
        if self._check_param(LineProfiler.__init__, "intra_op_num_threads"):
            kwargs["intra_op_num_threads"] = self.intra_op_threads
        return LineProfiler(**kwargs)

    def _init_default_retriever(self) -> Any:
        from cento.recall.retriever import TriChannelRetriever

        kwargs: dict[str, Any] = {}
        if self._check_param(TriChannelRetriever.__init__, "buckets_dir"):
            kwargs["buckets_dir"] = self.buckets_dir
        ccpoem_onnx = self.buckets_dir / "ccpoem_int8.onnx"
        if self._check_param(TriChannelRetriever.__init__, "ccpoem_onnx_path") and ccpoem_onnx.exists():
            kwargs["ccpoem_onnx_path"] = ccpoem_onnx
        duiyun_path = self.datasets_dir / "duiyun_tables.json"
        if self._check_param(TriChannelRetriever.__init__, "duiyun_path") and duiyun_path.exists():
            kwargs["duiyun_path"] = duiyun_path
        if self._check_param(TriChannelRetriever.__init__, "intra_op_num_threads"):
            kwargs["intra_op_num_threads"] = self.intra_op_threads
        if self._check_param(TriChannelRetriever.__init__, "scanner_workers"):
            kwargs["scanner_workers"] = 2
        return TriChannelRetriever(**kwargs)

    def _init_default_scorer(self) -> Any:
        from cento.scoring.scorer import CoupletScorer

        kwargs: dict[str, Any] = {}
        if self._check_param(CoupletScorer.__init__, "weights_path"):
            kwargs["weights_path"] = self.weights_path
        duiyun_path = self.datasets_dir / "duiyun_tables.json"
        if self._check_param(CoupletScorer.__init__, "duiyun_path") and duiyun_path.exists():
            kwargs["duiyun_path"] = duiyun_path
        return CoupletScorer(**kwargs)

    def _init_default_reranker(self, *, allow_missing: bool) -> Any | None:
        reranker_onnx = self.models_dir / "reranker_int8.onnx"
        if not reranker_onnx.is_file():
            if allow_missing:
                self._reranker_unavailable_reason = "reranker_model_missing"
                logger.warning(
                    "ONNX reranker model not found at %s; starting in deterministic rule-degraded mode.",
                    reranker_onnx,
                )
                return None
            raise FileNotFoundError(f"ONNX reranker model not found: {reranker_onnx}")

        from cento.rerank.infer import OnnxReranker

        kwargs: dict[str, Any] = {}
        if self._check_param(OnnxReranker.__init__, "model_path"):
            kwargs["model_path"] = reranker_onnx
        if self._check_param(OnnxReranker.__init__, "intra_op_num_threads"):
            kwargs["intra_op_num_threads"] = self.intra_op_threads
        return OnnxReranker(**kwargs)

    @property
    def degraded_mode(self) -> bool:
        return self._reranker is None

    def disable_reranker(self, reason: str = "reranker_disabled") -> None:
        """Explicitly disable neural reranker (used by degradation tests)."""
        self._reranker = None
        self._reranker_unavailable_reason = reason

    # ------------------------------------------------------------------
    # Profiling (with 50,000-entry LRUCache & Canonical Bucket Sync)
    # ------------------------------------------------------------------

    def _lookup_corpus_line(self, norm_text: str, raw_query: str = "") -> tuple[int, str] | None:
        """Lookup earliest contiguous `(line_id, db_norm_text)` via `idx_lines_norm_text`.

        Checks exact `raw_query` first (e.g. `烟波回想洞庭山` sent from search card), then `norm_text`,
        and finally bounded classical `s2t` glyph variants (`煙->烟`, `里->裏/裡`, `閒<->閑`, etc.).
        """
        raw_clean = raw_query.strip() if raw_query else ""
        if (not norm_text and not raw_clean) or not self.db_path.is_file():
            return None
        try:
            with borrow_connection(self.db_path) as conn:
                probes = (raw_clean, norm_text) if (raw_clean and raw_clean != norm_text) else (norm_text,)
                for probe in probes:
                    if not probe:
                        continue
                    row = conn.execute(
                        "SELECT line_id, norm_text FROM lines WHERE norm_text = ? ORDER BY line_id ASC LIMIT 1",
                        (probe,),
                    ).fetchone()
                    if row is not None:
                        return int(row[0]), str(row[1])

                variants = _expand_corpus_glyph_variants(norm_text) if norm_text else []
                if variants:
                    placeholders = ",".join("?" for _ in variants)
                    row = conn.execute(
                        f"SELECT line_id, norm_text FROM lines WHERE norm_text IN ({placeholders}) ORDER BY line_id ASC LIMIT 1",
                        tuple(variants),
                    ).fetchone()
                    if row is not None:
                        return int(row[0]), str(row[1])
        except sqlite3.Error as exc:
            logger.warning("SQLite canonical line_id lookup failed for %r: %s", norm_text or raw_clean, exc)
            return None
        return None

    def _lookup_corpus_line_id(self, norm_text: str, raw_query: str = "") -> int | None:
        """Lookup earliest contiguous `line_id` for `norm_text` / `raw_query` via `idx_lines_norm_text`."""
        found = self._lookup_corpus_line(norm_text, raw_query=raw_query)
        return found[0] if found is not None else None

    def _reconstruct_single_sq8_vec(self, bucket_name: str, line_id: int) -> np.ndarray | None:
        """Reconstruct 512d SQ8 vector from `bucket_name` in O(log N) (`<0.01ms`, zero C++/ONNX calls)."""
        scanners = getattr(self._retriever, "scanners", None)
        faiss_map = getattr(self._retriever, "faiss_indexes", None)
        if not isinstance(scanners, dict) or not isinstance(faiss_map, dict):
            return None
        sc = scanners.get(bucket_name)
        fi = faiss_map.get(bucket_name)
        if sc is None or fi is None or sc.size == 0 or fi.ntotal != sc.size:
            return None
        vmin = getattr(fi, "_vmin", None)
        vdiff = getattr(fi, "_vdiff", None)
        slices = getattr(fi, "_codes_slices", None)
        bounds = getattr(fi, "_shard_bounds", None)
        if vmin is None or vdiff is None or not slices or bounds is None:
            return None
        lid_col = sc.records["line_id"]
        b_pos = int(np.searchsorted(lid_col, np.int32(line_id)))
        if b_pos >= sc.size or int(lid_col[b_pos]) != line_id:
            return None
        sh = int(np.searchsorted(bounds, b_pos, side="right") - 1)
        code_u8 = slices[sh][b_pos - int(bounds[sh])].astype(np.float32)
        return (vmin + ((code_u8 + np.float32(0.5)) / np.float32(255.0)) * vdiff).astype(np.float32)

    def _sync_canonical_bucket_profile(self, prof_obj: Any, raw_query: str = "") -> Any:
        """Align online `LineProfile` features & canonical glyph with 32B bucket records for in-corpus lines.

        Eliminates both `s2t` variant glyph drift (`烟波回想洞庭山` vs `煙波回想洞庭山`, `個裏` vs `個里`)
        and subtle batch-vs-online UPOS edge flips so `/api/search` and `/api/explain` stay `<1e-4` identical.
        """
        scanners = getattr(self._retriever, "scanners", None)
        if not isinstance(scanners, dict) or not self.db_path.is_file():
            return prof_obj
        from cento.profile.profiler import LineProfile, compute_intra_topo

        if not isinstance(prof_obj, LineProfile):
            return prof_obj

        norm_text = prof_obj.norm_text
        L = prof_obj.length
        if L not in (5, 7) or not norm_text:
            return prof_obj

        found = self._lookup_corpus_line(norm_text, raw_query=raw_query)
        if found is None:
            return prof_obj
        lid, db_norm_text = found
        canonical_norm = db_norm_text if len(db_norm_text) == L else norm_text
        tail_tb = int(prof_obj.tone_bits[-1]) if prof_obj.tone_bits else 3
        pref_buckets = (f"{L}_P", f"{L}_Z") if (tail_tb & TONE_BIT_P) else (f"{L}_Z", f"{L}_P")

        from cento.profile.upos import CANONICAL_RHYTHMS, derive_poetic_spans_and_rhythm
        from cento.recall.buckets import unpack_record_profile

        for b_name in pref_buckets:
            sc = scanners.get(b_name)
            if sc is None or sc.size == 0:
                continue
            lid_col = sc.records["line_id"]
            pos = int(np.searchsorted(lid_col, np.int32(lid)))
            if pos >= sc.size or int(lid_col[pos]) != lid:
                continue
            unp = unpack_record_profile(sc.records[pos], length=L)
            unp_tbits = tuple(int(x) for x in unp["tone_bits"])
            t_bits = (
                (unp_tbits[:-1] + (int(prof_obj.tone_bits[-1]),))
                if getattr(prof_obj, "role_flipped", False) and prof_obj.tone_bits
                else unp_tbits
            )
            c_upos = tuple(int(x) for x in unp["coarse_upos"])
            s_masks = tuple(int(x) for x in unp["sem_masks"])
            f_mask = int(unp["func_mask"])
            has_neg = bool(unp["has_neg_polarity"])
            rhy_id = int(unp["rhythm_id"])
            topo_id = int(unp["intra_topo_id"])

            if (
                canonical_norm == prof_obj.norm_text
                and t_bits == prof_obj.tone_bits
                and c_upos == prof_obj.coarse_upos
                and s_masks == prof_obj.sem_masks
                and f_mask == prof_obj.func_mask
                and has_neg == prof_obj.has_neg_polarity
                and rhy_id == prof_obj.rhythm_id
                and topo_id == prof_obj.intra_topo_id
            ):
                return prof_obj

            # Re-profile `canonical_norm` natively when glyph changed (`煙波` -> `烟波`) so `words`, `segments`,
            # and `self_pair` come directly from `@corpus-profile`'s native profiler!
            base_prof = prof_obj
            if canonical_norm != prof_obj.norm_text and hasattr(self._profiler, "profile_line"):
                try:
                    if self._profiler_accepts_flip:
                        re_p = self._profiler.profile_line(
                            canonical_norm,
                            flip_role=bool(getattr(prof_obj, "role_flipped", False)),
                        )
                    else:
                        re_p = self._profiler.profile_line(canonical_norm)
                    if isinstance(re_p, LineProfile):
                        base_prof = dc_replace(
                            re_p,
                            query_raw=prof_obj.query_raw,
                            ambiguous_simp_notes=prof_obj.ambiguous_simp_notes,
                            inferred_role=prof_obj.inferred_role,
                            target_bucket=prof_obj.target_bucket,
                            can_flip_role=prof_obj.can_flip_role,
                            role_flipped=prof_obj.role_flipped,
                        )
                except Exception:
                    base_prof = prof_obj

            w_spans = base_prof.word_spans
            rhy_str = base_prof.rhythm_str
            if 0 <= rhy_id < len(CANONICAL_RHYTHMS):
                cand_rhy = CANONICAL_RHYTHMS[rhy_id]
                parts = [int(p) for p in cand_rhy.split("-")]
                if sum(parts) == L:
                    rhy_str = cand_rhy
                    cur = 0
                    sp_list: list[tuple[int, int]] = []
                    for step in parts:
                        sp_list.append((cur, cur + step))
                        cur += step
                    w_spans = tuple(sp_list)
            else:
                synth_fine = [COARSE_UPOS[min(11, max(0, u))] for u in c_upos]
                derived = derive_poetic_spans_and_rhythm(canonical_norm, synth_fine, c_upos)
                w_spans, rhy_str = derived[0], derived[1]

            topo_pat = (
                compute_intra_topo(canonical_norm)[0]
                if canonical_norm != base_prof.norm_text
                else base_prof.intra_topo_pattern
            )
            new_simp = t2s(canonical_norm) if canonical_norm != base_prof.norm_text else base_prof.text_simp

            new_chars = []
            for i, ch_p in enumerate(base_prof.chars):
                ch_trad = canonical_norm[i]
                ch_simp = t2s(ch_trad) if ch_trad != ch_p.char_trad else ch_p.char_simp
                tb_i = t_bits[i]
                t_code, t_sym = _tone_from_any(None, tb_i)
                u_id = min(11, max(0, c_upos[i]))
                sm = s_masks[i]
                sem_t, sem_s = _decode_sem_classes(sm)
                new_chars.append(
                    dc_replace(
                        ch_p,
                        char_trad=ch_trad,
                        char_simp=ch_simp,
                        tone=t_code,  # type: ignore[arg-type]
                        tone_bits=tb_i,
                        tone_symbol=t_sym,  # type: ignore[arg-type]
                        upos=COARSE_UPOS[u_id],
                        upos_id=u_id,
                        upos_label_trad=COARSE_UPOS_LABELS_TRAD[u_id],
                        upos_label_simp=COARSE_UPOS_LABELS_SIMP[u_id],
                        is_function=bool((f_mask >> i) & 1),
                        sem_mask=sm,
                        sem_classes=sem_t,
                        sem_classes_simp=sem_s,
                    )
                )

            replace_kwargs: dict[str, Any] = {
                "norm_text": canonical_norm,
                "text_simp": new_simp,
                "tone_bits": t_bits,
                "coarse_upos": c_upos,
                "sem_masks": s_masks,
                "func_mask": f_mask,
                "has_neg_polarity": has_neg,
                "rhythm_id": rhy_id,
                "rhythm_str": rhy_str,
                "word_spans": w_spans,
                "intra_topo_id": topo_id,
                "intra_topo_pattern": topo_pat,
                "chars": tuple(new_chars),
            }

            # Recompute `words`, `segments`, `self_pair` cleanly using `@corpus-profile` native builders
            lp_fields = getattr(LineProfile, "__dataclass_fields__", {})
            need_layer_recalc = (
                canonical_norm != base_prof.norm_text
                or c_upos != base_prof.coarse_upos
                or s_masks != base_prof.sem_masks
                or f_mask != base_prof.func_mask
                or w_spans != base_prof.word_spans
                or rhy_str != base_prof.rhythm_str
            )
            if need_layer_recalc and any(k in lp_fields for k in ("words", "segments", "self_pair", "self_pair_kind")):
                from cento.profile.profiler import build_word_profiles, detect_self_pair
                from cento.profile.upos import derive_poetic_segments

                if "segments" in lp_fields:
                    replace_kwargs["segments"] = derive_poetic_segments(L, w_spans, rhy_str, c_upos)
                if "words" in lp_fields:
                    replace_kwargs["words"] = build_word_profiles(canonical_norm, w_spans, c_upos, s_masks, f_mask)
                sp_code, sp_dict = detect_self_pair(canonical_norm, w_spans, c_upos, s_masks, f_mask)
                if "self_pair_kind" in lp_fields:
                    replace_kwargs["self_pair_kind"] = int(sp_code)
                if "self_pair" in lp_fields:
                    replace_kwargs["self_pair"] = sp_dict

            return dc_replace(base_prof, **replace_kwargs)
        return prof_obj

    def _profile_sync(self, clean_query: str, flip_role: bool = False) -> tuple[Any, ProfileEventDict]:
        cache_key = (clean_query, bool(flip_role))
        hit, cached = self.profile_cache.get(cache_key)
        if hit:
            prof_obj, base_dict = cached
            event_copy = dict(base_dict)
            event_copy["latency_ms"] = 0.05
            return prof_obj, event_copy

        t0 = time.perf_counter()
        if self._profiler_accepts_flip:
            prof_obj = self._profiler.profile_line(clean_query, flip_role=bool(flip_role))
        else:
            prof_obj = self._profiler.profile_line(clean_query)
            if flip_role and self._profiler_accepts_force_tone:
                opp = TONE_PING if getattr(prof_obj, "inferred_role", "up") == "up" else TONE_ZE
                prof_obj = self._profiler.profile_line(clean_query, force_tail_tone=opp)
        prof_obj = self._sync_canonical_bucket_profile(prof_obj, raw_query=clean_query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        event_dict = serialize_line_profile(
            prof_obj,
            query_raw=clean_query,
            flip_role=bool(flip_role),
            latency_ms=elapsed_ms,
        )
        self.profile_cache.put(cache_key, (prof_obj, event_dict))
        return prof_obj, dict(event_dict)

    # ------------------------------------------------------------------
    # Recall + SQLite Enrichment
    # ------------------------------------------------------------------

    def _recall_and_enrich_sync(
        self,
        q_prof: Any,
        feedback_spec: dict[str, Any] | None = None,
    ) -> tuple[RecallEventDict, list[_EnrichedCandidate], set[int], set[int]]:
        t0 = time.perf_counter()
        if feedback_spec is not None and self._check_param(self._retriever.retrieve, "feedback_spec"):
            batch = self._retriever.retrieve(q_prof, feedback_spec=feedback_spec)
        else:
            batch = self._retriever.retrieve(q_prof)
        raw_cands = list(getattr(batch, "candidates", []))
        cand_ids = [int(getattr(c, "line_id")) for c in raw_cands]

        meta_map = fetch_lines_meta(cand_ids, db_path=self.db_path) if self.db_path.is_file() else {}
        q_role = str(getattr(q_prof, "inferred_role", "up"))
        cand_role = "down" if q_role == "up" else "up"
        q_norm = str(getattr(q_prof, "norm_text", ""))
        excl_ids: set[int] = set(int(x) for x in (feedback_spec.get("exclude_line_ids") or ())) if feedback_spec else set()

        enriched: list[_EnrichedCandidate] = [
            _EnrichedCandidate(rc, meta_map.get(int(getattr(rc, "line_id"))), cand_role)
            for rc in raw_cands
            if int(getattr(rc, "line_id", -1)) not in excl_ids
        ]
        existing_by_lid: dict[int, _EnrichedCandidate] = {ec.line_id: ec for ec in enriched}

        # Channel O (Origin Couplet Direct Oracle): guarantee canonical same-couplet partner is never lost!
        origin_partner_lids: set[int] = set()
        origin_count = 0
        if q_norm and self.db_path.is_file():
            origin_rows = fetch_origin_couplet_partners(q_norm, db_path=self.db_path)
            req_tail_bit = TONE_BIT_P if cand_role == "down" else TONE_BIT_Z
            for orig in origin_rows:
                olid = int(orig["line_id"])
                if olid in existing_by_lid:
                    origin_partner_lids.add(olid)
                    ec_exist = existing_by_lid[olid]
                    if "O" not in ec_exist.channels:
                        ec_exist.channels.append("O")
                    origin_count += 1
                    continue
                if olid in excl_ids:
                    continue
                try:
                    o_prof, _ = self._profile_sync(str(orig["text_trad"]), False)
                except (ValidationError, ValueError, RuntimeError) as exc:
                    logger.warning("Channel O skipped unprofilable partner line_id=%d: %s", olid, exc)
                    continue
                o_tbits = getattr(o_prof, "tone_bits", ())
                tail_ok = bool(o_tbits and (int(o_tbits[-1]) & req_tail_bit) != 0)
                if not tail_ok:
                    # Skip non-antithetical quatrain/ancient-verse opening pairs with same-tone tails
                    # (e.g. `中巴之東巴東山`[平] / `江水開闢流其間`[平])
                    continue
                origin_partner_lids.add(olid)
                o_cos = 0.0
                if getattr(self._retriever, "ccpoem_encoder", None) is not None:
                    try:
                        if cand_role == "down":
                            c_opt = self._compute_pair_cosine_sync(q_prof, o_prof)
                        else:
                            c_opt = self._compute_pair_cosine_sync(o_prof, q_prof)
                        o_cos = float(c_opt) if c_opt is not None else 0.0
                    except (ValueError, RuntimeError) as exc:
                        logger.warning("Channel O pair cosine failed for line_id=%d: %s", olid, exc)
                        o_cos = 0.0
                ec_orig = _EnrichedCandidate(o_prof, orig, cand_role)
                ec_orig.line_id = olid
                ec_orig.poem_id = int(orig["poem_id"])
                ec_orig.ccpoem_cos = o_cos
                ec_orig.recall_score = 1.0
                ec_orig.channels = ["O"]
                origin_count += 1
                enriched.insert(0, ec_orig)
                existing_by_lid[olid] = ec_orig

        same_poem_ids = (
            find_same_poem_ids(
                q_norm,
                [ec.poem_id for ec in enriched],
                db_path=self.db_path,
            )
            if self.db_path.is_file()
            else set()
        )
        for ec in enriched:
            ec.is_origin_couplet = ec.line_id in origin_partner_lids
            ec.is_same_poem = (ec.poem_id in same_poem_ids) or ec.is_origin_couplet

        # Align `ccpoem_cos` symmetrically (`dot(SQ8_Z(up), SQ8_P(down))`) when query itself resides in corpus
        # so `search(up)->down`, `search(down)->up`, and cold-cache `explain(up, down)` share 100% identical inputs!
        if (
            enriched
            and q_norm
            and getattr(self._retriever, "ccpoem_encoder", None) is not None
            and isinstance(getattr(self._retriever, "faiss_indexes", None), dict)
        ):
            L_q = int(getattr(q_prof, "length", len(q_norm)))
            own_bucket = f"{L_q}_Z" if q_role == "up" else f"{L_q}_P"
            target_b = f"{L_q}_P" if q_role == "up" else f"{L_q}_Z"
            q_lid = self._lookup_corpus_line_id(q_norm)
            q_sq8 = self._reconstruct_single_sq8_vec(own_bucket, q_lid) if q_lid is not None else None
            fi_tgt = self._retriever.faiss_indexes.get(target_b)
            sc_tgt = self._retriever.scanners.get(target_b)
            if q_sq8 is not None and fi_tgt is not None and sc_tgt is not None and sc_tgt.size > 0:
                lid_col_tgt = sc_tgt.records["line_id"]
                cand_lids = np.array([ec.line_id for ec in enriched], dtype=np.int32)
                b_positions = np.searchsorted(lid_col_tgt, cand_lids)
                in_b = np.minimum(b_positions, sc_tgt.size - 1)
                valid_b = (b_positions < sc_tgt.size) & (lid_col_tgt[in_b] == cand_lids)
                if np.any(valid_b):
                    valid_indices = np.flatnonzero(valid_b)
                    sym_cos = fi_tgt.reconstruct_cosines(q_sq8, b_positions[valid_indices].tolist())
                    for idx_valid, c_val in zip(valid_indices.tolist(), sym_cos.tolist()):
                        enriched[idx_valid].ccpoem_cos = round(float(c_val), 6)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        preview_top10: list[RecallPreviewItemDict] = []
        for ec in enriched[:10]:
            preview_top10.append(
                {
                    "line_id": ec.line_id,
                    "poem_id": ec.poem_id,
                    "text_trad": ec.text_trad,
                    "text_simp": ec.text_simp,
                    "author": ec.author,
                    "author_simp": ec.author_simp,
                    "dynasty": ec.dynasty,
                    "title": ec.title,
                    "title_simp": ec.title_simp,
                    "recall_score": round(ec.recall_score, 4),
                    "channels": ec.channels,
                }
            )

        raw_ch_counts = getattr(batch, "channel_counts", None) or {}
        channel_counts = {
            "A": int(raw_ch_counts.get("A", 0)),
            "B": int(raw_ch_counts.get("B", 0)),
            "C": int(raw_ch_counts.get("C", 0)),
            "O": origin_count,
        }
        target_bucket = str(
            getattr(batch, "target_bucket", None)
            or getattr(q_prof, "target_bucket", "")
        )

        recall_event: RecallEventDict = {
            "count": len(enriched),
            "target_bucket": target_bucket,
            "channel_counts": channel_counts,
            "latency_ms": round(elapsed_ms, 2),
            "preview_top10": preview_top10,
        }
        return recall_event, enriched, same_poem_ids, origin_partner_lids

    # ------------------------------------------------------------------
    # Rerank + M6 Scoring (with Semaphore(2) & 1.5s Timeout Degradation)
    # ------------------------------------------------------------------

    def _run_rerank_pairs_sync(
        self,
        q_prof: Any,
        candidates: list[_EnrichedCandidate],
        cancel_flag: threading.Event,
    ) -> list[dict[str, float]] | None:
        if cancel_flag.is_set() or self._reranker is None or not candidates:
            return None
        has_cos = self._check_param(self._reranker.score_pairs, "ccpoem_cos")
        outputs: list[dict[str, float]] = []
        # Micro-batch (`chunk_size = 32`) keeps dual concurrent ORT activation buffers compact
        for start in range(0, len(candidates), _RERANK_MICRO_BATCH):
            if cancel_flag.is_set():
                return None
            sub_cands = candidates[start : start + _RERANK_MICRO_BATCH]
            if has_cos:
                sub_cos = [c.ccpoem_cos for c in sub_cands]
                outputs.extend(self._reranker.score_pairs(q_prof, sub_cands, ccpoem_cos=sub_cos))
            else:
                outputs.extend(self._reranker.score_pairs(q_prof, sub_cands))
        return outputs

    def _normalize_candidate_dict(
        self,
        raw_scored: dict[str, Any],
        ec: _EnrichedCandidate | None,
        q_prof: Any,
        same_poem_ids: set[int],
        weights: dict[str, Any],
    ) -> ScoredCandidateDict:
        q_role = str(getattr(q_prof, "inferred_role", "up"))
        q_trad = str(getattr(q_prof, "norm_text", ""))
        q_simp = str(getattr(q_prof, "text_simp", "") or t2s(q_trad))

        cand_role: Any = "down" if q_role == "up" else "up"
        c_trad = str(raw_scored.get("text_trad") or (ec.text_trad if ec else ""))
        c_simp = str(raw_scored.get("text_simp") or (ec.text_simp if ec else t2s(c_trad)))

        if q_role == "up":
            up_obj, down_obj = q_prof, (ec if ec is not None else q_prof)
            up_trad, up_simp = q_trad, q_simp
            down_trad, down_simp = c_trad, c_simp
        else:
            up_obj, down_obj = (ec if ec is not None else q_prof), q_prof
            up_trad, up_simp = c_trad, c_simp
            down_trad, down_simp = q_trad, q_simp

        line_id = int(raw_scored.get("line_id", ec.line_id if ec else -1))
        poem_id = int(raw_scored.get("poem_id", ec.poem_id if ec else -1))
        author = str(raw_scored.get("author") or (ec.author if ec else ""))
        title = str(raw_scored.get("title") or (ec.title if ec else ""))
        dynasty = str(raw_scored.get("dynasty") or (ec.dynasty if ec else ""))

        tier: Any = str(raw_scored.get("tier") or "T2")
        if tier not in ("T0", "T1", "T2", "T3"):
            tier = "T2"
        tier_gamma = float(raw_scored.get("tier_gamma", weights["tier_gammas"].get(tier, TIER_GAMMAS[tier])))

        s_syn = float(raw_scored.get("s_syn", 0.0))
        s_sem = float(raw_scored.get("s_sem", 0.0))
        intra_topo_valid = bool(
            raw_scored.get("intra_topo_valid", float(raw_scored.get("topo_bonus", 0.0)) > 0.0)
        )
        topo_bonus = float(
            raw_scored.get("topo_bonus", weights["beta_topo"] if intra_topo_valid else 0.0)
        )
        delta_sum = float(raw_scored.get("delta_sum", 0.0))
        bonus_anti = float(raw_scored.get("bonus_anti", 0.0))

        total_score = compute_composite_score(
            s_syn=s_syn,
            s_sem=s_sem,
            topo_bonus=topo_bonus,
            tier_gamma=tier_gamma,
            delta_sum=delta_sum,
            bonus_anti=bonus_anti,
            alpha=weights["alpha"],
            w_t=weights["w_t"],
            w_d=weights["w_d"],
            w_b=weights["w_b"],
        )

        styles = [str(s) for s in (raw_scored.get("styles") or [])]
        defects = [str(d) for d in (raw_scored.get("defects") or [])]
        is_same_poem = bool(raw_scored.get("is_same_poem", False)) or (poem_id in same_poem_ids)
        has_variant = bool(raw_scored.get("has_variant", ec.has_variant if ec else False))

        char_grid = _normalize_char_grid(raw_scored.get("char_grid"), up_obj, down_obj)
        origin_is_parallel = bool(
            raw_scored.get("origin_is_parallel", is_origin_couplet_parallel(styles, defects))
        )
        defect_details = (
            list(raw_scored["defect_details"])
            if isinstance(raw_scored.get("defect_details"), list)
            else _build_fallback_defect_details(defects, up_trad, down_trad)
        )
        tri_layer = (
            dict(raw_scored["tri_layer"])
            if isinstance(raw_scored.get("tri_layer"), dict)
            else _build_fallback_tri_layer(styles, defects, tier, char_grid)
        )

        return {
            "line_id": line_id,
            "poem_id": poem_id,
            "candidate_role": cand_role,
            "text_trad": c_trad,
            "text_simp": c_simp,
            "up_text_trad": up_trad,
            "up_text_simp": up_simp,
            "down_text_trad": down_trad,
            "down_text_simp": down_simp,
            "author": author,
            "author_simp": str(raw_scored.get("author_simp") or (ec.author_simp if ec else t2s(author))),
            "dynasty": dynasty,
            "title": title,
            "title_simp": str(raw_scored.get("title_simp") or (ec.title_simp if ec else t2s(title))),
            "s_syn": round(s_syn, 6),
            "s_sem": round(s_sem, 6),
            "topo_bonus": round(topo_bonus, 6),
            "intra_topo_valid": intra_topo_valid,
            "tier": tier,
            "tier_gamma": round(tier_gamma, 4),
            "delta_sum": round(delta_sum, 6),
            "bonus_anti": round(bonus_anti, 6),
            "total_score": round(total_score, 6),
            "styles": styles,
            "styles_trad": to_trad_tags(styles),
            "defects": defects,
            "defects_trad": to_trad_tags(defects),
            "defect_details": defect_details,  # type: ignore[typeddict-item]
            "tri_layer": tri_layer,  # type: ignore[typeddict-item]
            "is_same_poem": is_same_poem,
            "origin_is_parallel": origin_is_parallel,
            "has_variant": has_variant,
            "char_grid": char_grid,
        }

    def _score_candidates_sync(
        self,
        q_prof: Any,
        candidates: list[_EnrichedCandidate],
        rerank_outputs: list[dict[str, float]] | None,
        same_poem_ids: set[int],
        weights: dict[str, Any],
        cancel_flag: threading.Event,
        *,
        origin_partner_lids: set[int] | None = None,
        positive_fb_lids: set[int] | None = None,
        strict_topo: bool = False,
        strict_no_repeat: bool = False,
    ) -> tuple[list[ScoredCandidateDict], list[ScoredCandidateDict]]:
        if cancel_flag.is_set() or not candidates:
            return [], []

        sc_kwargs: dict[str, Any] = {"rerank_outputs": rerank_outputs}
        if self._check_param(self._scorer.score_candidates, "weights_override"):
            sc_kwargs["weights_override"] = weights
        if self._check_param(self._scorer.score_candidates, "top_k"):
            sc_kwargs["top_k"] = 0
        raw_list = self._scorer.score_candidates(q_prof, candidates, **sc_kwargs)

        orig_set = origin_partner_lids or set()
        pos_set = positive_fb_lids or set()
        q_topo = int(getattr(q_prof, "intra_topo_id", 0))

        by_lid: dict[int, _EnrichedCandidate] = {c.line_id: c for c in candidates}
        normalized: list[ScoredCandidateDict] = []
        origin_scored: list[ScoredCandidateDict] = []

        for idx, item in enumerate(raw_list):
            lid = int(item.get("line_id", candidates[idx].line_id if idx < len(candidates) else -1))
            ec = by_lid.get(lid) or (candidates[idx] if idx < len(candidates) else None)
            if (
                isinstance(item, dict)
                and "char_grid" in item
                and "styles_trad" in item
                and "up_text_trad" in item
                and isinstance(item["char_grid"], list)
                and (not item["char_grid"] or "up_label_trad" in item["char_grid"][0])
            ):
                pid = int(item.get("poem_id", ec.poem_id if ec else -1))
                item["poem_id"] = pid
                item["is_same_poem"] = bool(item.get("is_same_poem", False)) or (pid in same_poem_ids)
                if ec is not None:
                    if not item.get("author"):
                        item["author"] = ec.author
                        item["author_simp"] = ec.author_simp
                    if not item.get("title"):
                        item["title"] = ec.title
                        item["title_simp"] = ec.title_simp
                    if not item.get("dynasty"):
                        item["dynasty"] = ec.dynasty
                    item["has_variant"] = bool(item.get("has_variant", False) or ec.has_variant)
                cand_dict: ScoredCandidateDict = item  # type: ignore[assignment]
            else:
                cand_dict = self._normalize_candidate_dict(item, ec, q_prof, same_poem_ids, weights)

            is_orig = lid in orig_set
            cand_dict["is_origin_couplet"] = is_orig
            if "origin_is_parallel" not in cand_dict:
                cand_dict["origin_is_parallel"] = is_origin_couplet_parallel(
                    cand_dict.get("styles", ()), cand_dict.get("defects", ())
                )
            cand_dict["feedback_verdict"] = "up" if lid in pos_set else None
            if is_orig:
                origin_scored.append(cand_dict)

            if strict_topo and q_topo != 0 and not is_orig and DEFECT_TOPO_MISMATCH in cand_dict.get("defects", ()):
                continue
            if strict_no_repeat and not is_orig and any(
                d in cand_dict.get("defects", ())
                for d in (DEFECT_SAME_POS_REPEAT, DEFECT_CROSS_POS_REPEAT, DEFECT_PARTIAL_YIZHONG)
            ):
                continue

            normalized.append(cand_dict)

        # User-endorsed positive benchmarks get gentle priority boost while Full Hezhang always sinks
        normalized.sort(
            key=lambda c: (
                1 if DEFECT_FULL_HEZHANG in c.get("defects", ()) else 0,
                -(float(c["total_score"]) + (0.06 if c.get("feedback_verdict") == "up" else 0.0)),
                c["line_id"],
            )
        )
        return normalized[:RERANK_TOP_K], origin_scored

    async def stream_search(
        self,
        raw_query: str,
        *,
        flip_role: bool = False,
        strict_topo: bool = False,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Validate input and stream `profile` -> `recall` -> `rerank` SSE events."""
        clean_query = validate_poem_line(raw_query, field_name="query")
        weights = self._active_formula_weights()
        weights_sig = (
            weights["alpha"],
            weights["w_t"],
            weights["w_d"],
            weights["w_b"],
            weights["beta_topo"],
        )

        # Check whether query has active user feedback before deciding cache eligibility
        q_prof_preview, profile_event = await asyncio.to_thread(
            self._profile_sync,
            clean_query,
            bool(flip_role),
        )
        q_norm = str(profile_event["norm_text"])
        q_role = str(profile_event["inferred_role"])
        fb_events = await asyncio.to_thread(
            self.feedback_store.list_query_feedback,
            q_norm,
            q_role,
        )
        fb_spec, fb_summary = compile_feedback_spec(
            fb_events,
            q_prof_preview,
            force_strict_topo=bool(strict_topo),
        )

        eff_strict_topo = bool(fb_summary.get("strict_topo", False))
        use_shared_cache = not bool(fb_summary["active"])
        search_key = (clean_query, bool(flip_role), eff_strict_topo, weights_sig)

        if use_shared_cache:
            hit, cached_blob = self.search_cache.get(search_key)
            if hit and not self.degraded_mode:
                p_ev, r_ev, rr_ev = json.loads(zlib.decompress(cached_blob).decode("utf-8"))
                p_ev["latency_ms"] = 0.05
                r_ev["latency_ms"] = 0.05
                rr_ev["latency_ms"] = 0.10
                rr_ev["feedback_summary"] = fb_summary
                yield ("profile", p_ev)
                yield ("recall", r_ev)
                yield ("rerank", rr_ev)
                return

        cancel_flag = threading.Event()
        q_prof: Any = q_prof_preview
        enriched: list[_EnrichedCandidate] | None = None
        rerank_outputs: list[dict[str, float]] | None = None

        try:
            # Stage 1: Profile (<15ms)
            yield ("profile", profile_event)

            # Stage 2: 4-Bucket Tri-Channel + Channel O Origin Oracle Recall (<30ms)
            (
                recall_event,
                enriched,
                same_poem_ids,
                origin_partner_lids,
            ) = await asyncio.to_thread(
                self._recall_and_enrich_sync,
                q_prof,
                fb_spec,
            )
            yield ("recall", recall_event)

            # Stage 3: Cross-Encoder Rerank + M6 Poetic Scoring (<200ms)
            t_rerank = time.perf_counter()
            degraded = False
            degrade_reason: str | None = None
            acquired = False
            all_to_rerank = list(enriched or [])

            if self._reranker is None:
                degraded = True
                degrade_reason = self._reranker_unavailable_reason or "reranker_unavailable"
            elif all_to_rerank:
                try:
                    await asyncio.wait_for(
                        self._rerank_sem.acquire(),
                        timeout=self.rerank_timeout_sec,
                    )
                    acquired = True
                except TimeoutError:
                    degraded = True
                    degrade_reason = "semaphore_timeout"
                    self.timeout_degradations += 1
                    logger.warning(
                        "Rerank semaphore acquisition exceeded %.2fs for query %r; falling back to M6 rule scoring.",
                        self.rerank_timeout_sec,
                        clean_query,
                    )

            try:
                if not degraded and self._reranker is not None and all_to_rerank:
                    rerank_outputs = await asyncio.to_thread(
                        self._run_rerank_pairs_sync,
                        q_prof,
                        all_to_rerank,
                        cancel_flag,
                    )
                else:
                    rerank_outputs = None
            finally:
                if acquired:
                    self._rerank_sem.release()

            pos_fb_set = set(int(x) for x in (fb_summary.get("positive_line_ids") or ()))
            scored_top100, origin_scored = await asyncio.to_thread(
                self._score_candidates_sync,
                q_prof,
                enriched or [],
                rerank_outputs,
                same_poem_ids,
                weights,
                cancel_flag,
                origin_partner_lids=origin_partner_lids,
                positive_fb_lids=pos_fb_set,
                strict_topo=eff_strict_topo,
                strict_no_repeat=bool(fb_summary.get("strict_no_repeat", False)),
            )

            # Filter out non-parallel quatrain/ancient-verse opening pairs (e.g. `江水開闢流其間`, score 0.087)
            # and late-anthology non-parallel cento citations (score < 0.35 when a real couplet exists)
            origin_scored.sort(key=lambda c: (-float(c["total_score"]), int(c["poem_id"])))
            origin_scored = [c for c in origin_scored if float(c["total_score"]) >= 0.25]
            if len(origin_scored) > 1 and float(origin_scored[0]["total_score"]) >= 0.50:
                origin_scored = [c for c in origin_scored if float(c["total_score"]) >= 0.35]

            q_topo_id = int(profile_event.get("intra_topo_id", 0))
            topo_summary = None
            if q_topo_id > 0:
                cnt_fn = getattr(self._retriever, "count_exact_topology_in_bucket", None)
                exact_bucket_cnt = (
                    int(cnt_fn(recall_event["target_bucket"], q_topo_id))
                    if callable(cnt_fn)
                    else sum(1 for c in scored_top100 if c.get("intra_topo_valid"))
                )
                qual_cnt = sum(
                    1
                    for c in scored_top100
                    if c.get("intra_topo_valid") and not c.get("defects") and not c.get("is_same_poem")
                )
                if exact_bucket_cnt <= 5:
                    note_t = f"此句含特殊複字回環句格，全唐宋詩對偶庫中嚴格同格且無疵者僅覓得 {qual_cnt} 副（同格共 {exact_bucket_cnt} 句）；其餘未應重字之句已作降階標示。"
                    note_s = f"此句含特殊复字回环句格，全唐宋诗对偶库中严格同格且无疵者仅觅得 {qual_cnt} 副（同格共 {exact_bucket_cnt} 句）；其余未应重字之句已作降阶标示。"
                else:
                    note_t = f"此句含句內複字格，對偶庫中共有 {exact_bucket_cnt} 句同格詩句，當前前百名內無疵同格佳對 {qual_cnt} 副。"
                    note_s = f"此句含句内复字格，对偶库中共有 {exact_bucket_cnt} 句同格诗句，当前前百名内无疵同格佳对 {qual_cnt} 副。"
                topo_summary = {
                    "has_query_topo": True,
                    "intra_topo_id": q_topo_id,
                    "exact_bucket_count": exact_bucket_cnt,
                    "qualified_count": qual_cnt,
                    "strict_topo_active": bool(fb_summary.get("strict_topo", False)),
                    "note_trad": note_t,
                    "note_simp": note_s,
                }

            rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

            rerank_event: RerankEventDict = {
                "degraded": degraded,
                "degrade_reason": degrade_reason,
                "latency_ms": round(rerank_ms, 2),
                "weights": weights,
                "candidates": scored_top100,
                "origin_couplets": origin_scored,
                "topo_summary": topo_summary,
                "feedback_summary": fb_summary,
            }

            if not degraded and use_shared_cache:
                compact_bytes = zlib.compress(
                    json.dumps(
                        (profile_event, recall_event, rerank_event),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode("utf-8"),
                    level=1,
                )
                self.search_cache.put(search_key, compact_bytes)

            yield ("rerank", rerank_event)

        except (asyncio.CancelledError, GeneratorExit):
            cancel_flag.set()
            self.cancelled_streams += 1
            logger.debug("SSE search stream cancelled by client for query %r", clean_query)
            raise
        finally:
            cancel_flag.set()
            q_prof = None
            enriched = None
            rerank_outputs = None

    # ------------------------------------------------------------------
    # Dual-Line Free Couplet Evaluator (`GET /api/explain?up=...&down=...`)
    # ------------------------------------------------------------------

    @staticmethod
    def _check_tail_tones(up_prof: Any, down_prof: Any) -> tuple[bool, str | None]:
        """Verify classical `上仄下平` tail constraint and produce diagnostic critique."""
        up_bits_seq = getattr(up_prof, "tone_bits", ())
        dn_bits_seq = getattr(down_prof, "tone_bits", ())
        up_tail_bits = int(up_bits_seq[-1]) if up_bits_seq else TONE_TO_BITS.get(
            getattr(up_prof.chars[-1], "tone", "A") if getattr(up_prof, "chars", None) else "A",
            3,
        )
        dn_tail_bits = int(dn_bits_seq[-1]) if dn_bits_seq else TONE_TO_BITS.get(
            getattr(down_prof.chars[-1], "tone", "A") if getattr(down_prof, "chars", None) else "A",
            3,
        )

        up_can_ze = bool(up_tail_bits & TONE_BIT_Z)
        dn_can_ping = bool(dn_tail_bits & TONE_BIT_P)
        if up_can_ze and dn_can_ping:
            return True, None

        if not up_can_ze and not dn_can_ping:
            return False, "失对/同平仄尾（上平下仄反置，宜互換上下聯）"
        return False, "失对/同平仄尾"

    def _compute_pair_cosine_sync(self, up_prof: Any, down_prof: Any) -> float | None:
        if getattr(self._retriever, "ccpoem_encoder", True) is None:
            return None
        u_txt = str(getattr(up_prof, "norm_text", "") or getattr(up_prof, "text_trad", ""))
        d_txt = str(getattr(down_prof, "norm_text", "") or getattr(down_prof, "text_trad", ""))
        L = len(u_txt)
        if L in (5, 7) and len(d_txt) == L and isinstance(getattr(self._retriever, "faiss_indexes", None), dict):
            u_lid = self._lookup_corpus_line_id(u_txt)
            d_lid = self._lookup_corpus_line_id(d_txt)
            u_sq8 = self._reconstruct_single_sq8_vec(f"{L}_Z", u_lid) if u_lid is not None else None
            d_sq8 = self._reconstruct_single_sq8_vec(f"{L}_P", d_lid) if d_lid is not None else None
            enc_fn = getattr(self._retriever, "encode_ccpoem", None)
            if u_sq8 is not None and d_sq8 is not None:
                return round(float(np.clip(np.dot(u_sq8, d_sq8), -1.0, 1.0)), 6)
            if d_sq8 is not None and callable(enc_fn):
                u_vec = enc_fn(u_txt)
                if u_vec is not None:
                    return round(float(np.clip(np.dot(np.asarray(u_vec, dtype=np.float32).reshape(-1), d_sq8), -1.0, 1.0)), 6)
            if u_sq8 is not None and callable(enc_fn):
                d_vec = enc_fn(d_txt)
                if d_vec is not None:
                    return round(float(np.clip(np.dot(u_sq8, np.asarray(d_vec, dtype=np.float32).reshape(-1)), -1.0, 1.0)), 6)
        fn = getattr(self._retriever, "compute_pair_cosine", None)
        if callable(fn):
            return float(fn(up_prof, down_prof))
        return None

    async def explain_couplet(self, raw_up: Any, raw_down: Any) -> ExplainResponseDict:
        """Evaluate an arbitrary upper/lower couplet pair with full diagnostic critique."""
        t0 = time.perf_counter()
        up_clean, down_clean = validate_couplet_pair(raw_up, raw_down)
        weights = self._active_formula_weights()

        (up_prof, up_event), (down_prof, down_event) = await asyncio.gather(
            asyncio.to_thread(self._profile_sync, up_clean, False),
            asyncio.to_thread(self._profile_sync, down_clean, False),
        )

        ccpoem_cos = await asyncio.to_thread(self._compute_pair_cosine_sync, up_prof, down_prof)
        rerank_cos = float(ccpoem_cos) if ccpoem_cos is not None else 0.0

        pre_tail_valid, _ = self._check_tail_tones(up_prof, down_prof)
        pre_swapped_valid, _ = self._check_tail_tones(down_prof, up_prof) if not pre_tail_valid else (False, None)
        pre_roles_reversed = bool(not pre_tail_valid and pre_swapped_valid)
        # Enforce AGENTS.md Rule 3: OnnxReranker strictly expects `[CLS] upper_ze [SEP] lower_ping [SEP]`
        rr_slot1_prof = down_prof if pre_roles_reversed else up_prof
        rr_slot2_prof = up_prof if pre_roles_reversed else down_prof
        rr_slot2_event = up_event if pre_roles_reversed else down_event

        degraded = False
        degrade_reason: str | None = None
        rerank_out: dict[str, float] | None = None
        acquired = False

        if self._reranker is None:
            degraded = True
            degrade_reason = self._reranker_unavailable_reason or "reranker_unavailable"
        else:
            try:
                await asyncio.wait_for(
                    self._rerank_sem.acquire(),
                    timeout=self.rerank_timeout_sec,
                )
                acquired = True
            except TimeoutError:
                degraded = True
                degrade_reason = "semaphore_timeout"
                self.timeout_degradations += 1

        try:
            if not degraded and self._reranker is not None:
                if hasattr(self._reranker, "score_couplet"):
                    rerank_out = await asyncio.to_thread(
                        self._reranker.score_couplet,
                        rr_slot1_prof,
                        rr_slot2_prof,
                        rerank_cos,
                    )
                else:
                    cand_view = _EnrichedCandidate(
                        rr_slot2_prof, {"text_trad": rr_slot2_event["norm_text"]}, "down"
                    )
                    outs = await asyncio.to_thread(
                        self._reranker.score_pairs,
                        rr_slot1_prof,
                        [cand_view],
                    )
                    rerank_out = outs[0] if outs else None
        finally:
            if acquired:
                self._rerank_sem.release()

        def _run_explain() -> dict[str, Any]:
            kwargs: dict[str, Any] = {}
            if self._check_param(self._scorer.explain_pair, "rerank_out"):
                kwargs["rerank_out"] = rerank_out
            if self._check_param(self._scorer.explain_pair, "ccpoem_cos"):
                kwargs["ccpoem_cos"] = ccpoem_cos
            if self._check_param(self._scorer.explain_pair, "weights_override"):
                kwargs["weights_override"] = weights
            return dict(self._scorer.explain_pair(up_prof, down_prof, **kwargs))

        raw_exp = await asyncio.to_thread(_run_explain)

        tail_valid_calc, tail_diag_calc = self._check_tail_tones(up_prof, down_prof)
        tail_tone_valid = bool(raw_exp.get("tail_tone_valid", tail_valid_calc)) and tail_valid_calc
        swapped_valid, _ = self._check_tail_tones(down_prof, up_prof) if not tail_tone_valid else (False, None)
        roles_reversed = bool(not tail_tone_valid and swapped_valid)
        tail_diagnostic = raw_exp.get("tail_diagnostic") or tail_diag_calc
        if roles_reversed and (not tail_diagnostic or not any(k in str(tail_diagnostic) for k in ("颠倒", "顛倒", "反置", "互換", "互换"))):
            tail_diagnostic = "失对/同平仄尾（上下颠倒）：上联末字为平、下联末字为仄，宜互换上下联"

        diagnostics: list[str] = [str(d) for d in (raw_exp.get("diagnostics") or [])]
        if not tail_tone_valid:
            if not any("失对/同平仄尾" in d for d in diagnostics):
                diagnostics.insert(0, "失对/同平仄尾")
            if tail_diagnostic and tail_diagnostic not in diagnostics:
                diagnostics.append(str(tail_diagnostic))

        up_trad = up_event["norm_text"]
        up_simp = up_event["text_simp"]
        dn_trad = down_event["norm_text"]
        dn_simp = down_event["text_simp"]

        tier: Any = str(raw_exp.get("tier") or "T3")
        if tier not in ("T0", "T1", "T2", "T3"):
            tier = "T3"
        tier_gamma = float(raw_exp.get("tier_gamma", weights["tier_gammas"].get(tier, TIER_GAMMAS[tier])))

        s_syn = float(raw_exp.get("s_syn", 0.0))
        s_sem = float(raw_exp.get("s_sem", 0.0))
        intra_topo_valid = bool(
            raw_exp.get("intra_topo_valid", float(raw_exp.get("topo_bonus", 0.0)) > 0.0)
        )
        topo_bonus = float(
            raw_exp.get("topo_bonus", weights["beta_topo"] if intra_topo_valid else 0.0)
        )
        delta_sum = float(raw_exp.get("delta_sum", 0.0))
        bonus_anti = float(raw_exp.get("bonus_anti", 0.0))

        s_struct = (1.0 - weights["alpha"]) * s_syn + weights["alpha"] * s_sem + topo_bonus
        tone_factor = tier_gamma ** weights["w_t"]
        defect_factor = max(0.05, 1.0 - weights["w_d"] * delta_sum)
        anti_term = weights["w_b"] * bonus_anti
        total_score = compute_composite_score(
            s_syn=s_syn,
            s_sem=s_sem,
            topo_bonus=topo_bonus,
            tier_gamma=tier_gamma,
            delta_sum=delta_sum,
            bonus_anti=bonus_anti,
            alpha=weights["alpha"],
            w_t=weights["w_t"],
            w_d=weights["w_d"],
            w_b=weights["w_b"],
        )

        styles = [str(s) for s in (raw_exp.get("styles") or [])]
        defects = [str(d) for d in (raw_exp.get("defects") or [])]
        char_grid = _normalize_char_grid(raw_exp.get("char_grid"), up_prof, down_prof)
        origin_is_parallel = bool(
            raw_exp.get("origin_is_parallel", is_origin_couplet_parallel(styles, defects))
        )
        defect_details = (
            list(raw_exp["defect_details"])
            if isinstance(raw_exp.get("defect_details"), list)
            else _build_fallback_defect_details(defects, up_trad, dn_trad)
        )
        tri_layer = (
            dict(raw_exp["tri_layer"])
            if isinstance(raw_exp.get("tri_layer"), dict)
            else _build_fallback_tri_layer(styles, defects, tier, char_grid)
        )

        raw_breakdown = raw_exp.get("score_breakdown")
        score_breakdown = (
            {str(k): round(float(v), 6) for k, v in raw_breakdown.items()}
            if isinstance(raw_breakdown, dict)
            else {
                "s_syn": round(s_syn, 6),
                "s_sem": round(s_sem, 6),
                "topo_bonus": round(topo_bonus, 6),
                "s_struct": round(s_struct, 6),
                "tone_factor": round(tone_factor, 6),
                "defect_factor": round(defect_factor, 6),
                "anti_term": round(anti_term, 6),
                "total_score": round(total_score, 6),
            }
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "line_id": -1,
            "poem_id": -1,
            "candidate_role": "pair",
            "text_trad": f"{up_trad}／{dn_trad}",
            "text_simp": f"{up_simp}／{dn_simp}",
            "up_text_trad": up_trad,
            "up_text_simp": up_simp,
            "down_text_trad": dn_trad,
            "down_text_simp": dn_simp,
            "author": "",
            "author_simp": "",
            "dynasty": "",
            "title": "",
            "title_simp": "",
            "s_syn": round(s_syn, 6),
            "s_sem": round(s_sem, 6),
            "topo_bonus": round(topo_bonus, 6),
            "intra_topo_valid": intra_topo_valid,
            "tier": tier,
            "tier_gamma": round(tier_gamma, 4),
            "delta_sum": round(delta_sum, 6),
            "bonus_anti": round(bonus_anti, 6),
            "total_score": round(total_score, 6),
            "styles": styles,
            "styles_trad": to_trad_tags(styles),
            "defects": defects,
            "defects_trad": to_trad_tags(defects),
            "defect_details": defect_details,  # type: ignore[typeddict-item]
            "tri_layer": tri_layer,  # type: ignore[typeddict-item]
            "is_same_poem": False,
            "origin_is_parallel": origin_is_parallel,
            "has_variant": False,
            "char_grid": char_grid,
            "degraded": degraded,
            "degrade_reason": degrade_reason,
            "latency_ms": round(elapsed_ms, 2),
            "weights": weights,
            "up_profile": up_event,
            "down_profile": down_event,
            "tail_tone_valid": tail_tone_valid,
            "roles_reversed": roles_reversed,
            "tail_diagnostic": str(tail_diagnostic) if tail_diagnostic else None,
            "diagnostics": diagnostics,
            "score_breakdown": score_breakdown,
        }

    # ------------------------------------------------------------------
    # Warmup & Health/Stats Introspection
    # ------------------------------------------------------------------

    def get_bucket_counts(self) -> dict[str, int]:
        """Inspect loaded 4-bucket line counts from `TriChannelRetriever` or `.npy` files."""
        counts: dict[str, int] = {b: 0 for b in BUCKETS}
        if hasattr(self._retriever, "bucket_counts"):
            bc = getattr(self._retriever, "bucket_counts")
            raw = bc() if callable(bc) else bc
            if isinstance(raw, dict):
                for b in BUCKETS:
                    counts[b] = int(raw.get(b, 0))
                return counts

        if hasattr(self._retriever, "buckets") and isinstance(self._retriever.buckets, dict):
            for b in BUCKETS:
                b_obj = self._retriever.buckets.get(b)
                if b_obj is not None:
                    if hasattr(b_obj, "__len__"):
                        counts[b] = len(b_obj)
                    elif hasattr(b_obj, "line_ids"):
                        counts[b] = len(b_obj.line_ids)
            if any(counts.values()):
                return counts

        for b in BUCKETS:
            for candidate_file in (
                self.buckets_dir / f"bucket_{b}_line_ids.npy",
                self.buckets_dir / f"{b}_line_ids.npy",
                self.buckets_dir / f"bucket_{b}.npy",
                self.buckets_dir / f"{b}.npy",
            ):
                if candidate_file.is_file():
                    arr = np.load(candidate_file, mmap_mode="r")
                    counts[b] = int(arr.shape[0])
                    break
        return counts

    async def warmup(self) -> None:
        """Warm up SQLite mmap, ONNX sessions, NumPy buckets, and FAISS indexes (<15s)."""
        if self.warmed_up:
            return
        t0 = time.perf_counter()
        if self.db_path.is_file():
            await asyncio.to_thread(get_connection, self.db_path)
            await asyncio.to_thread(fetch_corpus_counts, self.db_path)

        for sample_query in ("山光悅鳥性", "天馬來出月支窟"):
            async for _event_name, _payload in self.stream_search(sample_query):
                pass

        # Reset warmup cache hits/misses and collect transient init buffers
        self.profile_cache.clear()
        self.search_cache.clear()
        gc.collect()
        self.warmed_up = True
        logger.info(
            "CentoEngine warmed up in %.2fs (RSS=%.1f MB, threads=%d, degraded=%s)",
            time.perf_counter() - t0,
            get_process_rss_mb(),
            self.intra_op_threads,
            self.degraded_mode,
        )

    def close(self) -> None:
        """Release retriever thread pools and read-only SQLite connections."""
        close_fn = getattr(self._retriever, "close", None)
        if callable(close_fn):
            close_fn()

    def record_feedback_sync(
        self,
        *,
        raw_query: Any,
        flip_role: bool = False,
        candidate_line_id: Any,
        candidate_trad: Any | None = None,
        verdict: Any,
        reason: Any | None = None,
        note: Any = "",
    ) -> dict[str, Any]:
        """Validate, enrich candidate linguistic features, and persist feedback judgment."""
        clean_q = validate_poem_line(raw_query, field_name="query")
        q_prof, q_ev = self._profile_sync(clean_q, bool(flip_role))
        q_norm = str(q_ev["norm_text"])
        q_role = str(q_ev["inferred_role"])

        if not isinstance(candidate_line_id, int) or isinstance(candidate_line_id, bool) or candidate_line_id < 0:
            raise ValidationError(
                "invalid_line_id",
                f"candidate_line_id 必須為非負整數，當前為 {candidate_line_id!r}",
                detail={"field": "candidate_line_id"},
            )

        if not isinstance(verdict, str) or not verdict.strip():
            raise ValidationError(
                "invalid_verdict",
                f"verdict 必須為 'up'、'down' 或 'clear'，當前為 {verdict!r}",
                detail={"field": "verdict"},
            )
        verdict_str = verdict.strip()
        if verdict_str == "clear":
            res = self.feedback_store.record_feedback(
                query_trad=q_norm,
                query_role=q_role,
                candidate_line_id=candidate_line_id,
                candidate_trad=q_norm,
                verdict="clear",
            )
            items = self.feedback_store.list_query_feedback(q_norm, q_role)
            _, summary = compile_feedback_spec(items, q_prof)
            res["feedback_summary"] = summary
            return res

        if candidate_trad is not None and not isinstance(candidate_trad, str):
            raise ValidationError(
                "invalid_type",
                "candidate_trad 必須為字符串",
                detail={"field": "candidate_trad"},
            )
        if reason is not None and not isinstance(reason, str):
            raise ValidationError(
                "invalid_reason",
                "reason 必須為字符串",
                detail={"field": "reason"},
            )
        if note is not None and not isinstance(note, str):
            raise ValidationError(
                "invalid_type",
                "note 必須為字符串",
                detail={"field": "note"},
            )

        cand_txt = (candidate_trad or "").strip()
        if not cand_txt and self.db_path.is_file():
            meta = fetch_line_meta(candidate_line_id, db_path=self.db_path)
            if meta:
                cand_txt = str(meta["text_trad"])
        if not cand_txt:
            raise ValidationError(
                "missing_candidate_text",
                "未提供 candidate_trad 且在詩庫中未查到對應 candidate_line_id",
                detail={"candidate_line_id": candidate_line_id},
            )

        cand_txt = validate_poem_line(cand_txt, field_name="candidate_trad")
        if len(cand_txt) != len(q_norm):
            raise ValidationError(
                "length_mismatch",
                "候選句字數必須與查詢句一致",
                detail={"query_length": len(q_norm), "candidate_length": len(cand_txt)},
            )

        c_prof, c_ev = self._profile_sync(cand_txt, False)
        c_norm = str(c_ev["norm_text"])
        c_upos = [int(x) for x in getattr(c_prof, "coarse_upos", ())]
        c_sems = [int(x) for x in getattr(c_prof, "sem_masks", ())]

        res = self.feedback_store.record_feedback(
            query_trad=q_norm,
            query_role=q_role,
            candidate_line_id=candidate_line_id,
            candidate_trad=c_norm,
            verdict=verdict_str,
            reason=reason.strip() if reason else None,
            cand_coarse_upos=c_upos,
            cand_sem_masks=c_sems,
            note=note or "",
        )
        items = self.feedback_store.list_query_feedback(q_norm, q_role)
        _, summary = compile_feedback_spec(items, q_prof)
        res["feedback_summary"] = summary
        return res

    def get_query_feedback_sync(
        self,
        raw_query: Any,
        *,
        flip_role: bool = False,
    ) -> dict[str, Any]:
        clean_q = validate_poem_line(raw_query, field_name="query")
        q_prof, q_ev = self._profile_sync(clean_q, bool(flip_role))
        q_norm = str(q_ev["norm_text"])
        q_role = str(q_ev["inferred_role"])
        items = self.feedback_store.list_query_feedback(q_norm, q_role)
        _, summary = compile_feedback_spec(items, q_prof)
        return {
            "query_trad": q_norm,
            "query_role": q_role,
            "items": items,
            "feedback_summary": summary,
            "global_stats": self.feedback_store.global_stats(),
        }

    def clear_query_feedback_sync(
        self,
        raw_query: Any,
        *,
        flip_role: bool | None = None,
    ) -> dict[str, Any]:
        clean_q = validate_poem_line(raw_query, field_name="query")
        q_prof, q_ev = self._profile_sync(clean_q, bool(flip_role))
        q_norm = str(q_ev["norm_text"])
        q_role = str(q_ev["inferred_role"]) if flip_role is not None else None
        deleted = self.feedback_store.clear_query_feedback(q_norm, q_role)
        _, summary = compile_feedback_spec([], q_prof)
        return {
            "query_trad": q_norm,
            "deleted": deleted,
            "feedback_summary": summary,
        }

    def stats_snapshot(self) -> HealthzResponseDict:
        """Build `/healthz` and `/api/stats` telemetry snapshot."""
        status: Any = (
            "degraded"
            if self.degraded_mode
            else ("ok" if self.warmed_up else "starting")
        )
        return {
            "status": status,
            "warmed_up": self.warmed_up,
            "degraded_mode": self.degraded_mode,
            "rss_mb": get_process_rss_mb(),
            "uptime_sec": round(time.monotonic() - self._started_at, 2),
            "onnx_threads": self.intra_op_threads,
            "rerank_concurrency_limit": self.rerank_concurrency,
            "buckets": self.get_bucket_counts(),
            "caches": {
                "profile": self.profile_cache.stats(),
                "search": self.search_cache.stats(),
            },
            "corpus": fetch_corpus_counts(self.db_path),
        }
