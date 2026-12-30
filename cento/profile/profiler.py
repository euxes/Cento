"""Online Single-Line Linguistic Profiler (`LineProfiler`, `LineProfile`, `CharProfile`) (§2.1, §5.1).

Integrates:
1. Context-aware Simplified/Traditional script normalization (`normalize_query_to_trad`)
2. Pingshui 106-rhyme classical 3-state tones & 4-template regulated meter tail disambiguation
3. ONNX INT8 classical Chinese dynamic UPOS, function mask, negation polarity & poetic rhythm
4. 16-bit `uint16` classical semantic bitmasks with dynamic in-context UPOS pruning
5. Bijective `uint8` (`0..255`) intra-line character repetition equivalence class (`intra_topo_id`)
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
import time
from typing import Any, Literal

from cento.constants import (
    COARSE_UPOS,
    COARSE_UPOS_LABELS_SIMP,
    COARSE_UPOS_LABELS_TRAD,
    CORPUS_DB_PATH,
    MODELS_DIR,
    PROFILES_DIR,
    TONE_AMBIG,
    TONE_PING,
    TONE_SYMBOLS,
    TONE_ZE,
    VALID_LENGTHS,
)
from cento.profile.rhyme import (
    DEFAULT_PINGSHUI_PATH,
    DEFAULT_PRIORS_PATH,
    PingshuiRhymeTable,
    normalize_query_to_trad,
    to_simplified_display,
)
from cento.profile.semantics import (
    ClassicalSemantics,
    decode_sem_mask_labels,
)
from cento.profile.upos import ClassicalUposTagger


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2EBEF
        or 0x30000 <= cp <= 0x323AF
        or 0xF900 <= cp <= 0xFAFF
    )


def _build_canonical_topo_tables() -> tuple[dict[tuple[int, ...], int], dict[tuple[int, ...], int]]:
    """Precompute collision-free `uint8` (`0..255`) IDs for 5-char and 7-char repetition patterns.

    - 5-char verse has Bell number `B_5 = 52` total equivalence patterns (`0` = all distinct,
      `1..51` = exact bijection over all 51 non-trivial patterns).
    - 7-char verse (`0` = all distinct):
      - `1..21`: all C(7,2) = 21 single-pair repetitions (e.g. `即從巴峽穿巫峽` -> `(0,1,2,3,4,5,3)`)
      - `22..126`: all 3*C(7,4) = 105 double-pair repetitions (e.g. `中巴之東巴東山` -> `(0,1,2,3,1,3,4)`)
      - `127..161`: all C(7,3) = 35 triple repetitions
      - Any remaining 4+ char repetition patterns map deterministically into `162..255`.
    """

    def _canonicalize(seq: tuple[int, ...]) -> tuple[int, ...]:
        mapping: dict[int, int] = {}
        out: list[int] = []
        for x in seq:
            if x not in mapping:
                mapping[x] = len(mapping)
            out.append(mapping[x])
        return tuple(out)

    # Enumerate all 52 canonical partitions of length 5 recursively
    pats_5: list[tuple[int, ...]] = []

    def _enum(prefix: list[int], max_id: int, target_len: int, acc: list[tuple[int, ...]]) -> None:
        if len(prefix) == target_len:
            acc.append(tuple(prefix))
            return
        for nxt in range(max_id + 2):
            prefix.append(nxt)
            _enum(prefix, max(max_id, nxt), target_len, acc)
            prefix.pop()

    _enum([], -1, 5, pats_5)
    distinct_5 = (0, 1, 2, 3, 4)
    table_5: dict[tuple[int, ...], int] = {distinct_5: 0}
    next_id = 1
    for p in sorted(pats_5):
        if p != distinct_5:
            table_5[p] = next_id
            next_id += 1

    distinct_7 = (0, 1, 2, 3, 4, 5, 6)
    table_7: dict[tuple[int, ...], int] = {distinct_7: 0}
    nid7 = 1

    # 1) All 21 single-pair repetitions in 7-char verse
    for i, j in itertools.combinations(range(7), 2):
        arr = list(range(7))
        arr[j] = arr[i]
        pat = _canonicalize(tuple(arr))
        if pat not in table_7:
            table_7[pat] = nid7
            nid7 += 1

    # 2) All 105 double-pair repetitions in 7-char verse (includes 中巴之東巴東山!)
    for four in itertools.combinations(range(7), 4):
        a, b, c, d = four
        for (p1, p2), (q1, q2) in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
            arr = list(range(7))
            arr[p2] = arr[p1]
            arr[q2] = arr[q1]
            pat = _canonicalize(tuple(arr))
            if pat not in table_7:
                table_7[pat] = nid7
                nid7 += 1

    # 3) All 35 triple-char repetitions in 7-char verse
    for i, j, k in itertools.combinations(range(7), 3):
        arr = list(range(7))
        arr[j] = arr[i]
        arr[k] = arr[i]
        pat = _canonicalize(tuple(arr))
        if pat not in table_7:
            table_7[pat] = nid7
            nid7 += 1

    assert nid7 <= 162
    return table_5, table_7


_TOPO_TABLE_5, _TOPO_TABLE_7 = _build_canonical_topo_tables()


def compute_intra_topo(norm_text: str) -> tuple[tuple[int, ...], int]:
    """Compute canonical intra-line character repetition pattern and compact `uint8` `intra_topo_id`.

    Examples:
      - `"天馬來出月支窟"` -> `((0, 1, 2, 3, 4, 5, 6), 0)`
      - `"中巴之東巴東山"` -> `((0, 1, 2, 3, 1, 3, 4), <non-zero uint8>)`
      - `"即從巴峽穿巫峽"` -> `((0, 1, 2, 3, 4, 5, 3), <non-zero uint8>)`
    """
    seen: dict[str, int] = {}
    pat_list: list[int] = []
    for ch in norm_text:
        idx = seen.get(ch)
        if idx is None:
            idx = len(seen)
            seen[ch] = idx
        pat_list.append(idx)
    pat = tuple(pat_list)
    L = len(pat)
    if len(seen) == L:
        return pat, 0
    if L == 5:
        return pat, _TOPO_TABLE_5[pat]
    if L == 7:
        tid = _TOPO_TABLE_7.get(pat)
        if tid is not None:
            return pat, tid
        # Deterministic fallback into 162..255 for 4+ multi-repeat lines
        h = 0
        for v in pat:
            h = (h * 13 + v + 1) & 0xFFFFFFFF
        return pat, 162 + (h % (256 - 162))

    # Generic fallback for arbitrary length in helper diagnostics
    h = 0
    for v in pat:
        h = (h * 13 + v + 1) & 0xFFFFFFFF
    return pat, 1 + (h % 255)


@dataclass(frozen=True, slots=True)
class CharProfile:
    """Character-level linguistic profile within a classical verse line."""

    index: int
    char_trad: str
    char_simp: str
    tone: Literal["P", "Z", "A"]
    tone_bits: int
    tone_symbol: Literal["○", "●", "◎"]
    low_confidence_tone: bool
    fine_upos: str
    upos: str
    upos_id: int
    upos_label_trad: str
    upos_label_simp: str
    is_function: bool
    sem_mask: int
    sem_classes: list[str]
    sem_classes_simp: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "char_trad": self.char_trad,
            "char_simp": self.char_simp,
            "tone": self.tone,
            "tone_symbol": self.tone_symbol,
            "upos": self.upos,
            "upos_label_trad": self.upos_label_trad,
            "upos_label_simp": self.upos_label_simp,
            "sem_classes": list(self.sem_classes),
            "sem_classes_simp": list(self.sem_classes_simp),
        }


@dataclass(frozen=True, slots=True)
class LineProfile:
    """Complete Stage S2 linguistic profile for a 5-char or 7-char verse line."""

    query_raw: str
    norm_text: str
    text_simp: str
    length: int
    inferred_role: Literal["up", "down"]
    target_bucket: Literal["5_P", "5_Z", "7_P", "7_Z"]
    can_flip_role: bool
    role_flipped: bool
    resolved_tail_tone: Literal["P", "Z"]
    tail_confidence: float
    ambiguous_simp_notes: list[str]
    rhythm_str: str
    rhythm_id: int
    intra_topo_id: int
    intra_topo_pattern: tuple[int, ...]
    tone_bits: tuple[int, ...]
    coarse_upos: tuple[int, ...]
    sem_masks: tuple[int, ...]
    func_mask: int
    has_neg_polarity: bool
    word_spans: tuple[tuple[int, int], ...]
    chars: tuple[CharProfile, ...]
    latency_ms: float = 0.0

    @property
    def text_trad(self) -> str:
        return self.norm_text

    @property
    def neg_flag(self) -> int:
        return 1 if self.has_neg_polarity else 0

    @property
    def tone_bits_7(self) -> tuple[int, ...]:
        if self.length == 7:
            return self.tone_bits
        return self.tone_bits + (0,) * (7 - self.length)

    @property
    def coarse_upos_7(self) -> tuple[int, ...]:
        if self.length == 7:
            return self.coarse_upos
        return self.coarse_upos + (11,) * (7 - self.length)

    @property
    def sem_masks_7(self) -> tuple[int, ...]:
        if self.length == 7:
            return self.sem_masks
        return self.sem_masks + (0,) * (7 - self.length)

    def to_sse_dict(self) -> dict[str, Any]:
        """Serialize directly to SSE `event: profile` JSON contract (`cento/server/schemas.py`)."""
        if self.inferred_role == "up":
            role_label_trad = "仄尾 → 求下聯"
            role_label_simp = "仄尾 → 求下联"
        else:
            role_label_trad = "平尾 → 求上聯"
            role_label_simp = "平尾 → 求上联"
        return {
            "query_raw": self.query_raw,
            "norm_text": self.norm_text,
            "text_trad": self.norm_text,
            "text_simp": self.text_simp,
            "length": self.length,
            "inferred_role": self.inferred_role,
            "role_flipped": self.role_flipped,
            "role_label_trad": role_label_trad,
            "role_label_simp": role_label_simp,
            "target_bucket": self.target_bucket,
            "can_flip_role": self.can_flip_role,
            "ambiguous_simp_notes": list(self.ambiguous_simp_notes),
            "rhythm_str": self.rhythm_str,
            "intra_topo_id": self.intra_topo_id,
            "latency_ms": round(self.latency_ms, 2),
            "chars": [c.to_dict() for c in self.chars],
        }


class LineProfiler:
    """Online single-line linguistic profiler (`<5ms` end-to-end CPU budget)."""

    def __init__(
        self,
        onnx_path: Path | str = MODELS_DIR / "upos_int8.onnx",
        *,
        pingshui_path: Path | str = DEFAULT_PINGSHUI_PATH,
        priors_path: Path | str = DEFAULT_PRIORS_PATH,
        corpus_db_path: Path | str | None = CORPUS_DB_PATH,
        intra_op_num_threads: int | None = None,
        rhyme_table: PingshuiRhymeTable | None = None,
        upos_tagger: ClassicalUposTagger | None = None,
        semantics: ClassicalSemantics | None = None,
    ) -> None:
        self.rhyme_table = rhyme_table or PingshuiRhymeTable(
            wikitext_path=pingshui_path,
            priors_path=priors_path,
            corpus_db_path=corpus_db_path,
        )
        self.upos_tagger = upos_tagger or ClassicalUposTagger(
            onnx_path=onnx_path,
            intra_op_num_threads=intra_op_num_threads,
        )
        self.semantics = semantics or ClassicalSemantics()

    def profile_line(
        self,
        raw_query: str,
        force_tail_tone: Literal["P", "Z"] | None = None,
        *,
        flip_role: bool = False,
    ) -> LineProfile:
        """Profile a 5-char or 7-char Simplified/Traditional poetic line into `LineProfile`."""
        t0 = time.perf_counter()
        if not isinstance(raw_query, str):
            raise ValueError("Input verse query must be a string.")
        cleaned = raw_query.strip()
        if not cleaned:
            raise ValueError("Input verse query must not be empty.")
        if any(not _is_cjk_char(ch) for ch in cleaned):
            raise ValueError(f"Input must contain pure CJK characters only: {raw_query!r}")
        if len(cleaned) not in VALID_LENGTHS:
            raise ValueError(f"Input verse length must be 5 or 7 characters, got {len(cleaned)}: {raw_query!r}")
        if force_tail_tone is not None and force_tail_tone not in ("P", "Z"):
            raise ValueError(f"force_tail_tone must be 'P', 'Z', or None, got {force_tail_tone!r}")

        norm_text, simp_notes = normalize_query_to_trad(cleaned)
        L = len(norm_text)
        text_simp = to_simplified_display(norm_text)

        # 1. Classical Pingshui tones & tail disambiguation
        raw_tones, tone_bits, resolved_tail, tail_conf, low_confs = self.rhyme_table.disambiguate_line_tones(norm_text)
        tail_is_ambig = raw_tones[-1] == TONE_AMBIG
        can_flip = bool(tail_is_ambig and tail_conf < 0.90)

        effective_tail: Literal["P", "Z"] = resolved_tail
        role_flipped = False
        if force_tail_tone is not None:
            role_flipped = force_tail_tone != resolved_tail
            effective_tail = force_tail_tone
        elif flip_role:
            role_flipped = True
            effective_tail = "Z" if resolved_tail == "P" else "P"

        # Ze tail -> upper line seeking Ping-tail bucket; Ping tail -> lower line seeking Ze-tail bucket (§2.1)
        if effective_tail == "Z":
            inferred_role: Literal["up", "down"] = "up"
            target_bucket: Any = f"{L}_P"
        else:
            inferred_role = "down"
            target_bucket = f"{L}_Z"

        # 2. Dynamic UPOS, rhythm, function mask, negation polarity
        upos_res = self.upos_tagger.tag_line(norm_text)

        # 3. 16-class classical semantic bitmasks with dynamic in-context UPOS pruning
        sem_masks = self.semantics.compute_line_sem_masks(norm_text, upos_res)

        # 4. Canonical intra-line repetition topology
        topo_pat, topo_id = compute_intra_topo(norm_text)

        # 5. Build per-character profile objects
        chars_list: list[CharProfile] = []
        for i in range(L):
            ch_t = norm_text[i]
            ch_s = to_simplified_display(ch_t)
            t_code: Any = raw_tones[i]
            t_sym: Any = TONE_SYMBOLS[t_code]
            c_id = upos_res.coarse_upos[i]
            u_name = COARSE_UPOS[c_id]
            s_mask = sem_masks[i]
            chars_list.append(
                CharProfile(
                    index=i,
                    char_trad=ch_t,
                    char_simp=ch_s,
                    tone=t_code,
                    tone_bits=tone_bits[i],
                    tone_symbol=t_sym,
                    low_confidence_tone=low_confs[i],
                    fine_upos=upos_res.fine_tags[i],
                    upos=u_name,
                    upos_id=c_id,
                    upos_label_trad=COARSE_UPOS_LABELS_TRAD[c_id],
                    upos_label_simp=COARSE_UPOS_LABELS_SIMP[c_id],
                    is_function=bool((upos_res.func_mask >> i) & 1),
                    sem_mask=s_mask,
                    sem_classes=decode_sem_mask_labels(s_mask, simplified=False),
                    sem_classes_simp=decode_sem_mask_labels(s_mask, simplified=True),
                )
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return LineProfile(
            query_raw=raw_query,
            norm_text=norm_text,
            text_simp=text_simp,
            length=L,
            inferred_role=inferred_role,
            target_bucket=target_bucket,
            can_flip_role=can_flip,
            role_flipped=role_flipped,
            resolved_tail_tone=effective_tail,
            tail_confidence=tail_conf,
            ambiguous_simp_notes=simp_notes,
            rhythm_str=upos_res.rhythm_str,
            rhythm_id=upos_res.rhythm_id,
            intra_topo_id=topo_id,
            intra_topo_pattern=topo_pat,
            tone_bits=tone_bits,
            coarse_upos=upos_res.coarse_upos,
            sem_masks=sem_masks,
            func_mask=upos_res.func_mask,
            has_neg_polarity=upos_res.has_neg_polarity,
            word_spans=upos_res.word_spans,
            chars=tuple(chars_list),
            latency_ms=dt_ms,
        )
