"""M2 Linguistic Profiling Pipeline (Stage S2).

Provides classical Pingshui 106-rhyme tonal analysis, Simplified-to-Traditional
poetic disambiguation, ONNX INT8 classical Chinese dynamic UPOS & rhythm tagging,
16-class `uint16` classical semantic bitmasks with in-context UPOS pruning,
intra-line character repetition topology, and Apple M4 MPS batch corpus profiling.
"""

from __future__ import annotations

from cento.profile.profiler import (
    SELF_PAIR_ANTONYM,
    SELF_PAIR_NONE,
    SELF_PAIR_PARALLEL,
    SELF_PAIR_SLOT_CROSS_TAIL,
    SELF_PAIR_SLOT_HEAD4,
    CharProfile,
    LineProfile,
    LineProfiler,
    build_word_profiles,
    compute_intra_topo,
    detect_self_pair,
)
from cento.profile.rhyme import PingshuiRhymeTable, normalize_query_to_trad
from cento.profile.semantics import ClassicalSemantics
from cento.profile.upos import (
    ClassicalUposTagger,
    derive_poetic_segments,
    export_upos_int8_onnx,
)

__all__ = [
    "CharProfile",
    "ClassicalSemantics",
    "ClassicalUposTagger",
    "LineProfile",
    "LineProfiler",
    "PingshuiRhymeTable",
    "SELF_PAIR_ANTONYM",
    "SELF_PAIR_NONE",
    "SELF_PAIR_PARALLEL",
    "SELF_PAIR_SLOT_CROSS_TAIL",
    "SELF_PAIR_SLOT_HEAD4",
    "build_word_profiles",
    "compute_intra_topo",
    "derive_poetic_segments",
    "detect_self_pair",
    "export_upos_int8_onnx",
    "normalize_query_to_trad",
]
