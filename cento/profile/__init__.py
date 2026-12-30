"""M2 Linguistic Profiling Pipeline (Stage S2).

Provides classical Pingshui 106-rhyme tonal analysis, Simplified-to-Traditional
poetic disambiguation, ONNX INT8 classical Chinese dynamic UPOS & rhythm tagging,
16-class `uint16` classical semantic bitmasks with in-context UPOS pruning,
intra-line character repetition topology, and Apple M4 MPS batch corpus profiling.
"""

from __future__ import annotations

from cento.profile.profiler import (
    CharProfile,
    LineProfile,
    LineProfiler,
    compute_intra_topo,
)
from cento.profile.rhyme import PingshuiRhymeTable, normalize_query_to_trad
from cento.profile.semantics import ClassicalSemantics
from cento.profile.upos import ClassicalUposTagger, export_upos_int8_onnx

__all__ = [
    "CharProfile",
    "ClassicalSemantics",
    "ClassicalUposTagger",
    "LineProfile",
    "LineProfiler",
    "PingshuiRhymeTable",
    "compute_intra_topo",
    "export_upos_int8_onnx",
    "normalize_query_to_trad",
]
