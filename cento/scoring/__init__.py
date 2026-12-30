"""M6 Poetic Defect/Tier Scoring, Character-Grid Explanation & Optuna Calibration."""

from typing import Any

from cento.scoring.defects import DefectAnalysis, LexicalKnowledgeBase, analyze_couplet_relations
from cento.scoring.scorer import CoupletScorer, compute_bounded_score, load_weights
from cento.scoring.tiers import TierAnalysis, evaluate_tonal_tier

__all__ = [
    "CalibrationAssertion",
    "CoupletScorer",
    "DefectAnalysis",
    "LexicalKnowledgeBase",
    "TierAnalysis",
    "analyze_couplet_relations",
    "calibrate_weights",
    "compute_bounded_score",
    "evaluate_concordance",
    "evaluate_tonal_tier",
    "load_weights",
]


def __getattr__(name: str) -> Any:
    if name in ("CalibrationAssertion", "calibrate_weights", "evaluate_concordance"):
        from cento.scoring import calibrate as _cal

        return getattr(_cal, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
