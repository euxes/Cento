"""Offline Feedback-to-Calibration & Hard-Negative Evolution Pipeline (`cento/scoring/feedback_tuner.py`).

Converts real user judgments accumulated in `data/feedback/feedback.sqlite` (paired with
positive user benchmarks or `Channel O` canonical origin couplets) into:
1. High-weight pairwise ordering assertions (`weight = 5.0`) jointly optimized with the
   baseline `calibration_pairs.json` via Optuna TPE so `config/weights.json` evolves without
   regressing poetic iron-law invariants.
2. Contrastive hard-negative triples/groups (`hard_negatives.json`) ready for Cross-Encoder
   incremental fine-tuning.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from cento.constants import (
    BUCKETS_DIR,
    CORPUS_DB_PATH,
    DATASETS_DIR,
    DEFECT_FULL_HEZHANG,
    FEEDBACK_DB_PATH,
    FEEDBACK_DIR,
    MODELS_DIR,
    WEIGHTS_JSON_PATH,
)
from cento.scoring.calibrate import (
    CalibrationAssertion,
    CandidateComponents,
    build_synthetic_multi_dim_assertions,
    calibrate_weights,
    evaluate_concordance,
    load_calibration_assertions,
)
from cento.scoring.scorer import CoupletScorer
from cento.server.feedback import FeedbackStore
from cento.server.store import fetch_lines_meta, fetch_origin_couplet_partners


def build_feedback_calibration_assertions(
    *,
    feedback_db_path: Path | str = FEEDBACK_DB_PATH,
    corpus_db_path: Path | str = CORPUS_DB_PATH,
    models_dir: Path | str = MODELS_DIR,
    weights_path: Path | str = WEIGHTS_JSON_PATH,
    user_pair_weight: float = 5.0,
) -> tuple[list[CalibrationAssertion], list[dict[str, Any]]]:
    """Compile persisted `feedback.sqlite` judgments into `CalibrationAssertion` pairs & hard negatives."""
    store = FeedbackStore(feedback_db_path)
    all_events = store.list_all_events()
    if not all_events:
        return [], []

    from cento.profile.profiler import LineProfiler
    from cento.rerank.infer import OnnxReranker

    onnx_upos = Path(models_dir) / "upos_int8.onnx"
    if not onnx_upos.is_file():
        raise FileNotFoundError(f"Missing UPOS ONNX model required for feedback tuning: {onnx_upos}")

    profiler = LineProfiler(
        onnx_path=onnx_upos,
        corpus_db_path=corpus_db_path if Path(corpus_db_path).is_file() else None,
    )
    reranker_path = Path(models_dir) / "reranker_int8.onnx"
    reranker = OnnxReranker(reranker_path) if reranker_path.is_file() else None
    scorer = CoupletScorer(weights_path=weights_path)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for ev in all_events:
        grouped[(str(ev["query_trad"]), str(ev["query_role"]))].append(ev)

    assertions: list[CalibrationAssertion] = []
    hard_negatives: list[dict[str, Any]] = []

    def _eval_pair_terms(q_prof: Any, q_role: str, cand_text: str) -> dict[str, Any]:
        c_prof = profiler.profile_line(cand_text)
        up_p, dn_p = (q_prof, c_prof) if q_role == "up" else (c_prof, q_prof)
        rr_out: dict[str, float] | None = None
        if reranker is not None:
            if hasattr(reranker, "score_couplet"):
                rr_out = reranker.score_couplet(up_p, dn_p, 0.0)
            else:
                outs = reranker.score_pairs(q_prof, [c_prof])
                rr_out = outs[0] if outs else None
        ranked = scorer.score_candidates(
            q_prof,
            [c_prof],
            rerank_outputs=[rr_out] if rr_out is not None else None,
            top_k=1,
        )
        scored = ranked[0]
        base_beta = max(1e-6, float(scorer.weights.get("beta_topo", 0.08)))
        topo_valid = bool(scored["intra_topo_valid"])
        topo_scale = (float(scored["topo_bonus"]) / base_beta) if topo_valid else 0.0
        defs = list(scored["defects"])
        return {
            "s_syn": float(scored["s_syn"]),
            "s_sem": float(scored["s_sem"]),
            "intra_topo_valid": topo_valid,
            "topo_scale": topo_scale,
            "tier": str(scored["tier"]),
            "delta_sum": float(scored["delta_sum"]),
            "bonus_anti": float(scored["bonus_anti"]),
            "total_score": float(scored["total_score"]),
            "defects": defs,
            "has_full_hezhang": DEFECT_FULL_HEZHANG in defs,
            "styles": list(scored["styles"]),
        }

    for (q_trad, q_role), evs in grouped.items():
        pos_evs = [e for e in evs if e["verdict"] == "up"]
        neg_evs = [e for e in evs if e["verdict"] == "down"]
        if not neg_evs:
            continue

        q_prof = profiler.profile_line(q_trad, force_tail_tone="Z" if q_role == "up" else "P")

        # Anchor positive references: explicit user `up` picks + canonical origin couplet from `corpus.sqlite`
        pos_texts: list[str] = [str(e["candidate_trad"]) for e in pos_evs]
        if not pos_texts and Path(corpus_db_path).is_file():
            origins = fetch_origin_couplet_partners(q_trad, db_path=corpus_db_path)
            for orig in origins:
                ot = str(orig["text_trad"])
                if len(ot) == len(q_trad) and ot not in pos_texts:
                    pos_texts.append(ot)

        if not pos_texts:
            continue

        pos_terms_list = [(pt, _eval_pair_terms(q_prof, q_role, pt)) for pt in pos_texts[:3]]
        neg_terms_list = [(e, _eval_pair_terms(q_prof, q_role, str(e["candidate_trad"]))) for e in neg_evs]

        hard_negatives.append(
            {
                "query_trad": q_trad,
                "query_role": q_role,
                "positives": [pt for pt, _ in pos_terms_list],
                "hard_negatives": [
                    {
                        "line_id": int(ne["candidate_line_id"]),
                        "text_trad": str(ne["candidate_trad"]),
                        "reason": str(ne["reason"]),
                        "pre_tune_score": round(nt["total_score"], 6),
                    }
                    for ne, nt in neg_terms_list
                ],
            }
        )

        for _pt, p_term in pos_terms_list:
            if p_term["has_full_hezhang"]:
                continue
            for ne, n_term in neg_terms_list:
                # Only genuine Full-Hezhang lines enter `<1%` hard-constraint `hezhang_sink`;
                # local `char_repeat` or subjective dislikes go to `defect_sink` / `structure`!
                if n_term["has_full_hezhang"]:
                    cat = "hezhang_sink"
                elif ne["reason"] == "char_repeat" or n_term["delta_sum"] > p_term["delta_sum"]:
                    cat = "defect_sink"
                else:
                    cat = "structure"
                assertions.append(
                    CalibrationAssertion(
                        category=cat,
                        weight=float(user_pair_weight),
                        better=CandidateComponents(
                            s_syn=p_term["s_syn"],
                            s_sem=p_term["s_sem"],
                            intra_topo_valid=p_term["intra_topo_valid"],
                            tier=p_term["tier"],
                            delta_base=p_term["delta_sum"],
                            bonus_anti=p_term["bonus_anti"],
                            topo_scale=p_term["topo_scale"],
                        ),
                        worse=CandidateComponents(
                            s_syn=n_term["s_syn"],
                            s_sem=n_term["s_sem"],
                            intra_topo_valid=n_term["intra_topo_valid"],
                            tier=n_term["tier"],
                            delta_base=n_term["delta_sum"],
                            bonus_anti=n_term["bonus_anti"],
                            has_rule_hezhang=n_term["has_full_hezhang"],
                            topo_scale=n_term["topo_scale"],
                        ),
                    )
                )

    return assertions, hard_negatives


def run_feedback_tuning(
    *,
    feedback_db_path: Path | str = FEEDBACK_DB_PATH,
    corpus_db_path: Path | str = CORPUS_DB_PATH,
    models_dir: Path | str = MODELS_DIR,
    base_pairs_path: Path | str | None = None,
    output_weights_path: Path | str | None = None,
    hard_negatives_out: Path | str | None = None,
    n_trials: int = 80,
    seed: int = 42,
    apply_weights: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end feedback preference calibration & export hard negatives."""
    fb_assertions, hard_negs = build_feedback_calibration_assertions(
        feedback_db_path=feedback_db_path,
        corpus_db_path=corpus_db_path,
        models_dir=models_dir,
        weights_path=output_weights_path or WEIGHTS_JSON_PATH,
    )

    hn_path = (
        Path(hard_negatives_out)
        if hard_negatives_out is not None
        else (Path(feedback_db_path).parent / "hard_negatives.json")
    )
    hn_path.parent.mkdir(parents=True, exist_ok=True)
    hn_path.write_text(json.dumps(hard_negs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not fb_assertions:
        return {
            "status": "no_actionable_pairs",
            "feedback_pairs": 0,
            "hard_negative_groups": len(hard_negs),
            "hard_negatives_path": str(hn_path),
        }

    resolved_base = (
        Path(base_pairs_path)
        if base_pairs_path is not None
        else (DATASETS_DIR / "calibration_pairs.json")
    )
    if resolved_base.is_file():
        base_assertions = load_calibration_assertions(resolved_base)
    else:
        base_assertions = build_synthetic_multi_dim_assertions(n_total=800, seed=seed)

    combined = [*base_assertions, *fb_assertions]
    target_out = (
        Path(output_weights_path or WEIGHTS_JSON_PATH)
        if apply_weights
        else (Path(feedback_db_path).parent / "weights_candidate.json")
    )

    calibrated = calibrate_weights(
        combined,
        n_trials=n_trials,
        seed=seed,
        output_path=target_out,
    )
    fb_eval = evaluate_concordance(fb_assertions, calibrated)
    all_eval = evaluate_concordance(combined, calibrated)

    return {
        "status": "calibrated",
        "applied_to_active_weights": bool(apply_weights),
        "output_weights_path": str(target_out),
        "hard_negatives_path": str(hn_path),
        "feedback_pairs": len(fb_assertions),
        "baseline_pairs": len(base_assertions),
        "hard_negative_groups": len(hard_negs),
        "feedback_concordance": round(float(fb_eval["weighted_concordance"]), 4),
        "overall_concordance": round(float(all_eval["weighted_concordance"]), 4),
        "calibrated_params": {
            "alpha": calibrated["alpha"],
            "w_t": calibrated["w_t"],
            "w_d": calibrated["w_d"],
            "w_b": calibrated["w_b"],
            "beta_topo": calibrated["beta_topo"],
        },
    }
