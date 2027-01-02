"""Constrained multi-dimensional Optuna pairwise calibration (§5.4).

Maximizes weighted pairwise concordance across ~2,000 multi-dimensional preference pairs:
  1. `"structure"`   : same tier & defect-free -> Gongdui > Kuandui > Jiedui/Liushui > Non-parallel
  2. `"tier_ladder"` : same structure & defect-free -> T0 > T1 > T2 > T3
  3. `"defect_sink"` : same structure & tier -> defect-free > local_dup/collision >> full Hezhang
  4. `"antithesis"`  : same structure & tier -> genuine antithesis >= ordinary positive parallel

Subject to hard CI behavioral anchor constraints (§6.4 ①②④⑤; violation returns `-1e9`):
  - Anchor ① `"天馬來出月支窟" -> "春風飲餞灞陵原"` MUST remain within Top-10 (`rank <= 10`, `T3`, zero defects)
  - Full Hezhang violation rate `< 1%` (`< 0.01`)
  - Antithesis violation rate `< 5%` (`< 0.05`)
  - Strictly decreasing tonal tier gammas `1.0 == gamma_T0 > gamma_T1 > gamma_T2 > gamma_T3 >= 0.50`
  - Non-degenerate positive slider gradients (`w_t >= 0.25`, `w_d >= 0.60`, `0.25 <= alpha <= 0.70`)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import optuna

from cento.constants import TIER_GAMMAS, WEIGHTS_JSON_PATH
from cento.scoring.scorer import compute_bounded_score, load_weights


@dataclass(slots=True, frozen=True)
class CandidateComponents:
    """Atomic score components for a single candidate couplet under calibration."""

    s_syn: float
    s_sem: float
    intra_topo_valid: bool
    tier: str
    delta_base: float
    bonus_anti: float
    p_hezhang: float = 0.0
    has_rule_hezhang: bool = False
    is_borderline_suspect: bool = False
    topo_scale: float = 1.0


@dataclass(slots=True, frozen=True)
class CalibrationAssertion:
    """A single pairwise preference assertion `better > worse` along a poetic dimension."""

    category: str  # "structure" | "tier_ladder" | "defect_sink" | "hezhang_sink" | "antithesis"
    better: CandidateComponents
    worse: CandidateComponents
    weight: float = 1.0
    allow_tie: bool = False


def score_components(comp: CandidateComponents, params: Mapping[str, Any]) -> float:
    """Evaluate total composite score of `comp` under candidate parameter vector `params`."""
    alpha = float(params["alpha"])
    w_t = float(params["w_t"])
    w_d = float(params["w_d"])
    w_b = float(params["w_b"])
    beta_topo = float(params["beta_topo"])
    tau_h = float(params["tau_h"])
    tau_low = float(params.get("tau_low", 0.45))

    gammas = params.get("tier_gammas") or {
        "T0": float(params.get("gamma_T0", 1.00)),
        "T1": float(params.get("gamma_T1", 0.92)),
        "T2": float(params.get("gamma_T2", 0.78)),
        "T3": float(params.get("gamma_T3", 0.65)),
    }
    gamma = float(gammas.get(comp.tier, TIER_GAMMAS.get(comp.tier, 0.65)))
    topo_bonus = (beta_topo * float(comp.topo_scale)) if comp.intra_topo_valid else 0.0

    delta = float(comp.delta_base)
    if comp.has_rule_hezhang or (comp.p_hezhang >= tau_h and not comp.is_borderline_suspect):
        delta = max(delta, 0.85)
    elif comp.is_borderline_suspect or (tau_low <= comp.p_hezhang < tau_h):
        delta = max(delta, 0.02)

    anti = 0.0 if delta >= 0.80 else float(comp.bonus_anti)
    return compute_bounded_score(
        s_syn=comp.s_syn,
        s_sem=comp.s_sem,
        topo_bonus=topo_bonus,
        tier_gamma=gamma,
        delta_sum=delta,
        bonus_anti=anti,
        alpha=alpha,
        w_t=w_t,
        w_d=w_d,
        w_b=w_b,
    )


def evaluate_concordance(
    assertions: Sequence[CalibrationAssertion],
    params: Mapping[str, Any],
) -> dict[str, float]:
    """Compute weighted pairwise concordance and per-category violation rates."""
    if not assertions:
        return {
            "weighted_concordance": 1.0,
            "hezhang_violation_rate": 0.0,
            "antithesis_violation_rate": 0.0,
            "tier_violation_rate": 0.0,
            "structure_violation_rate": 0.0,
        }

    total_w = 0.0
    passed_w = 0.0
    cat_totals: dict[str, int] = {}
    cat_violations: dict[str, int] = {}

    for item in assertions:
        s_hi = score_components(item.better, params)
        s_lo = score_components(item.worse, params)
        ok = (s_hi >= s_lo - 1e-9) if item.allow_tie else (s_hi > s_lo + 1e-7)
        total_w += item.weight
        if ok:
            passed_w += item.weight
        cat_totals[item.category] = cat_totals.get(item.category, 0) + 1
        if not ok:
            cat_violations[item.category] = cat_violations.get(item.category, 0) + 1

    def _vrate(cat: str) -> float:
        tot = cat_totals.get(cat, 0)
        return float(cat_violations.get(cat, 0) / tot) if tot > 0 else 0.0

    return {
        "weighted_concordance": float(passed_w / max(1e-9, total_w)),
        "hezhang_violation_rate": _vrate("hezhang_sink"),
        "antithesis_violation_rate": _vrate("antithesis"),
        "tier_violation_rate": _vrate("tier_ladder"),
        "structure_violation_rate": _vrate("structure"),
        "defect_violation_rate": _vrate("defect_sink"),
    }


def _parse_component_dict(d: Mapping[str, Any]) -> CandidateComponents:
    return CandidateComponents(
        s_syn=float(d["s_syn"]),
        s_sem=float(d["s_sem"]),
        intra_topo_valid=bool(d.get("intra_topo_valid", False)),
        tier=str(d.get("tier", "T1")),
        delta_base=float(d.get("delta_base", d.get("delta_sum", 0.0))),
        bonus_anti=float(d.get("bonus_anti", 0.0)),
        p_hezhang=float(d.get("p_hezhang", 0.0)),
        has_rule_hezhang=bool(d.get("has_rule_hezhang", False)),
        is_borderline_suspect=bool(d.get("is_borderline_suspect", False)),
        topo_scale=float(d.get("topo_scale", 1.0)),
    )


def load_calibration_assertions(path: Path | str) -> list[CalibrationAssertion]:
    """Load calibration assertions JSON produced by M3/M5 (`calibration_pairs.json`)."""
    raw = json.loads(Path(path).read_text("utf-8"))
    records = raw.get("pairs", raw) if isinstance(raw, Mapping) else raw
    out: list[CalibrationAssertion] = []
    for rec in records:
        out.append(
            CalibrationAssertion(
                category=str(rec.get("category", "structure")),
                better=_parse_component_dict(rec["better"]),
                worse=_parse_component_dict(rec["worse"]),
                weight=float(rec.get("weight", 1.0)),
                allow_tie=bool(rec.get("allow_tie", False)),
            )
        )
    return out


def build_synthetic_multi_dim_assertions(n_total: int = 2000, seed: int = 42) -> list[CalibrationAssertion]:
    """Generate a balanced 2,000-pair 4-dimensional calibration suite (§5.4) when needed or to augment M3 pairs."""
    import numpy as np

    rng = np.random.default_rng(seed)
    pairs: list[CalibrationAssertion] = []
    per_group = max(1, n_total // 5)

    # 1. Pure structure order: Gongdui > Kuandui > Jiedui/Liushui > Non-parallel (same tier, 0 defect)
    tiers = ("T0", "T1", "T2", "T3")
    for i in range(per_group):
        t = tiers[i % 4]
        hi_syn = float(rng.uniform(0.82, 0.98))
        hi_sem = float(rng.uniform(0.78, 0.96))
        lo_syn = float(rng.uniform(0.50, 0.74))
        lo_sem = float(rng.uniform(0.32, 0.62))
        pairs.append(
            CalibrationAssertion(
                category="structure",
                better=CandidateComponents(hi_syn, hi_sem, False, t, 0.0, 0.0),
                worse=CandidateComponents(lo_syn, lo_sem, False, t, 0.0, 0.0),
                weight=1.0,
            )
        )

    # 2. Tonal tier ladder: T0 > T1 > T2 > T3 under equal structure & zero defects
    ladder = (("T0", "T1"), ("T1", "T2"), ("T2", "T3"), ("T0", "T3"))
    for i in range(per_group):
        t_hi, t_lo = ladder[i % 4]
        syn = float(rng.uniform(0.70, 0.95))
        sem = float(rng.uniform(0.65, 0.92))
        pairs.append(
            CalibrationAssertion(
                category="tier_ladder",
                better=CandidateComponents(syn, sem, False, t_hi, 0.0, 0.0),
                worse=CandidateComponents(syn, sem, False, t_lo, 0.0, 0.0),
                weight=1.0,
            )
        )

    # 3a. Defect suppression: clean > local_dup / collision
    for i in range(per_group):
        t = tiers[i % 4]
        syn = float(rng.uniform(0.72, 0.95))
        sem = float(rng.uniform(0.68, 0.92))
        delta = float(rng.choice([0.04, 0.08, 0.12, 0.16]))
        pairs.append(
            CalibrationAssertion(
                category="defect_sink",
                better=CandidateComponents(syn, sem, False, t, 0.0, 0.0),
                worse=CandidateComponents(syn, sem, False, t, delta, 0.0),
                weight=1.1,
            )
        )

    # 3b. Full Hezhang hard sink (<1% violation redline §7): clean/kuandui >> full Hezhang
    for i in range(per_group):
        t_clean = tiers[i % 4]
        t_hz = tiers[(i + 1) % 2]  # Even T0/T1 Hezhang MUST sink below T2/T3 clean parallel!
        clean_syn = float(rng.uniform(0.68, 0.92))
        clean_sem = float(rng.uniform(0.58, 0.88))
        hz_syn = float(rng.uniform(0.80, 0.98))
        hz_sem = float(rng.uniform(0.80, 0.98))
        use_model_hz = bool(i % 2 == 1)
        pairs.append(
            CalibrationAssertion(
                category="hezhang_sink",
                better=CandidateComponents(clean_syn, clean_sem, False, t_clean, 0.0, 0.0),
                worse=CandidateComponents(
                    hz_syn,
                    hz_sem,
                    False,
                    t_hz,
                    0.0 if use_model_hz else 0.85,
                    0.0,
                    p_hezhang=float(rng.uniform(0.78, 0.99)) if use_model_hz else 0.2,
                    has_rule_hezhang=not use_model_hz,
                ),
                weight=1.5,
            )
        )

    # 4. Antithesis incentive: genuine antithesis >= ordinary positive parallel (<5% violation §7)
    rem = max(1, n_total - len(pairs))
    for i in range(rem):
        t = tiers[i % 4]
        syn = float(rng.uniform(0.74, 0.95))
        sem = float(rng.uniform(0.68, 0.92))
        anti_conf = float(rng.uniform(0.55, 0.95))
        # Allow tiny natural semantic jitter (+/- 0.015) so `w_b` has real discriminative pressure
        jitter = float(rng.uniform(-0.015, 0.015))
        pairs.append(
            CalibrationAssertion(
                category="antithesis",
                better=CandidateComponents(syn, max(0.0, min(1.0, sem + jitter)), False, t, 0.0, anti_conf),
                worse=CandidateComponents(syn, sem, False, t, 0.0, 0.0),
                weight=1.2,
            )
        )

    return pairs


def calibrate_weights(
    assertions: Sequence[CalibrationAssertion],
    *,
    hard_anchor_check: Callable[[Mapping[str, Any]], bool] | None = None,
    n_trials: int = 120,
    seed: int = 42,
    base_weights_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run constrained Optuna TPE optimization over `assertions` and write `config/weights.json`."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    base = load_weights(base_weights_path)

    # Built-in analytical hard anchor pool modeling CI Gate ① ("天馬來出月支窟 -> 春風飲餞灞陵原"):
    # A top-tier T3 couplet (s_syn~0.94, s_sem~0.92) MUST beat mediocre T0/T1 candidates (~0.66-0.72),
    # preventing w_t or gamma_T3 from over-crushing classical non-regulated masterpieces!
    tianma_t3 = CandidateComponents(0.94, 0.92, False, "T3", 0.0, 0.0)
    mediocre_t0_competitors = [
        CandidateComponents(0.71, 0.68, False, "T0", 0.0, 0.0),
        CandidateComponents(0.74, 0.69, False, "T1", 0.0, 0.0),
        CandidateComponents(0.92, 0.90, False, "T0", 0.85, 0.0, has_rule_hezhang=True),
    ]
    # Borderline CI Gate ④: `蟬噪林逾靜 / 鳥鳴山更幽` (p_hezhang ~ 0.56 grey zone) MUST NOT sink!
    chanzao_borderline = CandidateComponents(0.92, 0.88, False, "T0", 0.0, 0.0, p_hezhang=0.56, is_borderline_suspect=True)
    weak_clean = CandidateComponents(0.60, 0.55, False, "T1", 0.0, 0.0)

    def _passes_hard_constraints(cand_params: Mapping[str, Any], stats: Mapping[str, float]) -> bool:
        # 1. Hard redlines from §7: Hezhang violation < 1%, Antithesis violation < 5%
        if stats["hezhang_violation_rate"] >= 0.01:
            return False
        if stats["antithesis_violation_rate"] >= 0.05:
            return False
        # 2. Analytical CI Gate ① & ④ checks
        s_tianma = score_components(tianma_t3, cand_params)
        if any(s_tianma <= score_components(comp, cand_params) for comp in mediocre_t0_competitors):
            return False
        if score_components(chanzao_borderline, cand_params) <= score_components(weak_clean, cand_params):
            return False
        # 3. External full-corpus live CI anchor callback (when index & reranker are mounted)
        if hard_anchor_check is not None and not hard_anchor_check(cand_params):
            return False
        return True

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    # Enqueue sensible default baseline first so optimization is strictly non-regressing
    study.enqueue_trial(
        {
            "alpha": 0.45,
            "w_t": 0.50,
            "w_d": 1.00,
            "w_b": 0.08,
            "beta_topo": 0.08,
            "gamma_T1": 0.92,
            "gamma_T2": 0.78,
            "gamma_T3": 0.65,
            "tau_h": 0.70,
        }
    )

    def objective(trial: optuna.Trial) -> float:
        alpha = trial.suggest_float("alpha", 0.30, 0.65)
        w_t = trial.suggest_float("w_t", 0.30, 0.85)
        w_d = trial.suggest_float("w_d", 0.85, 1.35)
        w_b = trial.suggest_float("w_b", 0.05, 0.12)
        beta_topo = trial.suggest_float("beta_topo", 0.05, 0.12)
        g1 = trial.suggest_float("gamma_T1", 0.88, 0.96)
        g2 = trial.suggest_float("gamma_T2", 0.72, min(0.85, g1 - 0.04))
        g3 = trial.suggest_float("gamma_T3", 0.58, min(0.74, g2 - 0.04))
        tau_h = trial.suggest_float("tau_h", 0.62, 0.78)

        cand = {
            "alpha": alpha,
            "w_t": w_t,
            "w_d": w_d,
            "w_b": w_b,
            "beta_topo": beta_topo,
            "gamma_T0": 1.00,
            "gamma_T1": g1,
            "gamma_T2": g2,
            "gamma_T3": g3,
            "tier_gammas": {"T0": 1.00, "T1": g1, "T2": g2, "T3": g3},
            "tau_h": tau_h,
            "tau_low": float(base.get("tau_low", 0.45)),
        }
        stats = evaluate_concordance(assertions, cand)
        if not _passes_hard_constraints(cand, stats):
            return -1.0e9
        return float(stats["weighted_concordance"])

    study.optimize(objective, n_trials=n_trials)

    if study.best_value < 0.0:
        raise RuntimeError(
            "Optuna calibration failed to find any feasible weight vector satisfying hard CI constraints!"
        )

    bp = study.best_params
    calibrated = dict(base)
    calibrated.update(
        {
            "alpha": round(float(bp["alpha"]), 4),
            "w_t": round(float(bp["w_t"]), 4),
            "w_d": round(float(bp["w_d"]), 4),
            "w_b": round(float(bp["w_b"]), 4),
            "beta_topo": round(float(bp["beta_topo"]), 4),
            "gamma_T0": 1.00,
            "gamma_T1": round(float(bp["gamma_T1"]), 4),
            "gamma_T2": round(float(bp["gamma_T2"]), 4),
            "gamma_T3": round(float(bp["gamma_T3"]), 4),
            "tier_gammas": {
                "T0": 1.00,
                "T1": round(float(bp["gamma_T1"]), 4),
                "T2": round(float(bp["gamma_T2"]), 4),
                "T3": round(float(bp["gamma_T3"]), 4),
            },
            "tau_h": round(float(bp["tau_h"]), 4),
            "calibrated": True,
        }
    )
    if "sliders" in calibrated:
        calibrated["sliders"]["alpha"]["default"] = calibrated["alpha"]
        calibrated["sliders"]["w_t"]["default"] = calibrated["w_t"]
        calibrated["sliders"]["w_d"]["default"] = calibrated["w_d"]

    final_stats = evaluate_concordance(assertions, calibrated)
    calibrated["calibration_meta"] = {
        "method": "optuna_tpe_constrained",
        "n_assertions": len(assertions),
        "n_trials": n_trials,
        **{k: round(v, 6) for k, v in final_stats.items()},
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(calibrated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return calibrated


def build_live_ci_anchor_checker() -> Callable[[Mapping[str, Any]], bool] | None:
    """Build a live full-corpus CI Gate ①④⑤ hard-constraint callback if full artifacts exist on disk."""
    from cento.constants import (
        BUCKETS_DIR,
        CORPUS_DB_PATH,
        DEFECT_FULL_HEZHANG,
        DEFECT_SUSPECT_HEZHANG,
        MODELS_DIR,
        STYLE_DANGJU,
        STYLE_FANDUI,
        STYLE_GONGDUI,
    )

    if not CORPUS_DB_PATH.is_file():
        return None
    if not all((BUCKETS_DIR / f"{b}_records.npy").is_file() for b in ("5_P", "5_Z", "7_P", "7_Z")):
        return None

    try:
        import sqlite3
        from cento.profile.profiler import LineProfiler
        from cento.recall.retriever import TriChannelRetriever
        from cento.scoring.scorer import CoupletScorer
    except Exception:
        return None

    try:
        profiler = LineProfiler()
        retriever = TriChannelRetriever(buckets_dir=BUCKETS_DIR)
        scorer = CoupletScorer()
    except Exception:
        return None

    reranker = None
    rerank_onnx = MODELS_DIR / "reranker_int8.onnx"
    if rerank_onnx.is_file():
        try:
            from cento.rerank.infer import OnnxReranker

            reranker = OnnxReranker(model_path=rerank_onnx)
        except Exception:
            reranker = None

    # Pre-profile & pre-recall CI Anchor ① once so each Optuna trial evaluates in <0.5ms!
    q_tianma = profiler.profile_line("天馬來出月支窟")
    batch_tianma = retriever.retrieve(q_tianma)
    cands_tianma = batch_tianma.candidates

    conn = sqlite3.connect(f"file:{CORPUS_DB_PATH}?mode=ro", uri=True)
    try:
        lids = [c.line_id for c in cands_tianma]
        if lids:
            ph = ",".join("?" * len(lids))
            rows = conn.execute(
                f"SELECT line_id, poem_id, norm_text FROM lines WHERE line_id IN ({ph})",
                lids,
            ).fetchall()
            meta = {int(r[0]): (int(r[1]), str(r[2])) for r in rows}
            for c in cands_tianma:
                if c.line_id in meta:
                    c.poem_id, c.norm_text = meta[c.line_id]
                    c.text_trad = c.norm_text
    finally:
        conn.close()

    rr_tianma = (
        reranker.score_pairs(q_tianma, cands_tianma, ccpoem_cos=[c.ccpoem_cos for c in cands_tianma])
        if reranker is not None and cands_tianma
        else None
    )

    # Pre-profile CI Gates ④ & ⑤ pairs
    p_duyou_u = profiler.profile_line("獨有英雄驅虎豹")
    p_duyou_d = profiler.profile_line("更無豪傑怕熊羆")
    rr_duyou = (
        reranker.score_couplet(p_duyou_u, p_duyou_d, retriever.compute_pair_cosine(p_duyou_u, p_duyou_d))
        if reranker is not None
        else None
    )

    p_chan_u = profiler.profile_line("蟬噪林逾靜")
    p_chan_d = profiler.profile_line("鳥鳴山更幽")
    cos_chan = retriever.compute_pair_cosine(p_chan_u, p_chan_d)
    rr_chan = reranker.score_couplet(p_chan_u, p_chan_d, cos_chan) if reranker is not None else None

    p_anti_u = profiler.profile_line("身無彩鳳雙飛翼")
    p_anti_d = profiler.profile_line("心有靈犀一點通")
    cos_anti = retriever.compute_pair_cosine(p_anti_u, p_anti_d)
    rr_anti = reranker.score_couplet(p_anti_u, p_anti_d, cos_anti) if reranker is not None else None

    # v0.5.0 Poetic Gates (Issue #10 Bug 1, 2, 4, 5)
    p_shan_u = profiler.profile_line("山光悅鳥性")
    p_shan_d = profiler.profile_line("潭影空人心")
    rr_shan = (
        reranker.score_couplet(p_shan_u, p_shan_d, retriever.compute_pair_cosine(p_shan_u, p_shan_d))
        if reranker is not None
        else None
    )

    p_heren_u = profiler.profile_line("何人左手作右字")
    heren_true_p = [
        profiler.profile_line(t) for t in ("無騎北將服南官", "不見前賢畏後生", "莫似北客歌南風")
    ]
    heren_true_rr = [
        reranker.score_couplet(p_heren_u, pd, retriever.compute_pair_cosine(p_heren_u, pd))
        if reranker is not None
        else None
        for pd in heren_true_p
    ]
    p_xizhou_d = profiler.profile_line("繫肘方書識是非")
    rr_xizhou = (
        reranker.score_couplet(p_heren_u, p_xizhou_d, retriever.compute_pair_cosine(p_heren_u, p_xizhou_d))
        if reranker is not None
        else None
    )

    retriever.close()

    def _check(cand_weights: Mapping[str, Any]) -> bool:
        # Gate ①: "天馬來出月支窟" -> "春風飲餞灞陵原" in Top-10 (cross-poem), T3, zero defects!
        ranked = scorer.score_candidates(
            q_tianma,
            cands_tianma,
            rerank_outputs=rr_tianma,
            weights_override=cand_weights,
            top_k=100,
        )
        cross_poem = [r for r in ranked if not r["is_same_poem"]]
        top10 = cross_poem[:10]
        hit = next((r for r in top10 if r["text_trad"] == "春風飲餞灞陵原"), None)
        if hit is None or hit["tier"] != "T3" or len(hit["defects"]) != 0:
            return False

        # Gate ④a: "獨有英雄驅虎豹 / 更無豪傑怕熊羆" -> 全句合掌
        exp_hz = scorer.explain_pair(
            p_duyou_u, p_duyou_d, rerank_out=rr_duyou, weights_override=cand_weights
        )
        if DEFECT_FULL_HEZHANG not in exp_hz["defects"]:
            return False

        # Gate ④b: "蟬噪林逾靜 / 鳥鳴山更幽" -> 疑似合掌 ONLY, not 全句合掌, high score
        exp_ch = scorer.explain_pair(
            p_chan_u, p_chan_d, rerank_out=rr_chan, ccpoem_cos=cos_chan, weights_override=cand_weights
        )
        if DEFECT_FULL_HEZHANG in exp_ch["defects"] or DEFECT_SUSPECT_HEZHANG not in exp_ch["defects"]:
            return False
        if exp_ch["total_score"] <= exp_hz["total_score"]:
            return False

        # Gate ⑤: "身無彩鳳雙飛翼 / 心有靈犀一點通" -> 反对 + bonus_anti > 0, zero Hezhang
        exp_an = scorer.explain_pair(
            p_anti_u, p_anti_d, rerank_out=rr_anti, ccpoem_cos=cos_anti, weights_override=cand_weights
        )
        if (
            STYLE_FANDUI not in exp_an["styles"]
            or exp_an["bonus_anti"] <= 0.0
            or DEFECT_FULL_HEZHANG in exp_an["defects"]
        ):
            return False

        # v0.5.0 Gate: `山光悅鳥性 / 潭影空人心` -> `工对`, and symmetric `當句對` beats non-self-paired `繫肘方書識是非`
        exp_shan = scorer.explain_pair(
            p_shan_u, p_shan_d, rerank_out=rr_shan, weights_override=cand_weights
        )
        if STYLE_GONGDUI not in exp_shan["styles"]:
            return False

        exp_xz = scorer.explain_pair(
            p_heren_u, p_xizhou_d, rerank_out=rr_xizhou, weights_override=cand_weights
        )
        for pd_dj, rr_dj in zip(heren_true_p, heren_true_rr):
            exp_dj = scorer.explain_pair(
                p_heren_u, pd_dj, rerank_out=rr_dj, weights_override=cand_weights
            )
            if STYLE_DANGJU not in exp_dj["styles"] or exp_dj["total_score"] <= exp_xz["total_score"]:
                return False

        return True

    return _check


def _main() -> None:
    import argparse
    from cento.constants import DATASETS_DIR

    parser = argparse.ArgumentParser(description="Run Stage S6 M6 Optuna Constrained Pairwise Calibration.")
    parser.add_argument(
        "--pairs",
        type=Path,
        default=DATASETS_DIR / "calibration_pairs.json",
        help="Path to M3/M5 pairwise calibration assertions JSON.",
    )
    parser.add_argument("--output", type=Path, default=WEIGHTS_JSON_PATH)
    parser.add_argument("--trials", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assertions: list[CalibrationAssertion] = []
    if args.pairs.is_file():
        assertions.extend(load_calibration_assertions(args.pairs))
    if len(assertions) < 2000:
        supplement = build_synthetic_multi_dim_assertions(
            n_total=max(400, 2000 - len(assertions)),
            seed=args.seed,
        )
        assertions.extend(supplement)

    live_checker = build_live_ci_anchor_checker()
    calibrated = calibrate_weights(
        assertions,
        hard_anchor_check=live_checker,
        n_trials=args.trials,
        seed=args.seed,
        base_weights_path=args.output,
        output_path=args.output,
    )
    print(
        f"Stage S6 Optuna calibration complete ({len(assertions)} assertions, "
        f"live_ci_check={live_checker is not None}):",
        json.dumps(calibrated["calibration_meta"], ensure_ascii=False),
    )


if __name__ == "__main__":
    _main()
