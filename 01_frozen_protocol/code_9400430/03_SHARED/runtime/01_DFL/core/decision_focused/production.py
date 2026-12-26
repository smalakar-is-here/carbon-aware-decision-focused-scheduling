"""Production archive DFL bridge for CarbonLGMH RQ1/RQ2 pre-campaign work.

This module replaces the M2/M3 smoke-only one-fixed-z execution path with the
actual population search.  It is not a campaign runner and performs no
confirmatory experiment by itself.
"""
from __future__ import annotations

import copy
from typing import Callable, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import torch

from decision_focused.preference import g_rho
from decision_focused.reinforce import reinforce_loss, sample_forecast
from evaluation.confirmatory_metrics import normalized_hypervolume
from evaluation.normalization import normalize
from evaluation.objectives import direct_f1, direct_f2, direct_f3, direct_f4
from models.carbon_trace import CarbonTrace
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler, HybridConfig
from scheduler.state import check_constraints


def _forecast_dict(forecast_hat):
    if torch.is_tensor(forecast_hat):
        f = forecast_hat.detach().cpu()
        if f.ndim == 3:
            if f.shape[0] != 1:
                raise ValueError("production DFL currently expects one forecast sample at a time")
            f = f[0]
        if f.ndim != 2:
            raise ValueError("forecast_hat must be [H,K] or [1,H,K]")
        return {(int(k), int(t)): float(f[t, k]) for t in range(f.shape[0]) for k in range(f.shape[1])}
    return {(int(k), int(t)): float(v) for (k, t), v in dict(forecast_hat).items()}


def _truth_nondominated(entries):
    feasible = [e for e in entries if e["truth_feasible"] and not e["truth_budget_violation"]]
    out = []
    for i, cand in enumerate(feasible):
        a = np.asarray(cand["truth_normalized"], dtype=float)
        dominated = False
        for j, other in enumerate(feasible):
            if i == j:
                continue
            b = np.asarray(other["truth_normalized"], dtype=float)
            if np.all(b <= a) and np.any(b < a):
                dominated = True
                break
        if not dominated:
            out.append(cand)
    return out


def execute_forecast_population_search(
    forecast_hat,
    truth_carbon,
    scenario,
    search_config: HybridConfig,
    search_seed: int,
    reference_directions=None,
    expected_decoder_evaluations: Optional[int] = None,
):
    """Forecast -> full CarbonLGMH search -> truth Pareto archive.

    The search scenario carries c_hat as forecast.  Truth is copied only into a
    post-search evaluation view.  This function never passes realized truth to
    the search objective or frozen decoder.
    """
    forecast = _forecast_dict(forecast_hat)
    sc_search = copy.deepcopy(scenario)
    sc_search.carbon = CarbonTrace(
        realised=dict(scenario.carbon.realised),  # retained structurally but search code uses forecast=False
        forecast=forecast,
    )

    scheduler = CarbonLGMHScheduler(
        sc_search,
        config=search_config,
        seed=int(search_seed),
        reference_directions=reference_directions,
    )
    run = scheduler.run()
    if expected_decoder_evaluations is not None and run.decoder_evaluations != int(expected_decoder_evaluations):
        raise RuntimeError(
            f"declared decoder-evaluation budget mismatch: expected {expected_decoder_evaluations}, "
            f"observed {run.decoder_evaluations}"
        )
    if not run.archive:
        raise RuntimeError("production CarbonLGMH search returned an empty archive")

    sc_eval = copy.deepcopy(sc_search)
    sc_eval.carbon = CarbonTrace(realised=dict(truth_carbon), forecast=forecast)
    truth_entries = []
    for idx, entry in enumerate(run.archive):
        schedule = entry.schedule
        truth_obj = [
            float(direct_f1(schedule, sc_eval, truth=True)),
            float(direct_f2(schedule, sc_eval)),
            float(direct_f3(schedule, sc_eval)),
            float(direct_f4(schedule, sc_eval)),
        ]
        truth_norm = [float(v) for v in normalize(truth_obj, sc_eval)]
        noncarbon_viol = [
            v for v in check_constraints(schedule, sc_eval, forecast=False, partial=False)
            if v.name != "carbon_budget"
        ]
        budget_violation = bool(truth_obj[0] > float(sc_eval.carbon_budget) + 1e-12)
        truth_entries.append({
            "archive_index": int(idx),
            "schedule": schedule,
            "forecast_objectives": [float(x) for x in entry.objective.tolist()],
            "forecast_normalized": [float(x) for x in entry.normalized.tolist()],
            "truth_objectives": truth_obj,
            "truth_normalized": truth_norm,
            "truth_feasible": len(noncarbon_viol) == 0,
            "truth_budget_violation": budget_violation,
            "truth_noncarbon_violations": [v.name for v in noncarbon_viol],
            "z": [float(x) for x in entry.z.tolist()],
        })

    truth_front = _truth_nondominated(truth_entries)
    normalized_points = [e["truth_normalized"] for e in truth_front]
    return {
        "search_run": run,
        "forecast_scenario": sc_search,
        "evaluation_scenario": sc_eval,
        "forecast_carbon": forecast,
        "truth_carbon": dict(truth_carbon),
        "forecast_archive_size": int(len(run.archive)),
        "truth_archive_all": truth_entries,
        "truth_front": truth_front,
        "A_true": normalized_points,
        "decoder_evaluations": int(run.decoder_evaluations),
    }


def archive_hv_loss(result, eta: float = 0.01) -> float:
    pts = result["A_true"]
    if not pts:
        return 1.0
    nhv = normalized_hypervolume(pts, eta=float(eta))
    return float(np.clip(1.0 - nhv, 0.0, 1.0))


def archive_preference_regret(
    result,
    rho_samples: Sequence[Sequence[float]],
    oracle_fn: Callable[[Sequence[float]], Mapping],
    eps_z: float = 1e-8,
):
    """F25/F26 over a supplied frozen preference support.

    Oracle results must expose an accepted certified reference; failures are
    explicit errors, never heuristic values.
    """
    A_true = result["A_true"]
    values = []
    oracle_records = []
    for rho in rho_samples:
        rec = dict(oracle_fn(rho))
        if rec.get("status") == "UNDEFINED_EMPTY_TRUTH_FEASIBLE_DOMAIN":
            # v4.1-FRZ Sec. 24: regret is undefined when X_true(c_hat, c) is
            # empty; fail closed rather than inventing a convention.
            raise RuntimeError(
                "preference regret undefined: empty truth-feasible comparison domain X_true(c_hat, c)"
            )
        if not rec.get("accepted_for_regret", False):
            raise RuntimeError(
                "certified preference oracle did not satisfy the predeclared acceptance gap"
            )
        z = rec.get("z_tilde", rec.get("oracle_value"))
        if z is None:
            raise RuntimeError("oracle returned no feasible upper-bound value")
        if not A_true:
            r = 1.0
        else:
            best = min(g_rho(p, rho) for p in A_true)
            denom = max(1.0 - float(z), float(eps_z))
            r = float(np.clip((best - float(z)) / denom, 0.0, 1.0))
        values.append(r)
        oracle_records.append(rec)
    if not values:
        raise ValueError("rho_samples must be non-empty")
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "max": float(arr.max()),
        "values": [float(x) for x in arr],
        "oracle_records": oracle_records,
        "n": int(arr.size),
    }


def production_quality(
    result,
    w_HV: float,
    w_P: float,
    rho_samples: Optional[Sequence[Sequence[float]]] = None,
    oracle_fn: Optional[Callable[[Sequence[float]], Mapping]] = None,
    eta: float = 0.01,
    eps_z: float = 1e-8,
):
    w_HV = float(w_HV); w_P = float(w_P)
    if w_HV < 0 or w_P < 0 or abs(w_HV + w_P - 1.0) > 1e-12:
        raise ValueError("w_HV and w_P must be non-negative and sum to one")
    lhv = archive_hv_loss(result, eta=eta)
    if w_P == 0:
        return {"Q": float(lhv), "L_HV": float(lhv), "L_pref": None, "preference": None}
    if rho_samples is None or oracle_fn is None:
        raise ValueError("preference support and certified oracle are required when w_P > 0")
    pref = archive_preference_regret(result, rho_samples, oracle_fn, eps_z=eps_z)
    q = w_HV * lhv + w_P * pref["mean"]
    return {"Q": float(q), "L_HV": float(lhv), "L_pref": float(pref["mean"]), "preference": pref}


def assert_carbon_scale_consistent(scenario, ci_max) -> float:
    """Fail closed unless the forecast bound and the normalisation bound agree and
    the premise of v4.1-FRZ P1 (0 <= c <= c_max) holds for the realised series.

    ``bounds()`` falls back to ``ci_max = 1.0`` and ``normalize()`` clips silently,
    while the certified oracle uses unclipped truth coefficients; a mismatch or an
    exceedance would therefore bias HV and regret without any error.  This guard
    does not choose c_max (owner decision DR-03); it only rejects inconsistent
    inputs.  Returns the validated bound.
    """
    c = float(ci_max)
    if not np.isfinite(c) or c <= 0:
        raise ValueError("ci_max must be a positive finite value")
    sc_c = getattr(scenario, "ci_max", None)
    if sc_c is None or not np.isclose(float(sc_c), c, rtol=0.0, atol=1e-12 * max(1.0, abs(c))):
        raise ValueError(
            f"ci_max={c} disagrees with scenario.ci_max={sc_c}: forecast scale and "
            "normalisation bound U1 = ci_max * U2 must use the same c_max")
    vals = np.asarray([float(v) for v in scenario.carbon.realised.values()], dtype=float)
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        raise ValueError("realised carbon must be non-empty and finite")
    if vals.min() < 0:
        raise ValueError("realised carbon must be non-negative")
    if vals.max() > c:
        raise ValueError(
            f"realised carbon max {vals.max()} exceeds ci_max={c}; P1 premise violated "
            "(normalisation would clip truth carbon silently, the oracle would not)")
    return c


def production_reinforce_step(
    model,
    optimizer,
    history,
    target,
    scenario,
    search_config: HybridConfig,
    search_seed: int,
    sigma_f: float,
    alpha: float,
    beta: float,
    kappa_r: float,
    ci_max: float,
    w_HV: float,
    w_P: float,
    baseline: float = 0.0,
    rho_samples=None,
    oracle_fn=None,
    eta: float = 0.01,
    expected_decoder_evaluations: Optional[int] = None,
):
    """One production DFL update through the score-function path only."""
    assert_carbon_scale_consistent(scenario, ci_max)
    optimizer.zero_grad()
    mu = model(history)
    y, log_prob = sample_forecast(mu, sigma_f)
    chat = float(ci_max) * torch.sigmoid(y)

    # The discrete search consumes detached numeric c_hat through _forecast_dict;
    # no scheduler operation is placed on the autograd path.
    result = execute_forecast_population_search(
        chat,
        scenario.carbon.realised,
        scenario,
        search_config,
        search_seed,
        expected_decoder_evaluations=expected_decoder_evaluations,
    )
    quality = production_quality(
        result,
        w_HV=w_HV,
        w_P=w_P,
        rho_samples=rho_samples,
        oracle_fn=oracle_fn,
        eta=eta,
    )

    mu_c = float(ci_max) * torch.sigmoid(mu)
    pred_loss = torch.sqrt(torch.mean((mu_c - target) ** 2) + 1e-12) / max(float(kappa_r), 1e-8)
    q_loss = reinforce_loss(quality["Q"], log_prob, baseline=baseline)
    total = float(alpha) * pred_loss + float(beta) * q_loss
    total.backward()
    optimizer.step()
    return {
        "loss": float(total.detach()),
        "prediction_loss": float(pred_loss.detach()),
        "Q": float(quality["Q"]),
        "L_HV": quality["L_HV"],
        "L_pref": quality["L_pref"],
        "forecast": chat.detach(),
        "result": result,
        "log_prob_requires_grad": bool(log_prob.requires_grad),
    }
