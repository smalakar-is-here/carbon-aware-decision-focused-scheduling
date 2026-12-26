import copy
import torch
from .hv_loss import truth_hv_loss
from .reinforce import sample_forecast, reinforce_loss
from .regret import expected_preference_regret
from .oracle import tiny_exhaustive_oracle
from evaluation.direct_recompute import direct_f1, direct_f2, direct_f3, direct_f4
from evaluation.normalization import normalize
from archive.pareto import update
from models.carbon_trace import CarbonTrace


def scenario_with_forecast(forecast_hat, scenario):
    """Return a scenario carrying the supplied forecast while preserving truth."""
    if torch.is_tensor(forecast_hat):
        f = forecast_hat.detach().cpu()
        if f.ndim == 3:
            f = f[0]
        if f.ndim != 2:
            raise ValueError("forecast_hat must be [H, K] or [1, H, K]")
        forecast = {
            (k, t): float(f[t, k])
            for k in range(f.shape[1])
            for t in range(f.shape[0])
        }
    else:
        forecast = dict(forecast_hat)
    sc = copy.copy(scenario)
    sc.carbon = CarbonTrace(realised=dict(scenario.carbon.realised), forecast=forecast)
    return sc


def execute_forecast_decision(forecast, truth, scenario, decoder, z):
    """Generate the decision from forecast only, then evaluate it using truth."""
    sc_forecast = scenario_with_forecast(forecast, scenario)
    # The decoder sees only the forecast scenario.  Realized truth is injected
    # into a separate evaluation-only view after the discrete decision is made.
    decision = decoder(z, sc_forecast)
    if decision is None:
        raise RuntimeError("infeasible decision")

    realised = dict(truth) if truth is not None else dict(scenario.carbon.realised)
    sc_eval = copy.copy(sc_forecast)
    sc_eval.carbon = CarbonTrace(
        realised=realised,
        forecast=dict(sc_forecast.carbon.forecast),
    )

    vals = [
        direct_f1(decision, sc_eval, truth=True),
        direct_f2(decision, sc_eval),
        direct_f3(decision, sc_eval),
        direct_f4(decision, sc_eval),
    ]
    norm = normalize(vals, sc_eval)
    truth_budget = float(sc_eval.carbon_budget)
    archive = update([], tuple(norm)) if vals[0] <= truth_budget else []
    return {
        "decision": decision,
        "truth_objectives": vals,
        "normalized": norm,
        "archive": archive,
        "A_true": archive,
        "forecast_scenario": sc_forecast,
        "evaluation_scenario": sc_eval,
        "truth_carbon": realised,
    }


def _validate_quality_weights(w_HV, w_P):
    w_HV = float(w_HV)
    w_P = float(w_P)
    if w_HV < 0 or w_P < 0 or abs(w_HV + w_P - 1.0) > 1e-9:
        raise ValueError("weights must be non-negative and sum to 1")
    return w_HV, w_P


def combined_quality(L_HV, L_pref, w_HV=0.5, w_P=0.5):
    w_HV, w_P = _validate_quality_weights(w_HV, w_P)
    L_HV = float(L_HV)
    L_pref = float(L_pref)
    if not (0.0 <= L_HV <= 1.0 and 0.0 <= L_pref <= 1.0):
        raise ValueError("loss terms must lie in [0,1]")
    return float(w_HV * L_HV + w_P * L_pref)


def decision_quality(result, eta=0.01, L_pref=None, w_HV=1.0, w_P=0.0):
    """M2-compatible decision quality, with optional combined Q."""
    w_HV, w_P = _validate_quality_weights(w_HV, w_P)
    L_HV = truth_hv_loss(result["archive"], eta=eta)
    if w_P > 0 and L_pref is None:
        raise ValueError("L_pref is required when w_P > 0")
    if w_P == 0:
        return float(L_HV)
    return combined_quality(L_HV, float(L_pref), w_HV=w_HV, w_P=w_P)


def preference_aware_decision_quality(
    result,
    scenario=None,
    alpha=(1.0, 1.0, 1.0, 1.0),
    n_samples=8,
    seed=42,
    eta=0.01,
    w_HV=0.5,
    w_P=0.5,
    eps_z=1e-8,
    max_candidates=200000,
):
    """Compute actual M3 preference-aware quality from a truth archive.

    This is the M3 integration point:
    A_true -> Dirichlet rho -> tiny exhaustive oracle -> regret -> L_pref
    -> L_HV + combined Q.
    """
    w_HV, w_P = _validate_quality_weights(w_HV, w_P)
    if w_P <= 0:
        raise ValueError("M3 preference-aware quality requires w_P > 0")
    sc = scenario if scenario is not None else result.get("forecast_scenario")
    if sc is None:
        raise ValueError("scenario is required for preference-aware quality")
    forecast = dict(sc.carbon.forecast)
    truth = dict(result.get("truth_carbon", sc.carbon.realised))
    A_true = result.get("A_true", result.get("archive", []))

    def oracle_for_rho(rho):
        return tiny_exhaustive_oracle(
            sc.workflow,
            sc,
            forecast,
            truth,
            rho,
            max_candidates=max_candidates,
        )

    pref = expected_preference_regret(
        A_true=A_true,
        alpha=alpha,
        oracle_fn=oracle_for_rho,
        n_samples=n_samples,
        seed=seed,
        eps_z=eps_z,
    )
    L_HV = truth_hv_loss(A_true, eta=eta)
    Q = combined_quality(L_HV, pref["mean"], w_HV=w_HV, w_P=w_P)
    return {
        "Q": Q,
        "L_HV": float(L_HV),
        "L_pref": float(pref["mean"]),
        "preference": pref,
        "A_true": list(A_true),
        "archive": list(result.get("archive", [])),
        "weights": {"w_HV": w_HV, "w_P": w_P},
    }


def prediction_loss(forecast_hat_logits, target, kappa_r=1.0, ci_max=1.0):
    """Frozen F14-style prediction loss on the bounded physical forecast."""
    k = max(float(kappa_r), 1e-8)
    mu_c = float(ci_max) * torch.sigmoid(forecast_hat_logits)
    return torch.sqrt(torch.mean((mu_c - target) ** 2) + 1e-12) / k


def dfl_loss_from_sample(
    mu,
    y,
    log_prob,
    result,
    alpha=0.5,
    beta=0.5,
    baseline=0.0,
    kappa_r=1.0,
    target=None,
    ci_max=1.0,
    decision_w_HV=1.0,
    decision_w_P=0.0,
    preference_alpha=(1.0, 1.0, 1.0, 1.0),
    preference_samples=8,
    preference_seed=42,
):
    if target is None:
        lpred = torch.zeros((), dtype=mu.dtype, device=mu.device)
    else:
        lpred = prediction_loss(mu, target, kappa_r, ci_max)

    if decision_w_P > 0:
        m3 = preference_aware_decision_quality(
            result,
            scenario=result.get("forecast_scenario"),
            alpha=preference_alpha,
            n_samples=preference_samples,
            seed=preference_seed,
            w_HV=decision_w_HV,
            w_P=decision_w_P,
        )
        result["_preference_quality"] = m3
        q = m3["Q"]
    else:
        q = decision_quality(result, w_HV=decision_w_HV, w_P=decision_w_P)

    lq = reinforce_loss(q, log_prob, baseline=baseline)
    total = float(alpha) * lpred + float(beta) * lq
    return total, lpred.detach(), torch.as_tensor(q, dtype=mu.dtype, device=mu.device)


def train_step(
    model,
    optimizer,
    history,
    target,
    scenario,
    decoder,
    z,
    sigma=0.1,
    alpha=0.5,
    beta=0.5,
    baseline=0.0,
    ci_max=1.0,
    decision_w_HV=1.0,
    decision_w_P=0.0,
    preference_alpha=(1.0, 1.0, 1.0, 1.0),
    preference_samples=8,
    preference_seed=42,
):
    optimizer.zero_grad()
    mu = model(history)
    y, log_prob = sample_forecast(mu, sigma)
    cmax = float(ci_max)
    chat = cmax * torch.sigmoid(y)
    result = execute_forecast_decision(chat, scenario.carbon.realised, scenario, decoder, z)
    total, lpred, q = dfl_loss_from_sample(
        mu,
        y,
        log_prob,
        result,
        alpha,
        beta,
        baseline,
        1.0,
        target,
        ci_max=float(ci_max),
        decision_w_HV=decision_w_HV,
        decision_w_P=decision_w_P,
        preference_alpha=preference_alpha,
        preference_samples=preference_samples,
        preference_seed=preference_seed,
    )
    total.backward()
    optimizer.step()
    return {
        "loss": float(total.detach()),
        "prediction_loss": float(lpred),
        "Q": float(q),
        "mu": mu.detach(),
        "sample": y.detach(),
        "forecast": chat.detach(),
        "result": result,
    }


def rmse_train_step(model, optimizer, history, target):
    optimizer.zero_grad()
    pred = model(history)
    loss = torch.mean((pred - target) ** 2)
    loss.backward()
    optimizer.step()
    return float(loss.detach()), pred.detach()


def rmse_loss(forecast_hat, target):
    return torch.mean((forecast_hat-target)**2)


def forecast_dependent_decision_loss(forecast_hat, truth_objectives, decision=None):
    raise RuntimeError('Obsolete non-decision-focused loss. Use dfl_loss_from_sample with the frozen REINFORCE path.')


def decision_focused_loss(truth_objectives):
    raise RuntimeError('Legacy interface-only loss removed from DFL training path.')
