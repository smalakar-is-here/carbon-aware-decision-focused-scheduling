"""Deterministic tiny-instance reference oracle for V4.1-FRZ M3.

The exhaustive oracle is intentionally small-instance only.  It enumerates
all machine assignments and start times, validates the frozen scheduling
constraints under the forecast carbon trace, recomputes realized-truth
objectives, normalizes them, and minimizes the preference-conditioned
scalarization.
"""
from __future__ import annotations

from itertools import product

from evaluation.direct_recompute import direct_f1, direct_f2, direct_f3, direct_f4
from evaluation.normalization import normalize
from scheduler.state import Schedule, check_constraints
from decision_focused.preference import g_rho


def _candidate_count(workflow, scenario):
    count = 1
    for task_id in workflow.tasks:
        task = workflow.tasks[task_id]
        assignment_choices = len(scenario.machines)
        start_choices = sum(
            max(0, scenario.horizon - task.slots(scenario.delta)[j] + 1)
            for j in range(len(scenario.machines))
        )
        # This is only an upper-bound diagnostic because assignment/start are
        # enumerated jointly below.
        count *= max(1, start_choices)
    return count


def tiny_exhaustive_oracle(
    workflow,
    scenario,
    forecast_carbon,
    truth_carbon,
    rho,
    max_candidates=200000,
):
    """Enumerate a tiny scheduling decision space and return z*_rho.

    The search space contains every assignment/start-time combination that
    fits the horizon.  Candidates must satisfy every forecast-time hard
    constraint and the realised-carbon budget, i.e. lie in
    X_true(c_hat, c) (v4.1-FRZ erratum E4, eq. (40)); the scalarised truth
    objective is minimised over that set.  An empty X_true returns status
    UNDEFINED_EMPTY_TRUTH_FEASIBLE_DOMAIN with no value (v4.1-FRZ Sec. 24).
    [2026-11-27 working-branch change: previously minimised over X(c_hat) and
    returned 1.0 for an empty domain.]
    """
    if max_candidates <= 0:
        raise ValueError("max_candidates must be positive")

    # Work on a shallow scenario copy so forecast/truth traces can be supplied
    # explicitly without mutating the caller's scenario.
    class _ScenarioView:
        pass

    sc = _ScenarioView()
    sc.workflow = workflow
    sc.machines = scenario.machines
    sc.delta = scenario.delta
    sc.horizon = scenario.horizon
    sc.carbon_budget = scenario.carbon_budget

    class _CarbonView:
        pass

    cv = _CarbonView()
    cv.forecast = dict(forecast_carbon)
    cv.realised = dict(truth_carbon)
    sc.carbon = cv

    task_ids = list(workflow.tasks.keys())
    choices = []
    for i in task_ids:
        per_machine = []
        for j in range(len(sc.machines)):
            q = workflow.tasks[i].slots(sc.delta)[j]
            if q <= sc.horizon:
                per_machine.append((j, tuple(range(sc.horizon - q + 1))))
        if not per_machine:
            return {
                "oracle_value": None,
                "z_tilde": None,
                "gap": None,
                "status": "UNDEFINED_EMPTY_TRUTH_FEASIBLE_DOMAIN",
                "total_candidates": 0,
                "feasible_candidates": 0,
                "forecast_budget_rejected": 0,
                "truth_feasible_candidates": 0,
                "feasible": False,
                "selected_solution": None,
                "objectives": None,
                "normalized_objectives": None,
            }
        choices.append(per_machine)

    best = None
    total = 0
    feasible = 0
    budget_rejected = 0
    truth_feasible = 0

    per_task_options = [
        tuple((j, st) for j, starts in opts for st in starts)
        for opts in choices
    ]

    for candidate_tuple in product(*per_task_options):
        total += 1
        if total > max_candidates:
            raise ValueError(
                f"tiny oracle candidate space exceeds max_candidates={max_candidates}"
            )

        s = Schedule()
        for i, (j, st) in zip(task_ids, candidate_tuple):
            s.assignment[i] = int(j)
            s.start[i] = int(st)

        # Hard constraints are evaluated against forecast carbon because this
        # defines X(chat) in the frozen formulation.
        violations = check_constraints(s, sc, forecast=True, partial=False)
        if violations:
            if any(v.name == "carbon_budget" for v in violations):
                budget_rejected += 1
            continue

        feasible += 1
        truth_f1 = direct_f1(s, sc, truth=True)
        truth_f2 = direct_f2(s, sc)
        truth_f3 = direct_f3(s, sc)
        truth_f4 = direct_f4(s, sc)
        vals = [truth_f1, truth_f2, truth_f3, truth_f4]
        norm = normalize(vals, sc)
        scalar = g_rho(norm, rho)
        if truth_f1 > sc.carbon_budget:
            # Outside X_true(c_hat, c): not part of the oracle comparison
            # domain (v4.1-FRZ erratum E4, eq. (40)).
            continue
        truth_feasible += 1

        key = (float(scalar), tuple(norm), tuple(sorted(s.assignment.items())), tuple(sorted(s.start.items())))
        if best is None or key < best[0]:
            best = (key, s, vals, norm, float(scalar))

    if best is None:
        return {
            "oracle_value": None,
            "z_tilde": None,
            "gap": None,
            "status": "UNDEFINED_EMPTY_TRUTH_FEASIBLE_DOMAIN",
            "total_candidates": total,
            "feasible_candidates": feasible,
            "forecast_budget_rejected": budget_rejected,
            "truth_feasible_candidates": truth_feasible,
            "feasible": False,
            "selected_solution": None,
            "objectives": None,
            "normalized_objectives": None,
        }

    _, solution, objectives, normalized_objectives, z = best
    return {
        "oracle_value": z,
        "z_tilde": z,
        "gap": 0.0,
        "status": "OPTIMAL",
        "total_candidates": total,
        "feasible_candidates": feasible,
        "forecast_budget_rejected": budget_rejected,
        "truth_feasible_candidates": truth_feasible,
        "feasible": True,
        "selected_solution": solution,
        "objectives": objectives,
        "normalized_objectives": normalized_objectives,
    }


# Historical compatibility helper.  This is deliberately not used by the
# M3 integration path.
def exhaustive_preference_oracle(candidate_factory, rho, evaluator, validator=None):
    candidates = list(candidate_factory())
    if not candidates:
        return {"z_tilde": 1.0, "gap": 1.0, "budget": 0, "feasible": False}
    vals = []
    for candidate in candidates:
        if validator is not None and not validator(candidate):
            continue
        vals.append(evaluator(candidate, rho))
    if not vals:
        return {"z_tilde": 1.0, "gap": 1.0, "budget": len(candidates), "feasible": False}
    z = min(vals)
    return {"z_tilde": float(z), "gap": 0.0, "budget": len(candidates), "feasible": True}


# Original M3 helper name retained for compatibility.
def preference_oracle(candidates, rho, g):
    if not candidates:
        return {"z_tilde": 1.0, "gap": 1.0, "budget": 0, "feasible": False}
    vals = [g(c, rho) for c in candidates]
    return {"z_tilde": float(min(vals)), "gap": 0.0, "budget": len(candidates), "feasible": True}
