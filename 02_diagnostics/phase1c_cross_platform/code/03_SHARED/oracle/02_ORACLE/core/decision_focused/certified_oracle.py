"""Certified MILP reference solver for frozen CarbonLGMH F24.

This module is analysis/experiment infrastructure for RQ1/RQ2.  It does not
change F22--F28.

Comparison domain (v4.1-FRZ erratum E4, eqs. (40)-(41)): the oracle minimises
over X_true(c_hat, c) = {x in X(c_hat) : f1(x; c) <= B_CO2}, i.e. schedules that
satisfy every forecast-time hard constraint *and* the realised-carbon budget.
The scheduler itself keeps only the forecast-time budget; the truth-budget row
exists only inside this oracle.  If X_true is empty the oracle is UNDEFINED
(v4.1-FRZ Sec. 24): status ``UNDEFINED_EMPTY_TRUTH_FEASIBLE_DOMAIN``, no value,
``accepted_for_regret=False``.  No substitute convention is applied.

[2026-11-27 working-branch change: the 2026-10-03 package constrained only
X(c_hat), i.e. the pre-erratum audit F24 domain.]

The solver uses scipy.optimize.milp (HiGHS) and exposes both a feasible
incumbent upper bound and the solver's certified dual lower bound.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from decision_focused.preference import g_rho
from evaluation.normalization import bounds as normalization_bounds, normalize
from evaluation.objectives import direct_f1, direct_f2, direct_f3, direct_f4
from models.carbon_trace import CarbonTrace
from scheduler.state import Schedule, check_constraints


@dataclass(frozen=True)
class OracleConfig:
    time_limit_seconds: float = 30.0
    mip_rel_gap: float = 1e-8
    accepted_relative_gap: float = 1e-6
    gap_epsilon: float = 1e-12
    presolve: bool = True

    def validate(self) -> None:
        if not (self.time_limit_seconds > 0 and math.isfinite(self.time_limit_seconds)):
            raise ValueError("time_limit_seconds must be positive and finite")
        if self.mip_rel_gap < 0 or not math.isfinite(self.mip_rel_gap):
            raise ValueError("mip_rel_gap must be finite and non-negative")
        if self.accepted_relative_gap < 0 or not math.isfinite(self.accepted_relative_gap):
            raise ValueError("accepted_relative_gap must be finite and non-negative")
        if self.gap_epsilon <= 0:
            raise ValueError("gap_epsilon must be positive")


def _scenario_view(workflow, scenario, forecast_carbon, truth_carbon):
    sc = type("OracleScenarioView", (), {})()
    sc.workflow = workflow
    sc.machines = scenario.machines
    sc.delta = scenario.delta
    sc.horizon = scenario.horizon
    sc.carbon_budget = scenario.carbon_budget
    sc.ci_max = getattr(scenario, "ci_max", 1.0)
    sc.carbon = CarbonTrace(realised=dict(truth_carbon), forecast=dict(forecast_carbon))
    return sc


def _option_payload(sc):
    """Return all legal horizon-fitting (task,machine,start) binary options."""
    options: List[Tuple[int, int, int, int]] = []
    by_task: Dict[int, List[int]] = {int(i): [] for i in sc.workflow.tasks}
    for i in sc.workflow.tasks:
        task = sc.workflow.tasks[i]
        slots = task.slots(sc.delta)
        for j in range(len(sc.machines)):
            if j not in slots:
                continue
            q = int(slots[j])
            if q <= 0 or q > sc.horizon:
                continue
            for st in range(sc.horizon - q + 1):
                idx = len(options)
                options.append((int(i), int(j), int(st), q))
                by_task[int(i)].append(idx)
    return options, by_task


def _energy_coeff(sc, i, j, q):
    m = sc.machines[j]
    return (float(m.power[i]) / 1000.0) * float(m.pue) * float(q) * float(sc.delta)


def _carbon_coeff(sc, i, j, st, q, carbon):
    m = sc.machines[j]
    return sum(
        (float(m.power[i]) / 1000.0)
        * float(m.pue)
        * float(sc.delta)
        * float(carbon[(m.region, t)])
        for t in range(st, st + q)
    )


def _build_milp(sc, rho):
    rho = np.asarray(rho, dtype=float)
    if rho.shape != (4,) or np.any(rho < 0) or not np.isclose(rho.sum(), 1.0, atol=1e-10):
        raise ValueError("rho must be a four-vector on the probability simplex")

    options, by_task = _option_payload(sc)
    if not options or any(not by_task[int(i)] for i in sc.workflow.tasks):
        raise ValueError("at least one task has no horizon-fitting machine/start option")

    nx = len(options)
    cmax_idx = nx
    nvar = nx + 1
    U1, U2, U3, U4 = [float(x) for x in normalization_bounds(sc)]

    c = np.zeros(nvar, dtype=float)
    for idx, (i, j, st, q) in enumerate(options):
        truth_carbon = _carbon_coeff(sc, i, j, st, q, sc.carbon.realised)
        energy = _energy_coeff(sc, i, j, q)
        sla = 1.0 if st + q > int(sc.workflow.tasks[i].deadline) else 0.0
        c[idx] = (
            rho[0] * truth_carbon / U1
            + rho[1] * energy / U2
            + rho[2] * (sla / U3) / len(sc.workflow.tasks)
        )
    # Cmax is represented in slots; f4 = delta * Cmax.
    c[cmax_idx] = rho[3] * float(sc.delta) / U4

    rows: List[Dict[int, float]] = []
    lb: List[float] = []
    ub: List[float] = []

    def add(coeffs: Mapping[int, float], lo=-np.inf, hi=np.inf):
        rows.append(dict(coeffs)); lb.append(float(lo)); ub.append(float(hi))

    # Assignment exactly once.
    for i in sc.workflow.tasks:
        add({idx: 1.0 for idx in by_task[int(i)]}, 1.0, 1.0)

    # Precedence: C_a <= S_b.
    for a, b in sc.workflow.edges:
        coeffs: Dict[int, float] = {}
        for idx in by_task[int(a)]:
            _, _, st, q = options[idx]
            coeffs[idx] = coeffs.get(idx, 0.0) + float(st + q)
        for idx in by_task[int(b)]:
            _, _, st, _ = options[idx]
            coeffs[idx] = coeffs.get(idx, 0.0) - float(st)
        add(coeffs, -np.inf, 0.0)

    # Time-indexed cumulative capacity.
    for j, machine in enumerate(sc.machines):
        for t in range(sc.horizon):
            coeffs = {}
            for idx, (i, jj, st, q) in enumerate(options):
                if jj == j and st <= t < st + q:
                    coeffs[idx] = float(sc.workflow.tasks[i].demand)
            if coeffs:
                add(coeffs, -np.inf, float(machine.capacity))

    # Forecast-carbon hard budget.
    coeffs = {
        idx: _carbon_coeff(sc, i, j, st, q, sc.carbon.forecast)
        for idx, (i, j, st, q) in enumerate(options)
    }
    add(coeffs, -np.inf, float(sc.carbon_budget))

    # Realised-carbon budget: restricts the oracle to X_true(c_hat, c)
    # (v4.1-FRZ E4, eq. (40)).  Oracle-only; never used by the scheduler.
    coeffs = {
        idx: _carbon_coeff(sc, i, j, st, q, sc.carbon.realised)
        for idx, (i, j, st, q) in enumerate(options)
    }
    add(coeffs, -np.inf, float(sc.carbon_budget))

    # Makespan variable >= each selected task completion.
    for i in sc.workflow.tasks:
        coeffs = {cmax_idx: -1.0}
        for idx in by_task[int(i)]:
            _, _, st, q = options[idx]
            coeffs[idx] = float(st + q)
        add(coeffs, -np.inf, 0.0)

    # Sparse constraint matrix.
    rr=[]; cc=[]; dd=[]
    for r, coeffs in enumerate(rows):
        for k, val in coeffs.items():
            if val != 0:
                rr.append(r); cc.append(k); dd.append(float(val))
    A = csr_matrix((dd, (rr, cc)), shape=(len(rows), nvar), dtype=float)
    cons = LinearConstraint(A, np.asarray(lb), np.asarray(ub))

    lower = np.zeros(nvar, dtype=float)
    upper = np.ones(nvar, dtype=float)
    upper[cmax_idx] = float(sc.horizon)
    integrality = np.zeros(nvar, dtype=int)
    integrality[:nx] = 1
    return c, integrality, Bounds(lower, upper), cons, options, by_task, cmax_idx


def _schedule_from_solution(x: np.ndarray, options, by_task) -> Schedule:
    s = Schedule()
    for i, indices in by_task.items():
        vals = [(float(x[idx]), idx) for idx in indices]
        _, chosen = max(vals, key=lambda z: (z[0], -z[1]))
        ii, j, st, _ = options[chosen]
        if ii != i:
            raise RuntimeError("oracle solution indexing corruption")
        s.assignment[int(i)] = int(j)
        s.start[int(i)] = int(st)
    return s


def certified_preference_oracle(
    workflow,
    scenario,
    forecast_carbon,
    truth_carbon,
    rho,
    config: OracleConfig = OracleConfig(),
):
    """Solve frozen F24 with a MILP and return incumbent + certified lower bound.

    UB is the scalarized value of the returned feasible schedule. LB is HiGHS'
    MIP dual bound. For minimization, LB <= z* <= UB when a feasible incumbent
    and finite dual bound are available.
    """
    config.validate()
    sc = _scenario_view(workflow, scenario, forecast_carbon, truth_carbon)
    c, integrality, var_bounds, constraints, options, by_task, cmax_idx = _build_milp(sc, rho)
    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=var_bounds,
        constraints=constraints,
        options={
            "time_limit": float(config.time_limit_seconds),
            "mip_rel_gap": float(config.mip_rel_gap),
            "presolve": bool(config.presolve),
            "disp": False,
        },
    )
    elapsed = time.perf_counter() - t0

    schedule = None
    objectives = None
    normalized = None
    ub_value = None
    hard_violations = None
    objective_agreement_error = None
    if getattr(res, "x", None) is not None:
        schedule = _schedule_from_solution(np.asarray(res.x), options, by_task)
        hard_violations = check_constraints(schedule, sc, forecast=True, partial=False)
        if hard_violations:
            raise RuntimeError(
                "MILP returned a schedule violating frozen hard constraints: "
                + ",".join(v.name for v in hard_violations)
            )
        truth_f1 = float(direct_f1(schedule, sc, truth=True))
        if truth_f1 > float(sc.carbon_budget) + 1e-9:
            raise RuntimeError(
                "MILP returned a schedule outside X_true(c_hat, c): "
                f"truth carbon {truth_f1} > B_CO2 {sc.carbon_budget}"
            )
        objectives = [
            float(direct_f1(schedule, sc, truth=True)),
            float(direct_f2(schedule, sc)),
            float(direct_f3(schedule, sc)),
            float(direct_f4(schedule, sc)),
        ]
        normalized = [float(v) for v in normalize(objectives, sc)]
        ub_value = float(g_rho(normalized, rho))
        objective_agreement_error = abs(ub_value - float(res.fun)) if res.fun is not None else None
        if objective_agreement_error is not None and objective_agreement_error > 1e-7:
            raise RuntimeError(
                f"oracle direct-objective mismatch: direct={ub_value}, milp={res.fun}"
            )

    lb_value = getattr(res, "mip_dual_bound", None)
    lb_value = float(lb_value) if lb_value is not None and np.isfinite(lb_value) else None
    absolute_gap = None
    relative_gap = None
    if ub_value is not None and lb_value is not None:
        # Numerical tolerance can make the dual bound infinitesimally above the
        # incumbent. Clamp only the reporting gap, not either certified bound.
        absolute_gap = max(0.0, ub_value - lb_value)
        relative_gap = absolute_gap / max(abs(ub_value), float(config.gap_epsilon))

    status_map = {
        0: "OPTIMAL",
        1: "LIMIT_REACHED",
        2: "INFEASIBLE",
        3: "UNBOUNDED",
        4: "SOLVER_ERROR",
    }
    status = status_map.get(int(res.status), f"STATUS_{res.status}")
    if status == "INFEASIBLE":
        # Every hard constraint row is exact, so MILP infeasibility means
        # X_true(c_hat, c) is empty: the oracle is undefined (v4.1-FRZ Sec. 24).
        status = "UNDEFINED_EMPTY_TRUTH_FEASIBLE_DOMAIN"
    accepted = bool(
        ub_value is not None
        and lb_value is not None
        and relative_gap is not None
        and relative_gap <= config.accepted_relative_gap
        and not hard_violations
    )

    return {
        "oracle_value": ub_value,
        "z_tilde": ub_value,
        "UB": ub_value,
        "LB": lb_value,
        "absolute_gap": absolute_gap,
        "relative_gap": relative_gap,
        "solver_reported_mip_gap": float(res.mip_gap) if getattr(res, "mip_gap", None) is not None else None,
        "status": status,
        "solver_status_code": int(res.status),
        "solver_message": str(res.message),
        "success": bool(res.success),
        "accepted_for_regret": accepted,
        "accepted_relative_gap": float(config.accepted_relative_gap),
        "runtime_seconds": float(elapsed),
        "node_count": int(res.mip_node_count) if getattr(res, "mip_node_count", None) is not None else None,
        "time_limit_seconds": float(config.time_limit_seconds),
        "mip_rel_gap_target": float(config.mip_rel_gap),
        "selected_solution": schedule,
        "objectives": objectives,
        "normalized_objectives": normalized,
        "hard_constraint_violations": [] if hard_violations is not None else None,
        "objective_agreement_error": objective_agreement_error,
        "variable_count": int(len(c)),
        "binary_variable_count": int(len(c) - 1),
        "constraint_count": int(constraints.A.shape[0]),
        "semantics": {
            "feasibility_carbon": "forecast hard constraints AND realised-carbon budget (X_true, v4.1-FRZ E4)",
            "objective_carbon": "truth",
            "empty_domain": "UNDEFINED_EMPTY_TRUTH_FEASIBLE_DOMAIN; no value; not accepted for regret",
            "bound_direction": "LB <= z_star <= UB",
            "approximate_regret_direction": "using UB=z_tilde>=z_star generally yields optimistic/lower regret than exact z_star",
        },
    }
