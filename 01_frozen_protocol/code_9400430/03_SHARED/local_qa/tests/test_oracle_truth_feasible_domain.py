"""Regression tests for v4.1-FRZ erratum E4 (eqs. (40)-(41)) and the Sec. 24
empty-domain rule in the preference oracle.  Engineering fixtures only: no
CO2Map data, no campaign, no H1/H5."""
import sys
from pathlib import Path

import pytest

ORACLE_CORE = Path(__file__).resolve().parents[2] / "oracle" / "02_ORACLE" / "core"


@pytest.fixture(scope="module")
def oracle_mods():
    # The oracle package ships its own core copy; import it in isolation.
    saved = {k: v for k, v in sys.modules.items()
             if k.split(".")[0] in {"decision_focused", "evaluation", "models", "scheduler"}}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(ORACLE_CORE))
    try:
        from decision_focused.certified_oracle import OracleConfig, certified_preference_oracle
        from decision_focused.oracle import tiny_exhaustive_oracle
        from models.carbon_trace import CarbonTrace
        from models.machine import Machine
        from models.scenario import Scenario
        from models.workflow import Task, Workflow
        from evaluation.objectives import direct_f1
        yield dict(OracleConfig=OracleConfig, milp=certified_preference_oracle,
                   tiny=tiny_exhaustive_oracle, CarbonTrace=CarbonTrace, Machine=Machine,
                   Scenario=Scenario, Task=Task, Workflow=Workflow, direct_f1=direct_f1)
    finally:
        sys.path.remove(str(ORACLE_CORE))
        for k in [k for k in sys.modules if k.split(".")[0] in {"decision_focused", "evaluation", "models", "scheduler"}]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_production_regret_fails_closed_on_undefined_oracle():
    from decision_focused.production import archive_preference_regret
    result = {"A_true": [(0.1, 0.1, 0.0, 0.5)]}
    undefined = lambda rho: {"status": "UNDEFINED_EMPTY_TRUTH_FEASIBLE_DOMAIN", "z_tilde": None,
                             "accepted_for_regret": False}
    with pytest.raises(RuntimeError, match="undefined"):
        archive_preference_regret(result, [[0.25, 0.25, 0.25, 0.25]], undefined)


def _scenario(m, budget):
    """One 1-slot task, two machines, horizon 3.  Forecast is flat and low, so
    every placement is forecast-feasible.  Truth is high except machine 0 at
    slots 1-2.  Energy per placement is 1 W/1000 * 1 h = 0.001 kWh."""
    task = m["Task"](0, {0: 1, 1: 1}, 1, 3)
    wf = m["Workflow"]({0: task}, [])
    machines = [m["Machine"](0, 0, 1, 1.0, {0: 1.0}), m["Machine"](1, 1, 1, 1.0, {0: 1.0})]
    forecast = {(k, t): 0.1 for k in (0, 1) for t in range(3)}
    truth = {(0, 0): 0.9, (0, 1): 0.1, (0, 2): 0.1, (1, 0): 0.9, (1, 1): 0.9, (1, 2): 0.9}
    return m["Scenario"](wf, machines, m["CarbonTrace"](truth, forecast), 1, 3, budget, ci_max=1.0)


MAKESPAN_ONLY = [0.0, 0.0, 0.0, 1.0]
CFG = dict(time_limit_seconds=5.0, mip_rel_gap=0.0, accepted_relative_gap=1e-9)


def test_oracle_excludes_forecast_feasible_but_truth_infeasible(oracle_mods):
    m = oracle_mods
    sc = _scenario(m, budget=0.0005)  # truth-feasible only: machine 0 at slot 1 or 2
    tiny = m["tiny"](sc.workflow, sc, sc.carbon.forecast, sc.carbon.realised, MAKESPAN_ONLY)
    milp = m["milp"](sc.workflow, sc, sc.carbon.forecast, sc.carbon.realised, MAKESPAN_ONLY, m["OracleConfig"](**CFG))
    for r in (tiny, milp):
        s = r["selected_solution"]
        assert s.assignment[0] == 0 and s.start[0] == 1
        assert m["direct_f1"](s, sc, truth=True) <= sc.carbon_budget
    # Makespan 2 of horizon 3; a start at slot 0 (makespan 1) would be truth-infeasible.
    assert tiny["z_tilde"] == pytest.approx(2.0 / 3.0)
    assert milp["UB"] == pytest.approx(tiny["z_tilde"], abs=1e-9)
    assert milp["LB"] <= milp["UB"] + 1e-10
    assert milp["accepted_for_regret"] is True
    assert tiny["truth_feasible_candidates"] == 2 and tiny["feasible_candidates"] == 6


def test_empty_truth_feasible_domain_is_undefined_not_a_number(oracle_mods):
    m = oracle_mods
    base = _scenario(m, budget=0.0005)
    # Truth uniformly above the budget while the forecast is within it:
    # X(c_hat) has all 6 placements but X_true(c_hat, c) is empty.
    truth_high = {k: 0.9 for k in base.carbon.realised}
    sc = m["Scenario"](base.workflow, base.machines,
                       m["CarbonTrace"](truth_high, dict(base.carbon.forecast)), 1, 3, 0.0005, ci_max=1.0)
    tiny = m["tiny"](sc.workflow, sc, sc.carbon.forecast, sc.carbon.realised, MAKESPAN_ONLY)
    milp = m["milp"](sc.workflow, sc, sc.carbon.forecast, sc.carbon.realised, MAKESPAN_ONLY, m["OracleConfig"](**CFG))
    assert tiny["feasible_candidates"] == 6 and tiny["truth_feasible_candidates"] == 0
    for r in (tiny, milp):
        assert r["status"] == "UNDEFINED_EMPTY_TRUTH_FEASIBLE_DOMAIN"
        assert r["z_tilde"] is None and r["oracle_value"] is None
    assert milp["accepted_for_regret"] is False
