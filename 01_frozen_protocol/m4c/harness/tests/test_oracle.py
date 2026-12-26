import copy

from experiments.dfl_smoke import build_tiny
from decision_focused.oracle import tiny_exhaustive_oracle
from decision_focused.preference import g_rho
from evaluation.direct_recompute import direct_f1, direct_f2, direct_f3, direct_f4
from evaluation.normalization import normalize
from scheduler.state import Schedule, check_constraints


def _oracle_inputs():
    sc = build_tiny()
    rho = [0.25, 0.25, 0.25, 0.25]
    return sc, dict(sc.carbon.forecast), dict(sc.carbon.realised), rho


def test_M3_T5_exhaustive_oracle_returns_feasible_reference():
    sc, forecast, truth, rho = _oracle_inputs()
    out = tiny_exhaustive_oracle(
        sc.workflow, sc, forecast, truth, rho, max_candidates=200000
    )
    assert out["feasible"] is True
    assert out["selected_solution"] is not None
    assert out["feasible_candidates"] >= 1
    assert out["oracle_value"] == out["z_tilde"]
    assert 0.0 <= out["oracle_value"] <= 1.0
    violations = check_constraints(out["selected_solution"], sc, forecast=True, partial=False)
    assert not violations


def test_M3_T6_restricted_suboptimal_reference_has_positive_gap():
    sc, forecast, truth, rho = _oracle_inputs()
    exact = tiny_exhaustive_oracle(
        sc.workflow, sc, forecast, truth, rho, max_candidates=200000
    )
    assert exact["feasible"]

    # Intentionally choose the opposite-region schedule from the exact tiny
    # reference and compare its scalarization against the exact minimum.
    restricted = Schedule({0: 0}, {0: 0})
    assert not check_constraints(restricted, sc, forecast=True, partial=False)
    vals = [
        direct_f1(restricted, sc, truth=True),
        direct_f2(restricted, sc),
        direct_f3(restricted, sc),
        direct_f4(restricted, sc),
    ]
    z_restricted = g_rho(normalize(vals, sc), rho)
    gap = z_restricted - exact["oracle_value"]
    assert gap > 0.0
