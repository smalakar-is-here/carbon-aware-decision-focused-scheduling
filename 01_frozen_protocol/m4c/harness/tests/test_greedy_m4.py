from experiments.dfl_smoke import build_tiny
from baselines.greedy_ca_st import greedy_ca_st
from scheduler.state import check_constraints


def test_greedy_ca_st_is_forecast_feasible_and_truth_evaluable():
    sc = build_tiny()
    out = greedy_ca_st(sc)
    assert not check_constraints(out["schedule"], sc, forecast=True)
    assert len(out["truth_objectives"]) == 4
