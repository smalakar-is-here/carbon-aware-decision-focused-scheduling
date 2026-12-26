from experiments.scenario_suite import scenario_blocks, build_scenario, describe_block
from scheduler.state import check_constraints
from baselines.greedy_ca_st import greedy_ca_st


def test_scenario_suite_has_15_blocks_and_three_regions():
    blocks = scenario_blocks(seed=42)
    assert len(blocks) == 15
    assert {b["region"] for b in blocks} == {0, 1, 2}
    assert len({b["workflow"] for b in blocks}) == 5


def test_each_block_has_greedy_feasible_reference():
    for block in scenario_blocks(seed=42):
        sc = block["scenario"]
        out = greedy_ca_st(sc)
        assert not check_constraints(out["schedule"], sc, forecast=True)
        assert len(out["truth_objectives"]) == 4
        assert out["forecast_carbon"] <= sc.carbon_budget + 1e-9


def test_scenario_metadata_is_finite():
    for block in scenario_blocks(seed=42):
        d = describe_block(block)
        assert d["tasks"] > 0
        assert d["machines"] == 6
        assert d["ci_min"] > 0
        assert d["ci_max"] <= 450.0
        assert d["ci_variance"] >= 0
