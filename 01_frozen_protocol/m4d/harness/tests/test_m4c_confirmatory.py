import copy
import json
from pathlib import Path

import pytest

from baselines.greedy_ca_st import greedy_ca_st
from experiments.m4c_confirmatory import (
    LOCKED_DECODER_EVALUATIONS,
    METHOD_CARBONLGMH,
    METHOD_GREEDY,
    OUTPUT_COLUMNS,
    _carbonlgmh_config,
    build_confirmatory_scenarios,
    carbon_signal_sha256,
    execute_one_block_seed,
    get_block,
    load_config,
    scenario_fingerprint,
    validate_budget_lock,
    validate_scenario_blocks,
    validation_table,
    write_outputs,
)
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler


def _config():
    return load_config()[0]


def test_m4c_exact_15_block_cross_product_and_validation_table():
    config = _config()
    blocks = validate_scenario_blocks(config)
    assert len(blocks) == 15
    assert len({b["id"] for b in blocks}) == 15
    assert {b["workflow_family"] for b in blocks} == {
        "chain", "fork_join", "diamond", "wide", "mixed"
    }
    assert {b["carbon_region"] for b in blocks} == {0, 1, 2}
    table = validation_table(config)
    for block in blocks:
        assert block["id"] in table


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("population_size", 29),
        ("iterations", 34),
        ("decoder_evaluations", 1019),
    ],
)
def test_m4c_budget_lock_fails_closed_on_any_mismatch(field, bad_value):
    config = _config()
    broken = copy.deepcopy(config)
    broken["search_budget"][field] = bad_value
    with pytest.raises(RuntimeError, match="budget lock violation"):
        validate_budget_lock(broken)


def test_m4c_perfect_information_and_fair_comparison_firewall():
    config = _config()
    block = get_block(config, "chain__region_0")
    canonical, carbon_sc, greedy_sc = build_confirmatory_scenarios(config, block)

    assert canonical.carbon.forecast == canonical.carbon.realised
    assert carbon_sc.carbon.forecast == carbon_sc.carbon.realised
    assert greedy_sc.carbon.forecast == greedy_sc.carbon.realised
    assert carbon_signal_sha256(carbon_sc) == carbon_signal_sha256(greedy_sc)
    assert scenario_fingerprint(carbon_sc) == scenario_fingerprint(greedy_sc)

    scheduler = CarbonLGMHScheduler(carbon_sc, _carbonlgmh_config(config), seed=42)
    assert scheduler.scenario.carbon.forecast == scheduler.scenario.carbon.realised
    before = carbon_signal_sha256(greedy_sc)
    greedy_ca_st(greedy_sc)
    assert carbon_signal_sha256(greedy_sc) == before


@pytest.fixture(scope="module")
def reproducibility_runs():
    config, _, config_sha = load_config()
    a = execute_one_block_seed(config, "chain__region_0", 42, config_sha256=config_sha)
    b = execute_one_block_seed(config, "chain__region_0", 42, config_sha256=config_sha)
    c = execute_one_block_seed(config, "chain__region_0", 43, config_sha256=config_sha)
    return config, a, b, c


def _rows_by_method(run):
    return {row["method"]: row for row in run["rows"]}


def test_m4c_same_block_same_seed_reproducible_except_runtime(reproducibility_runs):
    _, a, b, _ = reproducibility_runs
    rows_a = _rows_by_method(a)
    rows_b = _rows_by_method(b)
    for method in (METHOD_CARBONLGMH, METHOD_GREEDY):
        assert rows_a[method]["result_fingerprint"] == rows_b[method]["result_fingerprint"]
        assert rows_a[method]["truth_archive_sha256"] == rows_b[method]["truth_archive_sha256"]
        for key in OUTPUT_COLUMNS:
            if key in {"runtime_seconds", "result_fingerprint"}:
                continue
            assert rows_a[method][key] == rows_b[method][key]


def test_m4c_different_seed_is_valid_and_carbonlgmh_is_stochastic(reproducibility_runs):
    _, a, _, c = reproducibility_runs
    rows_a = _rows_by_method(a)
    rows_c = _rows_by_method(c)
    assert rows_a[METHOD_CARBONLGMH]["seed"] == 42
    assert rows_c[METHOD_CARBONLGMH]["seed"] == 43
    assert rows_a[METHOD_GREEDY]["truth_carbon"] == rows_c[METHOD_GREEDY]["truth_carbon"]
    assert rows_a[METHOD_GREEDY]["truth_energy"] == rows_c[METHOD_GREEDY]["truth_energy"]
    # The stochastic method is permitted, but not required, to land on a
    # different discrete archive for a different seed.


def test_m4c_rows_have_locked_budget_schema_and_truth_archive(reproducibility_runs):
    config, a, _, _ = reproducibility_runs
    rows = _rows_by_method(a)
    carbon = rows[METHOD_CARBONLGMH]
    greedy = rows[METHOD_GREEDY]
    assert set(OUTPUT_COLUMNS) == set(carbon.keys())
    assert set(OUTPUT_COLUMNS) == set(greedy.keys())
    assert carbon["population_size"] == 30
    assert carbon["iterations"] == 33
    assert carbon["decoder_evaluations"] == LOCKED_DECODER_EVALUATIONS
    assert carbon["forecast_equals_truth"] is True
    assert greedy["forecast_equals_truth"] is True
    assert carbon["L_pref"] is None
    assert greedy["L_pref"] is None
    assert 0.0 <= carbon["nHV"] <= 1.0
    assert 0.0 <= greedy["nHV"] <= 1.0
    assert a["archives"][METHOD_CARBONLGMH]
    assert config["evaluation"]["preference_regret"]["preserve_truth_archive"] is True


def test_m4c_output_writer_refuses_silent_overwrite(tmp_path, reproducibility_runs):
    config, a, _, _ = reproducibility_runs
    _, config_path, config_sha = load_config()
    first = write_outputs(a, config, config_path, config_sha, tmp_path)
    assert (first / "CarbonLGMH.csv").exists()
    assert (first / "Greedy-CA-ST.csv").exists()
    assert (first / "CarbonLGMH_truth_archive.json").exists()
    with pytest.raises(FileExistsError):
        write_outputs(a, config, config_path, config_sha, tmp_path)


def test_m4c_scalable_nhv_matches_frozen_small_archive_definition():
    from decision_focused.hv_loss import hypervolume as inclusion_exclusion_hv
    from evaluation.confirmatory_metrics import hypervolume_min, normalized_hypervolume

    points = [
        (0.20, 0.60, 0.10, 0.40),
        (0.35, 0.30, 0.20, 0.50),
        (0.10, 0.80, 0.30, 0.20),
        (0.50, 0.20, 0.40, 0.10),
    ]
    ref = (1.01, 1.01, 1.01, 1.01)
    expected_hv = inclusion_exclusion_hv(points, ref)
    assert hypervolume_min(points, ref) == pytest.approx(expected_hv, rel=0, abs=1e-12)
    assert normalized_hypervolume(points, eta=0.01) == pytest.approx(
        expected_hv / (1.01 ** 4), rel=0, abs=1e-12
    )
