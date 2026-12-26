import copy
import hashlib
import json
from pathlib import Path

import pytest

from baselines.greedy_ca_st import greedy_ca_st
from experiments.m4c_confirmatory import _carbonlgmh_config, carbon_signal_sha256, scenario_fingerprint
from experiments.m4d_analysis import pair_method_rows, read_method_rows, write_analysis_dataset
from experiments.m4d_moderator import (
    LOCKED_DECODER_EVALUATIONS,
    METHOD_CARBONLGMH,
    METHOD_GREEDY,
    OUTPUT_COLUMNS,
    _ensure_output_root_is_m4d,
    execute_one_cell_seed,
    load_config,
    validate_budget_lock,
    validate_config,
    verify_m4c_immutable_evidence,
    write_outputs,
)
from experiments.m4d_scenarios import build_m4d_scenario, moderator_grid
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler


def _config():
    return load_config()[0]


def _structural_payload(sc):
    return {
        "tasks": {
            i: {
                "runtime": dict(sorted(t.runtime.items())),
                "demand": t.demand,
            }
            for i, t in sorted(sc.workflow.tasks.items())
        },
        "edges": list(sc.workflow.edges),
        "machines": [
            (m.id, m.region, m.capacity, m.pue, tuple(sorted(m.power.items())))
            for m in sc.machines
        ],
        "horizon": sc.horizon,
        "delta": sc.delta,
        "carbon_budget": sc.carbon_budget,
        "ci_max": sc.ci_max,
    }


def test_m4d_config_and_grid_are_frozen():
    config, _, _ = load_config()
    validate_config(config)
    cells = moderator_grid(config)
    assert len(cells) == 135
    assert len({c["scenario_id"] for c in cells}) == 135
    assert {c["workflow_family"] for c in cells} == {"chain", "fork_join", "diamond", "wide", "mixed"}
    assert {c["carbon_region"] for c in cells} == {0, 1, 2}
    assert {c["deadline_regime"] for c in cells} == {"low", "medium", "high"}
    assert {c["variability_regime"] for c in cells} == {"low", "medium", "high"}


@pytest.mark.parametrize(
    "field,bad",
    [("population_size", 29), ("iterations", 34), ("decoder_evaluations", 1019)],
)
def test_m4d_budget_lock_fails_closed(field, bad):
    config = _config()
    broken = copy.deepcopy(config)
    broken["search_budget"][field] = bad
    with pytest.raises(RuntimeError, match="budget lock violation"):
        validate_budget_lock(broken)


def test_m4d_config_file_hash_lock_fails_on_mutation(tmp_path):
    _, path, _ = load_config()
    mutated = json.loads(path.read_text())
    mutated["scientific_design"]["scenario_generation_seed"] = 43
    p = tmp_path / "mutated.json"
    p.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(RuntimeError, match="config SHA256 mismatch"):
        load_config(p)


def test_m4c_immutable_evidence_hashes_verify():
    verify_m4c_immutable_evidence(_config())


def test_deadline_tightness_changes_only_deadlines_and_is_monotone():
    config = _config()
    scenarios = {}
    metas = {}
    for d in ("low", "medium", "high"):
        sc, meta = build_m4d_scenario(config, "chain", 0, d, "medium")
        scenarios[d] = sc
        metas[d] = meta
    assert _structural_payload(scenarios["low"]) == _structural_payload(scenarios["medium"]) == _structural_payload(scenarios["high"])
    assert carbon_signal_sha256(scenarios["low"]) == carbon_signal_sha256(scenarios["medium"]) == carbon_signal_sha256(scenarios["high"])
    assert metas["low"].deadlines != metas["medium"].deadlines != metas["high"].deadlines
    assert metas["low"].deadline_tightness < metas["medium"].deadline_tightness < metas["high"].deadline_tightness
    assert metas["low"].slack_slots == 30
    assert metas["medium"].slack_slots == 24
    assert metas["high"].slack_slots == 12


def test_ci_variability_preserves_mean_and_all_noncarbon_factors():
    config = _config()
    out = {}
    for v in ("low", "medium", "high"):
        sc, meta = build_m4d_scenario(config, "diamond", 1, "medium", v)
        out[v] = (sc, meta)
    assert _structural_payload(out["low"][0]) == _structural_payload(out["medium"][0]) == _structural_payload(out["high"][0])
    deadlines = [tuple(t.deadline for _, t in sorted(sc.workflow.tasks.items())) for sc, _ in out.values()]
    assert deadlines[0] == deadlines[1] == deadlines[2]
    means = [meta.mean_CI for _, meta in out.values()]
    assert means == pytest.approx([220.0, 220.0, 220.0], abs=1e-10)
    variances = [out[v][1].V_c for v in ("low", "medium", "high")]
    assert variances[0] == 0.0
    assert variances[0] < variances[1] < variances[2]
    assert variances[1] == pytest.approx((60.0 / 450.0) ** 2, abs=1e-12)
    assert variances[2] == pytest.approx((100.0 / 450.0) ** 2, abs=1e-12)


def test_ci_mean_matching_holds_across_all_legacy_profile_blocks():
    config = _config()
    for region in (0, 1, 2):
        for variability in ("low", "medium", "high"):
            _, meta = build_m4d_scenario(config, "chain", region, "medium", variability)
            assert meta.mean_CI == pytest.approx(220.0, abs=1e-10)


def test_m4d_perfect_information_firewall_and_greedy_signal_identity():
    config = _config()
    sc, _ = build_m4d_scenario(config, "chain", 0, "medium", "medium")
    assert sc.carbon.forecast == sc.carbon.realised
    scheduler = CarbonLGMHScheduler(copy.deepcopy(sc), _carbonlgmh_config(config), seed=42)
    assert scheduler.scenario.carbon.forecast == scheduler.scenario.carbon.realised
    greedy_sc = copy.deepcopy(sc)
    before = carbon_signal_sha256(greedy_sc)
    greedy_ca_st(greedy_sc)
    assert carbon_signal_sha256(greedy_sc) == before
    assert scenario_fingerprint(sc) == scenario_fingerprint(greedy_sc)


@pytest.fixture(scope="module")
def reproducibility_runs():
    config, _, config_sha = load_config()
    a = execute_one_cell_seed(config, "chain", 0, "medium", "medium", 42, config_sha)
    b = execute_one_cell_seed(config, "chain", 0, "medium", "medium", 42, config_sha)
    c = execute_one_cell_seed(config, "chain", 0, "medium", "medium", 43, config_sha)
    return config, config_sha, a, b, c


def _by_method(run):
    return {r["method"]: r for r in run["rows"]}


def test_m4d_same_cell_same_seed_reproducible(reproducibility_runs):
    _, _, a, b, _ = reproducibility_runs
    ra, rb = _by_method(a), _by_method(b)
    for method in (METHOD_CARBONLGMH, METHOD_GREEDY):
        assert ra[method]["result_fingerprint"] == rb[method]["result_fingerprint"]
        assert ra[method]["truth_archive_sha256"] == rb[method]["truth_archive_sha256"]
        for field in OUTPUT_COLUMNS:
            if field in {"runtime_seconds", "result_fingerprint"}:
                continue
            assert ra[method][field] == rb[method][field]


def test_m4d_different_seed_allowed_and_greedy_deterministic(reproducibility_runs):
    _, _, a, _, c = reproducibility_runs
    ra, rc = _by_method(a), _by_method(c)
    assert ra[METHOD_CARBONLGMH]["seed"] == 42
    assert rc[METHOD_CARBONLGMH]["seed"] == 43
    for f in ("truth_carbon", "truth_energy", "truth_sla", "truth_makespan", "nHV"):
        assert ra[METHOD_GREEDY][f] == rc[METHOD_GREEDY][f]


def test_m4d_rows_have_required_fields_budget_and_lpref_status(reproducibility_runs):
    _, _, a, _, _ = reproducibility_runs
    rows = _by_method(a)
    cl = rows[METHOD_CARBONLGMH]
    gr = rows[METHOD_GREEDY]
    assert set(cl) == set(OUTPUT_COLUMNS)
    assert set(gr) == set(OUTPUT_COLUMNS)
    assert cl["population_size"] == 30
    assert cl["iterations"] == 33
    assert cl["decoder_evaluations"] == LOCKED_DECODER_EVALUATIONS
    assert gr["decoder_evaluations"] == 0
    assert cl["forecast_equals_truth"] is True and gr["forecast_equals_truth"] is True
    assert cl["L_pref"] is None and gr["L_pref"] is None
    assert cl["L_pref_status"] == "DEFERRED_NO_FROZEN_SCALABLE_REFERENCE_ORACLE_IN_HANDOFF"


def test_m4d_output_is_separate_refuses_overwrite_and_analysis_is_no_inference(tmp_path, reproducibility_runs):
    config, config_sha, a, _, _ = reproducibility_runs
    _, config_path, _ = load_config()
    outroot = tmp_path / "m4d_validation"
    run_dir = write_outputs(a, config, config_path, config_sha, outroot)
    assert (run_dir / "CarbonLGMH.csv").exists()
    assert (run_dir / "Greedy-CA-ST.csv").exists()
    with pytest.raises(FileExistsError):
        write_outputs(a, config, config_path, config_sha, outroot)

    rows = read_method_rows(outroot)
    paired = pair_method_rows(rows)
    assert len(paired) == 1
    assert "T_tight_x_V_c" in paired[0]
    analysis_csv = tmp_path / "design.csv"
    spec_json = tmp_path / "spec.json"
    _, spec = write_analysis_dataset(rows, analysis_csv, spec_json)
    assert spec["model_fit_performed"] is False
    assert spec["p_values_computed"] is False
    assert "p_value" not in analysis_csv.read_text(encoding="utf-8")


def test_m4d_refuses_m4c_output_roots(tmp_path):
    config = _config()
    repo = Path(__file__).resolve().parents[1]
    with pytest.raises(RuntimeError, match="protected M4C"):
        _ensure_output_root_is_m4d(config, repo / "results" / "m4c_confirmatory")
    with pytest.raises(RuntimeError, match="protected M4C"):
        _ensure_output_root_is_m4d(config, repo / "results" / "m4c_validation" / "x")
