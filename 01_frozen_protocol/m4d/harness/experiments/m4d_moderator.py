"""M4D moderator harness for CarbonLGMH H3/H4.

One invocation executes exactly one deterministic moderator cell x one approved
replication seed, with CarbonLGMH and Greedy-CA-ST paired on byte-identical
scientific scenario inputs.  No full M4D campaign or confirmatory inference is
performed by this module.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Tuple

from baselines.greedy_ca_st import greedy_ca_st
from evaluation.normalization import normalize
from experiments.m4c_confirmatory import (
    METHOD_CARBONLGMH,
    METHOD_GREEDY,
    _carbonlgmh_config,
    _nhv_from_truth_entries,
    _schedule_payload,
    _sha256_json,
    _truth_archive_entry,
    _truth_nondominated,
    _truth_objectives,
    carbon_signal_sha256,
    scenario_fingerprint,
)
from experiments.m4d_scenarios import build_m4d_scenario, moderator_grid
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler
from scheduler.state import check_constraints


LOCKED_POPULATION_SIZE = 30
LOCKED_ITERATIONS = 33
LOCKED_DECODER_EVALUATIONS = 1020
METHODS = [METHOD_CARBONLGMH, METHOD_GREEDY]

DEFAULT_CONFIG = Path(__file__).with_name("m4d_moderator_config.json")
DEFAULT_CONFIG_LOCK = Path(__file__).with_name("m4d_moderator_config.lock.json")
DEFAULT_SCHEMA = Path(__file__).with_name("m4d_output_schema.json")

OUTPUT_COLUMNS = [
    "scenario_id",
    "base_scenario_block_id",
    "workflow_family",
    "carbon_region",
    "carbon_profile",
    "deadline_regime",
    "deadline_tightness",
    "slack_ratio",
    "critical_path_slots",
    "slack_slots",
    "common_deadline_slots",
    "deadlines_json",
    "variability_regime",
    "V_c",
    "mean_CI",
    "seed",
    "scenario_seed",
    "method",
    "forecast_condition",
    "forecast_equals_truth",
    "population_size",
    "iterations",
    "decoder_evaluations",
    "truth_carbon",
    "truth_energy",
    "truth_sla",
    "truth_makespan",
    "nHV",
    "L_pref",
    "L_pref_status",
    "runtime_seconds",
    "feasible",
    "truth_budget_violation",
    "archive_size",
    "truth_archive_size",
    "carbon_budget",
    "horizon",
    "delta",
    "scenario_fingerprint",
    "carbon_signal_sha256",
    "config_sha256",
    "truth_archive_sha256",
    "result_fingerprint",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def validate_budget_lock(config: dict) -> None:
    budget = config.get("search_budget", {})
    observed = (
        budget.get("population_size"),
        budget.get("iterations"),
        budget.get("decoder_evaluations"),
    )
    expected = (
        LOCKED_POPULATION_SIZE,
        LOCKED_ITERATIONS,
        LOCKED_DECODER_EVALUATIONS,
    )
    if observed != expected:
        raise RuntimeError(
            "M4D search-budget lock violation: expected "
            f"population={expected[0]}, iterations={expected[1]}, "
            f"decoder_evaluations={expected[2]}, got {observed}."
        )
    if budget.get("fail_closed") is not True:
        raise RuntimeError("M4D search-budget lock must fail closed")
    if LOCKED_POPULATION_SIZE * (LOCKED_ITERATIONS + 1) != LOCKED_DECODER_EVALUATIONS:
        raise RuntimeError("Internal M4D decoder-budget identity is inconsistent")


def _verify_config_lock(raw: bytes) -> dict:
    if not DEFAULT_CONFIG_LOCK.exists():
        raise RuntimeError(f"M4D config lock is missing: {DEFAULT_CONFIG_LOCK}")
    lock = json.loads(DEFAULT_CONFIG_LOCK.read_text(encoding="utf-8"))
    observed = _sha256_bytes(raw)
    expected = lock.get("config_sha256")
    if observed != expected:
        raise RuntimeError(
            f"M4D frozen config SHA256 mismatch: expected {expected}, observed {observed}"
        )
    grid_rel = lock.get("grid_file")
    grid_sha = lock.get("grid_sha256")
    if grid_rel and grid_sha:
        grid_path = _repo_root() / grid_rel
        if not grid_path.exists():
            raise RuntimeError(f"M4D frozen grid manifest is missing: {grid_path}")
        observed_grid_sha = _sha256_bytes(grid_path.read_bytes())
        if observed_grid_sha != grid_sha:
            raise RuntimeError(
                f"M4D frozen grid SHA256 mismatch: expected {grid_sha}, observed {observed_grid_sha}"
            )
    return lock


def verify_m4c_immutable_evidence(config: dict) -> None:
    root = _repo_root() / "artifacts" / "m4c_immutable"
    manifest_path = root / "M4C_IMMUTABLE_SHA256SUMS.txt"
    if not manifest_path.exists():
        raise RuntimeError("M4C immutable evidence manifest is missing")
    observed_manifest_sha = _sha256_bytes(manifest_path.read_bytes())
    expected_manifest_sha = config["provenance"]["m4c_immutable_manifest_sha256"]
    if observed_manifest_sha != expected_manifest_sha:
        raise RuntimeError(
            "M4C immutable evidence manifest SHA256 mismatch: "
            f"expected {expected_manifest_sha}, observed {observed_manifest_sha}"
        )
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_sha, filename = line.split(maxsplit=1)
        filename = filename.strip()
        path = root / filename
        if not path.exists():
            raise RuntimeError(f"M4C immutable evidence file missing: {path}")
        observed = _sha256_bytes(path.read_bytes())
        if observed != expected_sha:
            raise RuntimeError(
                f"M4C immutable evidence changed: {filename}; expected {expected_sha}, observed {observed}"
            )


def validate_config(config: dict) -> None:
    validate_budget_lock(config)
    design = config.get("scientific_design", {})
    if design.get("workflow_families") != ["chain", "fork_join", "diamond", "wide", "mixed"]:
        raise RuntimeError("M4D workflow families must remain the frozen five-family set")
    if design.get("carbon_regions") != [0, 1, 2]:
        raise RuntimeError("M4D carbon regions must remain [0,1,2]")
    if design.get("methods") != METHODS:
        raise RuntimeError("M4D methods must be exactly CarbonLGMH and Greedy-CA-ST")
    if design.get("forecast_condition") != "perfect_information" or design.get("forecast_equals_truth") is not True:
        raise RuntimeError("M4D firewall requires c_hat = c for both methods")
    seeds = design.get("replication_seeds", [])
    if seeds != list(range(42, 72)):
        raise RuntimeError("M4D replication seeds must be exactly 42..71")
    if design.get("moderator_grid", {}).get("deadline_levels") != ["low", "medium", "high"]:
        raise RuntimeError("M4D deadline levels must be low/medium/high")
    if design.get("moderator_grid", {}).get("variability_levels") != ["low", "medium", "high"]:
        raise RuntimeError("M4D variability levels must be low/medium/high")
    if len(moderator_grid(config)) != 135:
        raise RuntimeError("M4D moderator grid must contain exactly 135 cells")
    if config.get("analysis_harness", {}).get("fit_during_harness_validation") is not False:
        raise RuntimeError("M4D harness validation must not fit the confirmatory moderator model")
    if config.get("analysis_harness", {}).get("p_values_during_harness_validation") is not False:
        raise RuntimeError("M4D harness validation must not report p-values")


def load_config(path: str | Path = DEFAULT_CONFIG) -> Tuple[dict, Path, str]:
    path = Path(path)
    raw = path.read_bytes()
    _verify_config_lock(raw)
    config = json.loads(raw.decode("utf-8"))
    validate_config(config)

    # Verify the M4B lock source copied in the inherited harness.
    source_rel = config["search_budget"].get("source_artifact")
    expected_sha = config["search_budget"].get("source_sha256")
    if source_rel and expected_sha:
        source_path = _repo_root() / source_rel
        if not source_path.exists():
            raise RuntimeError(f"M4B budget-lock source artifact is missing: {source_path}")
        observed = _sha256_bytes(source_path.read_bytes())
        if observed != expected_sha:
            raise RuntimeError(
                f"M4B budget-lock source artifact changed: expected {expected_sha}, observed {observed}"
            )

    verify_m4c_immutable_evidence(config)
    return config, path, _sha256_bytes(raw)


def validation_table(config: dict) -> str:
    rows = [
        "deadline_regime | slack_slots | variability_regime | sigma_g_per_kwh | expected_V_c",
        "-------------------------------------------------------------------------------------",
    ]
    for d in config["scientific_design"]["moderator_grid"]["deadline_levels"]:
        slack = config["deadline_tightness"]["levels"][d]["slack_slots"]
        for v in config["scientific_design"]["moderator_grid"]["variability_levels"]:
            sigma = config["carbon_variability"]["levels"][v]["sigma_g_per_kwh"]
            expected_v = config["carbon_variability"]["expected_V_c"][v]
            rows.append(f"{d} | {slack} | {v} | {sigma} | {expected_v:.12g}")
    return "\n".join(rows)


def _base_row(config: dict, meta, seed: int, scenario, config_sha256: str) -> Dict[str, Any]:
    return {
        "scenario_id": meta.scenario_id,
        "base_scenario_block_id": meta.base_scenario_block_id,
        "workflow_family": meta.workflow_family,
        "carbon_region": meta.carbon_region,
        "carbon_profile": meta.carbon_profile,
        "deadline_regime": meta.deadline_regime,
        "deadline_tightness": meta.deadline_tightness,
        "slack_ratio": meta.slack_ratio,
        "critical_path_slots": meta.critical_path_slots,
        "slack_slots": meta.slack_slots,
        "common_deadline_slots": meta.common_deadline_slots,
        "deadlines_json": json.dumps(list(meta.deadlines), separators=(",", ":")),
        "variability_regime": meta.variability_regime,
        "V_c": meta.V_c,
        "mean_CI": meta.mean_CI,
        "seed": int(seed),
        "scenario_seed": int(config["scientific_design"]["scenario_generation_seed"]),
        "method": None,
        "forecast_condition": "perfect_information",
        "forecast_equals_truth": bool(scenario.carbon.forecast == scenario.carbon.realised),
        "population_size": None,
        "iterations": None,
        "decoder_evaluations": None,
        "truth_carbon": None,
        "truth_energy": None,
        "truth_sla": None,
        "truth_makespan": None,
        "nHV": None,
        "L_pref": None,
        "L_pref_status": config["evaluation"]["preference_regret"]["status"],
        "runtime_seconds": None,
        "feasible": None,
        "truth_budget_violation": None,
        "archive_size": None,
        "truth_archive_size": None,
        "carbon_budget": float(scenario.carbon_budget),
        "horizon": int(scenario.horizon),
        "delta": int(scenario.delta),
        "scenario_fingerprint": scenario_fingerprint(scenario),
        "carbon_signal_sha256": carbon_signal_sha256(scenario),
        "config_sha256": config_sha256,
        "truth_archive_sha256": None,
        "result_fingerprint": None,
    }


def _fingerprint_row(row: dict) -> str:
    payload = {k: row[k] for k in OUTPUT_COLUMNS if k not in {"runtime_seconds", "result_fingerprint"}}
    return _sha256_json(payload)


def run_carbonlgmh(config: dict, meta, seed: int, scenario, config_sha256: str):
    cfg = _carbonlgmh_config(config)
    reference_directions = config["carbonlgmh_fixed_parameters"]["reference_directions"]
    t0 = time.perf_counter()
    result = CarbonLGMHScheduler(
        scenario=scenario,
        config=cfg,
        seed=int(seed),
        reference_directions=reference_directions,
    ).run()
    runtime = time.perf_counter() - t0
    if result.decoder_evaluations != LOCKED_DECODER_EVALUATIONS:
        raise RuntimeError(
            f"M4D actual decoder budget violation: expected {LOCKED_DECODER_EVALUATIONS}, "
            f"observed {result.decoder_evaluations}"
        )
    if not result.archive:
        raise RuntimeError("CarbonLGMH returned an empty archive")

    truth_entries = [_truth_archive_entry(entry, scenario, idx) for idx, entry in enumerate(result.archive)]
    truth_front = _truth_nondominated(truth_entries)
    if not truth_front:
        raise RuntimeError("CarbonLGMH has no truth-feasible archive member under c_hat=c")
    selected = min(
        truth_front,
        key=lambda e: (
            e["truth_objectives"][0],
            e["truth_objectives"][1],
            e["truth_objectives"][2],
            e["truth_objectives"][3],
            tuple(e["schedule"]["assignment"]),
            tuple(e["schedule"]["start"]),
        ),
    )
    truth = selected["truth_objectives"]
    eta = float(config["evaluation"]["hypervolume_reference_eta"])
    row = _base_row(config, meta, seed, scenario, config_sha256)
    row.update({
        "method": METHOD_CARBONLGMH,
        "population_size": int(cfg.population_size),
        "iterations": int(cfg.iterations),
        "decoder_evaluations": int(result.decoder_evaluations),
        "truth_carbon": truth[0],
        "truth_energy": truth[1],
        "truth_sla": truth[2],
        "truth_makespan": truth[3],
        "nHV": _nhv_from_truth_entries(truth_front, eta),
        "runtime_seconds": float(runtime),
        "feasible": bool(selected["truth_feasible"]),
        "truth_budget_violation": bool(selected["truth_budget_violation"]),
        "archive_size": int(len(result.archive)),
        "truth_archive_size": int(len(truth_front)),
        "truth_archive_sha256": _sha256_json(truth_entries),
    })
    row["result_fingerprint"] = _fingerprint_row(row)
    return row, truth_entries


def run_greedy(config: dict, meta, seed: int, scenario, config_sha256: str):
    t0 = time.perf_counter()
    out = greedy_ca_st(scenario)
    runtime = time.perf_counter() - t0
    schedule = out["schedule"]
    truth = _truth_objectives(schedule, scenario)
    violations = check_constraints(schedule, scenario, forecast=False, partial=False)
    truth_budget_violation = bool(truth[0] > float(scenario.carbon_budget) + 1e-12)
    truth_norm = [float(x) for x in normalize(truth, scenario)]
    entry = {
        "archive_index": 0,
        "schedule": _schedule_payload(schedule),
        "truth_objectives": truth,
        "truth_normalized": truth_norm,
        "truth_feasible": not violations,
        "truth_budget_violation": truth_budget_violation,
        "truth_violations": [v.name for v in violations],
    }
    eta = float(config["evaluation"]["hypervolume_reference_eta"])
    truth_front = [entry] if entry["truth_feasible"] and not truth_budget_violation else []
    row = _base_row(config, meta, seed, scenario, config_sha256)
    row.update({
        "method": METHOD_GREEDY,
        "population_size": None,
        "iterations": None,
        "decoder_evaluations": 0,
        "truth_carbon": truth[0],
        "truth_energy": truth[1],
        "truth_sla": truth[2],
        "truth_makespan": truth[3],
        "nHV": _nhv_from_truth_entries(truth_front, eta),
        "runtime_seconds": float(runtime),
        "feasible": not violations,
        "truth_budget_violation": truth_budget_violation,
        "archive_size": 1,
        "truth_archive_size": len(truth_front),
        "truth_archive_sha256": _sha256_json([entry]),
    })
    row["result_fingerprint"] = _fingerprint_row(row)
    return row, [entry]


def execute_one_cell_seed(
    config: dict,
    workflow: str,
    region: int,
    deadline: str,
    variability: str,
    seed: int,
    config_sha256: str = "IN_MEMORY_CONFIG",
) -> dict:
    validate_config(config)
    if int(seed) not in config["scientific_design"]["replication_seeds"]:
        raise ValueError("seed must be one of the frozen replications 42..71")

    canonical, meta = build_m4d_scenario(config, workflow, int(region), deadline, variability)
    carbon_sc = copy.deepcopy(canonical)
    greedy_sc = copy.deepcopy(canonical)

    # Perfect-information firewall and paired-scenario identity before execution.
    if carbon_sc.carbon.forecast != carbon_sc.carbon.realised:
        raise RuntimeError("CarbonLGMH M4D scenario violates c_hat=c")
    if greedy_sc.carbon.forecast != greedy_sc.carbon.realised:
        raise RuntimeError("Greedy M4D scenario violates c_hat=c")
    if scenario_fingerprint(carbon_sc) != scenario_fingerprint(greedy_sc):
        raise RuntimeError("M4D paired scenarios differ before method execution")
    if carbon_signal_sha256(carbon_sc) != carbon_signal_sha256(greedy_sc):
        raise RuntimeError("M4D paired carbon signals differ before method execution")

    carbon_row, carbon_archive = run_carbonlgmh(config, meta, int(seed), carbon_sc, config_sha256)
    greedy_row, greedy_archive = run_greedy(config, meta, int(seed), greedy_sc, config_sha256)

    if carbon_row["scenario_fingerprint"] != greedy_row["scenario_fingerprint"]:
        raise RuntimeError("M4D post-run fairness check failed: scenario fingerprints differ")
    if carbon_row["carbon_signal_sha256"] != greedy_row["carbon_signal_sha256"]:
        raise RuntimeError("M4D post-run firewall failed: carbon signals differ")

    return {
        "metadata": meta,
        "seed": int(seed),
        "rows": [carbon_row, greedy_row],
        "archives": {METHOD_CARBONLGMH: carbon_archive, METHOD_GREEDY: greedy_archive},
    }


def _csv_value(value: Any) -> Any:
    return "" if value is None else value


def _write_method_csv(path: Path, row: dict) -> None:
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerow({k: _csv_value(row.get(k)) for k in OUTPUT_COLUMNS})


def _ensure_output_root_is_m4d(config: dict, output_root: Path) -> None:
    candidate = output_root.resolve(strict=False)
    repo = _repo_root().resolve(strict=False)
    for bad in config["output"].get("m4c_roots_forbidden", []):
        protected = (repo / bad).resolve(strict=False)
        if candidate == protected or protected in candidate.parents:
            raise RuntimeError(f"M4D refuses to write into protected M4C output root: {bad}")
    lowered_parts = {part.lower() for part in candidate.parts}
    if "m4c_confirmatory" in lowered_parts or "m4c_validation" in lowered_parts:
        raise RuntimeError("M4D refuses output paths carrying protected M4C dataset names")


def write_outputs(run: dict, config: dict, config_path: Path, config_sha256: str, output_root: str | Path) -> Path:
    root = Path(output_root)
    _ensure_output_root_is_m4d(config, root)
    meta = run["metadata"]
    run_dir = root / meta.scenario_id / f"seed_{run['seed']}"
    run_dir.mkdir(parents=True, exist_ok=False)
    rows = {row["method"]: row for row in run["rows"]}
    _write_method_csv(run_dir / "CarbonLGMH.csv", rows[METHOD_CARBONLGMH])
    _write_method_csv(run_dir / "Greedy-CA-ST.csv", rows[METHOD_GREEDY])
    (run_dir / "CarbonLGMH_truth_archive.json").write_text(
        json.dumps(run["archives"][METHOD_CARBONLGMH], indent=2, sort_keys=True), encoding="utf-8"
    )
    (run_dir / "Greedy-CA-ST_truth_archive.json").write_text(
        json.dumps(run["archives"][METHOD_GREEDY], indent=2, sort_keys=True), encoding="utf-8"
    )
    shutil.copyfile(config_path, run_dir / "config_snapshot.json")
    shutil.copyfile(DEFAULT_CONFIG_LOCK, run_dir / "config_lock_snapshot.json")
    shutil.copyfile(DEFAULT_SCHEMA, run_dir / "output_schema_snapshot.json")
    metadata = {
        "milestone": "M4D_MODERATOR_HARNESS",
        "inference_performed": False,
        "full_m4d_campaign_performed": False,
        "scenario_id": meta.scenario_id,
        "seed": int(run["seed"]),
        "config_sha256": config_sha256,
        "perfect_information": True,
        "m4c_immutable_evidence_verified": True,
        "search_budget": config["search_budget"],
        "moderators": {
            "deadline_regime": meta.deadline_regime,
            "deadline_tightness": meta.deadline_tightness,
            "slack_ratio": meta.slack_ratio,
            "deadlines": list(meta.deadlines),
            "variability_regime": meta.variability_regime,
            "V_c": meta.V_c,
            "mean_CI": meta.mean_CI,
            "per_region_mean_CI": list(meta.per_region_mean_CI),
            "per_region_temporal_variance": list(meta.per_region_temporal_variance),
        },
        "method_result_fingerprints": {r["method"]: r["result_fingerprint"] for r in run["rows"]},
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    (run_dir / "run.log").write_text(
        "\n".join([
            "M4D moderator harness validation run",
            f"scenario_id={meta.scenario_id}",
            f"seed={run['seed']}",
            "forecast_condition=perfect_information (c_hat=c)",
            f"deadline_tightness={meta.deadline_tightness:.12g}",
            f"V_c={meta.V_c:.12g}",
            f"mean_CI={meta.mean_CI:.12g}",
            f"CarbonLGMH decoder_evaluations={rows[METHOD_CARBONLGMH]['decoder_evaluations']}",
            "confirmatory_inference_performed=false",
        ]) + "\n",
        encoding="utf-8",
    )
    return run_dir


def _print_result_summary(run: dict, run_dir: Path) -> None:
    meta = run["metadata"]
    print(f"output_dir={run_dir}")
    print(
        f"scenario_id={meta.scenario_id} T_tight={meta.deadline_tightness:.12g} "
        f"V_c={meta.V_c:.12g} mean_CI={meta.mean_CI:.12g}"
    )
    for row in run["rows"]:
        print(
            f"{row['method']}: truth_carbon={row['truth_carbon']:.12g} "
            f"truth_energy={row['truth_energy']:.12g} truth_sla={row['truth_sla']:.12g} "
            f"truth_makespan={row['truth_makespan']:.12g} nHV={row['nHV']:.12g} "
            f"L_pref={row['L_pref']} decoder_evaluations={row['decoder_evaluations']} "
            f"fingerprint={row['result_fingerprint']}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run one frozen M4D moderator cell x one seed (paired methods).")
    ap.add_argument("--workflow", required=True, choices=["chain", "fork_join", "diamond", "wide", "mixed"])
    ap.add_argument("--region", required=True, type=int, choices=[0, 1, 2])
    ap.add_argument("--deadline", required=True, choices=["low", "medium", "high"])
    ap.add_argument("--variability", required=True, choices=["low", "medium", "high"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--output-root", default=None)
    args = ap.parse_args()

    config, config_path, config_sha = load_config(args.config)
    print("M4D MODERATOR GRID VALIDATION")
    print(validation_table(config))
    print("validated: 5 workflows x 3 carbon regions x 3 deadline levels x 3 variability levels = 135 cells")
    print("budget lock: population=30 iterations=33 decoder_evaluations=1020")
    print("M4C immutable evidence: SHA256 verified")

    run = execute_one_cell_seed(
        config,
        args.workflow,
        args.region,
        args.deadline,
        args.variability,
        args.seed,
        config_sha256=config_sha,
    )
    output_root = args.output_root or config["output"]["default_root"]
    run_dir = write_outputs(run, config, config_path, config_sha, output_root)
    _print_result_summary(run, run_dir)


if __name__ == "__main__":
    main()
