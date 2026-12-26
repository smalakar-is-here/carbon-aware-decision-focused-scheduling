"""M4C confirmatory harness for the frozen RQ3 isolation.

One invocation executes exactly one frozen scenario block x one approved run seed.
It never launches the 15 x 30 campaign and performs no statistical inference.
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
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from baselines.greedy_ca_st import greedy_ca_st
from evaluation.normalization import normalize
from evaluation.confirmatory_metrics import normalized_hypervolume
from evaluation.objectives import direct_f1, direct_f2, direct_f3, direct_f4
from experiments.scenario_suite import REGIONS, _family_sizes, build_scenario, describe_block
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler, HybridConfig
from scheduler.state import check_constraints


LOCKED_POPULATION_SIZE = 30
LOCKED_ITERATIONS = 33
LOCKED_DECODER_EVALUATIONS = 1020
EXPECTED_BLOCK_COUNT = 15
EXPECTED_REPLICATIONS = 30
METHOD_CARBONLGMH = "CarbonLGMH"
METHOD_GREEDY = "Greedy-CA-ST"

DEFAULT_CONFIG = Path(__file__).with_name("m4c_confirmatory_config.json")
DEFAULT_SCHEMA = Path(__file__).with_name("m4c_output_schema.json")

OUTPUT_COLUMNS = [
    "scenario_block_id",
    "workflow_family",
    "carbon_region",
    "carbon_profile",
    "scenario_seed",
    "seed",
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
    "L_pref",
    "L_pref_status",
    "nHV",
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


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(_canonical_json(value).encode("utf-8"))


def load_config(path: str | Path = DEFAULT_CONFIG) -> Tuple[dict, Path, str]:
    path = Path(path)
    raw = path.read_bytes()
    config = json.loads(raw.decode("utf-8"))
    validate_config(config)

    # Verify the handed-off M4B budget-lock artifact itself, not only the copied
    # numeric values in the M4C config. This prevents an unnoticed provenance
    # swap from being treated as the frozen calibration source.
    source_rel = config["search_budget"].get("source_artifact")
    expected_sha = config["search_budget"].get("source_sha256")
    if source_rel and expected_sha:
        repo_root = Path(__file__).resolve().parents[1]
        source_path = repo_root / source_rel
        if not source_path.exists():
            raise RuntimeError(f"M4B budget-lock source artifact is missing: {source_path}")
        observed_sha = _sha256_bytes(source_path.read_bytes())
        if observed_sha != expected_sha:
            raise RuntimeError(
                "M4B budget-lock source artifact SHA256 mismatch: "
                f"expected {expected_sha}, observed {observed_sha}"
            )
    return config, path, _sha256_bytes(raw)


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
            "M4C search-budget lock violation: expected "
            f"population={expected[0]}, iterations={expected[1]}, "
            f"decoder_evaluations={expected[2]}, got {observed}."
        )
    if budget.get("fail_closed") is not True:
        raise RuntimeError("M4C search-budget lock must fail closed")
    nominal = LOCKED_POPULATION_SIZE * (LOCKED_ITERATIONS + 1)
    if nominal != LOCKED_DECODER_EVALUATIONS:
        raise RuntimeError("Internal M4C budget identity is inconsistent")


def validate_scenario_blocks(config: dict) -> List[dict]:
    design = config.get("scientific_design", {})
    blocks = design.get("scenario_blocks", [])
    families = list(design.get("workflow_families", []))
    regions = list(design.get("carbon_regions", []))

    if int(design.get("scenario_block_count", -1)) != EXPECTED_BLOCK_COUNT:
        raise RuntimeError("scenario_block_count must equal 15")
    if len(blocks) != EXPECTED_BLOCK_COUNT:
        raise RuntimeError(f"expected exactly 15 scenario blocks, found {len(blocks)}")
    if families != list(_family_sizes().keys()):
        raise RuntimeError(
            "workflow family set/order does not match the supplied M4B scenario generator"
        )
    if tuple(regions) != tuple(REGIONS):
        raise RuntimeError("carbon regions must be exactly [0, 1, 2]")

    ids = [b.get("id") for b in blocks]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate scenario block IDs detected")
    if any(not isinstance(x, str) or not x for x in ids):
        raise RuntimeError("every scenario block requires a non-empty string ID")

    expected_pairs = {(family, region) for family in families for region in regions}
    observed_pairs = set()
    allowed_profiles = {0: "flat", 1: "diurnal", 2: "highvar"}
    for block in blocks:
        family = block.get("workflow_family")
        region = block.get("carbon_region")
        profile = block.get("carbon_profile")
        if family not in families:
            raise RuntimeError(f"invalid workflow family in block {block}")
        if region not in regions:
            raise RuntimeError(f"invalid carbon region in block {block}")
        if profile != allowed_profiles[region]:
            raise RuntimeError(
                f"invalid carbon profile metadata for {block.get('id')}: "
                f"region {region} must map to {allowed_profiles[region]}"
            )
        pair = (family, region)
        if pair in observed_pairs:
            raise RuntimeError(f"duplicate workflow/region pair: {pair}")
        observed_pairs.add(pair)

    if observed_pairs != expected_pairs:
        missing = sorted(expected_pairs - observed_pairs)
        extra = sorted(observed_pairs - expected_pairs)
        raise RuntimeError(f"scenario block cross-product mismatch; missing={missing}, extra={extra}")
    return blocks


def validate_config(config: dict) -> None:
    validate_budget_lock(config)
    blocks = validate_scenario_blocks(config)
    design = config.get("scientific_design", {})
    if design.get("statistical_unit") != "scenario_block":
        raise RuntimeError("M4C statistical unit must be scenario_block")
    if int(design.get("replications_per_block", -1)) != EXPECTED_REPLICATIONS:
        raise RuntimeError("M4C replications_per_block must equal 30")
    seeds = design.get("replication_seeds", [])
    if len(seeds) != EXPECTED_REPLICATIONS or len(set(seeds)) != EXPECTED_REPLICATIONS:
        raise RuntimeError("M4C requires exactly 30 unique pre-registered replication seeds")
    if design.get("forecast_condition") != "perfect_information" or design.get("forecast_equals_truth") is not True:
        raise RuntimeError("M4C RQ3 firewall requires perfect_information with c_hat = c")
    if design.get("methods") != [METHOD_CARBONLGMH, METHOD_GREEDY]:
        raise RuntimeError("M4C methods must be exactly CarbonLGMH and Greedy-CA-ST")
    if len(blocks) != EXPECTED_BLOCK_COUNT:
        raise RuntimeError("M4C block validation failed")


def validation_table(config: dict) -> str:
    blocks = validate_scenario_blocks(config)
    header = "block_id | workflow_family | carbon_region | carbon_profile"
    divider = "-" * len(header)
    rows = [header, divider]
    rows.extend(
        f"{b['id']} | {b['workflow_family']} | {b['carbon_region']} | {b['carbon_profile']}"
        for b in blocks
    )
    return "\n".join(rows)


def get_block(config: dict, block_id: str) -> dict:
    matches = [b for b in config["scientific_design"]["scenario_blocks"] if b["id"] == block_id]
    if len(matches) != 1:
        raise ValueError(f"unknown scenario block: {block_id}")
    return matches[0]


def _carbon_payload(carbon: dict) -> List[list]:
    return [
        [int(region), int(slot), float(value)]
        for (region, slot), value in sorted(carbon.items())
    ]


def carbon_signal_sha256(scenario) -> str:
    payload = {
        "forecast": _carbon_payload(scenario.carbon.forecast),
        "realised": _carbon_payload(scenario.carbon.realised),
    }
    return _sha256_json(payload)


def scenario_fingerprint(scenario) -> str:
    tasks = []
    for i, task in sorted(scenario.workflow.tasks.items()):
        tasks.append({
            "id": int(i),
            "runtime": [[int(j), float(v)] for j, v in sorted(task.runtime.items())],
            "demand": float(task.demand),
            "deadline": int(task.deadline),
        })
    machines = []
    for j, machine in enumerate(scenario.machines):
        machines.append({
            "index": int(j),
            "id": int(machine.id),
            "region": int(machine.region),
            "capacity": float(machine.capacity),
            "pue": float(machine.pue),
            "power": [[int(i), float(v)] for i, v in sorted(machine.power.items())],
        })
    payload = {
        "tasks": tasks,
        "edges": [[int(a), int(b)] for a, b in scenario.workflow.edges],
        "machines": machines,
        "forecast": _carbon_payload(scenario.carbon.forecast),
        "realised": _carbon_payload(scenario.carbon.realised),
        "delta": int(scenario.delta),
        "horizon": int(scenario.horizon),
        "carbon_budget": float(scenario.carbon_budget),
        "ci_max": float(scenario.ci_max),
    }
    return _sha256_json(payload)


def build_confirmatory_scenarios(config: dict, block: dict):
    design = config["scientific_design"]
    canonical = build_scenario(
        block["workflow_family"],
        int(block["carbon_region"]),
        seed=int(design["scenario_generation_seed"]),
        deadline_regime=design["deadline_regime"],
        carbon_profile=block["carbon_profile"],
        perfect_forecast=True,
    )
    if canonical.carbon.forecast != canonical.carbon.realised:
        raise RuntimeError("RQ3 perfect-information firewall violation: c_hat != c")

    carbonlgmh_scenario = copy.deepcopy(canonical)
    greedy_scenario = copy.deepcopy(canonical)
    for name, sc in ((METHOD_CARBONLGMH, carbonlgmh_scenario), (METHOD_GREEDY, greedy_scenario)):
        if sc.carbon.forecast != sc.carbon.realised:
            raise RuntimeError(f"RQ3 perfect-information firewall violation for {name}")
    if scenario_fingerprint(carbonlgmh_scenario) != scenario_fingerprint(greedy_scenario):
        raise RuntimeError("fair-comparison firewall violation: method scenarios differ")
    if carbon_signal_sha256(carbonlgmh_scenario) != carbon_signal_sha256(greedy_scenario):
        raise RuntimeError("fair-comparison firewall violation: carbon signals differ")
    return canonical, carbonlgmh_scenario, greedy_scenario


def _schedule_payload(schedule) -> dict:
    return {
        "assignment": [[int(i), int(j)] for i, j in sorted(schedule.assignment.items())],
        "start": [[int(i), int(st)] for i, st in sorted(schedule.start.items())],
    }


def _truth_objectives(schedule, scenario) -> List[float]:
    return [
        float(direct_f1(schedule, scenario, truth=True)),
        float(direct_f2(schedule, scenario)),
        float(direct_f3(schedule, scenario)),
        float(direct_f4(schedule, scenario)),
    ]


def _truth_archive_entry(search_entry, scenario, index: int) -> dict:
    truth = _truth_objectives(search_entry.schedule, scenario)
    truth_norm = [float(x) for x in normalize(truth, scenario)]
    violations = check_constraints(search_entry.schedule, scenario, forecast=False, partial=False)
    truth_budget_violation = bool(truth[0] > float(scenario.carbon_budget) + 1e-12)
    return {
        "archive_index": int(index),
        "schedule": _schedule_payload(search_entry.schedule),
        "search_objectives_forecast": [float(x) for x in search_entry.objective.tolist()],
        "search_normalized_forecast": [float(x) for x in search_entry.normalized.tolist()],
        "truth_objectives": truth,
        "truth_normalized": truth_norm,
        "truth_feasible": not violations,
        "truth_budget_violation": truth_budget_violation,
        "truth_violations": [v.name for v in violations],
        "z": [float(x) for x in search_entry.z.tolist()],
    }


def _dominates(a: Iterable[float], b: Iterable[float]) -> bool:
    aa = np.asarray(list(a), dtype=float)
    bb = np.asarray(list(b), dtype=float)
    return bool(np.all(aa <= bb) and np.any(aa < bb))


def _truth_nondominated(entries: List[dict]) -> List[dict]:
    feasible = [e for e in entries if e["truth_feasible"] and not e["truth_budget_violation"]]
    out = []
    for i, candidate in enumerate(feasible):
        if any(
            j != i and _dominates(other["truth_normalized"], candidate["truth_normalized"])
            for j, other in enumerate(feasible)
        ):
            continue
        out.append(candidate)
    return out


def _nhv_from_truth_entries(entries: List[dict], eta: float) -> float:
    points = [e["truth_normalized"] for e in entries]
    return normalized_hypervolume(points, eta=eta)


def _carbonlgmh_config(config: dict) -> HybridConfig:
    budget = config["search_budget"]
    fixed = config["carbonlgmh_fixed_parameters"]
    return HybridConfig(
        population_size=int(budget["population_size"]),
        iterations=int(budget["iterations"]),
        rho_G=float(fixed["rho_G"]),
        rho_L=float(fixed["rho_L"]),
        rho_J=float(fixed["rho_J"]),
        beta_L=float(fixed["beta_L"]),
        gamma_L=float(fixed["gamma_L"]),
        kappa_G=float(fixed["kappa_G"]),
        rho_T=float(fixed["rho_T"]),
        epsilon=float(fixed["epsilon"]),
        max_initial_attempts=int(fixed["max_initial_attempts"]),
    )


def _base_row(config: dict, block: dict, seed: int, scenario, config_sha256: str) -> Dict[str, Any]:
    design = config["scientific_design"]
    pref = config["evaluation"]["preference_regret"]
    return {
        "scenario_block_id": block["id"],
        "workflow_family": block["workflow_family"],
        "carbon_region": int(block["carbon_region"]),
        "carbon_profile": block["carbon_profile"],
        "scenario_seed": int(design["scenario_generation_seed"]),
        "seed": int(seed),
        "forecast_condition": design["forecast_condition"],
        "forecast_equals_truth": True,
        "L_pref": pref.get("output_value"),
        "L_pref_status": pref["status"],
        "carbon_budget": float(scenario.carbon_budget),
        "horizon": int(scenario.horizon),
        "delta": int(scenario.delta),
        "scenario_fingerprint": scenario_fingerprint(scenario),
        "carbon_signal_sha256": carbon_signal_sha256(scenario),
        "config_sha256": config_sha256,
    }


def _fingerprint_row(row: dict) -> str:
    # Runtime is intentionally excluded: it is measured wall time, not a
    # deterministic scientific result. The fingerprint covers all deterministic
    # row content plus the truth-archive checksum.
    payload = {k: row.get(k) for k in OUTPUT_COLUMNS if k not in {"runtime_seconds", "result_fingerprint"}}
    return _sha256_json(payload)


def run_carbonlgmh(config: dict, block: dict, seed: int, scenario, config_sha256: str) -> Tuple[dict, List[dict]]:
    fixed = config["carbonlgmh_fixed_parameters"]
    cfg = _carbonlgmh_config(config)
    reference_directions = np.asarray(fixed["reference_directions"], dtype=float)

    t0 = time.perf_counter()
    result = CarbonLGMHScheduler(
        scenario,
        config=cfg,
        seed=int(seed),
        reference_directions=reference_directions,
    ).run()
    runtime = time.perf_counter() - t0

    if result.decoder_evaluations != LOCKED_DECODER_EVALUATIONS:
        raise RuntimeError(
            "M4C actual decoder-evaluation budget violation: expected "
            f"{LOCKED_DECODER_EVALUATIONS}, observed {result.decoder_evaluations}."
        )
    if not result.archive:
        raise RuntimeError("CarbonLGMH returned an empty archive")

    truth_entries = [
        _truth_archive_entry(entry, scenario, idx)
        for idx, entry in enumerate(result.archive)
    ]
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
    archive_sha = _sha256_json(truth_entries)
    eta = float(config["evaluation"]["hypervolume_reference_eta"])

    row = _base_row(config, block, seed, scenario, config_sha256)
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
        "truth_archive_sha256": archive_sha,
    })
    row["result_fingerprint"] = _fingerprint_row(row)
    return row, truth_entries


def run_greedy(config: dict, block: dict, seed: int, scenario, config_sha256: str) -> Tuple[dict, List[dict]]:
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
    archive_sha = _sha256_json([entry])

    row = _base_row(config, block, seed, scenario, config_sha256)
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
        "truth_archive_sha256": archive_sha,
    })
    row["result_fingerprint"] = _fingerprint_row(row)
    return row, [entry]


def execute_one_block_seed(config: dict, block_id: str, seed: int, config_sha256: str = "IN_MEMORY_CONFIG") -> dict:
    validate_config(config)
    approved_seeds = config["scientific_design"]["replication_seeds"]
    if int(seed) not in approved_seeds:
        raise ValueError(
            f"seed {seed} is not in the frozen 30-seed replication schedule: {approved_seeds}"
        )
    block = get_block(config, block_id)
    canonical, carbonlgmh_sc, greedy_sc = build_confirmatory_scenarios(config, block)

    carbon_row, carbon_archive = run_carbonlgmh(
        config, block, int(seed), carbonlgmh_sc, config_sha256
    )
    greedy_row, greedy_archive = run_greedy(
        config, block, int(seed), greedy_sc, config_sha256
    )

    if carbon_row["scenario_fingerprint"] != greedy_row["scenario_fingerprint"]:
        raise RuntimeError("post-run fairness check failed: scenario fingerprints differ")
    if carbon_row["carbon_signal_sha256"] != greedy_row["carbon_signal_sha256"]:
        raise RuntimeError("post-run perfect-information check failed: carbon signals differ")

    return {
        "block": block,
        "seed": int(seed),
        "scenario_metadata": describe_block({
            "workflow": block["workflow_family"],
            "region": block["carbon_region"],
            "scenario": canonical,
        }),
        "rows": [carbon_row, greedy_row],
        "archives": {
            METHOD_CARBONLGMH: carbon_archive,
            METHOD_GREEDY: greedy_archive,
        },
    }


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    return value


def _write_method_csv(path: Path, row: dict) -> None:
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerow({k: _csv_value(row.get(k)) for k in OUTPUT_COLUMNS})


def write_outputs(run: dict, config: dict, config_path: Path, config_sha256: str, output_root: str | Path) -> Path:
    root = Path(output_root)
    run_dir = root / run["block"]["id"] / f"seed_{run['seed']}"
    run_dir.mkdir(parents=True, exist_ok=False)

    rows = {row["method"]: row for row in run["rows"]}
    _write_method_csv(run_dir / "CarbonLGMH.csv", rows[METHOD_CARBONLGMH])
    _write_method_csv(run_dir / "Greedy-CA-ST.csv", rows[METHOD_GREEDY])

    (run_dir / "CarbonLGMH_truth_archive.json").write_text(
        json.dumps(run["archives"][METHOD_CARBONLGMH], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (run_dir / "Greedy-CA-ST_truth_archive.json").write_text(
        json.dumps(run["archives"][METHOD_GREEDY], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    shutil.copyfile(config_path, run_dir / "config_snapshot.json")
    if DEFAULT_SCHEMA.exists():
        shutil.copyfile(DEFAULT_SCHEMA, run_dir / "output_schema_snapshot.json")

    metadata = {
        "milestone": "M4C_CONFIRMATORY_HARNESS",
        "inference_performed": False,
        "full_15x30_campaign_performed": False,
        "scenario_block_id": run["block"]["id"],
        "seed": run["seed"],
        "config_sha256": config_sha256,
        "scenario_metadata": run["scenario_metadata"],
        "method_result_fingerprints": {
            row["method"]: row["result_fingerprint"] for row in run["rows"]
        },
        "perfect_information": True,
        "search_budget": config["search_budget"],
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )

    log_lines = [
        "M4C confirmatory harness validation run",
        f"block={run['block']['id']}",
        f"seed={run['seed']}",
        "forecast_condition=perfect_information (c_hat=c)",
        f"CarbonLGMH decoder_evaluations={rows[METHOD_CARBONLGMH]['decoder_evaluations']}",
        f"CarbonLGMH result_fingerprint={rows[METHOD_CARBONLGMH]['result_fingerprint']}",
        f"Greedy-CA-ST result_fingerprint={rows[METHOD_GREEDY]['result_fingerprint']}",
        "confirmatory_inference_performed=false",
    ]
    (run_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return run_dir


def _print_result_summary(run: dict, run_dir: Path) -> None:
    print(f"output_dir={run_dir}")
    for row in run["rows"]:
        print(
            f"{row['method']}: "
            f"truth_carbon={row['truth_carbon']:.12g} "
            f"truth_energy={row['truth_energy']:.12g} "
            f"truth_sla={row['truth_sla']:.12g} "
            f"truth_makespan={row['truth_makespan']:.12g} "
            f"nHV={row['nHV']:.12g} "
            f"L_pref={row['L_pref']} "
            f"archive_size={row['archive_size']} "
            f"decoder_evaluations={row['decoder_evaluations']} "
            f"fingerprint={row['result_fingerprint']}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run exactly one frozen M4C scenario block x one seed."
    )
    ap.add_argument("--block", required=True, help="Frozen scenario block ID")
    ap.add_argument("--seed", required=True, type=int, help="Frozen replication seed")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument(
        "--output-root",
        default=None,
        help="Optional output root; default is config output.default_root",
    )
    args = ap.parse_args()

    config, config_path, config_sha256 = load_config(args.config)
    print("M4C SCENARIO-BLOCK VALIDATION")
    print(validation_table(config))
    print(
        "validated: 5 workflow families x 3 carbon regions = 15 unique blocks; "
        "budget lock 30 x 33 = 1020"
    )

    run = execute_one_block_seed(config, args.block, args.seed, config_sha256=config_sha256)
    output_root = args.output_root or config["output"]["default_root"]
    run_dir = write_outputs(run, config, config_path, config_sha256, output_root)
    _print_result_summary(run, run_dir)


if __name__ == "__main__":
    main()
