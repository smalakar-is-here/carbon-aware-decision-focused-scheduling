"""Prepare (but do not fit) the frozen M4D moderator-analysis dataset.

This module pairs method rows and constructs the moderator design variables for
H3/H4.  It deliberately performs no hypothesis test, no p-value calculation,
and no model fitting during harness validation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


PAIR_KEY = (
    "scenario_id",
    "workflow_family",
    "carbon_region",
    "deadline_regime",
    "variability_regime",
    "seed",
)

ANALYSIS_COLUMNS = [
    "scenario_id",
    "base_scenario_block_id",
    "workflow_family",
    "carbon_region",
    "carbon_profile",
    "deadline_regime",
    "T_tight",
    "slack_ratio",
    "variability_regime",
    "V_c",
    "T_tight_x_V_c",
    "mean_CI",
    "seed",
    "deltaE",
    "delta_nHV",
    "delta_energy",
    "delta_sla",
    "delta_makespan",
    "carbonlgmh_truth_carbon",
    "greedy_truth_carbon",
    "carbonlgmh_nHV",
    "greedy_nHV",
]


def _coerce(value: str):
    if value == "":
        return None
    if value in {"True", "False"}:
        return value == "True"
    try:
        if any(ch in value for ch in ".eE"):
            return float(value)
        return int(value)
    except (TypeError, ValueError):
        return value


def read_method_rows(root: str | Path) -> List[dict]:
    root = Path(root)
    rows: List[dict] = []
    for name in ("CarbonLGMH.csv", "Greedy-CA-ST.csv"):
        for path in sorted(root.rglob(name)):
            with path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    parsed = {k: _coerce(v) for k, v in row.items()}
                    parsed["_source"] = str(path)
                    rows.append(parsed)
    return rows


def pair_method_rows(rows: Iterable[dict]) -> List[dict]:
    grouped: Dict[Tuple, Dict[str, dict]] = {}
    for row in rows:
        key = tuple(row[k] for k in PAIR_KEY)
        methods = grouped.setdefault(key, {})
        method = row["method"]
        if method in methods:
            raise RuntimeError(f"duplicate method row for {key}: {method}")
        methods[method] = row

    paired: List[dict] = []
    for key, methods in sorted(grouped.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        if set(methods) != {"CarbonLGMH", "Greedy-CA-ST"}:
            raise RuntimeError(f"unpaired M4D method rows for {key}: {sorted(methods)}")
        cl = methods["CarbonLGMH"]
        gr = methods["Greedy-CA-ST"]
        immutable_fields = [
            "scenario_id", "base_scenario_block_id", "workflow_family", "carbon_region",
            "carbon_profile", "deadline_regime", "deadline_tightness", "slack_ratio",
            "variability_regime", "V_c", "mean_CI", "seed", "scenario_fingerprint",
            "carbon_signal_sha256", "carbon_budget", "horizon", "delta",
        ]
        for field in immutable_fields:
            if cl[field] != gr[field]:
                raise RuntimeError(f"paired fairness mismatch in {field} for {key}")

        T = float(cl["deadline_tightness"])
        V = float(cl["V_c"])
        paired.append({
            "scenario_id": cl["scenario_id"],
            "base_scenario_block_id": cl["base_scenario_block_id"],
            "workflow_family": cl["workflow_family"],
            "carbon_region": int(cl["carbon_region"]),
            "carbon_profile": cl["carbon_profile"],
            "deadline_regime": cl["deadline_regime"],
            "T_tight": T,
            "slack_ratio": float(cl["slack_ratio"]),
            "variability_regime": cl["variability_regime"],
            "V_c": V,
            "T_tight_x_V_c": T * V,
            "mean_CI": float(cl["mean_CI"]),
            "seed": int(cl["seed"]),
            "deltaE": float(gr["truth_carbon"]) - float(cl["truth_carbon"]),
            "delta_nHV": float(gr["nHV"]) - float(cl["nHV"]),
            "delta_energy": float(gr["truth_energy"]) - float(cl["truth_energy"]),
            "delta_sla": float(gr["truth_sla"]) - float(cl["truth_sla"]),
            "delta_makespan": float(gr["truth_makespan"]) - float(cl["truth_makespan"]),
            "carbonlgmh_truth_carbon": float(cl["truth_carbon"]),
            "greedy_truth_carbon": float(gr["truth_carbon"]),
            "carbonlgmh_nHV": float(cl["nHV"]),
            "greedy_nHV": float(gr["nHV"]),
        })
    return paired


def write_analysis_dataset(rows: Iterable[dict], output_csv: str | Path, spec_json: str | Path | None = None):
    paired = pair_method_rows(rows)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ANALYSIS_COLUMNS)
        writer.writeheader()
        writer.writerows(paired)

    spec = {
        "status": "DESIGN_MATRIX_ONLY_NO_INFERENCE",
        "response": "deltaE = truth_carbon(Greedy-CA-ST) - truth_carbon(CarbonLGMH)",
        "formula": "deltaE ~ T_tight * V_c + C(workflow_family) + C(carbon_region)",
        "random_effects_plan": [
            "random intercept for base_scenario_block_id",
            "crossed random intercept for seed if supported by the final mixed-model implementation"
        ],
        "statistical_unit": "scenario_block = workflow_family x carbon_region x deadline_regime x variability_regime",
        "blocking_unit": "base_scenario_block = workflow_family x carbon_region",
        "repeated_measurements": "seed within scenario block",
        "mean_CI_handling": "exactly matched at 220 by design; logged as a balance diagnostic, not fitted as a covariate",
        "p_values_computed": False,
        "model_fit_performed": False,
        "n_paired_rows": len(paired),
    }
    if spec_json is not None:
        spec_json = Path(spec_json)
        spec_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return paired, spec


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare M4D paired moderator design data; do not fit inference.")
    ap.add_argument("--input-root", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--spec-json", required=True)
    args = ap.parse_args()
    rows = read_method_rows(args.input_root)
    paired, spec = write_analysis_dataset(rows, args.output_csv, args.spec_json)
    print(f"paired_rows={len(paired)}")
    print("model_fit_performed=false")
    print("p_values_computed=false")


if __name__ == "__main__":
    main()
