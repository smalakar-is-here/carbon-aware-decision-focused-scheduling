"""M4B RQ3 pilot: perfect-information CarbonLGMH vs Greedy-CA-ST.

Controlled synthetic pilot only. The confirmatory protocol is larger (15
scenario blocks x 30 matched replications); this script is intentionally
configurable and preserves every run in long-form CSV.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from baselines.greedy_ca_st import greedy_ca_st
from experiments.scenario_suite import build_scenario, _family_sizes
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler, HybridConfig
from evaluation.objectives import direct_f1


def run_one(workflow: str, region: int, scenario_seed: int, run_seed: int, config: HybridConfig):
    # Rebuild a fresh scenario for every matched run to prevent accidental
    # state coupling across replications.
    sc = build_scenario(workflow, region, seed=scenario_seed, perfect_forecast=True)
    hybrid = CarbonLGMHScheduler(sc, config=config, seed=run_seed).run()
    greedy = greedy_ca_st(sc)
    h_truth_carbon = min(direct_f1(e.schedule, sc, truth=True) for e in hybrid.archive)
    g_truth_carbon = direct_f1(greedy["schedule"], sc, truth=True)
    return {
        "workflow": workflow,
        "region": int(region),
        "scenario_seed": int(scenario_seed),
        "run_seed": int(run_seed),
        "hybrid_truth_carbon": float(h_truth_carbon),
        "greedy_truth_carbon": float(g_truth_carbon),
        "deltaE": float(g_truth_carbon - h_truth_carbon),
        "hybrid_archive_size": len(hybrid.archive),
        "hybrid_decoder_evaluations": hybrid.decoder_evaluations,
        "greedy_feasible": True,
    }


def main():
    import json
    import subprocess
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--replications", type=int, default=1)
    ap.add_argument("--output", type=str, default="m4b_rq3_pilot.csv")
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--population", type=int, default=30)
    ap.add_argument("--workflow", type=str, default=None)
    ap.add_argument("--region", type=int, default=None)
    args = ap.parse_args()

    workflows = [args.workflow] if args.workflow else list(_family_sizes())
    regions = [args.region] if args.region is not None else [0, 1, 2]
    rows = []
    for workflow in workflows:
        for region in regions:
            for r in range(args.replications):
                cmd = [
                    sys.executable, "-m", "experiments.m4_rq3_single",
                    "--workflow", workflow, "--region", str(region),
                    "--scenario-seed", str(args.seed), "--run-seed", str(args.seed + r),
                    "--iterations", str(args.iterations), "--population", str(args.population),
                ]
                raw = subprocess.check_output(cmd, text=True, cwd=Path(__file__).resolve().parents[1])
                rows.append(json.loads(raw.strip().splitlines()[-1]))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
    print(f"replications={args.replications} iterations={args.iterations} population={args.population}")


if __name__ == "__main__":
    main()
