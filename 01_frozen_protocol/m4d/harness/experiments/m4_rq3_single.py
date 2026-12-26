"""Single-process isolated RQ3 run used by the batch pilot harness."""
from __future__ import annotations

import argparse
import json

from experiments.m4_rq3_pilot import run_one
from optimization.carbonlgmh_scheduler import HybridConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workflow', required=True)
    ap.add_argument('--region', type=int, required=True)
    ap.add_argument('--scenario-seed', type=int, default=42)
    ap.add_argument('--run-seed', type=int, default=42)
    ap.add_argument('--iterations', type=int, default=50)
    ap.add_argument('--population', type=int, default=30)
    args = ap.parse_args()
    cfg = HybridConfig(population_size=args.population, iterations=args.iterations, max_initial_attempts=20000)
    out = run_one(args.workflow, args.region, args.scenario_seed, args.run_seed, cfg)
    print(json.dumps(out, sort_keys=True))


if __name__ == '__main__':
    main()
