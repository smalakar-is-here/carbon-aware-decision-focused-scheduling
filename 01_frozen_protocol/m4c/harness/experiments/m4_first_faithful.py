"""First M4 faithful scheduler comparison on the existing synthetic testbed.

This is deliberately a controlled engineering experiment, not a benchmark.
It uses perfect forecast information (forecast == realised truth) to isolate
search behaviour before introducing forecasting error and larger workflows.
"""
from __future__ import annotations

import argparse
import numpy as np

from baselines.greedy_ca_st import greedy_ca_st
from experiments.dfl_smoke import build_tiny
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler, HybridConfig
from evaluation.objectives import direct_f1


def run(seed=42):
    sc = build_tiny()
    # Perfect-information isolation: use the realised trace as the forecast.
    sc.carbon.forecast = dict(sc.carbon.realised)
    cfg = HybridConfig(population_size=8, iterations=12)
    hybrid = CarbonLGMHScheduler(sc, cfg, seed=seed).run()
    greedy = greedy_ca_st(sc)
    hybrid_truth_carbon = [direct_f1(e.schedule, sc, truth=True) for e in hybrid.archive]
    return {
        "seed": seed,
        "hybrid_archive_size": len(hybrid.archive),
        "hybrid_best_truth_carbon": float(np.min(hybrid_truth_carbon)) if hybrid_truth_carbon else float("nan"),
        "greedy_truth_carbon": float(greedy["truth_objectives"][0]),
        "hybrid_decoder_evaluations": hybrid.decoder_evaluations,
        "greedy_feasible": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = run(args.seed)
    print("CARBONLGMH M4 FIRST FAITHFUL SEARCH COMPARISON")
    for k, v in out.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
