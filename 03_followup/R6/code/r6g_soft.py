#!/usr/bin/env python3
"""R6-G (zero GPU): soft-cap vs hard-cap SLA penalty phase boundary, from the R6-A rows (same CA-HEFT schedules).

J_soft(beta) = J(pi; c, w) + beta * max(0, E(pi; c) - B) / B, regret = mean_w max(0, J_soft - J_o(w));
beta = inf is the strict non-rewarded J_ceil (identical to score_strict). For every beta on the grid: pooled mean R_bar,
Holm-significant cells better/worse vs pto (pooled n = 145 and seed-averaged n = 29 families). beta*: for each arm, the
exact sign change of the pooled mean Delta R_bar(beta) vs pto (monotone piecewise-linear in beta; bisection on
[0, 1e6]) and the first grid beta at which Holm-better cells exceed Holm-worse cells.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r6_common as R  # noqa: E402

BETAS = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, math.inf]
ARMS = ["pto", "pto_conf0.05", "ridge", "ridge_conf0.05", "patchtf_pto", "patchtf_conf0.05", "spo_l1", "r3raw"]


def load(path, gam):
    rows = []
    with gzip.open(path, "rt", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            g = float(r["gamma"])
            if g not in gam or r["arm"] not in ARMS:
                continue
            for k in ["gamma", "budget", "violation_gco2e", "realised_carbon_gco2e", "realised_makespan_s", "r_bar", "r_max", "viol_rel"] + \
                     [f"j_o{i}" for i in range(5)] + [f"j_raw{i}" for i in range(5)]:
                r[k] = float(r[k])
            r["window"], r["seed_idx"] = int(r["window"]), int(r["seed_idx"])
            r["feasible"] = r["feasible"] == "True"
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r6a-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((pathlib.Path(a.r6a_dir) / "r6a_results.json").read_text())
    gam, topos, S, ne = meta["gammas_binding"], meta["topologies"], len(meta["seeds"]), meta["n_eval_windows"]
    base = load(pathlib.Path(a.r6a_dir) / "r6a_rows.csv.gz", set(gam))

    def at_beta(beta):
        return [dict(r, r_bar=R.soft_r_bar(r, beta), set="soft") for r in base]

    per_beta = {}
    for beta in BETAS:
        rows = at_beta(beta)
        ex = R.experiment(rows, "soft", topos, gam, ARMS, "pto", S, ne)
        per_beta[str(beta)] = {"pooled": {arm: {"r_bar_mean": ex["pooled"][arm]["r_bar_mean"], "r_bar_sd": ex["pooled"][arm]["r_bar_sd"],
                                                **({k: ex["pooled"][arm][k] for k in ("cells_sig_better_holm05", "cells_sig_worse_holm05", "wlt")} if arm != "pto" else {})}
                                          for arm in ARMS},
                               "seedavg": ex["seedavg_summary"]}
        print(f"[R6-G] beta={beta}: " + ", ".join(f"{arm} {per_beta[str(beta)]['pooled'][arm]['r_bar_mean']:.4f}" for arm in ARMS), flush=True)

    # exact pooled crossover beta* per arm (mean over all rows of the arm minus the same for pto)
    by_arm = {arm: [r for r in base if r["arm"] == arm] for arm in ARMS}

    def delta(arm, beta):
        return statistics.mean(R.soft_r_bar(r, beta) for r in by_arm[arm]) - statistics.mean(R.soft_r_bar(r, beta) for r in by_arm["pto"])

    cross = {}
    for arm in ARMS[1:]:
        d0, dinf = delta(arm, 0.0), delta(arm, math.inf)
        info = {"delta_at_0": d0, "delta_at_inf": dinf}
        if d0 > 0 >= dinf or d0 < 0 <= dinf:
            lo, hi = 0.0, 1e6
            if (delta(arm, hi) > 0) == (d0 > 0):
                info["beta_star_pooled_mean"] = None
                info["note"] = "sign change only in the hard-cap limit (beta = inf)"
            else:
                for _ in range(200):
                    mid = 0.5 * (lo + hi)
                    if (delta(arm, mid) > 0) == (d0 > 0):
                        lo = mid
                    else:
                        hi = mid
                info["beta_star_pooled_mean"] = hi
        else:
            info["beta_star_pooled_mean"] = None
            info["note"] = "no sign change of the pooled mean difference over beta in [0, inf]"
        first = None
        for beta in BETAS:
            p = per_beta[str(beta)]["pooled"][arm]
            if p["cells_sig_better_holm05"] > p["cells_sig_worse_holm05"]:
                first = beta
                break
        info["first_grid_beta_holm_better_gt_worse_pooled"] = first
        cross[arm] = info
    payload = {"experiment": "R6-G", "betas": [str(b) for b in BETAS], "arms": ARMS, "ref": "pto", "gammas": gam, "topologies": topos,
               "definition": __doc__, "per_beta": per_beta, "crossover": cross}
    (out / "r6g_results.json").write_text(json.dumps(payload, indent=1, default=list), encoding="utf-8")
    print(json.dumps(cross), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
