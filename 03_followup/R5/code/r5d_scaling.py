#!/usr/bin/env python3
"""R5-D1: large-workflow scaling of GreedyCAST, CarbonAwareHEFT(0.5) and FeasibilityFirstNSGA2 (pop 120, gen 40,
rng seeds 42 and 43) with the R4 pairwise relative tie-break (rel_tol_1e-09) installed in every worker.

Grid: topology {wide, layered, diamond, chain} x N {24, 48, 96, 192, 384} x 10 instance seeds, gamma = 0.10,
6 VMs, carbon traces = real CO2Map TRAIN windows (same rule as the R2/R4 'co2map_train' source).
Parallelism: multiprocessing Pool with nproc-4 workers, one instance per task, OMP/MKL threads = 1, so every
per-instance runtime is measured inside a single worker process (wall-clock, time.perf_counter).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r5_common as C  # noqa: E402
import p2_2_r4_pairwise as r4p  # noqa: E402

TOPOS = ("wide", "layered", "diamond", "chain")
GAMMA = 0.10
_CO2 = None


def _init(csv_path):
    global _CO2
    r4p.install("tiebreak")
    _CO2, _ = C.rc.read_co2map_matrix(C.guard_csv(csv_path))


def _job(job):
    topo, n, k, pop, gen, nseeds = job
    seed = 200_000 + 10_000 * TOPOS.index(topo) + 10 * n + k
    inst = C.p21.generate_synthetic_dag(topo, num_tasks=n, num_vms=6, rng_seed=seed)
    n_slots = len(inst.vms[0].carbon_trace)
    start = int(np.random.default_rng(5000 + seed).integers(0, _CO2.shape[0] - n_slots - 4))
    inst = C.rc.apply_co2map_window(inst, _CO2, start)
    t0 = time.perf_counter()
    L, U, _ = C.p21.compute_carbon_bounds(inst)
    bounds_ms = (time.perf_counter() - t0) * 1e3
    B = L + GAMMA * (U - L)
    rec = {"topology": topo, "N": n, "instance_seed": seed, "n_slots": n_slots, "L": L, "U": U, "B": B,
           "bounds_ms": bounds_ms, "pid": os.getpid(), "tie_rule": C.p22.lexicographic_compare.__name__}
    for name, alg in (("GreedyCAST", C.p22.GreedyCAST()), ("CarbonAwareHEFT", C.p22.CarbonAwareHEFT(carbon_weight=0.5))):
        t0 = time.perf_counter()
        r = alg.schedule(inst, B)
        rec[name] = {"feasible": bool(r.feasible), "carbon": r.carbon_gco2e, "makespan": r.makespan,
                     "runtime_ms": (time.perf_counter() - t0) * 1e3}
    runs = []
    for s in nseeds:
        t0 = time.perf_counter()
        r, front = C.p22.FeasibilityFirstNSGA2(pop_size=pop, generations=gen, rng_seed=s).schedule(inst, B)
        runs.append({"rng_seed": s, "feasible": bool(r.feasible), "carbon": r.carbon_gco2e, "makespan": r.makespan,
                     "front_size": len(front), "runtime_ms": (time.perf_counter() - t0) * 1e3})
    rec["FeasibilityFirstNSGA2"] = {"feasible": all(x["feasible"] for x in runs),
                                    "carbon": statistics.mean(x["carbon"] for x in runs),
                                    "makespan": statistics.mean(x["makespan"] for x in runs),
                                    "runtime_ms": statistics.mean(x["runtime_ms"] for x in runs), "runs": runs}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--workers", type=int, default=C.default_workers())
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    sizes, inst_n, pop, gen, nseeds = [24, 48, 96, 192, 384], 10, 120, 40, [42, 43]
    if a.smoke_test:
        sizes, inst_n, pop, gen, nseeds = [24, 48], 1, 20, 4, [42]
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(t, n, k, pop, gen, nseeds) for n in sorted(sizes, reverse=True) for t in TOPOS for k in range(inst_n)]
    import multiprocessing as mp
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.co2map_csv,)) as pool:
        recs = pool.map(_job, jobs, chunksize=1)
    elapsed = time.perf_counter() - t0
    recs.sort(key=lambda r: (TOPOS.index(r["topology"]), r["N"], r["instance_seed"]))
    algs = ("GreedyCAST", "CarbonAwareHEFT", "FeasibilityFirstNSGA2")
    cells, tests = [], []
    for t in TOPOS:
        for n in sizes:
            rs = [r for r in recs if r["topology"] == t and r["N"] == n]
            c = {"topology": t, "N": n, "n_instances": len(rs), "mean_bounds_ms": statistics.mean(r["bounds_ms"] for r in rs)}
            for al in algs:
                rt = [r[al]["runtime_ms"] for r in rs]
                c[f"{al}_feasible_pct"] = 100.0 * sum(r[al]["feasible"] for r in rs) / len(rs)
                c[f"{al}_runtime_ms_mean"] = statistics.mean(rt)
                c[f"{al}_runtime_ms_sd"] = statistics.stdev(rt) if len(rt) > 1 else 0.0
                c[f"{al}_makespan_mean"] = statistics.mean(r[al]["makespan"] for r in rs)
                c[f"{al}_carbon_over_B_mean"] = statistics.mean(r[al]["carbon"] / r["B"] for r in rs)
            for x, y in (("FeasibilityFirstNSGA2", "CarbonAwareHEFT"), ("FeasibilityFirstNSGA2", "GreedyCAST"), ("CarbonAwareHEFT", "GreedyCAST")):
                for m in ("makespan", "carbon"):
                    d = [r[x][m] - r[y][m] for r in rs]
                    tests.append({"topology": t, "N": n, "a": x, "b": y, "metric": m, "n": len(d), "mean_diff": statistics.mean(d),
                                  "wlt_a": list(C.rc.wlt(d, tol=1e-9)), "p_raw": C.rc.wilcoxon_p(d, tol=1e-9)})
            cells.append(c)
    for m in ("makespan", "carbon"):
        fam = [x for x in tests if x["metric"] == m]
        for x, p in zip(fam, C.rc.holm([x["p_raw"] for x in fam])):
            x["p_holm"] = p
    by_n = {}
    for n in sizes:
        rs = [r for r in recs if r["N"] == n]
        by_n[str(n)] = {al: {"feasible_pct": 100.0 * sum(r[al]["feasible"] for r in rs) / len(rs),
                             "runtime_ms_mean": statistics.mean(r[al]["runtime_ms"] for r in rs),
                             "runtime_ms_median": statistics.median(r[al]["runtime_ms"] for r in rs),
                             "n": len(rs)} for al in algs}
        nh = [x for x in tests if x["N"] == n and x["a"] == "FeasibilityFirstNSGA2" and x["b"] == "CarbonAwareHEFT" and x["metric"] == "makespan"]
        by_n[str(n)]["NSGA_vs_HEFT_makespan_wlt"] = [sum(x["wlt_a"][j] for x in nh) for j in range(3)]
        by_n[str(n)]["NSGA_vs_HEFT_makespan_cells_sig_better"] = sum(x["mean_diff"] < 0 and x["p_holm"] < 0.05 for x in nh)
        by_n[str(n)]["NSGA_vs_HEFT_makespan_cells_sig_worse"] = sum(x["mean_diff"] > 0 and x["p_holm"] < 0.05 for x in nh)
    # log-log runtime scaling exponent per algorithm (median runtime vs N)
    slopes = {}
    for al in algs:
        xs = np.log([float(n) for n in sizes])
        ys = np.log([by_n[str(n)][al]["runtime_ms_median"] for n in sizes])
        slopes[al] = float(np.polyfit(xs, ys, 1)[0]) if len(sizes) > 1 else None
    payload = {"experiment": "R5-D1", "smoke_test": a.smoke_test, "gamma": GAMMA, "sizes": sizes, "instances_per_cell": inst_n,
               "nsga": {"pop": pop, "gen": gen, "rng_seeds": nseeds}, "workers": a.workers, "tie_rule": "rel_tol_1e-09 (R4 lex_pairwise)",
               "worker_tie_rules": sorted({r["tie_rule"] for r in recs}), "n_worker_pids": len({r["pid"] for r in recs}),
               "elapsed_s": round(elapsed, 1), "all_feasible": all(r[al]["feasible"] for r in recs for al in algs),
               "by_N": by_n, "runtime_loglog_slope": slopes, "cells": cells, "tests": tests, "records": recs}
    (out / "r5d_scaling_results.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("elapsed_s", "all_feasible", "worker_tie_rules", "n_worker_pids", "runtime_loglog_slope")}), flush=True)
    for n in sizes:
        print(n, json.dumps(by_n[str(n)]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
