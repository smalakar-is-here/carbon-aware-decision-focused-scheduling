#!/usr/bin/env python3
"""R2 Gate P2-2 at full scale (Tier-2 vNext): GreedyCAST vs CarbonAwareHEFT vs FeasibilityFirstNSGA2.

Grid (same instances as p2_1_full.py): source {synthetic, co2map_train} x topology {wide, layered,
diamond, chain} x size {24, 48} x 10 instance seeds x f {0.05, 0.10, 0.15}. NSGA-II: pop 120,
40 generations, 2 rng seeds per instance (per-instance values = mean over the 2 seeds; the
seed-to-seed spread is reported). Algorithms schedule on the TRUE trace (baseline-integrity gate,
as in R1). Paired Wilcoxon over the 20 instances of each (source, topology, f) cell, Holm per metric
across all cells x algorithm pairs. Calls the R1 classes unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2_common as rc  # noqa: E402
import p2_1_feasibility_seeding as p21  # noqa: E402
import p2_2_baselines_caheft_nsga2 as p22  # noqa: E402
from p2_1_full import TOPOLOGIES, instance_seed, make_instance  # noqa: E402

ALGOS = ("GreedyCAST", "CarbonAwareHEFT", "FeasibilityFirstNSGA2")
PAIRS = (("FeasibilityFirstNSGA2", "CarbonAwareHEFT"), ("FeasibilityFirstNSGA2", "GreedyCAST"), ("CarbonAwareHEFT", "GreedyCAST"))
_CO2 = None


def _init(csv_path):
    global _CO2
    _CO2, _ = rc.read_co2map_matrix(csv_path)


def _job(job):
    source, ti, topo, size, k, nsga_pop, nsga_gen, nsga_seeds = job
    seed = instance_seed(ti, size, k)
    inst = make_instance(source, topo, size, seed, _CO2)
    L, U, _ = p21.compute_carbon_bounds(inst)
    out = []
    for f in p21.BINDING_FRACTIONS:
        B = L + f * (U - L)
        rec = {"source": source, "topology": topo, "size": size, "instance_seed": seed, "f": f, "L": L, "U": U, "B": B}
        for name, alg in (("GreedyCAST", p22.GreedyCAST()), ("CarbonAwareHEFT", p22.CarbonAwareHEFT(carbon_weight=0.5))):
            t0 = time.perf_counter()
            r = alg.schedule(inst, B)
            rec[name] = {"feasible": bool(r.feasible), "carbon": r.carbon_gco2e, "makespan": r.makespan,
                         "violation": r.violation, "runtime_ms": (time.perf_counter() - t0) * 1e3}
        runs = []
        for s in nsga_seeds:
            t0 = time.perf_counter()
            r, front = p22.FeasibilityFirstNSGA2(pop_size=nsga_pop, generations=nsga_gen, rng_seed=s).schedule(inst, B)
            runs.append({"rng_seed": s, "feasible": bool(r.feasible), "carbon": r.carbon_gco2e, "makespan": r.makespan,
                         "violation": r.violation, "front_size": len(front), "runtime_ms": (time.perf_counter() - t0) * 1e3})
        rec["FeasibilityFirstNSGA2"] = {
            "feasible": all(x["feasible"] for x in runs), "carbon": statistics.mean(x["carbon"] for x in runs),
            "makespan": statistics.mean(x["makespan"] for x in runs), "violation": max(x["violation"] for x in runs),
            "runtime_ms": statistics.mean(x["runtime_ms"] for x in runs),
            "makespan_seed_spread": max(x["makespan"] for x in runs) - min(x["makespan"] for x in runs), "runs": runs}
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--sizes", nargs="+", type=int, default=[24, 48])
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--nsga-pop", type=int, default=120)
    ap.add_argument("--nsga-gen", type=int, default=40)
    ap.add_argument("--nsga-seeds", nargs="+", type=int, default=[42, 43])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    if a.smoke_test:
        a.sizes, a.instances, a.nsga_pop, a.nsga_gen, a.nsga_seeds = [24], 1, 36, 10, [42]
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(src, ti, topo, size, k, a.nsga_pop, a.nsga_gen, a.nsga_seeds)
            for src in ("synthetic", "co2map_train") for ti, topo in enumerate(TOPOLOGIES) for size in a.sizes for k in range(a.instances)]
    t0 = time.perf_counter()
    with Pool(a.workers, initializer=_init, initargs=(a.co2map_csv,)) as pool:
        recs = [r for chunk in pool.map(_job, jobs, chunksize=1) for r in chunk]
    elapsed = time.perf_counter() - t0
    recs.sort(key=lambda r: (r["source"], TOPOLOGIES.index(r["topology"]), r["size"], r["instance_seed"], r["f"]))

    cells, tests = [], []
    for src in ("synthetic", "co2map_train"):
        for topo in TOPOLOGIES:
            for f in p21.BINDING_FRACTIONS:
                rs = [r for r in recs if r["source"] == src and r["topology"] == topo and r["f"] == f]
                c = {"source": src, "topology": topo, "f": f, "n_instances": len(rs)}
                for al in ALGOS:
                    c[f"{al}_feasible_rate"] = sum(r[al]["feasible"] for r in rs) / len(rs)
                    c[f"{al}_mean_makespan_s"] = statistics.mean(r[al]["makespan"] for r in rs)
                    c[f"{al}_mean_carbon_over_B"] = statistics.mean(r[al]["carbon"] / r["B"] for r in rs)
                    c[f"{al}_mean_runtime_ms"] = statistics.mean(r[al]["runtime_ms"] for r in rs)
                c["nsga_mean_makespan_seed_spread_s"] = statistics.mean(r["FeasibilityFirstNSGA2"]["makespan_seed_spread"] for r in rs)
                for x, y in PAIRS:
                    for metric, key in (("makespan", "makespan"), ("carbon", "carbon")):
                        d = [r[x][key] - r[y][key] for r in rs]
                        tests.append({"source": src, "topology": topo, "f": f, "a": x, "b": y, "metric": metric,
                                      "n": len(d), "mean_diff": statistics.mean(d), "median_diff": statistics.median(d),
                                      "wlt_a": rc.wlt(d, tol=1e-9), "p_raw": rc.wilcoxon_p(d, tol=1e-9)})
                cells.append(c)
    for metric in ("makespan", "carbon"):
        fam = [t for t in tests if t["metric"] == metric]
        for t, p in zip(fam, rc.holm([t["p_raw"] for t in fam])):
            t["p_holm"] = p
    all_feasible = all(r[al]["feasible"] for r in recs for al in ALGOS)
    payload = {"gate": "P2-2", "run": "R2_full", "smoke_test": a.smoke_test, "co2map_csv": a.co2map_csv,
               "grid": {"sources": ["synthetic", "co2map_train"], "topologies": TOPOLOGIES, "sizes": a.sizes,
                        "instances_per_cell": a.instances, "f": p21.BINDING_FRACTIONS, "nsga_pop": a.nsga_pop,
                        "nsga_gen": a.nsga_gen, "nsga_seeds": a.nsga_seeds, "workers": a.workers},
               "n_schedules": len(recs) * (2 + len(a.nsga_seeds)), "P2_2a_all_feasible": all_feasible,
               "infeasible_records": [{"source": r["source"], "topology": r["topology"], "size": r["size"], "seed": r["instance_seed"],
                                       "f": r["f"], "algo": al, "violation": r[al]["violation"]}
                                      for r in recs for al in ALGOS if not r[al]["feasible"]],
               "elapsed_s": round(elapsed, 1), "cells": cells, "tests": tests, "records": recs}
    (out / "p2_2_full_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def t_of(src, topo, f, x, y, m):
        return next(t for t in tests if (t["source"], t["topology"], t["f"], t["a"], t["b"], t["metric"]) == (src, topo, f, x, y, m))

    tex = ["% R2 P2-2 full: Source & Topology & f & Feas G/H/N & Makespan(s) G & H & N & E/B G & H & N & W/L/T N-vs-H (makespan) & p_Holm"]
    for c in cells:
        t = t_of(c["source"], c["topology"], c["f"], "FeasibilityFirstNSGA2", "CarbonAwareHEFT", "makespan")
        fe = "/".join(f"{100*c[f'{al}_feasible_rate']:.0f}" for al in ALGOS)
        tex.append(f"{c['source'].replace('_', chr(92) + '_')} & {c['topology']} & {c['f']:.2f} & {fe}\\% & "
                   + " & ".join(f"{c[f'{al}_mean_makespan_s']:.1f}" for al in ALGOS) + " & "
                   + " & ".join(f"{c[f'{al}_mean_carbon_over_B']:.4f}" for al in ALGOS)
                   + f" & {t['wlt_a'][0]}/{t['wlt_a'][1]}/{t['wlt_a'][2]} & {rc.fmt_p(t['p_holm'])} \\\\")
    (out / "p2_2_full_latex_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(json.dumps({"n_schedules": payload["n_schedules"], "P2_2a_all_feasible": all_feasible,
                      "n_infeasible": len(payload["infeasible_records"]), "elapsed_s": payload["elapsed_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
