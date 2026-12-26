#!/usr/bin/env python3
"""R2 Gate P2-1 at full scale (Tier-2 vNext): feasibility-first seeding + tie-flip audit.

Grid: carbon source {synthetic (R1 generator), co2map_train (TRAIN-split windows)} x
topology {wide, layered, diamond, chain} x size {24, 48} x 10 instance seeds x f {0.05, 0.10, 0.15},
pop = 120. Calls the R1 functions unchanged.

Tie-flip audit: the R1 smoke test perturbs cost ~12.35 by +-4.4e-16, which is below one ULP at that
magnitude (1.8e-15), so base + delta == base and the test cannot fail. R2 adds perturbations of
1, 2 and 4 ULP on 100,000 random (cost, makespan) pairs and reports flip rates for the eps=1e-12
quantised key and for the raw (unquantised) float key.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2_common as rc  # noqa: E402
import p2_1_feasibility_seeding as p21  # noqa: E402

TOPOLOGIES = ("wide", "layered", "diamond", "chain")


def make_instance(source, topo, size, seed, co2):
    inst = p21.generate_synthetic_dag(topo, num_tasks=size, num_vms=6, rng_seed=seed)
    if source == "co2map_train":
        n_slots = len(inst.vms[0].carbon_trace)
        start = int(np.random.default_rng(5000 + seed).integers(0, co2.shape[0] - n_slots - 4))
        inst = rc.apply_co2map_window(inst, co2, start)
    return inst


def instance_seed(topo_idx, size, k):
    return 10_000 + 1_000 * topo_idx + 10 * size + k


def tie_flip_audit(n: int, seed: int = 20261218):
    rng = np.random.default_rng(seed)
    costs = rng.uniform(1.0, 50.0, n)
    mss = rng.uniform(500.0, 3000.0, n)
    out = {}

    def perturb(x, kind, sign):
        if kind == "abs_4.4e-16":
            return x + sign * 4.4e-16
        k = int(kind.split("_")[1])
        y = x.copy()
        for _ in range(k):
            y = np.nextafter(y, sign * np.inf)
        return y

    for kind in ("abs_4.4e-16", "ulp_1", "ulp_2", "ulp_4"):
        for sign in (-1.0, 1.0):
            c2 = perturb(costs, kind, sign)
            m2 = perturb(mss, kind, -sign)
            unchanged = int(np.sum((c2 == costs) & (m2 == mss)))
            flips_q = flips_raw = 0
            for c, m, cc, mm in zip(costs, mss, c2, m2):
                if not (p21.lexicographic_compare(c, m, (0, 1, 2)) < p21.lexicographic_compare(cc, mm, (0, 1, 3))):
                    flips_q += 1
                if not ((c, m, (0, 1, 2)) < (cc, mm, (0, 1, 3))):
                    flips_raw += 1
            out[f"{kind}_{'neg' if sign < 0 else 'pos'}"] = {
                "n": n, "perturbation_had_no_effect": unchanged,
                "flips_eps_quantised": flips_q, "flip_rate_eps_quantised": flips_q / n,
                "flips_raw_float": flips_raw, "flip_rate_raw_float": flips_raw / n}
    # R1 smoke-test reproduction (single base point)
    base_c, base_m = 12.345678901234, 450.123456789012
    r1 = 0
    for delta in (-4.4e-16, -1.1e-16, 0.0, 1.1e-16, 4.4e-16):
        if not (p21.lexicographic_compare(base_c, base_m, (0, 1, 2)) < p21.lexicographic_compare(base_c + delta, base_m - delta, (0, 1, 3))):
            r1 += 1
    out["r1_smoke_reproduction"] = {"tie_flips": r1, "base_plus_4.4e-16_equals_base": (base_c + 4.4e-16) == base_c}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--sizes", nargs="+", type=int, default=[24, 48])
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--pop", type=int, default=120)
    ap.add_argument("--tie-trials", type=int, default=100_000)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    if a.smoke_test:
        a.sizes, a.instances, a.tie_trials = [24], 1, 2000
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    co2, cols = rc.read_co2map_matrix(a.co2map_csv)
    t0 = time.perf_counter()
    recs = []
    for source in ("synthetic", "co2map_train"):
        for ti, topo in enumerate(TOPOLOGIES):
            for size in a.sizes:
                for k in range(a.instances):
                    seed = instance_seed(ti, size, k)
                    inst = make_instance(source, topo, size, seed, co2)
                    L, U, amin = p21.compute_carbon_bounds(inst)
                    rng_naive = np.random.default_rng(9000 + seed)
                    for f in p21.BINDING_FRACTIONS:
                        B = L + f * (U - L)
                        pop = p21.seed_feasible_population(inst, budget_gco2e=B, pop_size=a.pop, rng_seed=100 + seed)
                        n_feas = sum(1 for ind in pop if ind.feasible)
                        n_distinct = len({ind.assignment for ind in pop})
                        naive = sum(1 for _ in range(a.pop) if p21.evaluate_assignment(
                            inst, rng_naive.integers(0, inst.num_vms, size=inst.num_tasks), B).feasible)
                        recs.append({"source": source, "topology": topo, "size": size, "instance_seed": seed, "f": f,
                                     "L": L, "U": U, "B": B, "pop": a.pop, "elite_seed_feasible": bool(pop[1].feasible),
                                     "anchor_L_feasible": bool(pop[0].feasible), "seeded_feasible": n_feas,
                                     "seeded_fallback_rate": 1 - n_feas / a.pop, "distinct_assignments": n_distinct,
                                     "naive_random_feasible": naive, "naive_fallback_rate": 1 - naive / a.pop,
                                     "elite_makespan_s": pop[1].makespan, "elite_carbon_gco2e": pop[1].carbon_gco2e})
    t_grid = time.perf_counter() - t0
    ties = tie_flip_audit(a.tie_trials)

    cells = []
    for source in ("synthetic", "co2map_train"):
        for topo in TOPOLOGIES:
            for f in p21.BINDING_FRACTIONS:
                rs = [r for r in recs if r["source"] == source and r["topology"] == topo and r["f"] == f]
                cells.append({"source": source, "topology": topo, "f": f, "n_instances": len(rs),
                              "n_individuals": sum(r["pop"] for r in rs),
                              "seeded_fallback_rate": 1 - sum(r["seeded_feasible"] for r in rs) / sum(r["pop"] for r in rs),
                              "naive_fallback_rate": 1 - sum(r["naive_random_feasible"] for r in rs) / sum(r["pop"] for r in rs),
                              "elite_feasible_rate": sum(r["elite_seed_feasible"] for r in rs) / len(rs),
                              "mean_distinct_assignments": float(np.mean([r["distinct_assignments"] for r in rs]))})
    tot = sum(r["pop"] for r in recs)
    seeded_fb = tot - sum(r["seeded_feasible"] for r in recs)
    wide = [r for r in recs if r["topology"] == "wide"]
    crit = {
        "P2_1a_seeded_fallback_zero": seeded_fb == 0,
        "P2_1b_wide_elite_100pct": all(r["elite_seed_feasible"] for r in wide),
        "P2_1b_wide_pop_ge_90pct_feasible": min(r["seeded_feasible"] / r["pop"] for r in wide) >= 0.90,
        "P2_1c_zero_flips_r1_style_abs_4.4e-16": all(v["flips_eps_quantised"] == 0 for k, v in ties.items() if k.startswith("abs")),
        "P2_1c_zero_flips_at_1_2_4_ulp": all(v["flips_eps_quantised"] == 0 for k, v in ties.items() if k.startswith("ulp")),
    }
    payload = {"gate": "P2-1", "run": "R2_full", "smoke_test": a.smoke_test, "co2map_csv": a.co2map_csv, "co2map_columns": cols,
               "grid": {"sources": ["synthetic", "co2map_train"], "topologies": TOPOLOGIES, "sizes": a.sizes,
                        "instances_per_cell": a.instances, "f": p21.BINDING_FRACTIONS, "pop": a.pop},
               "total_individuals": tot, "seeded_fallback_count": seeded_fb,
               "naive_fallback_rate_overall": 1 - sum(r["naive_random_feasible"] for r in recs) / tot,
               "criteria": crit, "tie_flip_audit": ties, "cells": cells, "records": recs, "grid_seconds": round(t_grid, 1),
               "note": "B = L + f(U-L) >= L and the seeder accepts only feasible moves, so 0% seeded fallback holds by construction."}
    (out / "p2_1_full_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tex = ["% R2 P2-1 full: Source & Topology & f & instances & Seeded fallback & Naive-random fallback & Elite feasible"]
    for c in cells:
        tex.append(f"{c['source'].replace('_', chr(92) + '_')} & {c['topology']} & {c['f']:.2f} & {c['n_instances']} & "
                   f"{rc.fmt_pct(c['seeded_fallback_rate'])} & {rc.fmt_pct(c['naive_fallback_rate'])} & {rc.fmt_pct(c['elite_feasible_rate'])} \\\\")
    tex.append("")
    tex.append("% R2 P2-1 tie-flip audit (100,000 random pairs): Perturbation & flips eps-quantised & flips raw float")
    for k, v in ties.items():
        if k.startswith(("abs", "ulp")):
            tex.append(f"{k.replace('_', chr(92) + '_')} & {v['flips_eps_quantised']} ({100*v['flip_rate_eps_quantised']:.3f}\\%) & "
                       f"{v['flips_raw_float']} ({100*v['flip_rate_raw_float']:.3f}\\%) \\\\")
    (out / "p2_1_full_latex_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("total_individuals", "seeded_fallback_count", "naive_fallback_rate_overall", "criteria", "grid_seconds")}, indent=2))
    print(json.dumps({k: (v["flips_eps_quantised"], v["flips_raw_float"]) if isinstance(v, dict) and "flips_raw_float" in v else v for k, v in ties.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
