#!/usr/bin/env python3
"""R3 Gate P2-1c: relative tie-break tolerance (Tier-2 vNext, H200_RUN_2026-12-18_R3_REL_EPS_AND_VALCAL).

R2 showed that the R1 absolute key round(x / 1e-12) still flips at 1-4 ULP, because one ULP of a
makespan in [500, 3000] s is 1.1e-13 .. 4.5e-13, a large fraction of 1e-12.

R3 runs the EXACT R2 stress test (same generator seed 20261218, same 100,000 (cost, makespan) pairs,
same +-4.4e-16 and 1/2/4-ULP perturbations, both signs, same flip definition) for these comparators,
each with coefficient k in {1e-9, 1e-8}:

  abs_1e-12        R1 key, unchanged (reproduction of R2)
  rel_literal_k    round(x / (k * max(1, |x|)))  -- the literal substitution of eps_rel into the R1 key.
                   For |x| >= 1 this is round(1/k), a constant, so it can never flip but it also
                   cannot distinguish any two values >= 1. Included to document the degeneracy.
  rel_binade_k     key (e, round(x / g_e)) with g_e = k * 2^floor(log2 max(1,|x|)), i.e. a fixed
                   grid inside each binade, k|x|/2 < g_e <= k|x|. A valid total-order key.
  rel_tol_k        pairwise comparator: field a and b tie iff |a - b| <= k * max(1, |a|, |b|),
                   then the next field, then the task-id tuple. Not a key function.

Extra checks (not in R2): (i) adversarial boundary points (values placed on a grid-cell rounding
boundary of each grid comparator), (ii) resolution: pairs separated by a relative gap delta must still
be ordered by value, (iii) agreement with the raw float order on independent random pairs,
(iv) seeding invariance: the full R2 P2-1 seeding grid re-run with each comparator monkey-patched
into the R1 seeder, compared with the R1 absolute comparator (which must reproduce R2 exactly).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2_common as rc  # noqa: E402  (puts r1_modules on sys.path)
import p2_1_feasibility_seeding as p21  # noqa: E402
import p2_1_full as p21f  # noqa: E402  (R2 script, byte-identical copy; main() not executed)

R1_LEX = p21.lexicographic_compare  # keep the original


# ----------------------------------------------------------------------------- comparators
def key_abs(c, m, tid, k=1e-12):
    return R1_LEX(c, m, tid, eps=k)


def key_rel_literal(c, m, tid, k):
    return (int(round(c / (k * max(1.0, abs(c))))), int(round(m / (k * max(1.0, abs(m))))), tuple(int(x) for x in tid))


def _binade_q(x, k):
    if x < 0.0:
        raise ValueError("rel_binade key is defined for non-negative objectives only")
    if x < 1.0:
        return (0, int(round(x / k)))
    e = math.frexp(x)[1]          # 2^(e-1) <= x < 2^e
    g = k * math.ldexp(1.0, e - 1)
    return (e, int(round(x / g)))


def _binade_grid(x, k):
    return k if x < 1.0 else k * math.ldexp(1.0, math.frexp(x)[1] - 1)


def key_rel_binade(c, m, tid, k):
    return (_binade_q(c, k), _binade_q(m, k), tuple(int(x) for x in tid))


class RelTolKey:
    __slots__ = ("v", "tid", "k")

    def __init__(self, c, m, tid, k):
        self.v = (float(c), float(m))
        self.tid = tuple(int(x) for x in tid)
        self.k = k

    def _cmp(self, o):
        for a, b in zip(self.v, o.v):
            if abs(a - b) <= self.k * max(1.0, abs(a), abs(b)):
                continue
            return -1 if a < b else 1
        return (self.tid > o.tid) - (self.tid < o.tid)

    def __lt__(self, o):
        return self._cmp(o) < 0

    def __gt__(self, o):
        return self._cmp(o) > 0

    def __le__(self, o):
        return self._cmp(o) <= 0

    def __ge__(self, o):
        return self._cmp(o) >= 0

    def __eq__(self, o):
        return self._cmp(o) == 0

    __hash__ = None


def key_rel_tol(c, m, tid, k):
    return RelTolKey(c, m, tid, k)


def variants():
    v = {"abs_1e-12": (key_abs, 1e-12)}
    for k in (1e-9, 1e-8):
        v[f"rel_literal_{k:.0e}"] = (key_rel_literal, k)
        v[f"rel_binade_{k:.0e}"] = (key_rel_binade, k)
        v[f"rel_tol_{k:.0e}"] = (key_rel_tol, k)
    return v


GRID_OF = {"abs": lambda x, k: k, "rel_literal": lambda x, k: k * max(1.0, abs(x)), "rel_binade": _binade_grid}


# ----------------------------------------------------------------------------- stress tests
def perturb(x, kind, sign):
    if kind == "abs_4.4e-16":
        return x + sign * 4.4e-16
    k = int(kind.split("_")[1])
    y = x.copy()
    for _ in range(k):
        y = np.nextafter(y, sign * np.inf)
    return y


def flip_test(costs, mss, fn, k):
    out = {}
    for kind in ("abs_4.4e-16", "ulp_1", "ulp_2", "ulp_4"):
        for sign in (-1.0, 1.0):
            c2 = perturb(costs, kind, sign)
            m2 = perturb(mss, kind, -sign)
            flips = 0
            for c, m, cc, mm in zip(costs.tolist(), mss.tolist(), c2.tolist(), m2.tolist()):
                if not (fn(c, m, (0, 1, 2), k) < fn(cc, mm, (0, 1, 3), k)):
                    flips += 1
            out[f"{kind}_{'neg' if sign < 0 else 'pos'}"] = {"n": len(costs), "flips": flips, "flip_rate": flips / len(costs)}
    out["max_flip_rate_1_2_4_ulp"] = max(v["flip_rate"] for kk, v in out.items() if kk.startswith("ulp"))
    out["max_flip_rate_all"] = max(v["flip_rate"] for kk, v in out.items() if isinstance(v, dict))
    return out


def boundary_points(x, family, k):
    """Move each x onto the nearest rounding boundary (n + 0.5) * g of the family's grid."""
    if family == "rel_tol":
        family = "rel_binade"  # use the binade boundaries as adversarial points for the tolerance comparator
    g = np.array([GRID_OF[family](float(v), k) for v in x])
    return (np.floor(x / g) + 0.5) * g


def resolution_test(n, seed, fn, k):
    rng = np.random.default_rng(seed)
    c = rng.uniform(1.0, 50.0, n)
    m = rng.uniform(500.0, 3000.0, n)
    res = {}
    for delta in (1e-10, 1e-9, 1e-8, 1e-7, 1e-6):
        ok_c = ok_m = 0
        for ci, mi in zip(c.tolist(), m.tolist()):
            # smaller value carries the LARGER task id, so a false tie is detected as a wrong order
            ok_c += fn(ci, mi, (0, 1, 3), k) < fn(ci * (1 + delta), mi, (0, 1, 2), k)
            ok_m += fn(ci, mi, (0, 1, 3), k) < fn(ci, mi * (1 + delta), (0, 1, 2), k)
        res[f"rel_gap_{delta:.0e}"] = {"cost_resolved_rate": ok_c / n, "makespan_resolved_rate": ok_m / n}
    c2 = rng.uniform(1.0, 50.0, n)
    m2 = rng.uniform(500.0, 3000.0, n)
    agree = 0
    for a, b, x, y in zip(c.tolist(), m.tolist(), c2.tolist(), m2.tolist()):
        agree += (fn(a, b, (0, 1, 2), k) < fn(x, y, (0, 1, 3), k)) == ((a, b) < (x, y))
    res["independent_pairs_agreement_with_raw_float_order"] = agree / n
    return res


# ----------------------------------------------------------------------------- seeding invariance
def seeding_grid(co2, sizes, instances, pop, lex_fn):
    p21.lexicographic_compare = lex_fn
    try:
        recs = []
        for source in ("synthetic", "co2map_train"):
            for ti, topo in enumerate(p21f.TOPOLOGIES):
                for size in sizes:
                    for kk in range(instances):
                        seed = p21f.instance_seed(ti, size, kk)
                        inst = p21f.make_instance(source, topo, size, seed, co2)
                        L, U, amin = p21.compute_carbon_bounds(inst)
                        for f in p21.BINDING_FRACTIONS:
                            B = L + f * (U - L)
                            popu = p21.seed_feasible_population(inst, budget_gco2e=B, pop_size=pop, rng_seed=100 + seed)
                            assigns = [tuple(int(a) for a in ind.assignment) for ind in popu]
                            recs.append({"source": source, "topology": topo, "size": size, "instance_seed": seed, "f": f,
                                         "L": L, "U": U, "B": B, "seeded_feasible": sum(1 for ind in popu if ind.feasible),
                                         "pop": pop, "elite_seed_feasible": bool(popu[1].feasible),
                                         "distinct_assignments": len(set(assigns)),
                                         "elite_makespan_s": popu[1].makespan, "elite_carbon_gco2e": popu[1].carbon_gco2e,
                                         "elite_assignment": assigns[1],
                                         "population_sha256": hashlib.sha256(repr(assigns).encode()).hexdigest()})
        return recs
    finally:
        p21.lexicographic_compare = R1_LEX


def compare_recs(base, other):
    n = len(base)
    same = lambda f: sum(1 for a, b in zip(base, other) if a[f] == b[f])  # noqa: E731
    return {"n_instance_f": n,
            "seeded_infeasible_total": sum(r["pop"] - r["seeded_feasible"] for r in other),
            "elite_feasible_rate": sum(r["elite_seed_feasible"] for r in other) / n,
            "identical_L": same("L"), "identical_U": same("U"),
            "identical_elite_assignment": same("elite_assignment"),
            "identical_population": same("population_sha256"),
            "max_abs_diff_L": max(abs(a["L"] - b["L"]) for a, b in zip(base, other)),
            "mean_rel_diff_L": float(np.mean([abs(a["L"] - b["L"]) / a["L"] for a, b in zip(base, other)])),
            "mean_rel_diff_elite_makespan": float(np.mean([abs(a["elite_makespan_s"] - b["elite_makespan_s"]) / a["elite_makespan_s"]
                                                           for a, b in zip(base, other)]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--r2-json", default=None, help="R2 p2_1_full_results.json (read-only) for reproduction checks")
    ap.add_argument("--tie-trials", type=int, default=100_000)
    ap.add_argument("--res-trials", type=int, default=20_000)
    ap.add_argument("--sizes", nargs="+", type=int, default=[24, 48])
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--pop", type=int, default=120)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    if a.smoke_test:
        a.tie_trials, a.res_trials, a.sizes, a.instances = 2000, 1000, [24], 1
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # exact R2 arrays
    rng = np.random.default_rng(20261218)
    costs = rng.uniform(1.0, 50.0, a.tie_trials)
    mss = rng.uniform(500.0, 3000.0, a.tie_trials)

    V = variants()
    flip, bnd, reso = {}, {}, {}
    for name, (fn, k) in V.items():
        flip[name] = flip_test(costs, mss, fn, k)
        fam = name.rsplit("_", 1)[0]
        bc = boundary_points(costs, fam, k)
        bm = boundary_points(mss, fam, k)
        bnd[name] = flip_test(bc, bm, fn, k)
        reso[name] = resolution_test(a.res_trials, 777, fn, k)
        print(f"[R3 P2-1c] {name}: max flip 1-4ULP={flip[name]['max_flip_rate_1_2_4_ulp']:.5f} "
              f"boundary={bnd[name]['max_flip_rate_1_2_4_ulp']:.5f} "
              f"agree={reso[name]['independent_pairs_agreement_with_raw_float_order']:.4f}", flush=True)
    t_tie = time.perf_counter() - t0

    # R2 reproduction of the absolute comparator
    r2_repro = None
    r2 = json.loads(pathlib.Path(a.r2_json).read_text()) if a.r2_json and pathlib.Path(a.r2_json).exists() else None
    if r2 is not None and not a.smoke_test:
        r2t = r2["tie_flip_audit"]
        r2_repro = {kk: {"r2": r2t[kk]["flips_eps_quantised"], "r3": flip["abs_1e-12"][kk]["flips"],
                         "match": r2t[kk]["flips_eps_quantised"] == flip["abs_1e-12"][kk]["flips"]}
                    for kk in flip["abs_1e-12"] if kk in r2t}

    # seeding invariance
    co2, _ = rc.read_co2map_matrix(a.co2map_csv)
    t1 = time.perf_counter()
    base = seeding_grid(co2, a.sizes, a.instances, a.pop, R1_LEX)
    seed_inv = {}
    seed_repro = None
    if r2 is not None and not a.smoke_test:
        fields = ("L", "U", "B", "seeded_feasible", "distinct_assignments", "elite_makespan_s", "elite_carbon_gco2e")
        r2recs = r2["records"]
        mism = sum(1 for x, y in zip(base, r2recs) for f in fields if x[f] != y[f])
        seed_repro = {"records_compared": min(len(base), len(r2recs)), "field_mismatches": mism,
                      "exact": mism == 0 and len(base) == len(r2recs)}
    for name, (fn, k) in V.items():
        if name == "abs_1e-12" or name.startswith("rel_literal_1e-08"):
            continue
        lex = (lambda c, m, tid, eps=None, _f=fn, _k=k: _f(c, m, tid, _k))
        seed_inv[name] = compare_recs(base, seeding_grid(co2, a.sizes, a.instances, a.pop, lex))
        print(f"[R3 P2-1c] seeding {name}: {json.dumps(seed_inv[name])}", flush=True)
    t_seed = time.perf_counter() - t1

    crit = {}
    for name in V:
        if name == "abs_1e-12":
            continue
        crit[name] = {
            "zero_flips_1_2_4_ulp_random": flip[name]["max_flip_rate_1_2_4_ulp"] == 0.0,
            "zero_flips_all_perturbations_random": flip[name]["max_flip_rate_all"] == 0.0,
            "zero_flips_adversarial_boundary": bnd[name]["max_flip_rate_all"] == 0.0,
            "resolves_rel_gap_1e-7": reso[name]["rel_gap_1e-07"]["cost_resolved_rate"] == 1.0
                                     and reso[name]["rel_gap_1e-07"]["makespan_resolved_rate"] == 1.0,
            "full_agreement_with_raw_order": reso[name]["independent_pairs_agreement_with_raw_float_order"] == 1.0,
            "seeding_zero_infeasible": (seed_inv[name]["seeded_infeasible_total"] == 0) if name in seed_inv else None,
        }
    payload = {"gate": "P2-1c", "run": "R3_REL_EPS", "smoke_test": a.smoke_test, "co2map_csv": a.co2map_csv,
               "tie_trials": a.tie_trials, "res_trials": a.res_trials, "generator_seed": 20261218,
               "flip_test_random_R2_arrays": flip, "flip_test_adversarial_boundary": bnd, "resolution": reso,
               "r2_abs_reproduction": r2_repro, "seeding_baseline_r2_reproduction": seed_repro,
               "seeding_invariance_vs_abs_1e-12": seed_inv, "criteria": crit,
               "seconds": {"tie_tests": round(t_tie, 1), "seeding": round(t_seed, 1)}}
    (out / "p2_1_r3_rel_eps_results.json").write_text(json.dumps(payload, indent=2, default=list), encoding="utf-8")

    pct = lambda x: f"{100*x:.3f}\\%"  # noqa: E731
    tex = ["% R3 P2-1c tie-flip stress test (100,000 random pairs, R2 arrays; flips at 1/2/4 ULP, neg / pos) "
           "& max flip, adversarial boundary & resolution at rel. gap 1e-7 & agreement with raw float order",
           "% Comparator & 1 ULP & 2 ULP & 4 ULP & boundary (max) & resolved @1e-7 & raw-order agreement"]
    for name in V:
        f = flip[name]
        cells = " & ".join(f"{pct(f[f'ulp_{u}_neg']['flip_rate'])} / {pct(f[f'ulp_{u}_pos']['flip_rate'])}" for u in (1, 2, 4))
        r7 = reso[name]["rel_gap_1e-07"]
        tex.append(f"{name.replace('_', chr(92) + '_')} & {cells} & {pct(bnd[name]['max_flip_rate_all'])} & "
                   f"{pct(min(r7['cost_resolved_rate'], r7['makespan_resolved_rate']))} & "
                   f"{pct(reso[name]['independent_pairs_agreement_with_raw_float_order'])} \\\\")
    tex += ["", "% R3 seeding invariance vs R1 abs 1e-12 (R2 P2-1 grid): Comparator & infeasible seeded & identical L & identical elite & identical population (of N)"]
    for name, s in seed_inv.items():
        tex.append(f"{name.replace('_', chr(92) + '_')} & {s['seeded_infeasible_total']} & {s['identical_L']}/{s['n_instance_f']} & "
                   f"{s['identical_elite_assignment']}/{s['n_instance_f']} & {s['identical_population']}/{s['n_instance_f']} \\\\")
    (out / "p2_1_r3_rel_eps_latex_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": crit, "r2_abs_reproduction_all_match": None if r2_repro is None else all(v["match"] for v in r2_repro.values()),
                      "seeding_baseline_r2_reproduction": seed_repro, "seconds": payload["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
