#!/usr/bin/env python3
"""R4 comparison: feasibility, makespan W/L/T + Holm-Wilcoxon per variant, and schedule identity vs R2."""
from __future__ import annotations

import argparse
import json
import pathlib

ALGOS = ("GreedyCAST", "CarbonAwareHEFT", "FeasibilityFirstNSGA2")
PAIRS = (("FeasibilityFirstNSGA2", "CarbonAwareHEFT"), ("FeasibilityFirstNSGA2", "GreedyCAST"), ("CarbonAwareHEFT", "GreedyCAST"))
SHORT = {"GreedyCAST": "G", "CarbonAwareHEFT": "H", "FeasibilityFirstNSGA2": "N"}


def keyof(r):
    return (r["source"], r["topology"], r["size"], r["instance_seed"], r["f"])


def schedules(r):
    """(label, feasible, makespan, carbon) for every individual schedule of a record (G, H, N seed runs)."""
    out = [(al, r[al]["feasible"], r[al]["makespan"], r[al]["carbon"]) for al in ALGOS[:2]]
    out += [(f"N_seed{x['rng_seed']}", x["feasible"], x["makespan"], x["carbon"]) for x in r["FeasibilityFirstNSGA2"]["runs"]]
    return out


def summarise(d):
    recs = d["records"]
    sch = [s for r in recs for s in schedules(r)]
    res = {"run": d["run"], "n_records": len(recs), "n_schedules": len(sch), "n_feasible": sum(s[1] for s in sch),
           "P2_2a_all_feasible": d["P2_2a_all_feasible"], "elapsed_s": d["elapsed_s"], "pairs": {}}
    for x, y in PAIRS:
        for metric in ("makespan", "carbon"):
            ts = [t for t in d["tests"] if t["a"] == x and t["b"] == y and t["metric"] == metric]
            res["pairs"][f"{SHORT[x]}_vs_{SHORT[y]}_{metric}"] = {
                "pooled_wlt": [sum(t["wlt_a"][i] for t in ts) for i in range(3)],
                "cells": len(ts),
                "cells_sig_better_holm05": sum(t["mean_diff"] < 0 and t["p_holm"] < 0.05 for t in ts),
                "cells_sig_worse_holm05": sum(t["mean_diff"] > 0 and t["p_holm"] < 0.05 for t in ts),
                "min_p_holm": min(t["p_holm"] for t in ts)}
    if "worker_lexicographic_compare" in recs[0]:
        res["worker_patch_check"] = {f: sorted({r[f] for r in recs}) for f in
                                     ("worker_lexicographic_compare", "worker_seeding_lexicographic_compare", "worker_nsga_dominates")}
        res["n_worker_pids"] = len({r["worker_pid"] for r in recs})
    return res


def identity(a, b):
    """Schedule-level identity between two runs (exact float equality of makespan and carbon)."""
    ma, mb = {keyof(r): r for r in a["records"]}, {keyof(r): r for r in b["records"]}
    out = {}
    for lab in ("GreedyCAST", "CarbonAwareHEFT", "N_seed42", "N_seed43"):
        same = n = 0
        maxrel = 0.0
        for k, ra in ma.items():
            sa = {s[0]: s for s in schedules(ra)}[lab]
            sb = {s[0]: s for s in schedules(mb[k])}[lab]
            n += 1
            if sa[2] == sb[2] and sa[3] == sb[3] and sa[1] == sb[1]:
                same += 1
            maxrel = max(maxrel, abs(sa[2] - sb[2]) / max(1e-12, abs(sb[2])), abs(sa[3] - sb[3]) / max(1e-12, abs(sb[3])))
        out[lab] = {"identical": same, "n": n, "max_rel_diff": maxrel}
    out["all_identical"] = all(v["identical"] == v["n"] for v in out.values() if isinstance(v, dict))
    # per-test identity of the statistics
    ta = {(t["source"], t["topology"], t["f"], t["a"], t["b"], t["metric"]): t for t in a["tests"]}
    tb = {(t["source"], t["topology"], t["f"], t["a"], t["b"], t["metric"]): t for t in b["tests"]}
    out["tests_identical_wlt_and_p"] = sum(1 for k in ta if ta[k]["wlt_a"] == tb[k]["wlt_a"] and ta[k]["p_holm"] == tb[k]["p_holm"])
    out["tests_total"] = len(ta)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2-json", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir)
    r2 = json.loads(pathlib.Path(a.r2_json).read_text())
    V = {v: json.loads((out / f"p2_2_r4_{v}" / "p2_2_full_results.json").read_text())
         for v in ("abs_repro", "tiebreak", "tiebreak_and_domination")}
    res = {"r2": summarise(r2), "variants": {v: summarise(d) for v, d in V.items()},
           "identity_vs_r2": {v: identity(d, r2) for v, d in V.items()},
           "identity_tiebreak_and_domination_vs_tiebreak": identity(V["tiebreak_and_domination"], V["tiebreak"])}
    crit = {}
    for v, s in res["variants"].items():
        p = s["pairs"]["N_vs_H_makespan"]
        crit[v] = {"feasible_1920_of_1920": s["n_schedules"] == 1920 and s["n_feasible"] == 1920,
                   "N_vs_H_makespan_pooled_wlt": p["pooled_wlt"],
                   "N_vs_H_makespan_sig_better_worse": [p["cells_sig_better_holm05"], p["cells_sig_worse_holm05"]]}
        if v != "abs_repro":
            pc = s.get("worker_patch_check", {})
            crit[v]["workers_used_pairwise_rule"] = pc.get("worker_lexicographic_compare") == ["lex_pairwise"] and \
                pc.get("worker_seeding_lexicographic_compare") == ["lex_pairwise"]
    crit["abs_repro_reproduces_R2_exactly"] = res["identity_vs_r2"]["abs_repro"]["all_identical"]
    res["criteria"] = crit
    (out / "r4_comparison.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    tex = ["% R4 P2-2 summary (1,920 schedules per run; makespan, NSGA-II (N) vs CA-HEFT (H), 24 cells, Holm per metric)",
           "% Run & tie rule & feasible & pooled W/L/T (N) & sig. better / worse & schedules identical to R2 (G/H/N42/N43 of 480)"]
    rows = [("R2", "abs $10^{-12}$", res["r2"], None)] + [
        (f"R4 {v.replace('_', chr(92) + '_')}",
         {"abs_repro": "abs $10^{-12}$", "tiebreak": "pairwise rel.\\ $10^{-9}$",
          "tiebreak_and_domination": "pairwise rel.\\ $10^{-9}$ + rel.\\ domination"}[v],
         res["variants"][v], res["identity_vs_r2"][v]) for v in V]
    for name, rule, s, idn in rows:
        p = s["pairs"]["N_vs_H_makespan"]
        ids = "--" if idn is None else "/".join(str(idn[k]["identical"]) for k in ("GreedyCAST", "CarbonAwareHEFT", "N_seed42", "N_seed43"))
        tex.append(f"{name} & {rule} & {s['n_feasible']}/{s['n_schedules']} & {p['pooled_wlt'][0]}/{p['pooled_wlt'][1]}/{p['pooled_wlt'][2]} & "
                   f"{p['cells_sig_better_holm05']}/{p['cells_sig_worse_holm05']} & {ids} \\\\")
    (out / "r4_summary_latex_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": crit, "identity_vs_r2": {v: {k: (x["identical"] if isinstance(x, dict) else x)
                                                               for k, x in d.items()} for v, d in res["identity_vs_r2"].items()}}, indent=1))


if __name__ == "__main__":
    main()
