#!/usr/bin/env python3
"""R5-E downstream schedule-flip audit + process A vs B bitwise comparison.

For each checkpoint x precision mode, the stored forecasts of process A (first 64 TRAIN windows, gCO2/kWh) drive
CA-HEFT(0.5) on each topology x gamma in {0.05, 0.10, 0.15} (budget from the TRUE window, as in R2/R3). A workflow
'flips' when its selected assignment differs from the assignment obtained with the cpu_fp64_1t forecast under the
SAME tie rule. Two tie rules: abs_1e-12 (R1 key, unpatched) and rel_tol_1e-09 (R4 pairwise rule, installed per
worker). Pool with nproc-4 workers.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r5_common as C  # noqa: E402

GAMMAS = [0.05, 0.10, 0.15]
_F = {}


def _init(rule):
    if rule == "rel_tol_1e-09":
        import p2_2_r4_pairwise as r4p
        r4p.install("tiebreak")


def _job(job):
    key, topo, gamma, i = job
    base = _F["bases"][topo]
    true_inst = C.p2b.replace_instance_carbon(base, _F["Y"][i])
    lo, hi = C.p21.compute_carbon_bounds(true_inst)[:2]
    budget = lo + gamma * max(0.0, hi - lo)
    out = {}
    for mode, arr in _F["fc"][key].items():
        hat = C.p2b.replace_instance_carbon(base, arr[i])
        s = C.p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat, budget)
        real = C.p21.evaluate_assignment(true_inst, s.assignment, budget)
        out[mode] = (tuple(s.assignment), bool(real.feasible))
    return key, topo, gamma, i, out, C.p22.lexicographic_compare.__name__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--precision-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--workers", type=int, default=C.default_workers())
    a = ap.parse_args()
    pdir, out = pathlib.Path(a.precision_dir), pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    A = json.loads((pdir / "r5e_precision_process_A.json").read_text())
    B = json.loads((pdir / "r5e_precision_process_B.json").read_text())
    fa = np.load(pdir / "r5e_forecasts_process_A.npz")
    fb = np.load(pdir / "r5e_forecasts_process_B.npz")
    ab = {}
    for model, d in A["models"].items():
        rb = {r["mode"]: r for r in B["models"][model]["rows"]}
        ab[model] = {r["mode"]: {"sha_A": r.get("sha256"), "sha_B": rb.get(r["mode"], {}).get("sha256"),
                                 "match": r.get("sha256") is not None and r.get("sha256") == rb.get(r["mode"], {}).get("sha256"),
                                 "arrays_identical": (f"{model}__{r['mode']}" in fa.files and f"{model}__{r['mode']}" in fb.files
                                                      and np.array_equal(fa[f"{model}__{r['mode']}"], fb[f"{model}__{r['mode']}"]))}
                     for r in d["rows"]}
    X_all, Y_all = C.load_all(a.co2map_csv)
    n = A["batch_size"]
    fc = {}
    for k in fa.files:
        model, mode = k.split("__")
        fc.setdefault(model, {})[mode] = fa[k]
    _F.update({"fc": fc, "Y": Y_all[:n], "bases": {t: C.base_instance(t) for t in C.TOPOLOGIES}})
    jobs = [(m, t, g, i) for m in fc for t in C.TOPOLOGIES for g in GAMMAS for i in range(n)]
    import multiprocessing as mp
    flips = {}
    for rule in ("abs_1e-12", "rel_tol_1e-09"):
        with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(rule,)) as pool:
            res = pool.map(_job, jobs, chunksize=8)
        rules_seen = sorted({r[5] for r in res})
        for model in fc:
            rr = [r for r in res if r[0] == model]
            per_mode = {}
            for mode in fc[model]:
                fl = sum(r[4][mode][0] != r[4]["cpu_fp64_1t"][0] for r in rr)
                ff = sum(r[4][mode][1] != r[4]["cpu_fp64_1t"][1] for r in rr)
                per_mode[mode] = {"n_workflows": len(rr), "flips": fl, "flip_rate_pct": 100.0 * fl / len(rr),
                                  "feasibility_changes": ff}
            flips.setdefault(model, {})[rule] = {"worker_tie_rule": rules_seen, "modes": per_mode}
        print(f"[R5-E flip] {rule}: " + json.dumps({m: {md: v['flip_rate_pct'] for md, v in flips[m][rule]['modes'].items()} for m in fc}), flush=True)
    payload = {"experiment": "R5-E flip audit + A/B", "n_windows": n, "topologies": C.TOPOLOGIES, "gammas": GAMMAS,
               "decision_rule": "CarbonAwareHEFT(0.5), budget from true window", "process_A_vs_B": ab, "flip_audit": flips}
    (out / "r5e_flip_and_ab_results.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    all_match = all(v["match"] and v["arrays_identical"] for m in ab.values() for v in m.values() if v["sha_A"])
    print(json.dumps({"all_modes_A_eq_B": all_match}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
