#!/usr/bin/env python3
"""R6-F: exact / solver-agnostic downstream verification (closes the CA-HEFT objection).

Two tiers, each paired with CA-HEFT(0.5) on IDENTICAL instances and forecasts (TRAIN EVAL windows 67..95, 4 topologies,
gamma in {0.05, 0.10, 0.15}, budget L + gamma (U - L) from the TRUE window; instances from the R5 generator and seed
rule 700 + topology index, 6 VMs; R5 saved forecasts; rel_tol_1e-09; strict J_ceil scoring of the chosen assignment
on the TRUE instance by the unchanged R2 scorer):

  enum8   N = 8 tasks. PROVABLY OPTIMAL decision: exhaustive vectorised enumeration of all 6^8 = 1,679,616 assignments
          under the exact R1 semantics (r6_common.exhaustive_schedule): argmin J(0.5, 0.5) (forecast-bank normalisation)
          s.t. forecast carbon <= B; if none feasible, argmin forecast carbon. 5 seeds.
  cpsat24 N = 24 tasks (the size requested). CP-SAT exact-model anytime solve (r6_common.cpsat_schedule: non-delay
          topological list schedule via AddMaxEquality, slot-integrated carbon, 0.01 s / 1e-8 g quantisation,
          deterministic: 1 worker, fixed seed, max_deterministic_time, CA-HEFT hint). Optimality is NOT proven at this
          size (status and gap reported). Seed slot 0 (seed 42) only, all 29 windows.

Arms: pto, r3raw, spo_l1, pto_conf0.05, ridge, ridge_conf0.05 (deterministic ridge arms solved once, replicated).
Sharded across hosts: --shard 'k1,k2/n' processes jobs j with j % n in {k1, k2}; --merge combines all shards of a tier.
Note: forecasts are 6-VM x 24-slot carbon vectors and do not depend on the task count; DFL arms were trained against
the N = 30 energy matrices (they are applied here as forecasts, which is how they are used at decision time).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r6_common as R  # noqa: E402
import r6a_score as A  # noqa: E402

C = R.C
ARMS = ["pto", "r3raw", "spo_l1", "pto_conf0.05", "ridge", "ridge_conf0.05"]
DET = {"ridge", "ridge_conf0.05"}
TIERS = {"enum8": {"n_tasks": 8, "solver": "exact_enum", "seed_slots": [0, 1, 2, 3, 4]},
         "cpsat24": {"n_tasks": 24, "solver": "cpsat", "seed_slots": [0]}}
EXTRA = ["tier", "n_tasks", "solver", "dec_status", "dec_decision", "dec_wall_s", "dec_objective", "dec_bound",
         "dec_exact_forecast_feasible", "dec_check_absdiff"]


def build_preds(npz, seeds, topos, X_all, Y_all, ev):
    n_fit, split_idx = C.split_indices(len(X_all))
    VAL = slice(n_fit, split_idx)
    Yv = Y_all[VAL]
    S = len(seeds)
    pto = np.stack([npz[f"main__lstm_pto__{s}"] for s in seeds])
    ridge = np.repeat(npz["main__ridge__0"][None], S, axis=0)
    out = {}
    for t in topos:
        out[t] = {"pto": pto[:, ev], "r3raw": np.stack([npz[f"main__r3raw__{t}__{s}"] for s in seeds])[:, ev],
                  "spo_l1": np.stack([npz[f"main__lstm_spo_l1__{t}__{s}"] for s in seeds])[:, ev],
                  "pto_conf0.05": np.stack([C.apply_margin(pto[s][ev], C.conformal_q(pto[s][VAL], Yv, 0.05)) for s in range(S)]),
                  "ridge": ridge[:, ev],
                  "ridge_conf0.05": np.stack([C.apply_margin(ridge[s][ev], C.conformal_q(ridge[s][VAL], Yv, 0.05)) for s in range(S)])}
    return out


def job(j):
    rule = R.install_tie_rule()
    tier, topo, gamma, i, arm = j
    cfg = TIERS[tier]
    base, true_inst, budget = R._instance("eval", topo, gamma, i)
    bank = R.p2b.build_oracle_bank(true_inst, budget)
    t_ub = R.rc.makespan_upper_bound(true_inst)
    arr = R._G["preds"]["eval"][topo][arm]
    slots = [0] if arm in DET else cfg["seed_slots"]
    rows = []
    for s in slots:
        hat = R.p2b.replace_instance_carbon(base, arr[s, i])
        heft = R.p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat, budget)
        if tier == "enum8":
            assign, info = R.exhaustive_schedule(hat, budget)
            info.update({"status": "OPTIMAL_PROVEN_BY_ENUMERATION", "objective": info["objective_J05"], "bound": info["objective_J05"],
                         "check": max(info["vector_vs_r1_carbon_absdiff"], info["vector_vs_r1_makespan_absdiff"])})
        else:
            assign, info = R.cpsat_schedule(hat, budget, det_time=R._G["det_time"], hint=list(heft.assignment))
            info["check"] = (abs(info["model_carbon_g"] - info["exact_forecast_carbon_g"]) if "model_carbon_g" in info else None)
        dec = R.p21.evaluate_assignment(hat, assign, budget)
        for solver, sched in ((cfg["solver"], dec), ("caheft", heft)):
            sc = R.rich_score(sched, true_inst, budget, bank, t_ub)
            row = {"set": "eval", "topology": topo, "gamma": gamma, "window": i, "arm": arm, "budget": budget, "t_ub": t_ub,
                   "tie_rule": rule, "assignment": "".join(str(v) for v in sched.assignment), **sc, "tier": tier,
                   "n_tasks": cfg["n_tasks"], "solver": solver, "dec_status": info["status"], "dec_decision": info["decision"],
                   "dec_wall_s": info["wall_s"], "dec_objective": info.get("objective"), "dec_bound": info.get("bound"),
                   "dec_exact_forecast_feasible": info["exact_forecast_feasible"], "dec_check_absdiff": info.get("check")}
            for ss in (cfg["seed_slots"] if arm in DET else [s]):
                rows.append({**row, "seed_idx": ss})
    return rows


def load_rows(paths):
    rows = []
    for p in paths:
        with gzip.open(p, "rt", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                for k in ("gamma", "budget", "t_ub", "violation_gco2e", "realised_carbon_gco2e", "realised_makespan_s", "r_bar",
                          "r_max", "viol_rel", "dec_wall_s"):
                    r[k] = float(r[k])
                for k in ("window", "seed_idx", "n_tasks"):
                    r[k] = int(r[k])
                r["feasible"] = r["feasible"] == "True"
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--r5-train-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--tier", required=True, choices=list(TIERS))
    ap.add_argument("--workers", type=int, default=R.default_workers())
    ap.add_argument("--det-time", type=float, default=10.0)
    ap.add_argument("--shard", default="0/1", help="comma-separated residues / modulus, e.g. 0,1,2/5")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cfg = TIERS[a.tier]
    seeds, topos, gam = C.SEEDS, C.TOPOLOGIES, R.GAMMAS_A
    if a.smoke_test:
        topos, gam = ["chain"], [0.10]
    X_all, Y_all = C.load_all(a.co2map_csv)
    n_fit, split_idx = C.split_indices(len(X_all))
    ne = len(X_all) - split_idx if not a.smoke_test else 2
    fields = A.ROW_FIELDS + EXTRA
    if a.merge:
        shards = sorted(out.glob(f"r6f_{a.tier}_rows_shard*.csv.gz"))
        rows = load_rows(shards)
        S = len(cfg["seed_slots"])
        exp_rows = 2 * len(topos) * len(gam) * ne * len(ARMS) * S
        if len(rows) != exp_rows:
            raise SystemExit(f"merge {a.tier}: expected {exp_rows} rows, found {len(rows)}")
        solver = cfg["solver"]
        dec_rows = [dict(r, set="dec") for r in rows if r["solver"] == solver]
        he_rows = [dict(r, set="heft") for r in rows if r["solver"] == "caheft"]
        res = {f"{solver}_arms_vs_pto": R.experiment(dec_rows, "dec", topos, gam, ARMS, "pto", S, ne),
               "caheft_arms_vs_pto": R.experiment(he_rows, "heft", topos, gam, ARMS, "pto", S, ne)}
        both = [dict(r, set="solver", arm=f"{r['arm']}__{r['solver']}") for r in rows]
        res["paired_solver_vs_caheft"] = {arm: R.experiment(both, "solver", topos, gam, [f"{arm}__caheft", f"{arm}__{solver}"],
                                                            f"{arm}__caheft", S, ne) for arm in ARMS}
        uniq = {}
        for r in dec_rows:
            uniq[(r["topology"], r["gamma"], r["window"], r["arm"], 0 if r["arm"] in DET else r["seed_idx"])] = r
        cnt = lambda key: {v: sum(1 for r in uniq.values() if r[key] == v) for v in sorted({r[key] for r in uniq.values()})}  # noqa: E731
        walls = [r["dec_wall_s"] for r in uniq.values()]
        gaps = []
        for r in uniq.values():
            try:
                o, b = float(r["dec_objective"]), float(r["dec_bound"])
                gaps.append((o - b) / abs(o) if o else 0.0)
            except (TypeError, ValueError):
                pass
        checks = [float(r["dec_check_absdiff"]) for r in uniq.values() if r["dec_check_absdiff"] not in ("", "None", None)]
        idx_dec = {(r["topology"], r["gamma"], r["window"], r["arm"], r["seed_idx"]): r for r in dec_rows}
        idx_he = {(r["topology"], r["gamma"], r["window"], r["arm"], r["seed_idx"]): r for r in he_rows}
        same = sum(1 for k, r in idx_dec.items() if r["assignment"] == idx_he[k]["assignment"])
        payload = {"experiment": "R6-F", "tier": a.tier, "n_tasks": cfg["n_tasks"], "solver": solver, "smoke_test": a.smoke_test,
                   "det_time": a.det_time if a.tier == "cpsat24" else None, "arms": ARMS, "topologies": topos, "gammas": gam,
                   "n_windows": ne, "seed_slots": cfg["seed_slots"], "n_unique_decisions": len(uniq),
                   "status_counts": cnt("dec_status"), "decision_counts": cnt("dec_decision"),
                   "pct_proven_optimal": 100.0 * sum(1 for r in uniq.values() if r["dec_status"] in ("OPTIMAL", "OPTIMAL_PROVEN_BY_ENUMERATION")) / max(1, len(uniq)),
                   "relative_gap": {"mean": float(np.mean(gaps)), "median": float(np.median(gaps)), "max": float(np.max(gaps))} if gaps else None,
                   "decision_wall_s": {"mean": float(np.mean(walls)), "median": float(np.median(walls)), "max": float(np.max(walls))},
                   "max_model_vs_r1_check_absdiff": max(checks) if checks else None,
                   "pct_decisions_identical_to_caheft": 100.0 * same / max(1, len(idx_dec)),
                   "shards": [p.name for p in shards], "results": res, "design": __doc__}
        (out / f"r6f_{a.tier}_results.json").write_text(json.dumps(payload, indent=1, default=list), encoding="utf-8")
        print(json.dumps({k: payload[k] for k in ("tier", "n_unique_decisions", "status_counts", "pct_proven_optimal", "relative_gap",
                                                   "decision_wall_s", "pct_decisions_identical_to_caheft", "max_model_vs_r1_check_absdiff")}), flush=True)
        return 0

    ks, n = a.shard.split("/")
    n = int(n)
    kset = {int(x) for x in ks.split(",")}
    npz = np.load(pathlib.Path(a.r5_train_dir) / "predictions.npz")
    ev = slice(split_idx, split_idx + ne)
    preds = build_preds(npz, seeds, topos, X_all, Y_all, ev)
    R.set_globals(preds={"eval": preds}, truth={"eval": Y_all[ev]}, bases={t: R.base_instance_n(t, cfg["n_tasks"]) for t in topos},
                  det_time=(0.5 if a.smoke_test else a.det_time))
    jobs = [(a.tier, t, g, i, arm) for t in topos for g in gam for i in range(ne) for arm in ARMS]
    mine = [j for q, j in enumerate(jobs) if q % n in kset]
    rows = R.run_pool(job, mine, a.workers, chunks=1)
    tag = ks.replace(",", "-")
    with gzip.open(out / f"r6f_{a.tier}_rows_shard{tag}of{n}.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({f: r[f] for f in fields})
    print(f"[R6-F {a.tier}] shard {a.shard}: {len(mine)} jobs, {len(rows)} rows ({time.perf_counter() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
