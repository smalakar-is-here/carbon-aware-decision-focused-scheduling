#!/usr/bin/env python3
"""R6-A (zero GPU, zero retraining): conformalised Ridge / PatchTransformer / TCN / Persistence on the saved R5
prediction arrays, seed-averaged independent-window significance for every R5-A/B and R6-A arm, carbon ROI and
price of conservatism. Also writes the rich per-row file used by R6-G and R6-F.

All rows are re-scored under the R6 conventions (CA-HEFT(0.5), budget from the TRUE window, rel_tol_1e-09 tie rule,
strict J_ceil). A parity check against the R5 rows (abs tie rule) is reported, not assumed.
Conformal margins: one-sided per-VM split-conformal quantile on VAL_CAL residuals (R5 conformal_q), alpha* = 0.05
(selected on VAL_CAL in R5) and alpha = 0.10 (sensitivity).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import pathlib
import statistics
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r6_common as R  # noqa: E402

C = R.C


def lam_tag(lam):
    return f"l{lam:g}"


ROW_FIELDS = ["set", "topology", "gamma", "window", "seed_idx", "arm", "budget", "t_ub", "tie_rule", "assignment",
              "feasible", "violation_gco2e", "realised_carbon_gco2e", "realised_makespan_s", "r_bar", "r_max", "viol_rel"] + \
             [f"j_o{k}" for k in range(5)] + [f"j_raw{k}" for k in range(5)]


def write_rows(path, rows):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ROW_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ROW_FIELDS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--r5-train-dir", required=True)
    ap.add_argument("--r5-pairs", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--workers", type=int, default=R.default_workers())
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tmeta = json.loads((pathlib.Path(a.r5_train_dir) / "r5_train_meta.json").read_text())
    seeds, topos = tmeta["config"]["seeds"], tmeta["config"]["topologies"]
    lambdas = tmeta["config"]["lambdas"]
    gam_a, gam_c = (R.GAMMAS_A, R.GAMMAS_C)
    if a.smoke_test:
        topos, gam_a, gam_c = topos[:1], [0.10], [0.10, 0.40]
    S = len(seeds)
    npz = np.load(pathlib.Path(a.r5_train_dir) / "predictions.npz")
    P = lambda k: npz[k.replace("|", "__")]  # noqa: E731

    X_all, Y_all = C.load_all(a.co2map_csv)
    n_fit, split_idx = C.split_indices(len(X_all))
    VAL, EV = slice(n_fit, split_idx), slice(split_idx, len(X_all))
    Y_val, Y_ev = Y_all[VAL], Y_all[EV]
    ne = len(X_all) - split_idx
    if a.smoke_test:
        ne = 3
        Y_ev = Y_ev[:ne]
    EVn = slice(split_idx, split_idx + ne)

    def stack(fmt):
        return np.stack([P(fmt.format(seed=s)) for s in seeds])

    def rep(arr):
        return np.repeat(arr[None], S, axis=0)

    def conf(arr_all, alpha):
        return np.stack([C.apply_margin(arr_all[s][EVn], C.conformal_q(arr_all[s][VAL], Y_val, alpha)) for s in range(S)])

    sel = json.loads((pathlib.Path(a.r5_train_dir).parent / "r5_score" / "r5_selection.json").read_text())
    lam_star, alpha_star = sel["lambda_star"], sel["alpha_star_pto"]
    ls = lam_tag(lam_star)
    alphas6 = [0.05, 0.10]
    base_full = {"pto": stack("main|lstm_pto|{seed}"), "persistence": rep(P("main|persistence|0")),
                 "ridge": rep(P("main|ridge|0")), "tcn_pto": stack("main|tcn_pto|{seed}"),
                 "patchtf_pto": stack("main|patchtf_pto|{seed}"), "gru_pto": stack("main|gru_pto|{seed}")}
    preds = {}
    for t in topos:
        d = {k: v[:, EVn] for k, v in base_full.items()}
        for al in [0.05, 0.10, 0.20, 0.30]:
            d[f"pto_conf{al:g}"] = conf(base_full["pto"], al)
        for lam in lambdas:
            dfl = np.stack([P(f"main|lstm_spo_{lam_tag(lam)}|{t}|{s}") for s in seeds])
            d[f"spo_{lam_tag(lam)}"] = dfl[:, EVn]
            for al in [0.05, 0.10, 0.20, 0.30]:
                d[f"spo_{lam_tag(lam)}_conf{al:g}"] = conf(dfl, al)
        d["r3raw"] = np.stack([P(f"main|r3raw|{t}|{s}") for s in seeds])[:, EVn]
        for mk in ("linear_spo", "tcn_spo"):
            d[f"{mk}_{ls}"] = np.stack([P(f"main|{mk}_{ls}|{t}|{s}") for s in seeds])[:, EVn]
        for lam in sorted({0.0, lam_star}):
            d[f"lstm_fy_{lam_tag(lam)}"] = np.stack([P(f"main|lstm_fy_{lam_tag(lam)}|{t}|{s}") for s in seeds])[:, EVn]
        for base in ("ridge", "patchtf_pto", "tcn_pto", "persistence"):
            short = base.replace("_pto", "")
            for al in alphas6:
                d[f"{short}_conf{al:g}"] = conf(base_full[base], al)
        d["oracle"] = rep(Y_all)[:, EVn]
        preds[t] = d

    arms_R5A = ["pto"] + [f"pto_conf{al:g}" for al in [0.05, 0.10, 0.20, 0.30]] + [f"spo_{lam_tag(l)}" for l in lambdas] + \
               [f"spo_{lam_tag(l)}_conf{al:g}" for l in lambdas for al in [0.05, 0.10, 0.20, 0.30]] + ["r3raw"]
    arms_R5B = ["pto", "persistence", "ridge", "gru_pto", "tcn_pto", "patchtf_pto", f"linear_spo_{ls}", f"spo_{ls}",
                f"tcn_spo_{ls}", "lstm_fy_l0"] + ([f"lstm_fy_{ls}"] if lam_star != 0.0 else [])
    arms_R6A = ["pto", "pto_conf0.05", "pto_conf0.1"] + [f"{b}_conf{al:g}" for b in ("ridge", "patchtf", "tcn", "persistence") for al in alphas6] + \
               ["ridge", "patchtf_pto", "tcn_pto", "persistence"]
    arms_R6A = list(dict.fromkeys(arms_R6A))
    arms_phase = ["pto", "pto_conf0.05", "ridge", "ridge_conf0.05", "patchtf_pto", "patchtf_conf0.05", "persistence", "oracle"]
    all_arms = list(dict.fromkeys(arms_R5A + arms_R5B + arms_R6A + arms_phase))
    afg = {("eval", g): (all_arms if g in gam_a else arms_phase) for g in sorted(set(gam_a) | set(gam_c))}
    R.set_globals(preds={"eval": preds}, truth={"eval": Y_ev}, bases={t: C.base_instance(t) for t in topos}, arms_for_gamma=afg)
    jobs = [("eval", t, g, i) for t in topos for g in sorted(set(gam_a) | set(gam_c)) for i in range(ne)]
    rows = R.run_pool(R.score_job, jobs, a.workers)
    rules = sorted({r["tie_rule"] for r in rows})
    print(f"[R6-A] scored {len(rows)} rows, worker tie rules {rules} ({time.perf_counter() - t0:.0f} s)", flush=True)
    if rules != ["lex_pairwise"]:
        raise SystemExit(f"tie rule not active in every worker: {rules}")

    # ---------------- parity vs R5 (abs tie rule) for the same arm / cell / window / seed
    r5 = {}
    with gzip.open(a.r5_pairs, "rt", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["set"] == "eval":
                r5[(r["topology"], round(float(r["gamma"]), 2), int(r["window"]), int(r["seed_idx"]), r["arm"])] = r
    n_cmp = n_same = n_feas_mm = 0
    max_d = 0.0
    for r in rows:
        k = (r["topology"], round(r["gamma"], 2), r["window"], r["seed_idx"], r["arm"])
        if k in r5:
            n_cmp += 1
            dd = abs(r["r_bar"] - float(r5[k]["r_bar"]))
            max_d = max(max_d, dd)
            n_same += dd == 0.0
            n_feas_mm += bool(r["feasible"]) != (r5[k]["feasible"] == "True")
    parity = {"rows_compared": n_cmp, "rows_identical_r_bar": n_same, "max_abs_diff_r_bar": max_d,
              "feasibility_mismatches": n_feas_mm,
              "note": "R5 used the R1 absolute tie key (abs 1e-12); R6 uses rel_tol_1e-09. Differences, if any, are tie-rule effects."}
    print(f"[R6-A] parity vs R5: {json.dumps(parity)}", flush=True)

    # ---------------- statistics
    res = {}
    res["R5A_rescored"] = R.experiment(rows, "eval", topos, gam_a, arms_R5A, "pto", S, ne)
    res["R5B_rescored"] = R.experiment(rows, "eval", topos, gam_a, arms_R5B, "pto", S, ne)
    res["R6A"] = R.experiment(rows, "eval", topos, gam_a, arms_R6A, "pto", S, ne)
    # paired conformal-vs-own-base comparisons (does the margin help THIS forecaster?)
    own = {}
    for base, cf in (("ridge", "ridge_conf0.05"), ("patchtf_pto", "patchtf_conf0.05"), ("tcn_pto", "tcn_conf0.05"),
                     ("persistence", "persistence_conf0.05"), ("pto", "pto_conf0.05")):
        own[cf] = R.experiment(rows, "eval", topos, gam_a, [base, cf], base, S, ne)
    res["conformal_vs_own_base"] = own
    res["phase"] = R.experiment(rows, "eval", topos, gam_c, arms_phase, "pto", S, ne)

    # ---------------- forecast metrics on EVAL (bias / RMSE), mean over topologies then seeds
    fm = {}
    for arm in all_arms:
        if arm == "oracle":
            continue
        per = [statistics.mean(C.forecast_metrics(preds[t][arm][s], Y_ev)["bias"] for t in topos) for s in range(S)]
        per_r = [statistics.mean(C.forecast_metrics(preds[t][arm][s], Y_ev)["rmse"] for t in topos) for s in range(S)]
        fm[arm] = {"bias_mean": float(np.mean(per)), "rmse_mean": float(np.mean(per_r))}

    # ---------------- R6-A.3 carbon ROI and price of conservatism (gamma = 0.10, 4 topologies x windows x seeds)
    g10 = 0.10 if 0.10 in gam_a else gam_a[0]
    roi_arms = ["persistence", "pto", "ridge", "pto_conf0.05", "ridge_conf0.05", "patchtf_pto", "patchtf_conf0.05"]
    sub = [r for r in rows if r["gamma"] == g10]

    def em(arm, feas_only=False):
        x = [r["realised_carbon_gco2e"] for r in sub if r["arm"] == arm and (r["feasible"] or not feas_only)]
        return (statistics.mean(x) if x else None), len(x)

    pers_all, _ = em("persistence")
    pers_f, _ = em("persistence", True)
    roi = {}
    for arm in roi_arms:
        e_all, n_all = em(arm)
        e_f, n_f = em(arm, True)
        roi[arm] = {"gco2e_per_workflow_all": e_all, "n_all": n_all,
                    "delta_per_1000_vs_persistence_all_g": None if e_all is None else 1000.0 * (e_all - pers_all),
                    "gco2e_per_workflow_feasible_only": e_f, "n_feasible": n_f,
                    "delta_per_1000_vs_persistence_feasible_only_g": None if (e_f is None or pers_f is None) else 1000.0 * (e_f - pers_f),
                    "feasible_rate": n_f / n_all if n_all else None}
    idx = R.index_rows(rows)
    poc = {}
    for base, cf in (("pto", "pto_conf0.05"), ("ridge", "ridge_conf0.05"), ("patchtf_pto", "patchtf_conf0.05")):
        for gsel in (gam_a, [g10]):
            ratios, de = [], []
            for (st, t, g, w, s, arm), r in idx.items():
                if arm != cf or g not in gsel:
                    continue
                b = idx[(st, t, g, w, s, base)]
                if r["feasible"] and b["feasible"]:
                    ratios.append(100.0 * (r["realised_makespan_s"] - b["realised_makespan_s"]) / b["realised_makespan_s"])
                    de.append(r["realised_carbon_gco2e"] - b["realised_carbon_gco2e"])
            key = f"{cf}_vs_{base}__gammas_{'all12cells' if len(gsel) > 1 else 'g0.10'}"
            poc[key] = {"n_jointly_feasible": len(ratios),
                        "makespan_overhead_pct_mean": statistics.mean(ratios) if ratios else None,
                        "makespan_overhead_pct_median": statistics.median(ratios) if ratios else None,
                        "carbon_delta_g_mean": statistics.mean(de) if de else None}

    meta = {"smoke_test": a.smoke_test, "workers": a.workers, "seeds": seeds, "topologies": topos, "gammas_binding": gam_a,
            "gammas_phase": gam_c, "n_eval_windows": ne, "tie_rule": R.TIE_RULE, "worker_tie_rules": rules,
            "lambda_star": lam_star, "alpha_star": alpha_star, "conformal_alphas_R6A": alphas6,
            "scoring": "strict J_ceil (R2 score_strict), CA-HEFT(0.5), budget from TRUE window",
            "elapsed_s": round(time.perf_counter() - t0, 1)}
    (out / "r6a_results.json").write_text(json.dumps({**meta, "parity_vs_R5": parity, "results": res, "forecast_metrics": fm,
                                                      "roi_g0.10": roi, "price_of_conservatism": poc}, indent=1, default=list), encoding="utf-8")
    write_rows(out / "r6a_rows.csv.gz", rows)
    print(json.dumps({"rows": len(rows), "elapsed_s": meta["elapsed_s"],
                      "R6A_seedavg": {k: (v["cells_sig_better_holm05"], v["cells_sig_worse_holm05"]) for k, v in res["R6A"]["seedavg_summary"].items()}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
