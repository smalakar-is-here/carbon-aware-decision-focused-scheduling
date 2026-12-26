#!/usr/bin/env python3
"""R5 stage 2 (CPU, multiprocessing Pool, nproc-4 workers): R5-A, R5-B, R5-C scoring from stored predictions.

Decision rule and scoring are the R3 ones: CA-HEFT(0.5) on the forecast instance, budget from the TRUE instance
bounds, oracle bank and non-rewarded J_ceil strict regret via the byte-identical R2 score_strict.

Selection protocol (no EVAL information is used for any choice):
  lambda*            argmin pooled mean R_bar of raw lstm_spo(lambda) on VAL_CAL windows (12 cells x 5 seeds)
  alpha* (PtO)       argmin pooled VAL_CAL R_bar of conformal PtO, margins CROSS-FITTED inside VAL_CAL
                     (q from VAL_CAL half A applied to half B and vice versa; halves = first 8 / last 9 windows)
  (lambda, alpha)*   same for anchored DFL over lambda x ({none} + alphas)
For EVAL the conformal margins are fitted on the full VAL_CAL slice (17 windows).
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
import r5_common as C  # noqa: E402

GAMMAS_A = [0.05, 0.10, 0.15]
GAMMAS_C = [0.02, 0.05, 0.10, 0.15, 0.25, 0.40]


def lam_tag(lam):
    return f"l{lam:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--r3-pairs-csv", default=None)
    ap.add_argument("--workers", type=int, default=C.default_workers())
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmeta = json.loads((pathlib.Path(a.train_dir) / "r5_train_meta.json").read_text())
    cfg = tmeta["config"]
    seeds, topos, lambdas, regions = cfg["seeds"], cfg["topologies"], cfg["lambdas"], cfg["loro_regions"]
    S = len(seeds)
    gam_a, gam_c = (GAMMAS_A, GAMMAS_C) if not a.smoke_test else ([0.05], [0.05, 0.40])
    npz = np.load(pathlib.Path(a.train_dir) / "predictions.npz")
    P = lambda k: npz[k.replace("|", "__")]  # noqa: E731

    X_all, Y_all = C.load_all(a.co2map_csv)
    n_fit, split_idx = C.split_indices(len(X_all))
    VAL = slice(n_fit, split_idx)
    EV = slice(split_idx, len(X_all))
    nv, ne = split_idx - n_fit, len(X_all) - split_idx
    hA = nv // 2  # cross-fit halves inside VAL_CAL: [0, hA) and [hA, nv)
    Y_val, Y_ev = Y_all[VAL], Y_all[EV]
    bases = {t: C.base_instance(t) for t in topos}

    def stack_seeds(fmt):
        return np.stack([P(fmt.format(seed=s)) for s in seeds])          # (S, 96, H, M)

    def rep(arr):  # deterministic arm -> S copies
        return np.repeat(arr[None], S, axis=0)

    pto = stack_seeds("main|lstm_pto|{seed}")
    dfl = {(t, lam): np.stack([P(f"main|lstm_spo_{lam_tag(lam)}|{t}|{s}") for s in seeds]) for t in topos for lam in lambdas}

    def conf(arr_all, alpha, cal_sl, ycal, target_sl):
        """per-seed conformal margin fitted on cal slice, applied to target slice"""
        return np.stack([C.apply_margin(arr_all[s][target_sl], C.conformal_q(arr_all[s][cal_sl], ycal, alpha)) for s in range(arr_all.shape[0])])

    def crossfit(arr_all, alpha):
        """VAL_CAL cross-fitted conformal predictions (S, nv, H, M)"""
        A = slice(n_fit, n_fit + hA)
        B = slice(n_fit + hA, split_idx)
        pa = conf(arr_all, alpha, B, Y_all[B], A)
        pb = conf(arr_all, alpha, A, Y_all[A], B)
        return np.concatenate([pa, pb], axis=1)

    t0 = time.perf_counter()
    # =============================================================== stage V: VAL_CAL selection
    preds_val = {}
    for t in topos:
        d = {"pto": pto[:, VAL]}
        for al in C.ALPHAS:
            d[f"pto_conf{al:g}"] = crossfit(pto, al)
        for lam in lambdas:
            d[f"spo_{lam_tag(lam)}"] = dfl[(t, lam)][:, VAL]
            for al in C.ALPHAS:
                d[f"spo_{lam_tag(lam)}_conf{al:g}"] = crossfit(dfl[(t, lam)], al)
        preds_val[t] = d
    C.set_scoring_globals(preds={"val": preds_val}, truth={"val": Y_val}, bases=bases)
    jobs = [("val", t, g, i) for t in topos for g in gam_a for i in range(nv)]
    rows_val = C.run_pool(jobs, a.workers)
    print(f"[R5 score] VAL_CAL selection scored: {len(rows_val)} rows ({time.perf_counter() - t0:.0f} s)", flush=True)

    def pooled_rbar(rows, arm):
        x = [r["r_bar"] for r in rows if r["arm"] == arm]
        return statistics.mean(x)

    sel_table = {arm: pooled_rbar(rows_val, arm) for arm in preds_val[topos[0]]}
    lam_star = min(lambdas, key=lambda l: (sel_table[f"spo_{lam_tag(l)}"], l))
    alpha_pto = min(C.ALPHAS, key=lambda al: (sel_table[f"pto_conf{al:g}"], al))
    dfl_cands = [(l, None) for l in lambdas] + [(l, al) for l in lambdas for al in C.ALPHAS]
    key_of = lambda l, al: f"spo_{lam_tag(l)}" + ("" if al is None else f"_conf{al:g}")  # noqa: E731
    best_dfl = min(dfl_cands, key=lambda c: (sel_table[key_of(*c)], c[0], -1 if c[1] is None else c[1]))
    selection = {"protocol": __doc__.split("Selection protocol")[1].split("For EVAL")[0].strip(),
                 "val_cal_pooled_r_bar": sel_table, "lambda_star": lam_star, "alpha_star_pto": alpha_pto,
                 "best_dfl": {"lambda": best_dfl[0], "alpha": best_dfl[1]},
                 "val_windows": nv, "crossfit_halves": [hA, nv - hA]}
    (out / "r5_selection.json").write_text(json.dumps(selection, indent=1), encoding="utf-8")
    print(f"[R5 score] lambda*={lam_star} alpha*_pto={alpha_pto} best_dfl={best_dfl}", flush=True)

    # =============================================================== stage E: EVAL scoring (R5-A, R5-B, R5-C)
    ls = lam_tag(lam_star)
    oracle = rep(Y_all)[:, EV]
    preds_ev, arms_A, arms_B, arms_C = {}, None, None, None
    for t in topos:
        d = {"pto": pto[:, EV]}
        for al in C.ALPHAS:
            d[f"pto_conf{al:g}"] = conf(pto, al, VAL, Y_val, EV)
        for lam in lambdas:
            d[f"spo_{lam_tag(lam)}"] = dfl[(t, lam)][:, EV]
            for al in C.ALPHAS:
                d[f"spo_{lam_tag(lam)}_conf{al:g}"] = conf(dfl[(t, lam)], al, VAL, Y_val, EV)
        d["r3raw"] = np.stack([P(f"main|r3raw|{t}|{s}") for s in seeds])[:, EV]
        # R5-B
        d["persistence"] = rep(P("main|persistence|0"))[:, EV]
        d["ridge"] = rep(P("main|ridge|0"))[:, EV]
        for arch in ("gru", "tcn", "patchtf"):
            d[f"{arch}_pto"] = stack_seeds(f"main|{arch}_pto|{{seed}}")[:, EV]
        for mk in ("linear_spo", "tcn_spo", "lstm_fy"):
            for lam in sorted({lam_star, 0.0}) if mk == "lstm_fy" else [lam_star]:
                d[f"{mk}_{lam_tag(lam)}"] = np.stack([P(f"main|{mk}_{lam_tag(lam)}|{t}|{s}") for s in seeds])[:, EV]
        # R5-C
        d["oracle"] = oracle
        d["pto_conf_star"] = d[f"pto_conf{alpha_pto:g}"]
        d["best_dfl"] = d[key_of(*best_dfl)]
        preds_ev[t] = d
    arms_A = ["pto"] + [f"pto_conf{al:g}" for al in C.ALPHAS] + [f"spo_{lam_tag(l)}" for l in lambdas] + \
             [f"spo_{lam_tag(l)}_conf{al:g}" for l in lambdas for al in C.ALPHAS] + ["r3raw"]
    arms_B = ["pto", "persistence", "ridge", "gru_pto", "tcn_pto", "patchtf_pto", f"linear_spo_{ls}", f"spo_{ls}",
              f"tcn_spo_{ls}", "lstm_fy_l0"] + ([f"lstm_fy_{ls}"] if lam_star != 0.0 else [])
    arms_C = ["pto", "oracle", "persistence", "pto_conf_star", "r3raw", "best_dfl"]
    all_arms = list(dict.fromkeys(arms_A + arms_B + arms_C))
    arms_for_gamma = {("eval", g): (all_arms if g in gam_a else arms_C) for g in gam_c + gam_a}
    C.set_scoring_globals(preds={"eval": preds_ev}, truth={"eval": Y_ev}, bases=bases, arms_for_gamma=arms_for_gamma)
    jobs = [("eval", t, g, i) for t in topos for g in sorted(set(gam_a) | set(gam_c)) for i in range(ne)]
    rows_ev = C.run_pool(jobs, a.workers)
    print(f"[R5 score] EVAL scored: {len(rows_ev)} rows ({time.perf_counter() - t0:.0f} s)", flush=True)

    # forecast metrics on EVAL (gCO2/kWh), mean +- SD over seeds (topology-dependent arms: averaged over topologies first)
    def fmetrics(arm):
        per_seed = {"bias": [], "rmse": [], "mae": []}
        for s in range(S):
            ms = [C.forecast_metrics(preds_ev[t][arm][s], Y_ev) for t in topos]
            for k in per_seed:
                per_seed[k].append(statistics.mean(m[k] for m in ms))
        return {f"{k}_{st}": (float(np.mean(v)) if st == "mean" else (float(np.std(v, ddof=1)) if S > 1 else 0.0))
                for k, v in per_seed.items() for st in ("mean", "sd")}

    def experiment(arms, gammas, ref, set_key="eval", rows=rows_ev, n_w=ne):
        cells = [C.cell_stats(rows, set_key, t, g, arms, ref, S, n_w) for t in topos for g in gammas]
        C.holm_cells(cells, arms, ref)
        pooled = C.pooled_summary(cells, rows, set_key, arms, ref, S)
        return cells, pooled

    cells_A, pooled_A = experiment(arms_A, gam_a, "pto")
    fm_A = {arm: fmetrics(arm) for arm in arms_A}
    cells_B, pooled_B = experiment(arms_B, gam_a, "pto")
    fm_B = {arm: fmetrics(arm) for arm in arms_B if arm != "oracle"}
    cells_C, pooled_C = experiment(arms_C, gam_c, "pto")
    for c in cells_C:  # Value of Information: Persistence minus Oracle-forecast (same CA-HEFT rule), per seed then mean
        c["delta_voi_mean"] = c["persistence__r_bar_mean"] - c["oracle__r_bar_mean"]
        c["delta_voi_pto_minus_oracle"] = c["pto__r_bar_mean"] - c["oracle__r_bar_mean"]

    # =============================================================== reproduction of R3 (pair level)
    repro = None
    if a.r3_pairs_csv and pathlib.Path(a.r3_pairs_csv).exists() and not a.smoke_test:
        r3 = {}
        with open(a.r3_pairs_csv, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                r3[(r["topology"], round(float(r["gamma"]), 2), int(r["seed"]), int(r["window"]))] = r
        mine = {(r["topology"], round(r["gamma"], 2), seeds[r["seed_idx"]], r["window"], r["arm"]): r for r in rows_ev
                if r["arm"] in ("pto", "r3raw") and r["gamma"] in GAMMAS_A}
        diffs = {"pto_vs_r3_pto_fit": [], "r3raw_vs_r3_dfl_fit": []}
        feas_mm = {"pto_vs_r3_pto_fit": 0, "r3raw_vs_r3_dfl_fit": 0}
        for (topo, g, s, w), r in r3.items():
            for arm, col, k in (("pto", "pto_fit", "pto_vs_r3_pto_fit"), ("r3raw", "dfl_fit", "r3raw_vs_r3_dfl_fit")):
                m = mine[(topo, g, s, w, arm)]
                diffs[k].append(max(abs(m["r_bar"] - float(r[f"{col}_r_bar"])), abs(m["r_max"] - float(r[f"{col}_r_max"]))))
                feas_mm[k] += int(bool(m["feasible"]) != (r[f"{col}_feasible"] == "True"))
        per_cell = []
        for c in cells_A:
            rs = [v for kk, v in r3.items() if kk[0] == c["topology"] and kk[1] == round(c["gamma"], 2)]
            per_cell.append({"topology": c["topology"], "gamma": c["gamma"],
                             "r5_lstm_pto_r_bar": statistics.mean([c["pto__r_bar_mean"]]),
                             "r3_pto_fit_r_bar": statistics.mean(float(v["pto_fit_r_bar"]) for v in rs)})
        repro = {"r3_pairs_csv": a.r3_pairs_csv, "pairs_compared": len(r3),
                 "max_abs_diff": {k: (max(v) if v else None) for k, v in diffs.items()},
                 "feasibility_mismatches": feas_mm,
                 "exact": all((max(v) if v else 1) == 0.0 for v in diffs.values()) and not any(feas_mm.values()),
                 "per_cell_r_bar": per_cell}
        print(f"[R5 score] R3 reproduction: {json.dumps({k: repro[k] for k in ('pairs_compared', 'max_abs_diff', 'feasibility_mismatches', 'exact')})}", flush=True)

    # =============================================================== LORO (R5-C2)
    preds_lo, truth_lo = {}, {}
    for held in regions:
        Yho = P(f"loro_truth_heldout|{held}")
        Ytr = P(f"loro_truth_trainreg|{held}")
        key = f"loro_{held}"
        truth_lo[key] = Yho[EV]
        lo_pto_tr = np.stack([P(f"loro|lstm_pto|{held}|{s}|trainreg") for s in seeds])
        lo_pto_ho = np.stack([P(f"loro|lstm_pto|{held}|{s}|heldout") for s in seeds])
        in_pto_ho = np.stack([P(f"indist|lstm_pto|{held}|{s}|heldout") for s in seeds])
        q_lo = [C.conformal_q(lo_pto_tr[s][VAL], Ytr[VAL], alpha_pto) for s in range(S)]
        q_in = [C.conformal_q(pto[s][VAL], Y_val, alpha_pto) for s in range(S)]
        bl, ba = best_dfl
        preds_lo[key] = {}
        for t in topos:
            d = {"indist_pto": in_pto_ho[:, EV], "loro_pto": lo_pto_ho[:, EV],
                 "indist_pto_conf": np.stack([C.apply_margin(in_pto_ho[s][EV], q_in[s]) for s in range(S)]),
                 "loro_pto_conf": np.stack([C.apply_margin(lo_pto_ho[s][EV], q_lo[s]) for s in range(S)]),
                 "persistence": rep(P(f"loro|persistence|{held}|0"))[:, EV]}
            lo_d_tr = np.stack([P(f"loro|lstm_spo_{lam_tag(bl)}|{held}|{t}|{s}|trainreg") for s in seeds])
            lo_d_ho = np.stack([P(f"loro|lstm_spo_{lam_tag(bl)}|{held}|{t}|{s}|heldout") for s in seeds])
            in_d_ho = np.stack([P(f"indist|lstm_spo_{lam_tag(bl)}|{held}|{t}|{s}|heldout") for s in seeds])
            if ba is None:
                d["loro_best_dfl"], d["indist_best_dfl"] = lo_d_ho[:, EV], in_d_ho[:, EV]
            else:
                d["loro_best_dfl"] = np.stack([C.apply_margin(lo_d_ho[s][EV], C.conformal_q(lo_d_tr[s][VAL], Ytr[VAL], ba)) for s in range(S)])
                d["indist_best_dfl"] = np.stack([C.apply_margin(in_d_ho[s][EV], C.conformal_q(dfl[(t, bl)][s][VAL], Y_val, ba)) for s in range(S)])
            preds_lo[key][t] = d
    C.set_scoring_globals(preds=preds_lo, truth=truth_lo, bases=bases)
    jobs = [(f"loro_{h}", t, g, i) for h in regions for t in topos for g in gam_a for i in range(ne)]
    rows_lo = C.run_pool(jobs, a.workers)
    print(f"[R5 score] LORO scored: {len(rows_lo)} rows ({time.perf_counter() - t0:.0f} s)", flush=True)
    arms_L = ["indist_pto", "loro_pto", "indist_pto_conf", "loro_pto_conf", "indist_best_dfl", "loro_best_dfl", "persistence"]
    loro = {}
    for h in regions:
        k = f"loro_{h}"
        c1, p1 = experiment(arms_L, gam_a, "indist_pto", set_key=k, rows=rows_lo)
        # shift effect per model family: LORO-trained vs in-distribution-trained, paired
        shift = {}
        for fam in ("pto", "pto_conf", "best_dfl"):
            cs, ps = experiment([f"indist_{fam}", f"loro_{fam}"], gam_a, f"indist_{fam}", set_key=k, rows=rows_lo)
            shift[fam] = {"pooled": ps[f"loro_{fam}"], "cells": [{kk: v for kk, v in c.items() if kk.startswith(f"loro_{fam}__") or kk in ("topology", "gamma")} for c in cs]}
        fm = {}
        for arm in arms_L:
            per = [statistics.mean(C.forecast_metrics(preds_lo[k][t][arm][s], truth_lo[k])["bias"] for t in topos) for s in range(S)]
            per_r = [statistics.mean(C.forecast_metrics(preds_lo[k][t][arm][s], truth_lo[k])["rmse"] for t in topos) for s in range(S)]
            fm[arm] = {"bias_mean": float(np.mean(per)), "bias_sd": float(np.std(per, ddof=1)) if S > 1 else 0.0,
                       "rmse_mean": float(np.mean(per_r)), "rmse_sd": float(np.std(per_r, ddof=1)) if S > 1 else 0.0}
        loro[h] = {"train_regions": [r for r in C.REGIONS if r != h], "cells": c1, "pooled": p1, "shift_loro_minus_indist": shift,
                   "forecast_metrics": fm}

    # =============================================================== write
    meta = {"smoke_test": a.smoke_test, "workers": a.workers, "seeds": seeds, "topologies": topos,
            "n_eval_windows": ne, "n_val_windows": nv, "pairs_per_cell": S * ne, "selection": selection,
            "tie_tolerance_wlt": C.rc.TIE_TOL, "scoring": "R2/R3 strict J_ceil (score_strict), CA-HEFT(0.5), no repair"}
    (out / "r5a_anchor_conformal_results.json").write_text(json.dumps({**meta, "experiment": "R5-A", "arms": arms_A, "ref": "pto (raw LSTM-PtO)",
                                                                     "cells": cells_A, "pooled": pooled_A, "forecast_metrics": fm_A,
                                                                     "r3_reproduction": repro}, indent=1, default=list), encoding="utf-8")
    (out / "r5b_architectures_results.json").write_text(json.dumps({**meta, "experiment": "R5-B", "arms": arms_B, "ref": "pto (LSTM-PtO)",
                                                                   "cells": cells_B, "pooled": pooled_B, "forecast_metrics": fm_B}, indent=1, default=list), encoding="utf-8")
    (out / "r5c_phase_loro_results.json").write_text(json.dumps({**meta, "experiment": "R5-C", "arms_phase": arms_C, "gammas": gam_c,
                                                                "phase_cells": cells_C, "phase_pooled": pooled_C, "loro": loro}, indent=1, default=list), encoding="utf-8")
    fields = ["set", "topology", "gamma", "window", "seed_idx", "arm", "budget", "feasible", "violation_gco2e",
              "realised_carbon_gco2e", "realised_makespan_s", "r_bar", "r_max"]
    with gzip.open(out / "r5_pairs_all.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows_val + rows_ev + rows_lo:
            w.writerow({k: r[k] for k in fields})
    print(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1), "rows": len(rows_val) + len(rows_ev) + len(rows_lo),
                      "lambda_star": lam_star, "alpha_star_pto": alpha_pto, "best_dfl": best_dfl,
                      "repro_exact": None if repro is None else repro["exact"]}), flush=True)
    return 0 if (repro is None or repro["exact"]) else 4


if __name__ == "__main__":
    sys.exit(main())
