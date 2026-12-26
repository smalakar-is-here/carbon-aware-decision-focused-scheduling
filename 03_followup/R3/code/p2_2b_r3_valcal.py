#!/usr/bin/env python3
"""R3 Gate P2-2b: held-out VAL_CAL calibration of Surrogate-DFL (Tier-2 vNext, TRAIN split only).

Data: the exact R2 windows (R1 loader, 96 chronological non-overlapping windows from the TRAIN-split
CSV; first 70% = 67 R2 training windows, last 29 = R2 evaluation windows). The R2 evaluation windows
lie in the last ~30% of the TRAIN CSV, so the 75/25 split is applied to the R2 TRAINING portion,
chronologically, which keeps every evaluation window untouched and strictly later:
    TRAIN_FIT = first 75% of the 67 training windows (50)  -> forecaster training only
    VAL_CAL   = last 25% (17)                               -> calibration fit only (out-of-sample)
    EVAL      = the 29 R2 evaluation windows (identical arrays to R2)
Arms (all scored with the R2 non-rewarded J_ceil rule, CA-HEFT(0.5), same oracle bank):
    pto_fit     MSE LSTM trained on TRAIN_FIT
    dfl_fit     SPO+ Surrogate-DFL LSTM trained on TRAIN_FIT
    pto_valcal  pto_fit + per-VM OLS affine (scale+offset) fitted on VAL_CAL out-of-sample predictions
    dfl_valcal  dfl_fit + per-VM OLS affine fitted on VAL_CAL out-of-sample predictions
    dfl_iscal   dfl_fit + affine fitted in-sample on TRAIN_FIT (the R2-style calibration, same model)
    pto_full    MSE LSTM trained on all 67 R2 training windows (= R2 'pto'; reproduction check)
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import statistics
import sys
import time
from typing import Dict, List

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2_common as rc  # noqa: E402
import p2_1_feasibility_seeding as p21  # noqa: E402
import p2_2_baselines_caheft_nsga2 as p22  # noqa: E402
import p2_2b_surrogate_dfl_h200 as p2b  # noqa: E402
import p2_2b_r2_nonrewarded as r2  # noqa: E402  (R2 script, byte-identical copy; run() not executed)
import torch  # noqa: E402

ARMS = ("pto_fit", "dfl_fit", "pto_valcal", "dfl_valcal", "dfl_iscal", "pto_full")
COMPARISONS = (("dfl_valcal", "pto_fit"), ("dfl_valcal", "pto_valcal"), ("dfl_valcal", "pto_full"),
               ("dfl_fit", "pto_fit"), ("dfl_valcal", "dfl_iscal"))
PRIMARY = ("dfl_valcal", "pto_fit")


def run(args) -> Dict[str, object]:
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke_test:  # R1/R2 smoke configuration
        topologies, num_tasks, num_vms, horizon, seq_len = ["diamond", "wide"], 12, 4, 16, 12
        num_windows, epochs, seeds, gammas, hidden_dim = 24, 12, [42], [0.05, 0.15], 24
    else:  # R1/R2 production configuration
        topologies = ["diamond", "wide", "chain", "layered"]
        num_tasks, num_vms, horizon, seq_len = args.num_tasks, args.num_vms, args.horizon, args.seq_len
        num_windows, epochs, seeds = args.num_windows, args.epochs, list(args.seeds)
        gammas, hidden_dim = list(args.tightness), args.hidden_dim

    rng = np.random.default_rng(2026)
    csv_path = pathlib.Path(args.co2map_csv)
    X_all, Y_all = p2b.load_co2map_traces(csv_path, num_vms, horizon, num_windows, seq_len, rng)
    split_idx = max(4, int(0.70 * len(X_all)))              # R2 split (unchanged)
    X_train, Y_train = X_all[:split_idx], Y_all[:split_idx]
    X_eval, Y_eval = X_all[split_idx:], Y_all[split_idx:]
    n_fit = int(round(0.75 * len(X_train)))
    X_fit, Y_fit = X_train[:n_fit], Y_train[:n_fit]
    X_val, Y_val = X_train[n_fit:], Y_train[n_fit:]
    # window start rows (same linspace rule as the R1 loader) for the audit trail
    with csv_path.open(newline="", encoding="utf-8") as fh:
        n_rows = sum(1 for _ in fh) - 1
    max_start = n_rows - (seq_len + horizon)
    starts = np.linspace(0, max_start, num=min(num_windows, max_start + 1), dtype=int)
    split_audit = {
        "csv_rows": n_rows, "window_len_rows": seq_len + horizon, "n_windows": int(len(X_all)),
        "train_fit_windows": [0, n_fit - 1], "val_cal_windows": [n_fit, split_idx - 1], "eval_windows": [split_idx, len(X_all) - 1],
        "train_fit_rows": [int(starts[0]), int(starts[n_fit - 1] + seq_len + horizon - 1)],
        "val_cal_rows": [int(starts[n_fit]), int(starts[split_idx - 1] + seq_len + horizon - 1)],
        "eval_rows": [int(starts[split_idx]), int(starts[-1] + seq_len + horizon - 1)],
    }
    split_audit["no_row_overlap"] = (split_audit["train_fit_rows"][1] < split_audit["val_cal_rows"][0]
                                     and split_audit["val_cal_rows"][1] < split_audit["eval_rows"][0])

    pair_rows: List[Dict[str, object]] = []
    calib_rows: List[Dict[str, object]] = []
    train_meta: List[Dict[str, object]] = []

    for topo_idx, topo in enumerate(topologies):
        base_inst = p21.generate_synthetic_dag(topology=topo, num_tasks=num_tasks, num_vms=num_vms, rng_seed=700 + topo_idx)
        energy_mat = p2b.instance_energy_matrix(base_inst)
        preds: Dict[str, List[np.ndarray]] = {a: [] for a in ARMS}
        for seed in seeds:
            common = dict(energy_mat=energy_mat, hidden_dim=hidden_dim, epochs=epochs, lr=args.lr, seed=seed,
                          device_str=args.device, precision=args.precision)
            tr_pto = p2b.train_forecaster(mode="pto", X_train=X_fit, Y_train=Y_fit, **common)
            tr_dfl = p2b.train_forecaster(mode="surrogate_dfl", X_train=X_fit, Y_train=Y_fit, **common)
            tr_full = p2b.train_forecaster(mode="pto", X_train=X_train, Y_train=Y_train, **common)
            train_meta.append({"topology": topo, "seed": seed, "device_used": tr_dfl["device_used"], "precision": tr_dfl["precision"]})
            preds["pto_full"].append(p2b.predict_deterministic_cpu_fp64_1t(tr_full, X_eval))
            for arm, tr in (("pto", tr_pto), ("dfl", tr_dfl)):
                p_eval = p2b.predict_deterministic_cpu_fp64_1t(tr, X_eval)
                p_val = p2b.predict_deterministic_cpu_fp64_1t(tr, X_val)
                p_fit = p2b.predict_deterministic_cpu_fp64_1t(tr, X_fit)
                par_val = r2.fit_affine_calibration(p_val, Y_val)     # out-of-sample (VAL_CAL)
                par_in = r2.fit_affine_calibration(p_fit, Y_fit)      # in-sample (TRAIN_FIT)
                p_eval_val = r2.apply_affine(p_eval, par_val)
                p_eval_in = r2.apply_affine(p_eval, par_in)
                preds[f"{arm}_fit"].append(p_eval)
                preds[f"{arm}_valcal"].append(p_eval_val)
                if arm == "dfl":
                    preds["dfl_iscal"].append(p_eval_in)
                calib_rows.append({
                    "topology": topo, "seed": seed, "arm": arm,
                    "valcal_a_b_per_vm": [[round(a, 6), round(b, 6)] for a, b in par_val],
                    "iscal_a_b_per_vm": [[round(a, 6), round(b, 6)] for a, b in par_in],
                    "train_fit_bias_raw": round(r2.mean_signed_bias(p_fit, Y_fit), 4),
                    "val_cal_bias_raw": round(r2.mean_signed_bias(p_val, Y_val), 4),
                    "eval_bias_raw": round(r2.mean_signed_bias(p_eval, Y_eval), 4),
                    "eval_bias_valcal": round(r2.mean_signed_bias(p_eval_val, Y_eval), 4),
                    "eval_bias_iscal": round(r2.mean_signed_bias(p_eval_in, Y_eval), 4),
                    "eval_mae_raw": round(float(np.mean(np.abs(p_eval - Y_eval))), 4),
                    "eval_mae_valcal": round(float(np.mean(np.abs(p_eval_val - Y_eval))), 4),
                    "eval_mae_iscal": round(float(np.mean(np.abs(p_eval_in - Y_eval))), 4),
                })

        for gamma in gammas:
            for i in range(len(Y_eval)):
                true_inst = p2b.replace_instance_carbon(base_inst, Y_eval[i])
                c_low, c_high = p21.compute_carbon_bounds(true_inst)[:2]
                budget = c_low + gamma * max(0.0, c_high - c_low)
                bank = p2b.build_oracle_bank(true_inst, budget)
                t_ub = rc.makespan_upper_bound(true_inst)
                for s_idx, seed in enumerate(seeds):
                    row = {"topology": topo, "gamma": gamma, "seed": seed, "window": i, "budget_gco2e": budget, "t_ub_s": t_ub}
                    for arm in ARMS:
                        hat_inst = p2b.replace_instance_carbon(base_inst, preds[arm][s_idx][i])
                        sched = p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat_inst, budget)
                        for k, v in r2.score_strict(sched, true_inst, budget, bank, t_ub).items():
                            row[f"{arm}_{k}"] = v
                    pair_rows.append(row)

    cells = sorted({(r["topology"], r["gamma"]) for r in pair_rows}, key=lambda c: (topologies.index(c[0]), c[1]))
    cell_rows = []
    for topo, gamma in cells:
        rs = [r for r in pair_rows if r["topology"] == topo and r["gamma"] == gamma]
        cell = {"topology": topo, "gamma": gamma, "n_pairs": len(rs)}
        for arm in ARMS:
            cell[f"{arm}_r_bar"] = statistics.mean(r[f"{arm}_r_bar"] for r in rs)
            cell[f"{arm}_r_max"] = statistics.mean(r[f"{arm}_r_max"] for r in rs)
            cell[f"{arm}_feasibility_rate"] = sum(r[f"{arm}_feasible"] for r in rs) / len(rs)
            cell[f"{arm}_mean_violation_gco2e"] = statistics.mean(r[f"{arm}_violation_gco2e"] for r in rs)
        for a, b in COMPARISONS:
            key = f"{a}_vs_{b}"
            d = [r[f"{a}_r_bar"] - r[f"{b}_r_bar"] for r in rs]
            dmax = [r[f"{a}_r_max"] - r[f"{b}_r_max"] for r in rs]
            cell[f"{key}_strict_delta_r_bar"] = statistics.mean(d)
            cell[f"{key}_strict_delta_r_max"] = statistics.mean(dmax)
            cell[f"{key}_strict_wlt"] = rc.wlt(d)
            cell[f"{key}_strict_p_raw"] = rc.wilcoxon_p(d)
            both = [r for r in rs if r[f"{a}_feasible"] and r[f"{b}_feasible"]]
            cell[f"{key}_n_both_feasible"] = len(both)
            if both:
                df = [r[f"{a}_r_bar"] - r[f"{b}_r_bar"] for r in both]
                cell[f"{key}_feasonly_delta_r_bar"] = statistics.mean(df)
                cell[f"{key}_feasonly_wlt"] = rc.wlt(df)
                cell[f"{key}_feasonly_p_raw"] = rc.wilcoxon_p(df)
            else:
                cell[f"{key}_feasonly_delta_r_bar"] = None
                cell[f"{key}_feasonly_wlt"] = (0, 0, 0)
                cell[f"{key}_feasonly_p_raw"] = 1.0
        cell_rows.append(cell)
    for a, b in COMPARISONS:
        for metric in ("strict", "feasonly"):
            k = f"{a}_vs_{b}_{metric}_p"
            for c, p in zip(cell_rows, rc.holm([c[f"{k}_raw"] for c in cell_rows])):
                c[f"{k}_holm"] = p

    # reproduction of R2 'pto' strict regret by pto_full (same data, seeds, code)
    repro = None
    if args.r2_results_json and pathlib.Path(args.r2_results_json).exists() and not args.smoke_test:
        r2j = json.loads(pathlib.Path(args.r2_results_json).read_text())
        rmap = {(c["topology"], float(c["gamma"])): c for c in r2j["cells"]}
        per = [{"topology": c["topology"], "gamma": c["gamma"],
                "abs_diff_r_bar": abs(c["pto_full_r_bar"] - rmap[(c["topology"], float(c["gamma"]))]["pto_r_bar"]),
                "abs_diff_feas": abs(c["pto_full_feasibility_rate"] - rmap[(c["topology"], float(c["gamma"]))]["pto_feasibility_rate"])}
               for c in cell_rows if (c["topology"], float(c["gamma"])) in rmap]
        mx = max(max(d["abs_diff_r_bar"], d["abs_diff_feas"]) for d in per)
        repro = {"r2_results_json": args.r2_results_json, "cells_compared": len(per), "max_abs_diff": mx, "exact": mx == 0.0, "per_cell": per}

    summ = {}
    for a, b in COMPARISONS:
        key = f"{a}_vs_{b}"
        summ[key] = {
            "cells_a_lower_mean_r_bar": sum(c[f"{key}_strict_delta_r_bar"] < 0 for c in cell_rows),
            "cells_a_sig_better_holm05": sum(c[f"{key}_strict_delta_r_bar"] < 0 and c[f"{key}_strict_p_holm"] < 0.05 for c in cell_rows),
            "cells_a_sig_worse_holm05": sum(c[f"{key}_strict_delta_r_bar"] > 0 and c[f"{key}_strict_p_holm"] < 0.05 for c in cell_rows),
            "pooled_wlt": [sum(c[f"{key}_strict_wlt"][j] for c in cell_rows) for j in range(3)],
            "feasonly_cells_sig_better_holm05": sum((c[f"{key}_feasonly_delta_r_bar"] or 0) < 0 and c[f"{key}_feasonly_p_holm"] < 0.05 for c in cell_rows),
            "feasonly_cells_sig_worse_holm05": sum((c[f"{key}_feasonly_delta_r_bar"] or 0) > 0 and c[f"{key}_feasonly_p_holm"] < 0.05 for c in cell_rows),
        }
    calib_summary = {}
    for arm in ("pto", "dfl"):
        rs = [r for r in calib_rows if r["arm"] == arm]
        calib_summary[arm] = {k: round(statistics.mean(r[k] for r in rs), 4) for k in
                              ("train_fit_bias_raw", "val_cal_bias_raw", "eval_bias_raw", "eval_bias_valcal", "eval_bias_iscal",
                               "eval_mae_raw", "eval_mae_valcal", "eval_mae_iscal")}

    payload = {
        "campaign": "Phase2_vNext_R3_REL_EPS_AND_VALCAL_Gate_P2_2b", "smoke_test": bool(args.smoke_test),
        "precision": args.precision, "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "torch": torch.__version__,
        "co2map_csv": str(csv_path),
        "config": {"topologies": topologies, "num_tasks": num_tasks, "num_vms": num_vms, "horizon": horizon, "seq_len": seq_len,
                   "num_windows": num_windows, "epochs": epochs, "seeds": seeds, "gammas": gammas, "hidden_dim": hidden_dim,
                   "lr": args.lr, "decision_rule": "CarbonAwareHEFT(carbon_weight=0.5)",
                   "violation_scoring": "R2 J_ceil, no repair", "tie_tolerance_wlt": rc.TIE_TOL,
                   "calibration": "per-VM OLS affine y = a + b*yhat; valcal fitted on VAL_CAL out-of-sample predictions"},
        "split_audit": split_audit, "train_meta": train_meta, "calibration": calib_rows, "calibration_summary": calib_summary,
        "comparison_summary": summ, "cells": cell_rows, "r2_pto_reproduction": repro,
    }
    (out_dir / "p2_2b_r3_valcal_results.json").write_text(json.dumps(payload, indent=2, default=list), encoding="utf-8")
    with (out_dir / "p2_2b_r3_valcal_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pair_rows[0].keys()))
        w.writeheader()
        w.writerows(pair_rows)
    write_latex(cell_rows, out_dir, args.precision)
    print(json.dumps({"split_audit": split_audit, "comparison_summary": summ, "calibration_summary": calib_summary,
                      "r2_pto_reproduction": None if repro is None else {k: repro[k] for k in ("cells_compared", "max_abs_diff", "exact")}},
                     indent=1, default=list))
    return payload


def write_latex(cells, out_dir: pathlib.Path, precision: str) -> None:
    w = lambda t: f"{t[0]}/{t[1]}/{t[2]}"  # noqa: E731
    k = "dfl_valcal_vs_pto_fit"
    e = [f"% R3 Table E ({precision}): held-out VAL_CAL-calibrated Surrogate-DFL vs PtO (both trained on TRAIN_FIT), strict non-rewarded regret",
         "% Topology & gamma & Rbar PtO & Rbar DFL-valcal & dRbar & Rmax PtO & Rmax DFL-valcal & W/L/T (DFL-valcal) & p_Holm"]
    f = [f"% R3 Table F ({precision}): realised feasibility and mean violation (gCO2e), TRAIN_FIT models",
         "% Topology & gamma & Feas PtO & Feas DFL & Feas DFL-valcal & Feas PtO-valcal & Viol PtO & Viol DFL & Viol DFL-valcal"]
    g = [f"% R3 Table G ({precision}): feasible-only paired regret, DFL-valcal vs PtO (both realised-feasible)",
         "% Topology & gamma & n_both & dRbar & W/L/T & p_Holm"]
    h = [f"% R3 Table H ({precision}): DFL-valcal vs PtO-valcal and vs PtO-full (R2 PtO, 67 windows), strict",
         "% Topology & gamma & dRbar vs PtO-valcal & W/L/T & p_Holm & dRbar vs PtO-full & W/L/T & p_Holm"]
    for r in cells:
        gm = f"{r['gamma']:.2f}"
        e.append(f"{r['topology']} & {gm} & {r['pto_fit_r_bar']:.4f} & {r['dfl_valcal_r_bar']:.4f} & {r[k+'_strict_delta_r_bar']:+.4f} & "
                 f"{r['pto_fit_r_max']:.4f} & {r['dfl_valcal_r_max']:.4f} & {w(r[k+'_strict_wlt'])} & {rc.fmt_p(r[k+'_strict_p_holm'])} \\\\")
        f.append(f"{r['topology']} & {gm} & {rc.fmt_pct(r['pto_fit_feasibility_rate'])} & {rc.fmt_pct(r['dfl_fit_feasibility_rate'])} & "
                 f"{rc.fmt_pct(r['dfl_valcal_feasibility_rate'])} & {rc.fmt_pct(r['pto_valcal_feasibility_rate'])} & "
                 f"{r['pto_fit_mean_violation_gco2e']:.4f} & {r['dfl_fit_mean_violation_gco2e']:.4f} & {r['dfl_valcal_mean_violation_gco2e']:.4f} \\\\")
        nb = r[k + "_n_both_feasible"]
        g.append(f"{r['topology']} & {gm} & {nb} & " + (f"{r[k+'_feasonly_delta_r_bar']:+.4f} & {w(r[k+'_feasonly_wlt'])} & "
                                                        f"{rc.fmt_p(r[k+'_feasonly_p_holm'])} \\\\" if nb else "-- & 0/0/0 & -- \\\\"))
        k2, k3 = "dfl_valcal_vs_pto_valcal", "dfl_valcal_vs_pto_full"
        h.append(f"{r['topology']} & {gm} & {r[k2+'_strict_delta_r_bar']:+.4f} & {w(r[k2+'_strict_wlt'])} & {rc.fmt_p(r[k2+'_strict_p_holm'])} & "
                 f"{r[k3+'_strict_delta_r_bar']:+.4f} & {w(r[k3+'_strict_wlt'])} & {rc.fmt_p(r[k3+'_strict_p_holm'])} \\\\")
    (out_dir / "p2_2b_r3_valcal_latex_table_rows.tex").write_text("\n".join(e + [""] + f + [""] + g + [""] + h) + "\n", encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--co2map-csv", required=True)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--precision", default="fp32", choices=["fp32", "tf32"])
    p.add_argument("--num-tasks", type=int, default=30)
    p.add_argument("--num-vms", type=int, default=6)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--seq-len", type=int, default=24)
    p.add_argument("--num-windows", type=int, default=96)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--tightness", nargs="+", type=float, default=[0.05, 0.10, 0.15])
    p.add_argument("--r2-results-json", default=None)
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


if __name__ == "__main__":
    t0 = time.perf_counter()
    run(parse_args())
    print(f"[R3 P2-2b] done in {time.perf_counter() - t0:.1f} s")
