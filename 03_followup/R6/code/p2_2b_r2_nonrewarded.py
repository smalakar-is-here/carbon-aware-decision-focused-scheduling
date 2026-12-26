#!/usr/bin/env python3
"""R2 Gate P2-2b/P2-2c: PtO vs Surrogate-DFL with NON-REWARDED fallback scoring (Tier-2 vNext).

Fix for the R1 fallback leak: R1 replaced any realised-budget violation with
build_feasible_seed_schedule(TRUE instance), a truth-informed repair that is also an oracle
candidate, so failing could LOWER regret. R2 never repairs. A realised violation
(E(pi; c) > B) is scored at the feasible ceiling, per preference w:
    J_ceil(w) = w_T * (T_ub - t_min)/t_span + w_E * (B - e_min)/e_span
with T_ub = makespan_upper_bound(true instance) >= makespan of any schedule, and every
feasible schedule has E <= B, so J_ceil(w) >= J(pi; w) for every feasible pi. Falling back can
never improve regret.

Training, forecasting, data split, oracle bank, preference grid and the CA-HEFT decision rule are
the R1 code, called unchanged from r1_modules/. Arms:
  pto       two-stage MSE LSTM (R1)
  dfl       SPO+ Surrogate-DFL LSTM (R1)
  dfl_cal   dfl forecasts after per-VM affine (mean/scale) calibration fitted on the TRAINING
            windows only (in-sample predictions vs truth; chronologically before every eval window)
  pto_cal   same calibration applied to pto (control)
Also recomputes the R1 leaky score for pto/dfl to check bit-level reproduction of R1.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import statistics
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2_common as rc  # noqa: E402  (puts r1_modules on sys.path)
import p2_1_feasibility_seeding as p21  # noqa: E402
import p2_2_baselines_caheft_nsga2 as p22  # noqa: E402
import p2_2b_surrogate_dfl_h200 as p2b  # noqa: E402
import torch  # noqa: E402

ARMS = ("pto", "dfl", "pto_cal", "dfl_cal")
COMPARISONS = (("dfl", "pto"), ("dfl_cal", "pto"), ("dfl_cal", "pto_cal"))


def fit_affine_calibration(pred_train: np.ndarray, y_train: np.ndarray) -> List[Tuple[float, float]]:
    """Per-VM OLS y = a + b * yhat over all (window, horizon) cells of the TRAINING windows."""
    params = []
    for m in range(pred_train.shape[2]):
        x = pred_train[:, :, m].ravel()
        y = y_train[:, :, m].ravel()
        vx = float(np.var(x))
        if vx < 1e-12:
            a, b = float(np.mean(y)), 0.0
        else:
            b = float(np.cov(x, y, bias=True)[0, 1] / vx)
            a = float(np.mean(y) - b * np.mean(x))
        params.append((a, b))
    return params


def apply_affine(pred: np.ndarray, params: List[Tuple[float, float]]) -> np.ndarray:
    out = np.empty_like(pred)
    for m, (a, b) in enumerate(params):
        out[:, :, m] = a + b * pred[:, :, m]
    return np.clip(out, 5.0, 900.0)  # same clip as R1 predict_deterministic_cpu_fp64_1t


def j_norm(ms, e, wt, we, tmin, t_span, emin, e_span):
    return wt * ((ms - tmin) / t_span) + we * ((e - emin) / e_span)


def score_strict(cand, true_inst, budget, bank, t_ub) -> Dict[str, float]:
    oracle_by_w, tmin, tmax, emin, emax = bank
    t_span = max(tmax - tmin, 1e-9)
    e_span = max(emax - emin, 1e-9)
    real = p21.evaluate_assignment(true_inst, cand.assignment, budget)
    regs = []
    for wt, we in p2b.PREFERENCE_GRID:
        o = oracle_by_w[(wt, we)]
        jo = j_norm(o.makespan, o.carbon_gco2e, wt, we, tmin, t_span, emin, e_span)
        if real.feasible:
            js = j_norm(real.makespan, real.carbon_gco2e, wt, we, tmin, t_span, emin, e_span)
        else:
            js = j_norm(max(t_ub, real.makespan), budget, wt, we, tmin, t_span, emin, e_span)
        regs.append(max(0.0, js - jo))
    return {
        "feasible": bool(real.feasible),
        "violation_gco2e": float(max(0.0, real.carbon_gco2e - budget)),
        "realised_carbon_gco2e": float(real.carbon_gco2e),
        "realised_makespan_s": float(real.makespan),
        "r_bar": float(statistics.mean(regs)),
        "r_max": float(max(regs)),
    }


def score_leaky_r1(cand, true_inst, budget, bank) -> Tuple[float, float, bool]:
    oracle_by_w, tmin, tmax, emin, emax = bank
    real, fb = p2b.project_to_realized_feasible(cand, true_inst, budget)
    rb, rm = p2b.compute_preference_regrets(real, oracle_by_w, tmin, tmax, emin, emax)
    return rb, rm, fb


def mean_signed_bias(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(pred - y))


def run(args) -> Dict[str, object]:
    out_dir = pathlib.Path(args.output_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    if args.smoke_test:  # identical to the R1 smoke configuration
        topologies, num_tasks, num_vms, horizon, seq_len = ["diamond", "wide"], 12, 4, 16, 12
        num_windows, epochs, seeds, gammas, hidden_dim, mh_repeats = 24, 12, [42], [0.05, 0.15], 24, 4
    else:  # identical to the R1 production configuration
        topologies = ["diamond", "wide", "chain", "layered"]
        num_tasks, num_vms, horizon, seq_len = args.num_tasks, args.num_vms, args.horizon, args.seq_len
        num_windows, epochs, seeds = args.num_windows, args.epochs, list(args.seeds)
        gammas, hidden_dim, mh_repeats = list(args.tightness), args.hidden_dim, 8

    rng = np.random.default_rng(2026)
    csv_path = pathlib.Path(args.co2map_csv) if args.co2map_csv else None
    X_all, Y_all = p2b.load_co2map_traces(csv_path, num_vms, horizon, num_windows, seq_len, rng)
    split_idx = max(4, int(0.70 * len(X_all)))
    X_train, Y_train = X_all[:split_idx], Y_all[:split_idx]
    X_eval, Y_eval = X_all[split_idx:], Y_all[split_idx:]

    pair_rows: List[Dict[str, object]] = []
    cell_rows: List[Dict[str, object]] = []
    snr_rows: List[Dict[str, object]] = []
    calib_rows: List[Dict[str, object]] = []
    train_meta: List[Dict[str, object]] = []
    ckpt_info = None

    for topo_idx, topo in enumerate(topologies):
        base_inst = p21.generate_synthetic_dag(topology=topo, num_tasks=num_tasks, num_vms=num_vms, rng_seed=700 + topo_idx)
        energy_mat = p2b.instance_energy_matrix(base_inst)
        preds: Dict[str, List[np.ndarray]] = {a: [] for a in ARMS}

        for seed in seeds:
            kw = dict(X_train=X_train, Y_train=Y_train, energy_mat=energy_mat, hidden_dim=hidden_dim, epochs=epochs,
                      lr=args.lr, seed=seed, device_str=args.device, precision=args.precision)
            tr_pto = p2b.train_forecaster(mode="pto", **kw)
            tr_dfl = p2b.train_forecaster(mode="surrogate_dfl", **kw)
            train_meta.append({"topology": topo, "seed": seed, "device_used": tr_dfl["device_used"],
                               "precision": tr_dfl["precision"], "pto_train_sec": round(float(tr_pto["train_sec"]), 3),
                               "dfl_train_sec": round(float(tr_dfl["train_sec"]), 3)})
            for arm, tr in (("pto", tr_pto), ("dfl", tr_dfl)):
                p_eval = p2b.predict_deterministic_cpu_fp64_1t(tr, X_eval)
                p_train = p2b.predict_deterministic_cpu_fp64_1t(tr, X_train)
                params = fit_affine_calibration(p_train, Y_train)
                p_eval_cal = apply_affine(p_eval, params)
                preds[arm].append(p_eval)
                preds[f"{arm}_cal"].append(p_eval_cal)
                calib_rows.append({
                    "topology": topo, "seed": seed, "arm": arm,
                    "affine_a_b_per_vm": [[round(a, 6), round(b, 6)] for a, b in params],
                    "train_bias_raw": round(mean_signed_bias(p_train, Y_train), 4),
                    "eval_bias_raw": round(mean_signed_bias(p_eval, Y_eval), 4),
                    "eval_bias_cal": round(mean_signed_bias(p_eval_cal, Y_eval), 4),
                    "eval_mae_raw": round(float(np.mean(np.abs(p_eval - Y_eval))), 4),
                    "eval_mae_cal": round(float(np.mean(np.abs(p_eval_cal - Y_eval))), 4),
                })
            if topo == args.ckpt_topology and seed == seeds[0]:
                ck_path = out_dir / "checkpoints" / f"pto_lstm_{topo}_seed{seed}_{args.precision}.pt"
                torch.save({"state_dict": tr_pto["model"].state_dict(), "x_mean": tr_pto["x_mean"],
                            "x_std": tr_pto["x_std"], "y_scale": tr_pto["y_scale"], "num_vms": num_vms,
                            "horizon": horizon, "seq_len": seq_len, "num_windows": num_windows,
                            "hidden_dim": hidden_dim, "topology": topo, "seed": seed,
                            "train_precision": args.precision, "device_used": tr_pto["device_used"],
                            "co2map_csv": str(csv_path) if csv_path else None,
                            "note": "R1 CarbonLSTMForecaster trained in FP32 on device, cast to float64 on CPU after training"},
                           ck_path)
                ckpt_info = {"path": ck_path.name, "sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest()}

        # ---- Gate P2-2c (R2, strict scoring) on the tightest gamma, PtO seed-0 forecasts (as R1)
        g0 = min(gammas)
        voi, mh_std = [], []
        for idx in range(min(len(Y_eval), 8)):
            true_inst = p2b.replace_instance_carbon(base_inst, Y_eval[idx])
            hat_inst = p2b.replace_instance_carbon(base_inst, preds["pto"][0][idx])
            c_low, c_high = p21.compute_carbon_bounds(true_inst)[:2]
            budget = c_low + g0 * max(0.0, c_high - c_low)
            bank = p2b.build_oracle_bank(true_inst, budget)
            t_ub = rc.makespan_upper_bound(true_inst)
            voi.append(score_strict(p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat_inst, budget), true_inst, budget, bank, t_ub)["r_bar"])
            reps = []
            for rep in range(mh_repeats):
                best, _ = p22.FeasibilityFirstNSGA2(pop_size=10, generations=10, rng_seed=100 + rep).schedule(hat_inst, budget)
                reps.append(score_strict(best, true_inst, budget, bank, t_ub)["r_bar"])
            mh_std.append(float(statistics.pstdev(reps)))
        d_voi, s_mh = float(statistics.mean(voi)), float(statistics.mean(mh_std))
        snr_rows.append({"topology": topo, "gamma": g0, "n_instances": len(voi), "mh_repeats": mh_repeats,
                         "delta_voi_strict": d_voi, "sigma_mh_10x10_strict": s_mh,
                         "snr_mh": (d_voi / s_mh) if s_mh > 0 else None,
                         "gate_p2_2c_mh_pass": bool(d_voi > 0 and s_mh <= 0.10 * d_voi)})

        # ---- Evaluation over gamma (oracle bank cached per (gamma, window); deterministic, as R1)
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
                        sc = score_strict(sched, true_inst, budget, bank, t_ub)
                        for k, v in sc.items():
                            row[f"{arm}_{k}"] = v
                        if arm in ("pto", "dfl"):
                            rb, rm, fb = score_leaky_r1(sched, true_inst, budget, bank)
                            row[f"{arm}_leaky_r_bar"], row[f"{arm}_leaky_r_max"], row[f"{arm}_leaky_fallback"] = rb, rm, fb
                    pair_rows.append(row)

    # ---- Cell statistics
    cells = sorted({(r["topology"], r["gamma"]) for r in pair_rows}, key=lambda c: (topologies.index(c[0]), c[1]))
    for topo, gamma in cells:
        rs = [r for r in pair_rows if r["topology"] == topo and r["gamma"] == gamma]
        cell = {"topology": topo, "gamma": gamma, "n_pairs": len(rs)}
        for arm in ARMS:
            cell[f"{arm}_r_bar"] = statistics.mean(r[f"{arm}_r_bar"] for r in rs)
            cell[f"{arm}_r_max"] = statistics.mean(r[f"{arm}_r_max"] for r in rs)
            cell[f"{arm}_feasibility_rate"] = sum(r[f"{arm}_feasible"] for r in rs) / len(rs)
            cell[f"{arm}_mean_violation_gco2e"] = statistics.mean(r[f"{arm}_violation_gco2e"] for r in rs)
            viol = [r[f"{arm}_violation_gco2e"] for r in rs if not r[f"{arm}_feasible"]]
            cell[f"{arm}_mean_violation_if_violating_gco2e"] = statistics.mean(viol) if viol else 0.0
            cell[f"{arm}_mean_violation_pct_of_budget"] = statistics.mean(100.0 * r[f"{arm}_violation_gco2e"] / r["budget_gco2e"] for r in rs)
        for a, b in COMPARISONS:
            key = f"{a}_vs_{b}"
            d = [r[f"{a}_r_bar"] - r[f"{b}_r_bar"] for r in rs]
            dmax = [r[f"{a}_r_max"] - r[f"{b}_r_max"] for r in rs]
            cell[f"{key}_strict_delta_r_bar"] = statistics.mean(d)
            cell[f"{key}_strict_median_delta_r_bar"] = statistics.median(d)
            cell[f"{key}_strict_delta_r_max"] = statistics.mean(dmax)
            cell[f"{key}_strict_wlt"] = rc.wlt(d)
            cell[f"{key}_strict_wlt_r_max"] = rc.wlt(dmax)
            cell[f"{key}_strict_p_raw"] = rc.wilcoxon_p(d)
            both = [r for r in rs if r[f"{a}_feasible"] and r[f"{b}_feasible"]]
            cell[f"{key}_n_both_feasible"] = len(both)
            if both:
                df = [r[f"{a}_r_bar"] - r[f"{b}_r_bar"] for r in both]
                cell[f"{key}_feasonly_{a}_r_bar"] = statistics.mean(r[f"{a}_r_bar"] for r in both)
                cell[f"{key}_feasonly_{b}_r_bar"] = statistics.mean(r[f"{b}_r_bar"] for r in both)
                cell[f"{key}_feasonly_delta_r_bar"] = statistics.mean(df)
                cell[f"{key}_feasonly_wlt"] = rc.wlt(df)
                cell[f"{key}_feasonly_p_raw"] = rc.wilcoxon_p(df)
            else:
                for s in (f"feasonly_{a}_r_bar", f"feasonly_{b}_r_bar", "feasonly_delta_r_bar"):
                    cell[f"{key}_{s}"] = None
                cell[f"{key}_feasonly_wlt"] = (0, 0, 0)
                cell[f"{key}_feasonly_p_raw"] = 1.0
        # leaky R1 reproduction (pto/dfl)
        for arm in ("pto", "dfl"):
            cell[f"leaky_{arm}_mean_regret"] = round(statistics.mean(r[f"{arm}_leaky_r_bar"] for r in rs), 6)
            cell[f"leaky_{arm}_fallback_rate"] = round(sum(r[f"{arm}_leaky_fallback"] for r in rs) / len(rs), 4)
        cell_rows.append(cell)

    # Holm within each (comparison, metric) family across all cells
    for a, b in COMPARISONS:
        for metric in ("strict", "feasonly"):
            k = f"{a}_vs_{b}_{metric}_p"
            adj = rc.holm([c[f"{k}_raw"] for c in cell_rows])
            for c, p in zip(cell_rows, adj):
                c[f"{k}_holm"] = p

    # ---- Reproduction check against R1 output
    repro = None
    if args.r1_results_json and pathlib.Path(args.r1_results_json).exists():
        r1 = json.loads(pathlib.Path(args.r1_results_json).read_text())
        r1_rows = {(r["topology"], float(r["gamma"])): r for r in r1["summary_rows"]}
        diffs = []
        for c in cell_rows:
            r = r1_rows.get((c["topology"], float(c["gamma"])))
            if r is None:
                continue
            diffs.append({
                "topology": c["topology"], "gamma": c["gamma"],
                "pto_regret_abs_diff": abs(c["leaky_pto_mean_regret"] - r["pto_mean_regret"]),
                "dfl_regret_abs_diff": abs(c["leaky_dfl_mean_regret"] - r["dfl_mean_regret"]),
                "pto_fallback_abs_diff": abs(c["leaky_pto_fallback_rate"] - r["pto_fallback_rate"]),
                "dfl_fallback_abs_diff": abs(c["leaky_dfl_fallback_rate"] - r["dfl_fallback_rate"]),
            })
        mx = max((max(v for k, v in d.items() if k.endswith("diff")) for d in diffs), default=None)
        repro = {"r1_results_json": args.r1_results_json, "cells_compared": len(diffs), "max_abs_diff": mx,
                 "exact_match_at_6dp": mx == 0.0 if mx is not None else None, "per_cell": diffs}

    payload = {
        "campaign": "Phase2_vNext_R2_NO_FALLBACK_LEAK_Gate_P2_2b_P2_2c",
        "smoke_test": bool(args.smoke_test), "precision": args.precision, "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch": torch.__version__, "co2map_csv": str(csv_path) if csv_path else None,
        "config": {"topologies": topologies, "num_tasks": num_tasks, "num_vms": num_vms, "horizon": horizon,
                   "seq_len": seq_len, "num_windows": num_windows, "n_train_windows": int(len(X_train)),
                   "n_eval_windows": int(len(X_eval)), "epochs": epochs, "seeds": seeds, "gammas": gammas,
                   "hidden_dim": hidden_dim, "lr": args.lr, "decision_rule": "CarbonAwareHEFT(carbon_weight=0.5)",
                   "violation_scoring": "J_ceil(w) = w_T*(T_ub-t_min)/t_span + w_E*(B-e_min)/e_span; no repair",
                   "tie_tolerance": rc.TIE_TOL, "calibration": "per-VM OLS affine on training windows (in-sample)"},
        "checkpoint": ckpt_info, "train_meta": train_meta, "calibration": calib_rows,
        "snr_precheck_gate_p2_2c_strict": snr_rows, "cells": cell_rows, "r1_leaky_reproduction": repro,
    }
    (out_dir / "p2_2b_r2_results.json").write_text(json.dumps(payload, indent=2, default=list), encoding="utf-8")
    with (out_dir / "p2_2b_r2_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pair_rows[0].keys()))
        w.writeheader()
        w.writerows(pair_rows)
    write_latex(cell_rows, out_dir, args.precision)
    print(json.dumps({"cells": len(cell_rows), "pairs": len(pair_rows), "repro": None if repro is None else
                      {k: repro[k] for k in ("cells_compared", "max_abs_diff", "exact_match_at_6dp")},
                      "snr": snr_rows}, indent=2, default=list))
    return payload


def write_latex(cells, out_dir: pathlib.Path, precision: str) -> None:
    w = lambda t: f"{t[0]}/{t[1]}/{t[2]}"  # noqa: E731
    k = "dfl_vs_pto"
    a = [f"% R2 Table A ({precision}): strict non-rewarded regret, Surrogate-DFL vs PtO",
         "% Topology & gamma & Rbar PtO & Rbar DFL & dRbar & Rmax PtO & Rmax DFL & W/L/T (DFL) & p_Holm"]
    b = [f"% R2 Table B ({precision}): feasible-only paired regret (both arms realised-feasible)",
         "% Topology & gamma & n_both & Rbar PtO & Rbar DFL & dRbar & W/L/T (DFL) & p_Holm"]
    c = [f"% R2 Table C ({precision}): realised feasibility (1 - fallback) and mean violation (gCO2e, all pairs)",
         "% Topology & gamma & Feas PtO & Feas DFL & Feas DFL-cal & Viol PtO & Viol DFL & Viol DFL-cal"]
    d = [f"% R2 Table D ({precision}): calibrated Surrogate-DFL (DFL-cal) vs PtO, strict regret",
         "% Topology & gamma & Rbar DFL-cal & dRbar vs PtO & W/L/T & p_Holm & n_both & feas-only dRbar & p_Holm(feas)"]
    for r in cells:
        g = f"{r['gamma']:.2f}"
        a.append(f"{r['topology']} & {g} & {r['pto_r_bar']:.4f} & {r['dfl_r_bar']:.4f} & {r[k+'_strict_delta_r_bar']:+.4f} & "
                 f"{r['pto_r_max']:.4f} & {r['dfl_r_max']:.4f} & {w(r[k+'_strict_wlt'])} & {rc.fmt_p(r[k+'_strict_p_holm'])} \\\\")
        if r[k + "_n_both_feasible"]:
            b.append(f"{r['topology']} & {g} & {r[k+'_n_both_feasible']} & {r[k+'_feasonly_pto_r_bar']:.4f} & "
                     f"{r[k+'_feasonly_dfl_r_bar']:.4f} & {r[k+'_feasonly_delta_r_bar']:+.4f} & {w(r[k+'_feasonly_wlt'])} & "
                     f"{rc.fmt_p(r[k+'_feasonly_p_holm'])} \\\\")
        else:
            b.append(f"{r['topology']} & {g} & 0 & -- & -- & -- & 0/0/0 & -- \\\\")
        c.append(f"{r['topology']} & {g} & {rc.fmt_pct(r['pto_feasibility_rate'])} & {rc.fmt_pct(r['dfl_feasibility_rate'])} & "
                 f"{rc.fmt_pct(r['dfl_cal_feasibility_rate'])} & {r['pto_mean_violation_gco2e']:.4f} & "
                 f"{r['dfl_mean_violation_gco2e']:.4f} & {r['dfl_cal_mean_violation_gco2e']:.4f} \\\\")
        kc = "dfl_cal_vs_pto"
        nb = r[kc + "_n_both_feasible"]
        fo = f"{r[kc+'_feasonly_delta_r_bar']:+.4f} & {rc.fmt_p(r[kc+'_feasonly_p_holm'])}" if nb else "-- & --"
        d.append(f"{r['topology']} & {g} & {r['dfl_cal_r_bar']:.4f} & {r[kc+'_strict_delta_r_bar']:+.4f} & "
                 f"{w(r[kc+'_strict_wlt'])} & {rc.fmt_p(r[kc+'_strict_p_holm'])} & {nb} & {fo} \\\\")
    (out_dir / "p2_2b_r2_latex_table_rows.tex").write_text("\n".join(a + [""] + b + [""] + c + [""] + d) + "\n", encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--co2map-csv", default=None)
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
    p.add_argument("--ckpt-topology", default="diamond")
    p.add_argument("--r1-results-json", default=None)
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


if __name__ == "__main__":
    t0 = time.perf_counter()
    run(parse_args())
    print(f"[R2 P2-2b] done in {time.perf_counter() - t0:.1f} s")
