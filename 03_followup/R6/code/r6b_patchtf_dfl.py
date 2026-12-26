#!/usr/bin/env python3
"""R6-B: PatchTransformer decision-focused training (H200 GPU, FP32, allow_tf32=False) on the exact R3/R5 split.

Per topology x seed (42-46), TRAIN_FIT windows 0..49 only:
  patchtf_spo_l{0, 0.15, 1}  linear SPO+ / denom + lambda * MSE after an MSE warm start (R1 recipe, R5 trainer)
  patchtf_fy_l{0, 1}         perturbed Fenchel-Young (sigma = 0.05 * y_scale, M = 16) / denom + lambda * MSE
  patchtf_spo_l1_conf0.05    patchtf_spo_l1 + one-sided split-conformal margin fitted on VAL_CAL (alpha* = 0.05)
Trainer fidelity: the R6 generic trainer with the PatchTransformer at loss=mse must reproduce the R5 patchtf_pto
predictions bit-for-bit (same seed) before any DFL model is trained (exit 3 otherwise).
Scoring: 12 binding cells, CA-HEFT(0.5), rel_tol_1e-09, strict J_ceil; refs LSTM-PtO and PatchTransformer-PtO;
pooled (n = 145 per cell) and seed-averaged (n = 29 per cell) families, each Holm-corrected.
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
import r6_common as R  # noqa: E402
import r6a_score as A  # noqa: E402  (row writer)

C = R.C
import torch  # noqa: E402

CONFIGS = [("spo", 0.0), ("spo", 0.15), ("spo", 1.0), ("fy", 0.0), ("fy", 1.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--r5-train-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--workers", type=int, default=R.default_workers())
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    seeds, topos, epochs, configs = C.SEEDS, C.TOPOLOGIES, C.EPOCHS, CONFIGS
    if a.smoke_test:
        seeds, topos, epochs, configs = [42], ["diamond"], 2, [("spo", 1.0), ("fy", 1.0)]
    S = len(seeds)
    X_all, Y_all = C.load_all(a.co2map_csv)
    n_fit, split_idx = C.split_indices(len(X_all))
    X_fit, Y_fit = X_all[:n_fit], Y_all[:n_fit]
    VAL, EV = slice(n_fit, split_idx), slice(split_idx, len(X_all))
    ne = len(X_all) - split_idx if not a.smoke_test else 3
    EVn = slice(split_idx, split_idx + ne)
    Y_val, Y_ev = Y_all[VAL], Y_all[EVn]
    npz = np.load(pathlib.Path(a.r5_train_dir) / "predictions.npz")
    energy = {t: C.p2b.instance_energy_matrix(C.base_instance(t)) for t in topos}

    # ---- trainer fidelity vs R5 patchtf_pto (production: 40 epochs must equal the stored R5 arrays)
    fid = None
    if not a.smoke_test:
        tr = R.cuda_retry(R.train_model_n, lambda: C.make_model("patchtf"), "mse", X_fit, Y_fit, None, 0.0, seeds[0], epochs=epochs)
        fid = float(np.max(np.abs(C.predict(tr, X_all) - npz[f"main__patchtf_pto__{seeds[0]}"])))
        print(f"[R6-B] trainer fidelity vs R5 patchtf_pto seed {seeds[0]}: max |diff| = {fid:.3e}", flush=True)
        if fid != 0.0:
            raise SystemExit(3)

    preds, meta = {}, []
    for t in topos:
        for seed in seeds:
            for loss, lam in configs:
                tr = R.cuda_retry(R.train_model_n, lambda: C.make_model("patchtf"), loss, X_fit, Y_fit, energy[t], lam, seed, epochs=epochs)
                key = f"patchtf_{loss}_l{lam:g}|{t}|{seed}"
                preds[key] = C.predict(tr, X_all)
                meta.append({"key": key, "train_sec": round(tr["train_sec"], 4), "final_loss": tr["final_loss"],
                             "device": tr["device_used"]})
            print(f"[R6-B] {t} seed {seed} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    np.savez_compressed(out / "r6b_predictions.npz", **{k.replace("|", "__"): v for k, v in preds.items()})

    # ---- scoring
    pto = np.stack([npz[f"main__lstm_pto__{s}"] for s in seeds])
    ptf = np.stack([npz[f"main__patchtf_pto__{s}"] for s in seeds])
    pr = {}
    for t in topos:
        d = {"pto": pto[:, EVn], "patchtf_pto": ptf[:, EVn],
             "patchtf_conf0.05": np.stack([C.apply_margin(ptf[s][EVn], C.conformal_q(ptf[s][VAL], Y_val, 0.05)) for s in range(S)])}
        for loss, lam in configs:
            arr = np.stack([preds[f"patchtf_{loss}_l{lam:g}|{t}|{s}"] for s in seeds])
            d[f"patchtf_{loss}_l{lam:g}"] = arr[:, EVn]
            if (loss, lam) == ("spo", 1.0):
                d["patchtf_spo_l1_conf0.05"] = np.stack([C.apply_margin(arr[s][EVn], C.conformal_q(arr[s][VAL], Y_val, 0.05)) for s in range(S)])
        pr[t] = d
    arms = list(pr[topos[0]].keys())
    gam = R.GAMMAS_A if not a.smoke_test else [0.10]
    R.set_globals(preds={"eval": pr}, truth={"eval": Y_ev}, bases={t: C.base_instance(t) for t in topos})
    rows = R.run_pool(R.score_job, [("eval", t, g, i) for t in topos for g in gam for i in range(ne)], a.workers)
    rules = sorted({r["tie_rule"] for r in rows})
    if rules != ["lex_pairwise"]:
        raise SystemExit(f"tie rule not active: {rules}")
    res = {"vs_lstm_pto": R.experiment(rows, "eval", topos, gam, arms, "pto", S, ne),
           "vs_patchtf_pto": R.experiment(rows, "eval", topos, gam, [x for x in arms if x != "pto"], "patchtf_pto", S, ne)}
    fm = {}
    for arm in arms:
        b = [float(np.mean([C.forecast_metrics(pr[t][arm][s], Y_ev)["bias"] for t in topos])) for s in range(S)]
        rm = [float(np.mean([C.forecast_metrics(pr[t][arm][s], Y_ev)["rmse"] for t in topos])) for s in range(S)]
        fm[arm] = {"bias_mean": float(np.mean(b)), "bias_sd": float(np.std(b, ddof=1)) if S > 1 else 0.0,
                   "rmse_mean": float(np.mean(rm)), "rmse_sd": float(np.std(rm, ddof=1)) if S > 1 else 0.0}
    payload = {"experiment": "R6-B", "smoke_test": a.smoke_test, "seeds": seeds, "topologies": topos, "gammas": gam,
               "configs": configs, "epochs": epochs, "precision": "fp32, allow_tf32=False", "trainer_fidelity_max_abs_diff": fid,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "worker_tie_rules": rules,
               "n_trainings": len(meta), "train_meta": meta, "results": res, "forecast_metrics_eval": fm,
               "elapsed_s": round(time.perf_counter() - t0, 1)}
    (out / "r6b_results.json").write_text(json.dumps(payload, indent=1, default=list), encoding="utf-8")
    A.write_rows(out / "r6b_rows.csv.gz", rows)
    print(json.dumps({"n_trainings": len(meta), "rows": len(rows), "fidelity": fid,
                      "seedavg_vs_pto": {k: (v["cells_sig_better_holm05"], v["cells_sig_worse_holm05"]) for k, v in res["vs_lstm_pto"]["seedavg_summary"].items()},
                      "bias": {k: round(v["bias_mean"], 2) for k, v in fm.items()}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
