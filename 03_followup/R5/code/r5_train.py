#!/usr/bin/env python3
"""R5 stage 1 (GPU, FP32, allow_tf32=False): train every forecaster once and store CPU-FP64-1T predictions.

Main data (exact R3 arrays, all 96 windows predicted; split used downstream: fit 0..49 / val 50..66 / eval 67..95):
  topology-independent PtO (MSE) per seed : lstm (R1 train_forecaster, = R3 pto_fit), gru, tcn, patchtf
  deterministic                           : persistence, ridge (alpha by VAL_CAL MSE)
  per topology x seed (decision-focused)  : r3raw (R1 surrogate_dfl recipe, = R3 dfl_fit),
                                            lstm_spo / linear_spo / tcn_spo / lstm_fy for every lambda in LAMBDAS
Leave-one-region-out (LORO): for each held-out region r, models trained on TRAIN_FIT windows built from the other
two regions only: lstm PtO per seed, lstm_spo per topology x seed x lambda. Predictions on the held-out-region
windows (EVAL slice used) and on the training-region windows (VAL_CAL slice used for conformal margins).
The main models are also applied to the held-out-region windows (in-distribution reference).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r5_common as C  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    seeds, topos, lambdas, epochs, regions = C.SEEDS, C.TOPOLOGIES, C.LAMBDAS, C.EPOCHS, C.REGIONS
    if a.smoke_test:
        seeds, topos, lambdas, epochs, regions = [42], ["diamond"], [0.0, 1.0], 4, ["BB"]

    X_all, Y_all = C.load_all(a.co2map_csv)
    n_fit, split_idx = C.split_indices(len(X_all))
    X_fit, Y_fit = X_all[:n_fit], Y_all[:n_fit]
    X_val, Y_val = X_all[n_fit:split_idx], Y_all[n_fit:split_idx]
    energy = {t: C.p2b.instance_energy_matrix(C.base_instance(t)) for t in topos}
    meta, preds = [], {}
    t_start = time.perf_counter()

    def keep(key, arr):
        preds[key] = arr

    def log(tr, extra):
        meta.append({"arch": tr.get("arch", "lstm"), "loss": tr.get("loss", extra.get("loss")), "lam": tr.get("lam"),
                     "seed": tr.get("seed", extra.get("seed")), "train_sec": round(float(tr["train_sec"]), 4),
                     "final_loss": float(tr["final_loss"]), "device_used": tr["device_used"], **extra})

    # ---------------- trainer fidelity self-check: generic trainer at lam=0.15 must equal the R1 surrogate_dfl recipe
    t0 = topos[0]
    ref = C.p2b.train_forecaster(mode="surrogate_dfl", X_train=X_fit, Y_train=Y_fit, energy_mat=energy[t0],
                                 hidden_dim=C.HIDDEN, epochs=epochs, lr=C.LR, seed=seeds[0], device_str="cuda", precision="fp32")
    mine = C.train_model("lstm", "spo", X_fit, Y_fit, energy[t0], 0.15, seeds[0], epochs=epochs)
    fidelity = float(np.max(np.abs(C.predict(ref, X_all) - C.predict(mine, X_all))))
    print(f"[R5 train] trainer fidelity (generic lam=0.15 vs R1 surrogate_dfl), max |diff| = {fidelity:.3e}", flush=True)

    # ---------------- main: topology-independent PtO
    ckpts, main_models = {}, {}
    for s_idx, seed in enumerate(seeds):
        tr = C.p2b.train_forecaster(mode="pto", X_train=X_fit, Y_train=Y_fit, energy_mat=energy[topos[0]],
                                    hidden_dim=C.HIDDEN, epochs=epochs, lr=C.LR, seed=seed, device_str="cuda", precision="fp32")
        tr["arch"], tr["loss"], tr["lam"], tr["seed"] = "lstm", "mse", None, seed
        log(tr, {"model_key": "lstm_pto", "trainer": "R1 train_forecaster(pto)"})
        keep(f"main|lstm_pto|{seed}", C.predict(tr, X_all))
        main_models[("lstm_pto", seed)] = tr
        if seed == seeds[0]:
            ckpts["lstm_pto"] = tr
        for arch in ("gru", "tcn", "patchtf"):
            tr = C.train_model(arch, "mse", X_fit, Y_fit, None, 0.0, seed, epochs=epochs)
            log(tr, {"model_key": f"{arch}_pto", "trainer": "R5 train_model"})
            keep(f"main|{arch}_pto|{seed}", C.predict(tr, X_all))
            if seed == seeds[0] and arch in ("tcn", "patchtf"):
                ckpts[f"{arch}_pto"] = tr
        print(f"[R5 train] PtO seed {seed} done ({time.perf_counter() - t_start:.0f} s)", flush=True)
    keep("main|persistence|0", C.persistence(X_all))
    (ridge_all,), ridge_alpha = C.ridge_fit_predict(X_fit, Y_fit, X_val, Y_val, [X_all])
    keep("main|ridge|0", ridge_all)

    # ---------------- main: decision-focused, per topology x seed
    for topo in topos:
        for seed in seeds:
            tr = C.p2b.train_forecaster(mode="surrogate_dfl", X_train=X_fit, Y_train=Y_fit, energy_mat=energy[topo],
                                        hidden_dim=C.HIDDEN, epochs=epochs, lr=C.LR, seed=seed, device_str="cuda", precision="fp32")
            tr["arch"], tr["loss"], tr["lam"], tr["seed"] = "lstm", "spo_r1_recipe", 0.15, seed
            log(tr, {"model_key": "r3raw", "topology": topo, "trainer": "R1 train_forecaster(surrogate_dfl)"})
            keep(f"main|r3raw|{topo}|{seed}", C.predict(tr, X_all))
            for lam in lambdas:
                for mk, arch, loss in (("lstm_spo", "lstm", "spo"), ("linear_spo", "linear", "spo"),
                                       ("tcn_spo", "tcn", "spo"), ("lstm_fy", "lstm", "fy")):
                    tr = C.train_model(arch, loss, X_fit, Y_fit, energy[topo], lam, seed, epochs=epochs)
                    log(tr, {"model_key": mk, "topology": topo, "trainer": "R5 train_model"})
                    keep(f"main|{mk}_l{lam:g}|{topo}|{seed}", C.predict(tr, X_all))
                    if mk == "lstm_spo":
                        main_models[("lstm_spo", topo, seed, lam)] = tr
            print(f"[R5 train] DFL {topo} seed {seed} done ({time.perf_counter() - t_start:.0f} s)", flush=True)

    # ---------------- LORO
    # 'loro'   = trained on the other two regions only (TRAIN_FIT windows of the 2-region tiling)
    # 'indist' = the main models (trained on the 3-region tiling, which includes the target region), reused, no retrain
    for held in regions:
        train_regions = [r for r in C.REGIONS if r != held]
        Xtr_all, Ytr_all = C.load_region_subset(a.co2map_csv, train_regions)
        Xho_all, Yho_all = C.load_region_subset(a.co2map_csv, [held])
        keep(f"loro_truth_heldout|{held}", Yho_all)
        keep(f"loro_truth_trainreg|{held}", Ytr_all)
        keep(f"loro|persistence|{held}|0", C.persistence(Xho_all))
        for seed in seeds:
            tr = C.p2b.train_forecaster(mode="pto", X_train=Xtr_all[:n_fit], Y_train=Ytr_all[:n_fit], energy_mat=energy[topos[0]],
                                        hidden_dim=C.HIDDEN, epochs=epochs, lr=C.LR, seed=seed, device_str="cuda", precision="fp32")
            tr["arch"], tr["loss"], tr["lam"], tr["seed"] = "lstm", "mse", None, seed
            log(tr, {"model_key": "loro_lstm_pto", "heldout": held, "trainer": "R1 train_forecaster(pto)"})
            keep(f"loro|lstm_pto|{held}|{seed}|heldout", C.predict(tr, Xho_all))
            keep(f"loro|lstm_pto|{held}|{seed}|trainreg", C.predict(tr, Xtr_all))
            mm = main_models[("lstm_pto", seed)]
            keep(f"indist|lstm_pto|{held}|{seed}|heldout", C.predict(mm, Xho_all))
            for topo in topos:
                for lam in lambdas:
                    tr = C.train_model("lstm", "spo", Xtr_all[:n_fit], Ytr_all[:n_fit], energy[topo], lam, seed, epochs=epochs)
                    log(tr, {"model_key": "loro_lstm_spo", "heldout": held, "topology": topo, "trainer": "R5 train_model"})
                    keep(f"loro|lstm_spo_l{lam:g}|{held}|{topo}|{seed}|heldout", C.predict(tr, Xho_all))
                    keep(f"loro|lstm_spo_l{lam:g}|{held}|{topo}|{seed}|trainreg", C.predict(tr, Xtr_all))
                    mm = main_models[("lstm_spo", topo, seed, lam)]
                    keep(f"indist|lstm_spo_l{lam:g}|{held}|{topo}|{seed}|heldout", C.predict(mm, Xho_all))
            print(f"[R5 train] LORO held={held} seed {seed} done ({time.perf_counter() - t_start:.0f} s)", flush=True)

    # ---------------- checkpoints for R5-E / R5-D
    ck_info = {}
    for k, tr in ckpts.items():
        p = out / "checkpoints" / f"{k}_diamondsplit_seed{seeds[0]}_fp32.pt"
        torch.save({"arch": k.split("_")[0], "state_dict": tr["model"].state_dict(), "x_mean": tr["x_mean"],
                    "x_std": tr["x_std"], "y_scale": tr["y_scale"], "num_vms": C.NUM_VMS, "horizon": C.HORIZON,
                    "seq_len": C.SEQ_LEN, "hidden_dim": C.HIDDEN, "num_windows": C.NUM_WINDOWS, "seed": seeds[0],
                    "train_precision": "fp32", "note": "trained on TRAIN_FIT (R3 split) FP32 on H200, stored as float64"}, p)
        ck_info[k] = {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

    np.savez_compressed(out / "predictions.npz", **{k.replace("|", "__"): v for k, v in preds.items()})
    payload = {"stage": "R5_train", "smoke_test": a.smoke_test, "co2map_csv": a.co2map_csv,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "torch": torch.__version__,
               "config": {"seeds": seeds, "topologies": topos, "lambdas": lambdas, "epochs": epochs, "hidden": C.HIDDEN,
                          "lr": C.LR, "precision": "fp32 (allow_tf32=False)", "fy_sigma_rel": 0.05, "fy_samples": 16,
                          "loro_regions": regions, "split": {"train_fit": [0, n_fit - 1], "val_cal": [n_fit, split_idx - 1],
                                                             "eval": [split_idx, len(X_all) - 1]}},
               "ridge_alpha": ridge_alpha, "trainer_fidelity_max_abs_diff": fidelity, "checkpoints": ck_info,
               "n_trainings": len(meta), "train_meta": meta, "n_prediction_arrays": len(preds),
               "elapsed_s": round(time.perf_counter() - t_start, 1)}
    (out / "r5_train_meta.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("n_trainings", "n_prediction_arrays", "ridge_alpha",
                                              "trainer_fidelity_max_abs_diff", "elapsed_s")}), flush=True)
    return 0 if fidelity == 0.0 else 3


if __name__ == "__main__":
    sys.exit(main())
