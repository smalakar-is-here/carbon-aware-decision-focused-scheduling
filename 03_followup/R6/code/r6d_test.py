#!/usr/bin/env python3
"""R6-D: one-shot locked vNext confirmation on the sealed TEST split (strictly demarcated).

Order of operations (each step logged):
  1. verify the freeze file hash (R6_D_FROZEN_RECIPES.sha256) and that this script's own hash equals the frozen one;
  2. retrain every frozen recipe on TRAIN_FIT (TRAIN windows 0..49; GPU FP32, allow_tf32=False) and verify that the
     TRAIN-window predictions are bit-identical to the stored R5 / R6-B predictions (recipe fidelity; reported per family);
  3. conformal margins from TRAIN VAL_CAL residuals (windows 50..66), alpha = 0.05;
  4. write the STARTED marker, then open the TEST CSV ONCE (R1 loader, 96 windows) and score the 12 binding cells
     (+ the 24-cell phase diagram for pto / pto_conf0.05 / ridge_conf0.05) with CA-HEFT(0.5), rel_tol_1e-09, strict J_ceil;
  5. statistics: pooled seed x window pairs (n = 480 per cell) and seed-averaged independent windows (n = 96 per cell),
     two-sided Wilcoxon, Holm across the cells of each family.
TEST truth and TEST forecasts are kept in memory only; only scored rows and statistics are written.
Smoke mode uses the TRAIN CSV as a stand-in for TEST and never opens the TEST path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import statistics
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r6_common as R  # noqa: E402
import r6a_score as A  # noqa: E402

C = R.C
TEST_CSV = "/home/user/CARBONLGMH/data_test/TEST_NW_BY_BB_gCO2_per_kWh.csv"


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True, help="TRAIN split")
    ap.add_argument("--r5-results-dir", required=True)
    ap.add_argument("--r6b-dir", required=True)
    ap.add_argument("--freeze-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--workers", type=int, default=R.default_workers())
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    log = []

    def note(msg):
        print(f"[R6-D] {msg}", flush=True)
        log.append({"t_s": round(time.perf_counter() - t0, 2), "msg": msg})

    # ---- 1. freeze verification
    fd = pathlib.Path(a.freeze_dir)
    frozen_hash = (fd / "R6_D_FROZEN_RECIPES.sha256").read_text().split()[0]
    if sha(fd / "R6_D_FROZEN_RECIPES.json") != frozen_hash:
        raise SystemExit("freeze file changed after it was hashed")
    frozen = json.loads((fd / "R6_D_FROZEN_RECIPES.json").read_text())
    for p in sorted(HERE.glob("*.py")):
        if frozen["code_sha256"].get(p.name) != sha(p):
            raise SystemExit(f"code changed after the freeze: {p.name}")
    note(f"freeze verified: sha256 {frozen_hash}; {len(frozen['code_sha256'])} code files unchanged")
    if not a.smoke_test and C.guard_csv(a.co2map_csv) is None:
        raise SystemExit("bad TRAIN path")

    seeds, topos, epochs = C.SEEDS, C.TOPOLOGIES, C.EPOCHS
    gam_a, gam_c = R.GAMMAS_A, R.GAMMAS_C
    if a.smoke_test:
        seeds, topos, epochs, gam_a, gam_c = [42], ["diamond"], 2, [0.10], [0.10, 0.40]
    S = len(seeds)
    X_all, Y_all = C.load_all(a.co2map_csv)
    n_fit, split_idx = C.split_indices(len(X_all))
    X_fit, Y_fit = X_all[:n_fit], Y_all[:n_fit]
    VAL = slice(n_fit, split_idx)
    Y_val = Y_all[VAL]
    energy = {t: C.p2b.instance_energy_matrix(C.base_instance(t)) for t in topos}
    r5npz = np.load(pathlib.Path(a.r5_results_dir) / "r5_train" / "predictions.npz")
    r6bnpz = np.load(pathlib.Path(a.r6b_dir) / "r6b_predictions.npz")

    # ---- 2. retrain frozen recipes on TRAIN_FIT and check TRAIN-window parity with the stored predictions
    models, parity = {}, {}

    def keep(name, tr, ref_key, src):
        models[name] = tr
        if a.smoke_test:
            return
        ref = (r5npz if src == "r5" else r6bnpz)[ref_key]
        d = float(np.max(np.abs(C.predict(tr, X_all) - ref)))
        fam = name.split("|")[0]
        parity.setdefault(fam, []).append(d)

    for s in seeds:
        tr = R.cuda_retry(C.p2b.train_forecaster, mode="pto", X_train=X_fit, Y_train=Y_fit, energy_mat=energy[topos[0]],
                          hidden_dim=C.HIDDEN, epochs=epochs, lr=C.LR, seed=s, device_str="cuda", precision="fp32")
        keep(f"pto|{s}", tr, f"main__lstm_pto__{s}", "r5")
        tr = R.cuda_retry(C.train_model, "patchtf", "mse", X_fit, Y_fit, None, 0.0, s, epochs=epochs)
        keep(f"patchtf_pto|{s}", tr, f"main__patchtf_pto__{s}", "r5")
        for t in topos:
            tr = R.cuda_retry(C.p2b.train_forecaster, mode="surrogate_dfl", X_train=X_fit, Y_train=Y_fit, energy_mat=energy[t],
                              hidden_dim=C.HIDDEN, epochs=epochs, lr=C.LR, seed=s, device_str="cuda", precision="fp32")
            keep(f"r3raw|{t}|{s}", tr, f"main__r3raw__{t}__{s}", "r5")
            tr = R.cuda_retry(C.train_model, "lstm", "spo", X_fit, Y_fit, energy[t], 1.0, s, epochs=epochs)
            keep(f"spo_l1|{t}|{s}", tr, f"main__lstm_spo_l1__{t}__{s}", "r5")
            tr = R.cuda_retry(C.train_model, "lstm", "fy", X_fit, Y_fit, energy[t], 0.0, s, epochs=epochs)
            keep(f"lstm_fy_l0|{t}|{s}", tr, f"main__lstm_fy_l0__{t}__{s}", "r5")
            tr = R.cuda_retry(R.train_model_n, lambda: C.make_model("patchtf"), "spo", X_fit, Y_fit, energy[t], 1.0, s, epochs=epochs)
            keep(f"patchtf_spo_l1|{t}|{s}", tr, f"patchtf_spo_l1__{t}__{s}", "r6b")
        note(f"seed {s} recipes retrained")
    parity_summary = {k: {"n_models": len(v), "max_abs_diff": max(v), "n_bit_identical": sum(x == 0.0 for x in v)} for k, v in parity.items()}
    note(f"TRAIN-window parity vs stored predictions: {json.dumps(parity_summary)}")

    # ---- 3. predictions on TRAIN VAL_CAL for conformal margins (computed before TEST is opened)
    def val_pred(name):
        return C.predict(models[name], X_all[VAL])
    q = {}
    for s in seeds:
        q[f"pto|{s}"] = C.conformal_q(val_pred(f"pto|{s}"), Y_val, 0.05)
        q[f"patchtf_pto|{s}"] = C.conformal_q(val_pred(f"patchtf_pto|{s}"), Y_val, 0.05)
        for t in topos:
            q[f"spo_l1|{t}|{s}"] = C.conformal_q(val_pred(f"spo_l1|{t}|{s}"), Y_val, 0.05)
    X_val, Y_valw = X_all[VAL], Y_all[VAL]
    (ridge_val,), ridge_alpha = C.ridge_fit_predict(X_fit, Y_fit, X_val, Y_valw, [X_val])
    q["ridge"] = C.conformal_q(ridge_val, Y_val, 0.05)
    note(f"conformal margins fitted on TRAIN VAL_CAL; ridge alpha = {ridge_alpha} (frozen R5 value {frozen['recipes']['ridge']['alpha_R5']})")

    # ---- 4. ONE-SHOT TEST access
    marker = out / "R6_D_TEST_STARTED.marker"
    if marker.exists() and not a.smoke_test:
        raise SystemExit("R6-D already started once; refusing a second TEST run")
    test_path = a.co2map_csv if a.smoke_test else TEST_CSV
    marker.write_text(json.dumps({"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "freeze_sha256": frozen_hash,
                                  "test_path": test_path, "smoke": a.smoke_test}), encoding="utf-8")
    import csv as _csv
    with open(test_path, newline="", encoding="utf-8") as fh:
        header = next(_csv.reader(fh))
    if header != ["timestamp_utc", "NW", "BY", "BB"]:
        raise SystemExit(f"unexpected TEST schema {header}")
    X_te, Y_te = C.p2b.load_co2map_traces(pathlib.Path(test_path), C.NUM_VMS, C.HORIZON, C.NUM_WINDOWS, C.SEQ_LEN, np.random.default_rng(2026))
    nt = len(X_te) if not a.smoke_test else 3
    X_te, Y_te = X_te[:nt], Y_te[:nt]
    note(f"TEST loaded once: {nt} windows, schema {header}")
    (ridge_te,), _ = C.ridge_fit_predict(X_fit, Y_fit, X_val, Y_valw, [X_te])
    preds = {}
    for t in topos:
        d = {"persistence": np.repeat(C.persistence(X_te)[None], S, axis=0),
             "pto": np.stack([C.predict(models[f"pto|{s}"], X_te) for s in seeds]),
             "r3raw": np.stack([C.predict(models[f"r3raw|{t}|{s}"], X_te) for s in seeds]),
             "spo_l1": np.stack([C.predict(models[f"spo_l1|{t}|{s}"], X_te) for s in seeds]),
             "lstm_fy_l0": np.stack([C.predict(models[f"lstm_fy_l0|{t}|{s}"], X_te) for s in seeds]),
             "ridge": np.repeat(ridge_te[None], S, axis=0),
             "patchtf_pto": np.stack([C.predict(models[f"patchtf_pto|{s}"], X_te) for s in seeds]),
             "patchtf_spo_l1": np.stack([C.predict(models[f"patchtf_spo_l1|{t}|{s}"], X_te) for s in seeds])}
        d["pto_conf0.05"] = np.stack([C.apply_margin(d["pto"][i], q[f"pto|{s}"]) for i, s in enumerate(seeds)])
        d["spo_l1_conf0.05"] = np.stack([C.apply_margin(d["spo_l1"][i], q[f"spo_l1|{t}|{s}"]) for i, s in enumerate(seeds)])
        d["ridge_conf0.05"] = np.stack([C.apply_margin(d["ridge"][i], q["ridge"]) for i in range(S)])
        d["patchtf_conf0.05"] = np.stack([C.apply_margin(d["patchtf_pto"][i], q[f"patchtf_pto|{s}"]) for i, s in enumerate(seeds)])
        preds[t] = d
    arms = ["pto", "persistence", "pto_conf0.05", "r3raw", "spo_l1", "spo_l1_conf0.05", "lstm_fy_l0", "ridge", "ridge_conf0.05",
            "patchtf_pto", "patchtf_conf0.05", "patchtf_spo_l1"]
    assert sorted(arms) == sorted(frozen["arms"]), "arm list differs from the frozen list"
    arms_phase = ["pto", "pto_conf0.05", "ridge_conf0.05"]
    afg = {("test", g): (arms if g in gam_a else arms_phase) for g in sorted(set(gam_a) | set(gam_c))}
    R.set_globals(preds={"test": preds}, truth={"test": Y_te}, bases={t: C.base_instance(t) for t in topos}, arms_for_gamma=afg)
    rows = R.run_pool(R.score_job, [("test", t, g, i) for t in topos for g in sorted(set(gam_a) | set(gam_c)) for i in range(nt)], a.workers)
    rules = sorted({r["tie_rule"] for r in rows})
    note(f"TEST scored once: {len(rows)} rows, tie rules {rules}")
    if rules != ["lex_pairwise"]:
        raise SystemExit(f"tie rule not active: {rules}")
    res = {"binding": R.experiment(rows, "test", topos, gam_a, arms, "pto", S, nt),
           "phase": R.experiment(rows, "test", topos, gam_c, arms_phase, "pto", S, nt)}
    for base, cf in (("ridge", "ridge_conf0.05"), ("patchtf_pto", "patchtf_conf0.05"), ("spo_l1", "spo_l1_conf0.05")):
        res[f"{cf}_vs_{base}"] = R.experiment(rows, "test", topos, gam_a, [base, cf], base, S, nt)
    fm = {arm: {"bias": float(np.mean([C.forecast_metrics(preds[t][arm][s], Y_te)["bias"] for t in topos for s in range(S)])),
                "rmse": float(np.mean([C.forecast_metrics(preds[t][arm][s], Y_te)["rmse"] for t in topos for s in range(S)]))} for arm in arms}
    em = {arm: statistics.mean(r["realised_carbon_gco2e"] for r in rows if r["arm"] == arm and r["gamma"] == (0.10 if 0.10 in gam_a else gam_a[0]))
          for arm in arms}
    payload = {"experiment": "R6-D one-shot locked TEST confirmation", "smoke_test": a.smoke_test, "freeze_sha256": frozen_hash,
               "test_csv": test_path, "n_test_windows": nt, "seeds": seeds, "topologies": topos, "gammas_binding": gam_a,
               "gammas_phase": gam_c, "train_parity": parity_summary, "ridge_alpha": ridge_alpha, "results": res,
               "forecast_metrics_test": fm, "realised_carbon_g_per_workflow_g0.10": em, "log": log,
               "elapsed_s": round(time.perf_counter() - t0, 1)}
    (out / "r6d_test_results.json").write_text(json.dumps(payload, indent=1, default=list), encoding="utf-8")
    A.write_rows(out / "r6d_test_rows.csv.gz", rows)
    note("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
