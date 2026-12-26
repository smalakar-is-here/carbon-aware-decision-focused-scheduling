#!/usr/bin/env python3
"""R6-D step 0: freeze every recipe evaluated on the sealed TEST split BEFORE the TEST split is opened.

Everything frozen here was selected on TRAIN / VAL_CAL only (R5 selection file; R5/R6 trainers). The freeze file and
the SHA-256 of every code file that will touch TEST are written and hashed; r6d_test.py refuses to run unless the
freeze file still has exactly this hash. No TEST path is opened by this script.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r5-results-dir", required=True)
    ap.add_argument("--r6b-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    r5 = pathlib.Path(a.r5_results_dir)
    sel = json.loads((r5 / "r5_score" / "r5_selection.json").read_text())
    tmeta = json.loads((r5 / "r5_train" / "r5_train_meta.json").read_text())
    import r5_common as C
    recipes = {
        "persistence": {"model": "last observed hour repeated over the 24-h horizon", "clip": [C.CLIP_LO, C.CLIP_HI]},
        "pto": {"trainer": "R1 p2b.train_forecaster(mode='pto')", "arch": "R1 CarbonLSTMForecaster", "seeds": C.SEEDS},
        "pto_conf0.05": {"base": "pto", "conformal": "one-sided per-VM split-conformal q_{0.95} of VAL_CAL residuals (TRAIN windows 50..66)"},
        "r3raw": {"trainer": "R1 p2b.train_forecaster(mode='surrogate_dfl') (SPO+, lambda = 0.15)", "per": "topology x seed"},
        "spo_l1": {"trainer": "R5 train_model('lstm','spo', lam=1.0)", "per": "topology x seed", "lambda_star_from": "R5 VAL_CAL selection"},
        "spo_l1_conf0.05": {"base": "spo_l1", "conformal": "VAL_CAL, alpha 0.05"},
        "lstm_fy_l0": {"trainer": "R5 train_model('lstm','fy', lam=0.0, sigma=0.05*y_scale, M=16)", "per": "topology x seed"},
        "ridge": {"trainer": "R5 ridge_fit_predict, alpha chosen by VAL_CAL MSE over {0.01,...,1000}", "alpha_R5": tmeta["ridge_alpha"]},
        "ridge_conf0.05": {"base": "ridge", "conformal": "VAL_CAL, alpha 0.05"},
        "patchtf_pto": {"trainer": "R5 train_model('patchtf','mse')", "seeds": C.SEEDS},
        "patchtf_conf0.05": {"base": "patchtf_pto", "conformal": "VAL_CAL, alpha 0.05"},
        "patchtf_spo_l1": {"trainer": "R6 train_model_n(PatchTransformer,'spo', lam=1.0)", "per": "topology x seed"},
    }
    frozen = {
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "purpose": "Tier-2 vNext one-shot locked confirmation on the sealed TEST split (R6-D). Not v4.1-FRZ RQ1/RQ2.",
        "arms": list(recipes), "recipes": recipes,
        "common": {"epochs": C.EPOCHS, "hidden": C.HIDDEN, "lr": C.LR, "seeds": C.SEEDS, "precision": "GPU FP32, allow_tf32=False",
                   "inference": "CPU FP64 single thread", "split_on_TRAIN": {"train_fit": [0, 49], "val_cal": [50, 66]},
                   "test_windows": "all windows of the R1 loader on the TEST CSV (num_windows=96, seq 24, horizon 24, 6 VMs, rng 2026)",
                   "instances": "generate_synthetic_dag(topology, 30 tasks, 6 VMs, seed 700+index), 4 topologies",
                   "budget": "L + gamma (U - L) from the TRUE TEST instance", "decision_rule": "CA-HEFT(0.5)",
                   "tie_rule": "rel_tol_1e-09 (R4 lex_pairwise)", "scoring": "strict non-rewarded J_ceil (R2 score_strict)",
                   "binding_cells": {"topologies": C.TOPOLOGIES, "gammas": [0.05, 0.10, 0.15]},
                   "phase_cells": {"gammas": [0.02, 0.05, 0.10, 0.15, 0.25, 0.40], "arms": ["pto", "pto_conf0.05", "ridge_conf0.05"]},
                   "reference_arm": "pto",
                   "tests": "two-sided paired Wilcoxon signed-rank + Holm at 0.05: (i) pooled seed x window pairs per cell, (ii) seed-averaged independent windows per cell"},
        "selection_evidence": {"r5_selection.json_sha256": sha(r5 / "r5_score" / "r5_selection.json"), "lambda_star": sel["lambda_star"],
                               "alpha_star_pto": sel["alpha_star_pto"], "r5_train_meta_sha256": sha(r5 / "r5_train" / "r5_train_meta.json"),
                               "r5_predictions_sha256": sha(r5 / "r5_train" / "predictions.npz"),
                               "r6b_predictions_sha256": sha(pathlib.Path(a.r6b_dir) / "r6b_predictions.npz")},
        "code_sha256": {p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
        "rules": ["zero tuning on TEST", "zero peeking: no TEST value is read before this file is hashed",
                  "one run only: r6d_test.py writes a STARTED marker before opening TEST and refuses if it exists",
                  "TEST truth and TEST forecasts are never written to disk; only scored rows and statistics"],
    }
    f = out / "R6_D_FROZEN_RECIPES.json"
    f.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    h = sha(f)
    (out / "R6_D_FROZEN_RECIPES.sha256").write_text(f"{h}  R6_D_FROZEN_RECIPES.json\n", encoding="utf-8")
    print(f"[R6-D freeze] {f} sha256 {h}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
