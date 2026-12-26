"""Bound scientific values for the RQ1/RQ2 campaign (owner-delegated, 2026-11-29).

Each constant cites its decision id in
00_CONTROL/OWNER_AUTHORIZATION_AND_DELEGATED_DECISIONS_2026-11-29.md.
Changing any value requires a new versioned record; `binding_hash()` is written
into every output so drift is detectable.
"""
from __future__ import annotations

import hashlib
import json

# D-03 (DR-03/OD-7): reference carbon scale, 1.05 x TRAIN maximum, fixed before TEST.
TRAIN_MAX_G_PER_KWH = 1011.1765643067838
C_MAX = 1.05 * TRAIN_MAX_G_PER_KWH            # 1061.7353925221230 gCO2/kWh

# D-01 (DR-01): history and horizon, hourly slots.
HISTORY = 24
HORIZON = 24
SLOT_HOURS = 1
REGION_ORDER = ("NW", "BY", "BB")              # region index 0, 1, 2 (binding manifest)

# D-02 (DR-02): bound split files and SHA256 (verified 2026-11-29 against REAL_DATA_BINDINGS.json).
SPLITS = {
    "TRAIN": ("TRAIN_NW_BY_BB_gCO2_per_kWh.csv",
              "b0676279d1fb7b2708185895cdcf4be320188138df4dba358956344092e4a1b3", 21888),
    "MODEL_SELECTION_VALIDATION": ("MODEL_SELECTION_VALIDATION_NW_BY_BB_gCO2_per_kWh.csv",
                                   "f6c9390f1e4072ae42911f3204b4596ce20ee622a96e626d4d85ca0a065bf11b", 4416),
    "SIGMA_CALIBRATION": ("SIGMA_CALIBRATION_NW_BY_BB_gCO2_per_kWh.csv",
                          "86da6dca82ce444b97a63efd10191b74e59273ec948e04ae9227d2a2f264001c", 4344),
    "TEST": ("TEST_NW_BY_BB_gCO2_per_kWh.csv",
             "a0842abbab475d641192219615c543048e150f45ce1555c8805d18d6021206dc", 8784),
}

# D-05 (DR-05): LSTM as implemented in the frozen package (forecasting/model.py:
# single nn.LSTM layer), joint 3-region, hidden 64, input c/C_MAX, output K x H logits,
# c_hat = C_MAX * sigmoid(logit). The 2-layer proposal is not promoted (owner-pack rule).
LSTM = {"input_dim": 3, "hidden_dim": 64, "num_layers": 1, "dropout": 0.0,
        "input_transform": "c / C_MAX", "output": "H x K logits, c_hat = C_MAX*sigmoid"}

# Owner-approved shared training values (prebinding, 2026-10-03; unchanged).
TRAIN = {"optimizer": "Adam", "learning_rate": 1e-3, "weight_decay": 0.0, "global_batch": 32,
         "epochs": 30, "early_stopping": False, "S": 1,
         "checkpoint_selection": "validation-only once/epoch; method-consistent; earliest exact tie"}

# D-04 (DR-04): forecast carbon budget = U1 = C_MAX * U2 (structural bound, as the frozen
# scenario suite); D-19: deadline = min(H, critical path + SLACK).  D-20: workflow
# instances fixed per family with suite seed 42 (scenario identity, not a replication seed).
SLACK_SLOTS = 12
WORKFLOW_SEED = 42
WORKFLOWS = ("chain", "fork_join", "diamond", "wide", "mixed")

# D-06 (DR-06/OD-10): sigma_f by RULE_A on SIGMA_CALIBRATION with the RMSE_PTO seed-42
# selected checkpoint as reference g_theta.
SIGMA_F_REFERENCE = {"method_id": "RMSE_PTO_IDENTICAL_DOWNSTREAM", "seed": 42}

# D-17 (DR-17/DR-12): sigma_R = pooled TRAIN RMSE of seasonal-naive(24) persistence
# (for H = 24 the seasonal-naive forecast equals the history window); scalar, as F14 code.
SIGMA_R_RULE = "pooled TRAIN RMSE of seasonal-naive(24) over all stride-1 windows"


def binding_dict() -> dict:
    return {"C_MAX": C_MAX, "TRAIN_MAX": TRAIN_MAX_G_PER_KWH, "HISTORY": HISTORY, "HORIZON": HORIZON,
            "REGION_ORDER": list(REGION_ORDER), "SPLITS": {k: list(v) for k, v in SPLITS.items()},
            "LSTM": LSTM, "TRAIN": TRAIN, "SLACK_SLOTS": SLACK_SLOTS, "WORKFLOW_SEED": WORKFLOW_SEED,
            "WORKFLOWS": list(WORKFLOWS), "SIGMA_F_REFERENCE": SIGMA_F_REFERENCE,
            "SIGMA_R_RULE": SIGMA_R_RULE}


def binding_hash() -> str:
    return hashlib.sha256(json.dumps(binding_dict(), sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()
