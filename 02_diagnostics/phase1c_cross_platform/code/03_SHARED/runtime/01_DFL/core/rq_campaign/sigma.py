"""sigma_f by RULE_A through the frozen calibrator (03_SHARED/sigma_f/sigma_f_calibration.py).

g_theta = logits of the RMSE_PTO seed-42 selected checkpoint (D-06) on all stride-1
SIGMA_CALIBRATION windows (history and target inside the split); residual
e = logit(c / C_MAX) - g_theta, pooled scalar sigma_f = sqrt(mean e^2).  GPU inference.

usage: python -m rq_campaign.sigma <data_dir> <checkpoint.pt> <H> <out_dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from . import bindings as B
from . import realdata

SIGMA_DIR = Path(__file__).resolve().parents[4] / "sigma_f"


def canon(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main(argv):
    import torch
    from forecasting.model import CarbonLSTM
    data_dir, ckpt, H, out = argv[0], Path(argv[1]), int(argv[2]), Path(argv[3])
    if not torch.cuda.is_available():
        raise SystemExit("FAIL-CLOSED: CUDA not available")
    out.mkdir(parents=True, exist_ok=True)
    ts, ca = realdata.load_split(data_dir, "SIGMA_CALIBRATION")
    X, Y, starts = realdata.windows(ca, horizon=H)
    model = CarbonLSTM(3, B.LSTM["hidden_dim"], H, 3).cuda()
    model.load_state_dict(torch.load(ckpt, map_location="cuda"))
    model.eval()
    with torch.no_grad():
        g = torch.cat([model(torch.tensor(X[i:i + 1024] / B.C_MAX, dtype=torch.float32, device="cuda"))
                       for i in range(0, len(X), 1024)]).cpu().numpy().astype(np.float64)
    tsw = np.array([ts[s + B.HISTORY + h] for s in starts for h in range(H)])
    npz = out / "sigma_calibration_input.npz"
    np.savez(npz, truth_c=Y.reshape(-1, 3), g_theta=g.reshape(-1, 3), timestamps_utc=tsw)
    sys.path.insert(0, str(SIGMA_DIR))
    from sigma_f_calibration import calibrate
    cmax = {"numeric_value": B.C_MAX, "fixed_before_test_evaluation": True,
            "rule": "1.05 x TRAIN max (D-03)"}
    team = {"source_identity": {"final_data_gate_status": "PASS"},
            "chronology": {"strictly_chronological_nonoverlap_verified": True,
                           "model_selection_validation": {"start_utc": "2022-07-01T00:00:00Z", "end_utc": "2022-12-31T23:00:00Z"},
                           "sigma_calibration": {"start_utc": "2023-01-01T00:00:00Z", "end_utc": "2023-06-30T23:00:00Z"},
                           "test": {"start_utc": "2023-07-01T00:00:00Z", "end_utc": "2024-06-30T23:00:00Z"}},
            "c_max": cmax, "calibration_split_sha256": B.SPLITS["SIGMA_CALIBRATION"][1]}
    prov = {"c_max_binding_sha256": canon(cmax), "calibration_split_sha256": B.SPLITS["SIGMA_CALIBRATION"][1],
            "reference_checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            "uses_test": False, "uses_H1": False, "uses_H5": False}
    res = calibrate({"rule": "RULE_A"}, team, prov, str(npz), str(ckpt))
    res.update(H=H, binding_hash=B.binding_hash(), n_windows=int(len(X)))
    (out / "SIGMA_F_RESULT.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
