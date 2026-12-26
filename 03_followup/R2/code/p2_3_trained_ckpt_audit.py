#!/usr/bin/env python3
"""R2 Gate P2-3 on a TRAINED PtO LSTM checkpoint (Tier-2 vNext).

Loads the PtO checkpoint saved by p2_2b_r2_nonrewarded.py (trained on TRAIN-split windows) and
benchmarks the identical 4 modes as R1 (cpu_fp64_1t reference, cpu_fp32_1t, cuda_fp32 with
allow_tf32=False, cuda_tf32), using the R1 functions _benchmark_torch_mode, compute_ulp_distance and
generate_latex_rows UNCHANGED. Inputs: the first --batch-size TRAIN windows, standardised with the
checkpoint's own training statistics. Outputs are in standardised units (model output before the
y_scale multiplication), so ULP distances refer to the network itself.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "r1_modules"))
import p2_3_deterministic_forecast_audit as p23  # noqa: E402
import p2_2b_surrogate_dfl_h200 as p2b  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    w64 = {"w_ih": sd["lstm.weight_ih_l0"], "w_hh": sd["lstm.weight_hh_l0"], "b_ih": sd["lstm.bias_ih_l0"],
           "b_hh": sd["lstm.bias_hh_l0"], "w_out": sd["head.weight"], "b_out": sd["head.bias"]}
    w64 = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in w64.items()}
    fp32_exact = all(np.array_equal(v, v.astype(np.float32).astype(np.float64)) for v in w64.values())

    X_all, _ = p2b.load_co2map_traces(pathlib.Path(a.co2map_csv), ck["num_vms"], ck["horizon"], ck["num_windows"],
                                      ck["seq_len"], np.random.default_rng(2026))
    n = min(a.batch_size, len(X_all))
    x64 = ((X_all[:n] - ck["x_mean"]) / ck["x_std"]).astype(np.float64)

    outputs, records = {}, []
    modes = [("cpu_fp64_1t", "cpu", torch.float64, False), ("cpu_fp32_1t", "cpu", torch.float32, False)]
    if torch.cuda.is_available():
        modes += [("cuda_fp32", "cuda", torch.float32, False), ("cuda_tf32", "cuda", torch.float32, True)]
    for name, dev, dt, tf32 in modes:
        o, r = p23._benchmark_torch_mode(name, dev, dt, tf32, x64, w64, a.warmup, a.repeats)
        outputs[name] = o
        records.append(r)

    ref = outputs["cpu_fp64_1t"]
    ref32 = ref.astype(np.float32)
    ref_lat = max(1e-6, float(records[0]["latency_median_ms"]))
    for rec in records:
        o = outputs[rec["mode"]]
        ulps = p23.compute_ulp_distance(o, ref) if o.dtype == np.float64 else p23.compute_ulp_distance(o, ref32)
        rec["max_ulp_vs_fp64_ref"] = int(np.max(ulps))
        rec["median_ulp_vs_fp64_ref"] = float(np.median(ulps))
        rec["p95_ulp_vs_fp64_ref"] = float(np.percentile(ulps, 95))
        rec["max_abs_err_vs_fp64_ref"] = float(np.max(np.abs(o.astype(np.float64) - ref)))
        rec["max_abs_err_gco2_per_kwh"] = rec["max_abs_err_vs_fp64_ref"] * float(ck["y_scale"])
        rec["latency_ratio_vs_ref"] = round(float(rec["latency_median_ms"]) / ref_lat, 3)
    payload = {
        "gate": "P2-3", "run": "R2_trained_checkpoint",
        "passed": all(r["sha256_consistent_across_repeats"] for r in records) and records[0]["max_ulp_vs_fp64_ref"] == 0,
        "checkpoint": {"file": pathlib.Path(a.checkpoint).name, "topology": ck["topology"], "seed": ck["seed"],
                       "train_precision": ck["train_precision"], "device_used": ck["device_used"],
                       "weights_exactly_fp32_representable": fp32_exact, "y_scale": ck["y_scale"]},
        "workload": {"batch_size": n, "seq_len": ck["seq_len"], "input_dim": ck["num_vms"], "hidden_dim": ck["hidden_dim"],
                     "output_dim": int(w64["w_out"].shape[0]), "repeats": a.repeats, "warmup": a.warmup,
                     "inputs": "first TRAIN windows, standardised with checkpoint statistics"},
        "host": {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__},
        "rows": records, "latex_table_rows": p23.generate_latex_rows(records),
    }
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "p2_3_trained_ckpt_audit_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "latex_table_rows"}, indent=2))
    print(payload["latex_table_rows"])
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
