#!/usr/bin/env python3
"""R5-E (one process; run twice as independent processes A and B): precision spectrum of trained PtO checkpoints.

Checkpoints (from r5_train): LSTM-PtO, TCN-PtO, PatchTransformer-PtO, seed 42, trained FP32 on TRAIN_FIT.
Inputs: first --batch-size TRAIN windows standardised with each checkpoint's statistics (R2 P2-3 convention).
Modes: cpu_fp64_1t (reference), cpu_fp32_1t, cpu_fp64_mt, cpu_fp32_mt, cuda_fp32 (allow_tf32=False), cuda_tf32,
       cuda_bf16, cuda_fp16. *_1t: torch.set_num_threads(1) with OMP/MKL=1 at process start; *_mt: set_num_threads(16).
Per mode: warmup 3, --repeats timed forward passes (CUDA synchronised), SHA-256 of the raw output bytes per repeat
(consistency across repeats), p50/p95 latency. Accuracy vs the cpu_fp64_1t reference: max abs diff in gCO2/kWh
(output x y_scale), max ULP: FP64 modes in float64 ULP, all other modes in float32 ULP (outputs cast to float32 vs
reference rounded to float32). Raw outputs are stored for the flip audit and the A/B comparison.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r5_common as C  # noqa: E402
import p2_3_deterministic_forecast_audit as p23  # noqa: E402  (R1 compute_ulp_distance, unchanged)
import torch  # noqa: E402

MODES = [("cpu_fp64_1t", "cpu", torch.float64, 1, False), ("cpu_fp32_1t", "cpu", torch.float32, 1, False),
         ("cpu_fp64_mt", "cpu", torch.float64, 16, False), ("cpu_fp32_mt", "cpu", torch.float32, 16, False),
         ("cuda_fp32", "cuda", torch.float32, None, False), ("cuda_tf32", "cuda", torch.float32, None, True),
         ("cuda_bf16", "cuda", torch.bfloat16, None, False), ("cuda_fp16", "cuda", torch.float16, None, False)]


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = C.make_model(ck["arch"]).to(torch.float64)
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


def run_mode(model64, x64, name, dev, dt, threads, tf32, warmup, repeats):
    if threads is not None:
        torch.set_num_threads(threads)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
    import copy
    m = copy.deepcopy(model64).to(device=dev, dtype=dt).eval()
    x = torch.tensor(x64, dtype=dt, device=dev)
    lat, shas, out = [], [], None
    with torch.no_grad():
        for _ in range(warmup):
            m(x)
        for _ in range(repeats):
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            y = m(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1e3)
            o = y.detach().to("cpu")
            o = (o.to(torch.float32) if dt in (torch.bfloat16, torch.float16) else o).numpy()
            shas.append(hashlib.sha256(np.ascontiguousarray(o).tobytes()).hexdigest())
            out = o
    rec = {"mode": name, "device": dev, "dtype": str(dt).replace("torch.", ""), "allow_tf32": tf32,
           "torch_threads": torch.get_num_threads() if dev == "cpu" else None,
           "latency_p50_ms": float(np.percentile(lat, 50)), "latency_p95_ms": float(np.percentile(lat, 95)),
           "sha256": shas[-1], "sha256_consistent_across_repeats": len(set(shas)) == 1, "repeats": repeats}
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
    return out, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--process", required=True, choices=["A", "B"])
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X_all, _ = C.load_all(a.co2map_csv)
    results, arrays = {}, {}
    for ck_path in sorted(pathlib.Path(a.checkpoint_dir).glob("*_pto_*.pt")):
        model64, ck = load_model(ck_path)
        key = ck_path.name.split("_diamondsplit")[0]
        x64 = ((X_all[:a.batch_size] - ck["x_mean"]) / ck["x_std"]).astype(np.float64)
        outs, recs = {}, []
        for name, dev, dt, th, tf in MODES:
            if dev == "cuda" and not torch.cuda.is_available():
                continue
            try:
                o, r = run_mode(model64, x64, name, dev, dt, th, tf, a.warmup, a.repeats)
            except Exception as e:  # noqa: BLE001  (e.g. a dtype unsupported by a kernel) -> recorded, not hidden
                recs.append({"mode": name, "error": f"{type(e).__name__}: {e}"})
                continue
            outs[name] = o
            recs.append(r)
        ref = outs["cpu_fp64_1t"]
        ref32 = ref.astype(np.float32)
        ref_lat = recs[0]["latency_p50_ms"]
        for r in recs:
            if "error" in r:
                continue
            o = outs[r["mode"]]
            ulps = p23.compute_ulp_distance(o, ref) if o.dtype == np.float64 else p23.compute_ulp_distance(o.astype(np.float32), ref32)
            r["ulp_unit"] = "float64" if o.dtype == np.float64 else "float32"
            r["max_ulp_vs_ref"] = int(np.max(ulps))
            r["median_ulp_vs_ref"] = float(np.median(ulps))
            r["max_abs_diff_gco2_per_kwh"] = float(np.max(np.abs(o.astype(np.float64) - ref))) * float(ck["y_scale"])
            r["latency_ratio_vs_ref"] = r["latency_p50_ms"] / ref_lat
            arrays[f"{key}__{r['mode']}"] = (np.clip(o.astype(np.float64) * float(ck["y_scale"]), C.CLIP_LO, C.CLIP_HI))
        results[key] = {"checkpoint": ck_path.name, "y_scale": ck["y_scale"], "rows": recs}
        print(f"[R5-E {a.process}] {key}: " + ", ".join(f"{r['mode']}:{r.get('max_ulp_vs_ref', r.get('error'))}" for r in recs), flush=True)
    np.savez_compressed(out / f"r5e_forecasts_process_{a.process}.npz", **arrays)
    payload = {"experiment": "R5-E", "process": a.process, "pid": os.getpid(), "batch_size": a.batch_size,
               "repeats": a.repeats, "warmup": a.warmup, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "models": results}
    (out / f"r5e_precision_process_{a.process}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
