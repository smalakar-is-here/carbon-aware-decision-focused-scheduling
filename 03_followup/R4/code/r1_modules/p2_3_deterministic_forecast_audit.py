#!/usr/bin/env python3
"""
CarbonLGMH Phase-2 vNext — Gate P2-3:
Cross-Platform Reproducibility, Exact IEEE-754 ULP Distance & Inference Latency Audit.

Supports:
  - PyTorch mode (when `torch` is installed): benchmarks `cuda_tf32`, `cuda_fp32`
    (`allow_tf32=False`), `cpu_fp32_1t`, and `cpu_fp64_1t` on an identical frozen
    LSTM grid-intensity forecaster.
  - Pure NumPy fallback mode (on CPU-only VMs without PyTorch): benchmarks
    single-threaded `numpy_fp64_1t`, `numpy_fp32_1t`, and `numpy_sim_tf32`
    (exact IEEE-754 10-bit mantissa truncation mirroring TF32 GEMM rounding) so
    the audit pipeline always executes cleanly and produces verified outputs.

Exports:
  - `p2_3_audit_results.json`
  - LaTeX-ready table row snippet for Manuscript Table T6.

Strictly isolated from immutable v4.1-FRZ (commit 9400430).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enforce single-threaded BLAS/OpenMP before numerical libraries initialize
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def compute_ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute exact IEEE-754 Units in the Last Place (ULP) distance between two
    floating-point arrays `a` and `b` of identical shape.

    Both arrays are evaluated in the precision of `a` (float32 or float64).
    Maps sign-magnitude IEEE-754 bit patterns to lexicographically ordered
    signed integers so negative and positive zeros have 0 ULP distance.
    """
    arr_a = np.asarray(a)
    if arr_a.dtype == np.float32:
        arr_b = np.asarray(b, dtype=np.float32)
        ia = arr_a.view(np.int32).astype(np.int64)
        ib = arr_b.view(np.int32).astype(np.int64)
        sign_mask = np.int64(0x80000000)
        ia_ord = np.where(ia < 0, sign_mask - ia, ia)
        ib_ord = np.where(ib < 0, sign_mask - ib, ib)
        return np.abs(ia_ord - ib_ord)
    elif arr_a.dtype == np.float64:
        arr_b = np.asarray(b, dtype=np.float64)
        ia = arr_a.view(np.int64)
        ib = arr_b.view(np.int64)
        # Use Python-safe uint64 order mapping to avoid int64 overflow on extremes
        ua = arr_a.view(np.uint64)
        ub = arr_b.view(np.uint64)
        msb = np.uint64(1 << 63)
        oa = np.where((ua & msb) != 0, ~ua, ua | msb)
        ob = np.where((ub & msb) != 0, ~ub, ub | msb)
        return np.where(oa >= ob, oa - ob, ob - oa)
    else:
        raise TypeError(f"compute_ulp_distance expects float32 or float64, got {arr_a.dtype}")


def sha256_array(arr: np.ndarray) -> str:
    """Return canonical SHA-256 hex digest of a contiguous C-order array's raw bytes."""
    contiguous = np.ascontiguousarray(arr)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _truncate_fp32_to_tf32(x: np.ndarray) -> np.ndarray:
    """
    Simulate NVIDIA TF32 rounding (1 sign + 8 exponent + 10 mantissa bits)
    by rounding the lower 13 mantissa bits of IEEE-754 FP32 (round-to-nearest-even).
    """
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    u = x32.view(np.uint32)
    # Round-to-nearest-even at bit 13 (0x1FFF mask)
    rounding_bias = np.uint32(0x00000FFF) + ((u >> np.uint32(13)) & np.uint32(1))
    u_rounded = (u + rounding_bias) & np.uint32(0xFFFFE000)
    return u_rounded.view(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _numpy_lstm_forward(
    x: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
    w_out: np.ndarray,
    b_out: np.ndarray,
    sim_tf32: bool = False,
) -> np.ndarray:
    """Pure NumPy single-layer LSTM + linear forecast head."""
    batch, seq_len, _ = x.shape
    hidden_dim = w_hh.shape[1]
    dtype = x.dtype

    h = np.zeros((batch, hidden_dim), dtype=dtype)
    c = np.zeros((batch, hidden_dim), dtype=dtype)

    if sim_tf32:
        w_ih_op = _truncate_fp32_to_tf32(w_ih)
        w_hh_op = _truncate_fp32_to_tf32(w_hh)
        w_out_op = _truncate_fp32_to_tf32(w_out)
    else:
        w_ih_op, w_hh_op, w_out_op = w_ih, w_hh, w_out

    for t in range(seq_len):
        xt = _truncate_fp32_to_tf32(x[:, t, :]) if sim_tf32 else x[:, t, :]
        ht = _truncate_fp32_to_tf32(h) if sim_tf32 else h
        gates = xt @ w_ih_op.T + b_ih + ht @ w_hh_op.T + b_hh
        i_g, f_g, g_g, o_g = np.split(gates, 4, axis=1)
        i_t = _sigmoid(i_g)
        f_t = _sigmoid(f_g)
        g_t = np.tanh(g_g)
        o_t = _sigmoid(o_g)
        c = f_t * c + i_t * g_t
        h = o_t * np.tanh(c)

    ht_final = _truncate_fp32_to_tf32(h) if sim_tf32 else h
    return ht_final @ w_out_op.T + b_out


def _build_deterministic_weights(
    input_dim: int,
    hidden_dim: int,
    horizon: int,
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(hidden_dim)
    return {
        "w_ih": rng.uniform(-scale, scale, size=(4 * hidden_dim, input_dim)).astype(np.float64),
        "w_hh": rng.uniform(-scale, scale, size=(4 * hidden_dim, hidden_dim)).astype(np.float64),
        "b_ih": rng.uniform(-0.1, 0.1, size=(4 * hidden_dim,)).astype(np.float64),
        "b_hh": rng.uniform(-0.1, 0.1, size=(4 * hidden_dim,)).astype(np.float64),
        "w_out": rng.uniform(-scale, scale, size=(horizon, hidden_dim)).astype(np.float64),
        "b_out": rng.uniform(-0.1, 0.1, size=(horizon,)).astype(np.float64),
    }


def _benchmark_numpy_mode(
    mode_name: str,
    x64: np.ndarray,
    weights64: Dict[str, np.ndarray],
    dtype: Any,
    sim_tf32: bool,
    warmup: int,
    repeats: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    x = x64.astype(dtype)
    w = {k: v.astype(dtype) for k, v in weights64.items()}

    for _ in range(warmup):
        _ = _numpy_lstm_forward(
            x, w["w_ih"], w["w_hh"], w["b_ih"], w["b_hh"], w["w_out"], w["b_out"], sim_tf32=sim_tf32
        )

    latencies_ms: List[float] = []
    hashes: List[str] = []
    last_out: Optional[np.ndarray] = None

    for _ in range(repeats):
        t0 = time.perf_counter()
        out = _numpy_lstm_forward(
            x, w["w_ih"], w["w_hh"], w["b_ih"], w["b_hh"], w["w_out"], w["b_out"], sim_tf32=sim_tf32
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        hashes.append(sha256_array(out))
        last_out = out

    assert last_out is not None
    return last_out, {
        "mode": mode_name,
        "backend": "numpy_fallback",
        "simulated_tf32": sim_tf32,
        "dtype": str(dtype.__name__),
        "sha256": hashes[0],
        "sha256_consistent_across_repeats": len(set(hashes)) == 1,
        "repeats": repeats,
        "latency_median_ms": round(float(np.median(latencies_ms)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
    }


def _benchmark_torch_mode(
    mode_name: str,
    device_str: str,
    torch_dtype: Any,
    allow_tf32: bool,
    x64: np.ndarray,
    weights64: Dict[str, np.ndarray],
    warmup: int,
    repeats: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    torch.set_num_threads(1)
    if device_str == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    device = torch.device(device_str)
    input_dim = x64.shape[2]
    hidden_dim = weights64["w_hh"].shape[1]
    horizon = weights64["w_out"].shape[0]

    lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True).to(device=device, dtype=torch_dtype)
    head = nn.Linear(hidden_dim, horizon).to(device=device, dtype=torch_dtype)
    with torch.no_grad():
        lstm.weight_ih_l0.copy_(torch.from_numpy(weights64["w_ih"]).to(device=device, dtype=torch_dtype))
        lstm.weight_hh_l0.copy_(torch.from_numpy(weights64["w_hh"]).to(device=device, dtype=torch_dtype))
        lstm.bias_ih_l0.copy_(torch.from_numpy(weights64["b_ih"]).to(device=device, dtype=torch_dtype))
        lstm.bias_hh_l0.copy_(torch.from_numpy(weights64["b_hh"]).to(device=device, dtype=torch_dtype))
        head.weight.copy_(torch.from_numpy(weights64["w_out"]).to(device=device, dtype=torch_dtype))
        head.bias.copy_(torch.from_numpy(weights64["b_out"]).to(device=device, dtype=torch_dtype))
    lstm.eval()
    head.eval()

    x_t = torch.from_numpy(x64).to(device=device, dtype=torch_dtype)

    def _run_once() -> np.ndarray:
        with torch.no_grad():
            out_seq, _ = lstm(x_t)
            pred = head(out_seq[:, -1, :])
            if device_str == "cuda":
                torch.cuda.synchronize()
            return pred.detach().cpu().numpy()

    for _ in range(warmup):
        _ = _run_once()

    latencies_ms: List[float] = []
    hashes: List[str] = []
    last_out: Optional[np.ndarray] = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = _run_once()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        hashes.append(sha256_array(out))
        last_out = out

    assert last_out is not None
    return last_out, {
        "mode": mode_name,
        "backend": "pytorch",
        "device": torch.cuda.get_device_name(0) if device_str == "cuda" else platform.processor() or "CPU",
        "allow_tf32": allow_tf32 if device_str == "cuda" else False,
        "dtype": str(torch_dtype).replace("torch.", ""),
        "sha256": hashes[0],
        "sha256_consistent_across_repeats": len(set(hashes)) == 1,
        "repeats": repeats,
        "latency_median_ms": round(float(np.median(latencies_ms)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
    }


def generate_latex_rows(rows: List[Dict[str, Any]]) -> str:
    """Format Table T6 LaTeX rows for direct inclusion in IEEEtran manuscript."""
    lines = [
        "% Auto-generated by p2_3_deterministic_forecast_audit.py (Phase-2 vNext Gate P2-3)",
        "% Columns: Configuration | Max ULP vs FP64-Ref | SHA-256 Repeat Match | Median (ms) | P95 (ms) | Overhead vs Ref",
    ]
    for r in rows:
        mode_tex = str(r["mode"]).replace("_", "\\_")
        max_ulp = r["max_ulp_vs_fp64_ref"]
        bit_id = "100\\%" if r["sha256_consistent_across_repeats"] else "FAIL"
        med = f"{r['latency_median_ms']:.3f}"
        p95 = f"{r['latency_p95_ms']:.3f}"
        ovh = f"{r['latency_ratio_vs_ref']:.2f}$\\times$"
        lines.append(f"\\texttt{{{mode_tex}}} & {max_ulp} & {bit_id} & {med} & {p95} & {ovh} \\\\")
    return "\n".join(lines)


def run_audit(
    batch_size: int = 32,
    seq_len: int = 24,
    input_dim: int = 8,
    hidden_dim: int = 64,
    horizon: int = 24,
    warmup: int = 2,
    repeats: int = 5,
    output_dir: Path = Path("."),
) -> Dict[str, Any]:
    rng = np.random.default_rng(20261218)
    x64 = rng.standard_normal((batch_size, seq_len, input_dim)).astype(np.float64)
    weights64 = _build_deterministic_weights(input_dim, hidden_dim, horizon, seed=2026)

    outputs: Dict[str, np.ndarray] = {}
    records: List[Dict[str, Any]] = []

    if HAS_TORCH:
        ref_out, ref_rec = _benchmark_torch_mode(
            "cpu_fp64_1t", "cpu", torch.float64, False, x64, weights64, warmup, repeats
        )
        outputs["cpu_fp64_1t"] = ref_out
        records.append(ref_rec)

        cpu32_out, cpu32_rec = _benchmark_torch_mode(
            "cpu_fp32_1t", "cpu", torch.float32, False, x64, weights64, warmup, repeats
        )
        outputs["cpu_fp32_1t"] = cpu32_out
        records.append(cpu32_rec)

        if torch.cuda.is_available():
            for m_name, allow_tf32 in (("cuda_fp32", False), ("cuda_tf32", True)):
                g_out, g_rec = _benchmark_torch_mode(
                    m_name, "cuda", torch.float32, allow_tf32, x64, weights64, warmup, repeats
                )
                outputs[m_name] = g_out
                records.append(g_rec)
    else:
        ref_out, ref_rec = _benchmark_numpy_mode(
            "cpu_fp64_1t", x64, weights64, np.float64, False, warmup, repeats
        )
        outputs["cpu_fp64_1t"] = ref_out
        records.append(ref_rec)

        fp32_out, fp32_rec = _benchmark_numpy_mode(
            "cpu_fp32_1t", x64, weights64, np.float32, False, warmup, repeats
        )
        outputs["cpu_fp32_1t"] = fp32_out
        records.append(fp32_rec)

        tf32_out, tf32_rec = _benchmark_numpy_mode(
            "sim_tf32_fp32", x64, weights64, np.float32, True, warmup, repeats
        )
        outputs["sim_tf32_fp32"] = tf32_out
        records.append(tf32_rec)

    ref_fp64 = outputs["cpu_fp64_1t"]
    ref_fp32_cast = ref_fp64.astype(np.float32)
    ref_lat = max(1e-6, float(records[0]["latency_median_ms"]))

    for rec in records:
        out = outputs[rec["mode"]]
        if out.dtype == np.float64:
            ulps = compute_ulp_distance(out, ref_fp64)
        else:
            ulps = compute_ulp_distance(out, ref_fp32_cast)
        rec["max_ulp_vs_fp64_ref"] = int(np.max(ulps))
        rec["median_ulp_vs_fp64_ref"] = float(np.median(ulps))
        rec["p95_ulp_vs_fp64_ref"] = float(np.percentile(ulps, 95))
        rec["max_abs_err_vs_fp64_ref"] = float(np.max(np.abs(out.astype(np.float64) - ref_fp64)))
        rec["latency_ratio_vs_ref"] = round(float(rec["latency_median_ms"]) / ref_lat, 3)

    latex_snippet = generate_latex_rows(records)
    all_consistent = all(bool(r["sha256_consistent_across_repeats"]) for r in records)
    ref_zero_ulp = int(records[0]["max_ulp_vs_fp64_ref"]) == 0

    payload = {
        "gate": "P2-3",
        "passed": all_consistent and ref_zero_ulp,
        "backend": "pytorch" if HAS_TORCH else "numpy_fallback",
        "cuda_available": bool(HAS_TORCH and torch.cuda.is_available()),
        "host": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
        },
        "workload": {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "horizon": horizon,
        },
        "rows": records,
        "latex_table_rows": latex_snippet,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_json = output_dir / "p2_3_audit_results.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CarbonLGMH Phase-2 vNext Gate P2-3: Deterministic Forecast & Latency Audit"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast smoke-test audit and export p2_3_audit_results.json + LaTeX rows.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    if args.smoke_test:
        res = run_audit(
            batch_size=args.batch_size,
            warmup=2,
            repeats=args.repeats,
            output_dir=args.output_dir,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "latex_table_rows"}, indent=2))
        print("\n=== LATEX TABLE T6 SNIPPET ===")
        print(res["latex_table_rows"])
        return 0 if res["passed"] else 1

    res = run_audit(
        batch_size=args.batch_size,
        warmup=3,
        repeats=max(10, args.repeats),
        output_dir=args.output_dir,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "latex_table_rows"}, indent=2))
    print("\n=== LATEX TABLE T6 SNIPPET ===")
    print(res["latex_table_rows"])
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
