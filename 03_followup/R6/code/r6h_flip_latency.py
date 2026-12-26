#!/usr/bin/env python3
"""R6-H.1 (CPU): regret / carbon impact of the R5-E reduced-precision schedule flips.
For every checkpoint x mode in the saved R5-E process-A forecasts (first 64 TRAIN windows), CA-HEFT(0.5) is run on each
topology x gamma in {0.05, 0.10, 0.15} (budget from the true window), rel_tol_1e-09, strict J_ceil; compared with the
cpu_fp64_1t forecast of the same checkpoint: |Delta R_bar| and |Delta E| (realised gCO2e) over all 768 workflows and
over the flipped workflows only (mean, median, max).

R6-H.2 (GPU + CPU): inference latency, 30 timed repeats (3 warm-up), batch B in {1, 16, 64, 256, 1024} for the R5
LSTM / TCN / PatchTransformer PtO checkpoints in cpu_fp32_1t, cpu_fp64_1t, cuda_fp32 (allow_tf32=False), cuda_tf32.
Inputs: TRAIN windows tiled to B (96 distinct windows). CUDA timings are synchronised. The GPU slice is shared with
other tenants (MIG/vGPU), so GPU timings include their interference; reported as measured.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r6_common as R  # noqa: E402

C = R.C
import torch  # noqa: E402

_F = {}


def _job(j):
    rule = R.install_tie_rule()
    model, topo, gamma, i = j
    base = _F["bases"][topo]
    true_inst = R.p2b.replace_instance_carbon(base, _F["Y"][i])
    lo, hi = R.p21.compute_carbon_bounds(true_inst)[:2]
    budget = lo + gamma * max(0.0, hi - lo)
    bank = R.p2b.build_oracle_bank(true_inst, budget)
    t_ub = R.rc.makespan_upper_bound(true_inst)
    out = {}
    for mode, arr in _F["fc"][model].items():
        hat = R.p2b.replace_instance_carbon(base, arr[i])
        s = R.p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat, budget)
        sc = R.r2.score_strict(s, true_inst, budget, bank, t_ub)
        out[mode] = (tuple(s.assignment), sc["r_bar"], sc["realised_carbon_gco2e"], sc["feasible"])
    return model, topo, gamma, i, out, rule


def stats(x):
    return {"n": len(x), "mean": float(np.mean(x)) if x else None, "median": float(np.median(x)) if x else None,
            "max": float(np.max(x)) if x else None}


def flip_impact(a):
    pdir = pathlib.Path(a.r5_precision_dir)
    fa = np.load(pdir / "r5e_forecasts_process_A.npz")
    fc = {}
    for k in fa.files:
        model, mode = k.split("__")
        fc.setdefault(model, {})[mode] = fa[k]
    n = next(iter(next(iter(fc.values())).values())).shape[0]
    _, Y_all = C.load_all(a.co2map_csv)
    topos, gam = (C.TOPOLOGIES, R.GAMMAS_A) if not a.smoke_test else (["diamond"], [0.10])
    if a.smoke_test:
        n = 3
    _F.update({"fc": fc, "Y": Y_all[:n], "bases": {t: C.base_instance(t) for t in topos}})
    jobs = [(m, t, g, i) for m in fc for t in topos for g in gam for i in range(n)]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = pool.map(_job, jobs, chunksize=4)
    rules = sorted({r[5] for r in res})
    out = {}
    for model in fc:
        rr = [r for r in res if r[0] == model]
        out[model] = {}
        for mode in ("cuda_fp32", "cuda_tf32", "cuda_fp16", "cuda_bf16", "cpu_fp32_1t", "cpu_fp32_mt", "cpu_fp64_mt"):
            if mode not in fc[model]:
                continue
            ref = [r[4]["cpu_fp64_1t"] for r in rr]
            cur = [r[4][mode] for r in rr]
            flipped = [i for i, (x, y) in enumerate(zip(cur, ref)) if x[0] != y[0]]
            dR = [abs(cur[i][1] - ref[i][1]) for i in range(len(rr))]
            dE = [abs(cur[i][2] - ref[i][2]) for i in range(len(rr))]
            sR = [cur[i][1] - ref[i][1] for i in range(len(rr))]
            sE = [cur[i][2] - ref[i][2] for i in range(len(rr))]
            out[model][mode] = {"n_workflows": len(rr), "n_flipped": len(flipped), "flip_rate_pct": 100.0 * len(flipped) / len(rr),
                                "feasibility_changes": sum(cur[i][3] != ref[i][3] for i in range(len(rr))),
                                "abs_dR_all": stats(dR), "abs_dE_g_all": stats(dE),
                                "abs_dR_flipped": stats([dR[i] for i in flipped]), "abs_dE_g_flipped": stats([dE[i] for i in flipped]),
                                "signed_dR_mean_all": float(np.mean(sR)), "signed_dE_g_mean_all": float(np.mean(sE))}
    return {"n_windows": n, "topologies": topos, "gammas": gam, "worker_tie_rules": rules, "impact": out}


def latency(a):
    batches = [1, 16, 64, 256, 1024] if not a.smoke_test else [1, 16]
    reps, warm = (30, 3) if not a.smoke_test else (2, 1)
    X_all, _ = C.load_all(a.co2map_csv)
    modes = [("cpu_fp32_1t", "cpu", torch.float32, False), ("cpu_fp64_1t", "cpu", torch.float64, False),
             ("cuda_fp32", "cuda", torch.float32, False), ("cuda_tf32", "cuda", torch.float32, True)]
    torch.set_num_threads(1)
    res = {}
    for ck_path in sorted(pathlib.Path(a.checkpoint_dir).glob("*_pto_*.pt")):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        key = ck_path.name.split("_diamondsplit")[0]
        m64 = C.make_model(ck["arch"]).to(torch.float64)
        m64.load_state_dict(ck["state_dict"])
        m64.eval()
        res[key] = {}
        for B in batches:
            idx = np.arange(B) % len(X_all)
            x64 = ((X_all[idx] - ck["x_mean"]) / ck["x_std"]).astype(np.float64)
            for name, dev, dt, tf in modes:
                if dev == "cuda" and not torch.cuda.is_available():
                    continue
                if dev == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = tf
                    torch.backends.cudnn.allow_tf32 = tf
                import copy
                m = copy.deepcopy(m64).to(device=dev, dtype=dt).eval()
                x = torch.tensor(x64, dtype=dt, device=dev)
                lat = []
                with torch.no_grad():
                    for _ in range(warm):
                        m(x)
                    for _ in range(reps):
                        if dev == "cuda":
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        m(x)
                        if dev == "cuda":
                            torch.cuda.synchronize()
                        lat.append((time.perf_counter() - t0) * 1e3)
                res[key][f"{name}|B{B}"] = {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                                            "mean_ms": float(np.mean(lat)), "per_sample_us_p50": 1e3 * float(np.percentile(lat, 50)) / B}
                del m, x
                if dev == "cuda":
                    torch.cuda.empty_cache()
        print(f"[R6-H.2] {key}: " + ", ".join(f"{k} {v['p50_ms']:.3f}" for k, v in res[key].items()), flush=True)
    cross = {}
    for key, d in res.items():
        cross[key] = {}
        for cpu in ("cpu_fp32_1t", "cpu_fp64_1t"):
            first = None
            for B in batches:
                g, c = d.get(f"cuda_fp32|B{B}"), d.get(f"{cpu}|B{B}")
                if g and c and g["p50_ms"] < c["p50_ms"]:
                    first = B
                    break
            cross[key][f"first_B_cuda_fp32_faster_than_{cpu}"] = first
        cross[key]["cuda_fp32_over_tf32_p50_ratio"] = {f"B{B}": d[f"cuda_fp32|B{B}"]["p50_ms"] / d[f"cuda_tf32|B{B}"]["p50_ms"]
                                                       for B in batches if f"cuda_fp32|B{B}" in d}
    return {"batches": batches, "repeats": reps, "warmup": warm, "cpu_threads": 1,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "latency": res, "crossover": cross}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--r5-precision-dir", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--workers", type=int, default=R.default_workers())
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    fi = flip_impact(a)
    print(f"[R6-H.1] done ({time.perf_counter() - t0:.0f} s); tie rules {fi['worker_tie_rules']}", flush=True)
    la = latency(a)
    (out / "r6h_results.json").write_text(json.dumps({"experiment": "R6-H", "smoke_test": a.smoke_test, "flip_impact": fi,
                                                      "latency": la, "elapsed_s": round(time.perf_counter() - t0, 1)}, indent=1), encoding="utf-8")
    print(json.dumps(la["crossover"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
