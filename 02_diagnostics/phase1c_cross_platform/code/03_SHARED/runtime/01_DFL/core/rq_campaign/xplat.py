"""Phase 1 angle C, Part B: cross-platform mechanism experiment on VAL windows only (never TEST).

Preregistration: 00_CONTROL/PHASE1_C_XPLATFORM_PREREGISTRATION_2026-12-10.md.  This module only imports the
frozen code (evaluate._point_forecasts, production.execute_forecast_population_search, the scheduler); it never
modifies it.  For tracing, two scheduler methods are wrapped at runtime in this process only; the wrappers record
values and call the original method unchanged, so the arithmetic and the RNG stream are untouched.

usage (cwd = core, PYTHONPATH = core):
  python -m rq_campaign.xplat env <out.json>
  python -m rq_campaign.xplat forecast <data_dir> <ckpt_dir> <ckpts.json> <variant> <out.npz>
        variant = gpu_default | gpu_strict | cpu_fp32 | cpu_fp64      (run each variant in its own process)
  python -m rq_campaign.xplat search <data_dir> <forecast.npz> <out_prefix> <workers>
        writes <out_prefix>.json (canonical per-unit decisions + near-tie gaps) and <out_prefix>_trace.npz
ckpts.json = [{"name", "method", "r", "seed", "ckpt"}]  (ckpt relative to ckpt_dir)
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

from . import bindings as B
from . import realdata, scenarios

VAL = "MODEL_SELECTION_VALIDATION"
N_WIN, STRIDE, H = 12, 167, 72
SLACK = 24
VAL_TAG = 8_000_001          # scheduler-seed tag for this study (TEST used 7_000_001); same on every machine
VARIANTS = ("gpu_default", "gpu_strict", "cpu_fp32", "cpu_fp64")


# ----------------------------------------------------------------------------------------------- environment
def env_record():
    import torch
    rec = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
           "numpy": np.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
           "cuda_available": torch.cuda.is_available(), "cpu_count": os.cpu_count(),
           "torch_threads": torch.get_num_threads(),
           "env_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
           "flags": {"cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
                     "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                     "cudnn.deterministic": torch.backends.cudnn.deterministic,
                     "cudnn.benchmark": torch.backends.cudnn.benchmark,
                     "float32_matmul_precision": torch.get_float32_matmul_precision(),
                     "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
           "torch_config": torch.__config__.show()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        rec["gpu"] = {"name": p.name, "capability": list(torch.cuda.get_device_capability(0)),
                      "total_memory": p.total_memory, "multi_processor_count": p.multi_processor_count}
    try:
        from numpy._core import _multiarray_umath as mu
    except ImportError:                                   # numpy < 2
        from numpy.core import _multiarray_umath as mu
    rec["numpy_cpu_baseline"] = list(getattr(mu, "__cpu_baseline__", []))
    rec["numpy_cpu_dispatch"] = list(getattr(mu, "__cpu_dispatch__", []))
    feats = getattr(mu, "__cpu_features__", {})
    rec["numpy_cpu_features_on"] = sorted(k for k, v in feats.items() if v)
    try:
        cfg = np.show_config(mode="dicts")
        rec["numpy_blas"] = cfg.get("Build Dependencies", {}).get("blas", {})
    except Exception as e:  # noqa: BLE001
        rec["numpy_blas"] = str(e)[:200]
    try:
        info = open("/proc/cpuinfo").read()
        rec["cpu_model"] = next(l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name"))
        fl = next(l.split(":", 1)[1].split() for l in info.splitlines() if l.startswith("flags"))
        rec["cpu_flags_selected"] = sorted(f for f in fl if f.startswith(("avx", "fma", "amx", "sse4")))
    except Exception:  # noqa: BLE001
        rec["cpu_model"] = platform.processor()
    return rec


# ---------------------------------------------------------------------------------------------------- data
def val_windows(data_dir):
    _, va = realdata.load_split(data_dir, VAL)
    starts = [STRIDE * k for k in range(N_WIN)]
    if starts[-1] + B.HISTORY + H > va.shape[0]:
        raise RuntimeError("VAL window layout exceeds VAL")
    X = np.stack([va[s:s + B.HISTORY] for s in starts])
    Y = np.stack([va[s + B.HISTORY:s + B.HISTORY + H] for s in starts])
    return X, Y, starts


# ------------------------------------------------------------------------------------------------ forecasts
def _forecast(variant, ckpt, X):
    import torch
    from forecasting.model import CarbonLSTM
    from . import evaluate
    if variant == "gpu_default":
        chat_frozen = evaluate._point_forecasts(ckpt, X, H)          # the exact frozen TEST code path
    if variant in ("gpu_default", "gpu_strict"):
        if not torch.cuda.is_available():
            raise SystemExit("FAIL-CLOSED: CUDA not available")
        dev, dt = "cuda", torch.float32
    else:
        dev, dt = "cpu", (torch.float64 if variant == "cpu_fp64" else torch.float32)
    m = CarbonLSTM(B.LSTM["input_dim"], B.LSTM["hidden_dim"], H, 3).to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev))
    m = m.to(dt)
    m.eval()
    with torch.no_grad():
        mu = m(torch.tensor(X / B.C_MAX, dtype=dt, device=dev))
        chat = (B.C_MAX * torch.sigmoid(mu)).cpu().numpy().astype(np.float64)
        mu = mu.cpu().numpy()
    if variant == "gpu_default" and not np.array_equal(chat, chat_frozen):
        raise SystemExit("FAIL-CLOSED: re-implemented gpu_default path differs from evaluate._point_forecasts")
    return mu, chat


def forecast_main(data_dir, ckpt_dir, ckpts_json, variant, out):
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant}")
    if variant == "gpu_strict":                     # the one GPU fix tested (prereg section 3)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    if variant.startswith("cpu"):
        import torch
        torch.set_num_threads(1)
    X, _, starts = val_windows(data_dir)
    jobs = json.load(open(ckpts_json))
    mus, chats, shas = [], [], []
    for j in jobs:
        p = os.path.join(ckpt_dir, j["ckpt"])
        shas.append(hashlib.sha256(open(p, "rb").read()).hexdigest())
        mu, chat = _forecast(variant, p, X)
        mus.append(mu); chats.append(chat)
    env = env_record()
    np.savez(out, mu=np.stack(mus), chat=np.stack(chats), starts=np.array(starts),
             jobs=json.dumps(jobs), ckpt_sha256=json.dumps(shas), variant=variant, env=json.dumps(env))
    print(json.dumps({"forecast": variant, "out": out, "n_ckpt": len(jobs), "mu_dtype": str(mus[0].dtype),
                      "gpu": env.get("gpu", {}).get("name"), "cpu": env.get("cpu_model")}), flush=True)


# --------------------------------------------------------------------------------------------------- search
_TRACE = None


def _install_trace():
    from optimization import carbonlgmh_scheduler as cs
    S = cs.CarbonLGMHScheduler
    if getattr(S, "_xplat_traced", False):
        return
    orig_eval, orig_scores = S._evaluate, S._scores

    def _evaluate(self, zvec):
        if _TRACE is not None:
            h = hashlib.blake2b(np.asarray(zvec, dtype=float).tobytes(), digest_size=8).digest()
            _TRACE["z"].append(int.from_bytes(h, "little", signed=True))
        return orig_eval(self, zvec)

    def _scores(self, entries, lam, ideal=None):
        out = orig_scores(self, entries, lam, ideal)
        if _TRACE is not None:
            _TRACE["s"].extend(float(x) for x in out)
            _TRACE["n"].append(len(out))
        return out

    S._evaluate, S._scores, S._xplat_traced = _evaluate, _scores, True


def _hx(v):
    return [float(x).hex() for x in v]


def _canon(res):
    out = []
    for e in res["truth_archive_all"]:
        s = e["schedule"]
        out.append({"i": e["archive_index"],
                    "assign": sorted([str(k), str(v)] for k, v in s.assignment.items()),
                    "start": sorted([str(k), str(v)] for k, v in s.start.items()),
                    "fobj": _hx(e["forecast_objectives"]), "fnorm": _hx(e["forecast_normalized"]),
                    "tobj": _hx(e["truth_objectives"]), "z": hashlib.sha256(np.asarray(e["z"]).tobytes()).hexdigest()[:16]})
    return out


def _unit(args):
    global _TRACE
    import torch
    from decision_focused.production import execute_forecast_population_search
    from decision_focused.preference import g_rho
    from optimization.carbonlgmh_scheduler import HybridConfig
    from . import evaluate
    _install_trace()
    ci, fam, k, chat, y, sseed = args
    sc = scenarios.build_scenario(fam, chat, y, heldout_region=None, horizon=H, slack=SLACK)
    _TRACE = {"z": [], "s": [], "n": []}
    t0 = time.perf_counter()
    try:
        res = execute_forecast_population_search(torch.as_tensor(chat), sc.carbon.realised, sc,
                                                 HybridConfig(population_size=30, iterations=33), sseed)
        failed = None
    except RuntimeError as e:
        res, failed = {"truth_archive_all": []}, str(e)[:160]
    tr, _TRACE = _TRACE, None
    canon = _canon(res)
    # near-tie measure (prereg section 3): R_dep selection rule on forecast values, per rho
    gaps, sel = [], []
    ent = res["truth_archive_all"]
    for rho in evaluate.all_rhos():
        if len(ent) < 2:
            gaps.append(None); sel.append(ent[0]["archive_index"] if ent else None); continue
        g = sorted((g_rho(e["forecast_normalized"], list(rho)), e["forecast_objectives"][0], e["archive_index"]) for e in ent)
        gaps.append((g[1][0] - g[0][0]) / max(abs(g[0][0]), 1e-12))
        sel.append(g[0][2])
    u = {"ckpt_index": ci, "family": fam, "window": k, "seed": sseed, "search_failed": failed,
         "decodes": res.get("decoder_evaluations"), "archive_size": len(ent),
         "archive_sha256": hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest(),
         "archive": canon, "rdep_sel": sel, "rdep_top2_relgap": gaps, "s": time.perf_counter() - t0}
    trace = (np.asarray(tr["z"], dtype=np.int64), np.asarray(tr["s"], dtype=np.float64), np.asarray(tr["n"], dtype=np.int32))
    return u, trace


def search_main(data_dir, fc_npz, out_prefix, workers):
    from concurrent.futures import ProcessPoolExecutor
    from .dfl import _sub
    from . import evaluate
    camp = str(evaluate.CAMPAIGN)
    if camp not in sys.path:
        sys.path.insert(0, camp)
    from rng_mapping import substream_seed
    _, Y, starts = val_windows(data_dir)
    fc = np.load(fc_npz)
    jobs = json.loads(str(fc["jobs"]))
    if list(fc["starts"]) != list(starts):
        raise SystemExit("window layout mismatch")
    args = []
    for ci, j in enumerate(jobs):
        base = substream_seed(evaluate._rq_of(j["method"]), int(j["seed"]), "scheduler_search")
        rtag = evaluate.PTO_RTAG if j["r"] is None else int(j["r"])
        for fi, fam in enumerate(B.WORKFLOWS):
            for k in range(N_WIN):
                args.append((ci, fam, k, fc["chat"][ci, k], Y[k], _sub(base, VAL_TAG, fi, rtag, k)))
    t0 = time.time()
    units, tr = [], {}
    if workers <= 1:
        it = map(_unit, args)
        pool = None
    else:
        pool = ProcessPoolExecutor(workers)
        it = pool.map(_unit, args)
    for i, (u, (z, s, n)) in enumerate(it):
        units.append(u)
        tr[f"u{i}_z"], tr[f"u{i}_s"], tr[f"u{i}_n"] = z, s, n
        if i % 10 == 0:
            print(json.dumps({"unit": i, "of": len(args), "elapsed_s": round(time.time() - t0, 1)}), flush=True)
    if pool:
        pool.shutdown()
    rec = {"forecast_npz": os.path.basename(fc_npz), "forecast_variant": str(fc["variant"]),
           "forecast_env": json.loads(str(fc["env"])), "search_env": env_record(), "jobs": jobs,
           "ckpt_sha256": json.loads(str(fc["ckpt_sha256"])), "val_tag": VAL_TAG, "n_win": N_WIN, "workers": workers,
           "code_sha": os.environ.get("CARBONLGMH_CODE_SHA"), "seconds": time.time() - t0,
           "rhos": [list(r) for r in evaluate.all_rhos()], "units": units}
    json.dump(rec, open(out_prefix + ".json", "w"))
    np.savez_compressed(out_prefix + "_trace.npz", **tr)
    print(json.dumps({"search_done": out_prefix, "units": len(units), "s": round(rec["seconds"], 1)}), flush=True)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "env":
        json.dump(env_record(), open(a[0], "w"), indent=1)
    elif cmd == "forecast":
        forecast_main(a[0], a[1], a[2], a[3], a[4])
    elif cmd == "search":
        search_main(a[0], a[1], a[2], int(a[3]))
    else:
        raise SystemExit("unknown command")
