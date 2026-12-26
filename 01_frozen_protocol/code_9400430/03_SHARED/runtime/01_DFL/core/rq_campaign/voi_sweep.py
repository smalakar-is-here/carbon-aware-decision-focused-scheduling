"""EXTENSION E1 value-of-information gate over decision-problem variants (never confirmatory evidence).

For each variant {name, regions, slack}: W windows of the given split (TRAIN for selection, VAL for
confirmation), family = j mod 5, all machines of the variant (evaluation semantics, no held-out region),
evaluation search 30x33, CRN across sources (same search seed / rho / noise per window).
Sources: truth, climatology, pto_noisy, untrained_noisy (constructed exactly as in rq_campaign.voi).
Output per (variant, method, source): mean Q and the paired difference Q(source) - Q(truth) with a 95%
window-bootstrap CI.  TEST is never loaded.

usage: python -m rq_campaign.voi_sweep <data_dir> <pto_checkpoint.pt> <out_dir> <config.json>
config: H, sigma_f, workers, split ("TRAIN" | "MODEL_SELECTION_VALIDATION"), windows, variants=[{name, regions, slack}]
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import bindings as B
from . import realdata
from .dfl import FIXED_RHO, METHODS, _sub, _with_cache, sample_quality, substreams
from .voi import forecasts, paired

SOURCES = ("truth", "climatology", "pto_noisy", "untrained_noisy")
BASE = substreams("RQ1", 1001, "voi_sweep_E1", True, None)


def main(argv):
    data_dir, pto_path, out_dir, cfg_path = argv[:4]
    cfg = json.loads(Path(cfg_path).read_text())
    split = cfg["split"]
    if split not in ("TRAIN", "MODEL_SELECTION_VALIDATION"):
        raise SystemExit("FAIL-CLOSED: split must be TRAIN or MODEL_SELECTION_VALIDATION")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("FAIL-CLOSED: CUDA not available")
    dev = torch.device("cuda:0")
    H, W = int(cfg["H"]), int(cfg["windows"])
    _, tr = realdata.load_split(data_dir, "TRAIN")
    _, sp = realdata.load_split(data_dir, split)
    _, Ytr, _ = realdata.windows(tr, horizon=H)
    Xs, Ys, _ = realdata.windows(sp, horizon=H)
    idx = np.linspace(0, len(Xs) - 1, W).astype(int)
    fc, rmse = forecasts(Xs, Ys, Ytr, idx, pto_path, float(cfg["sigma_f"]), H, dev)
    fams = B.WORKFLOWS
    drho = np.random.default_rng(_sub(BASE, 3)).dirichlet(np.ones(4), size=W)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    res, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as pool:
        for v in cfg["variants"]:
            regions, slack, cache = tuple(v["regions"]), int(v["slack"]), {}
            for src in SOURCES:
                for method, (_, _, _, kind) in METHODS.items():
                    jobs, keys = [], []
                    for j, wi in enumerate(idx):
                        rho = FIXED_RHO if kind == "fixed" else (drho[j].tolist() if kind else None)
                        jobs.append((method, fams[j % len(fams)], None, fc[src][j], Ys[wi], H, slack, 30, 33,
                                     _sub(BASE, 4, j), rho, None, regions))
                        keys.append((split, int(wi), fams[j % len(fams)], v["name"], tuple(rho) if rho else None))
                    outs, _ = _with_cache(cache, jobs, keys, lambda js: list(pool.map(sample_quality, js)))
                    res[(v["name"], src, method)] = [dict(Q=o["Q"], fallback=o["fallback"], family=o["family"]) for o in outs]
                    print(f"{time.time() - t0:7.0f}s {v['name']} {src} {method} meanQ={np.mean([o['Q'] for o in outs]):.4f}", flush=True)
            (out / "sweep_raw.json").write_text(json.dumps({"|".join(k): x for k, x in res.items()}))
    rng = np.random.default_rng(_sub(BASE, 5))
    summary = {"split": split, "windows": [int(i) for i in idx], "rmse_by_source": rmse, "variants": cfg["variants"], "rows": []}
    for (vn, src, method), x in res.items():
        tq = res[(vn, "truth", method)]
        both = [a["fallback"] is None and b["fallback"] is None for a, b in zip(x, tq)]
        d = paired([a["Q"] for a, k in zip(x, both) if k], [b["Q"] for b, k in zip(tq, both) if k], rng)
        summary["rows"].append({"variant": vn, "source": src, "method": method, "mean_Q": float(np.mean([a["Q"] for a in x])),
                                "fallbacks": int(sum(1 for a in x if a["fallback"])), "minus_truth": d[0], "ci95": d[1:]})
    summary.update(test_access=False, uses_H1=False, uses_H5=False, seconds=time.time() - t0)
    (out / "sweep_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
