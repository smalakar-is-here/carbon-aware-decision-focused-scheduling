"""Value-of-information probe (VAL only; diagnostic, never confirmatory evidence).

Question: does the frozen decision problem reward forecast accuracy at all?  For W VAL windows
(family = j mod 5, r = 0) the frozen sample_quality (search on the forecast, score on truth) is
evaluated for every DFL method's Q under several forecast SOURCES, with common random numbers:
the same search seed, rho and noise draw per window for every source, so differences between
sources are due to the forecast alone.

SOURCES
  truth            c_hat = realised carbon (perfect information)
  truth_noisy      truth in logit space + sigma_f noise (isolates the frozen sampling noise)
  truth_shuffled   realised values with the hours permuted per window (right level, timing destroyed)
  pto_mean         PtO seed-42 selected checkpoint, point forecast
  pto_noisy        PtO + sigma_f noise
  untrained_mean   frozen model_init (diagnostic seed 1001 namespace), point forecast
  untrained_noisy  untrained + sigma_f noise
  climatology      TRAIN mean per (lead hour, zone); identical for every window
SEARCHES  train = config train_search (10x10); eval = D-25 (30x33)

usage: python -m rq_campaign.voi <data_dir> <pto_checkpoint.pt> <out_dir> <config.json>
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

SOURCES = ("truth", "truth_noisy", "truth_shuffled", "pto_mean", "pto_noisy", "untrained_mean",
           "untrained_noisy", "climatology")
VOI_BASE = substreams("RQ1", 1001, "voi_probe", True, None)


def forecasts(Xva, Yva, Ytr, idx, pto_path, sigma_f, H, dev):
    import torch
    from forecasting.model import CarbonLSTM
    cmax = float(B.C_MAX)

    def mu_of(model):
        model.eval()
        with torch.no_grad():
            x = torch.tensor(Xva[idx] / cmax, dtype=torch.float32, device=dev)
            return model(x)

    def logit(c):
        p = np.clip(np.asarray(c, float) / cmax, 1e-6, 1 - 1e-6)
        return torch.tensor(np.log(p / (1 - p)), dtype=torch.float32, device=dev)

    def noise(j):
        g = torch.Generator(device=dev); g.manual_seed(_sub(VOI_BASE, 1, j) % (2 ** 63))
        return torch.randn((H, 3), generator=g, device=dev)

    to_c = lambda y: (cmax * torch.sigmoid(y)).cpu().numpy().astype(float)
    pto = CarbonLSTM(B.LSTM["input_dim"], B.LSTM["hidden_dim"], H, 3).to(dev)
    pto.load_state_dict(torch.load(pto_path, map_location=dev))
    torch.manual_seed(substreams("RQ1", 1001, "model_init", True, None) % (2 ** 63))
    unt = CarbonLSTM(B.LSTM["input_dim"], B.LSTM["hidden_dim"], H, 3).to(dev)
    mp, mu = mu_of(pto), mu_of(unt)
    clim = Ytr.mean(axis=0)
    shuf = np.random.default_rng(_sub(VOI_BASE, 2))
    out = {s: [] for s in SOURCES}
    for j, wi in enumerate(idx):
        n = float(sigma_f) * noise(j)
        y = Yva[wi]
        out["truth"].append(np.asarray(y, float))
        out["truth_noisy"].append(to_c(logit(y) + n))
        out["truth_shuffled"].append(np.asarray(y, float)[shuf.permutation(H)])
        out["pto_mean"].append(to_c(mp[j])); out["pto_noisy"].append(to_c(mp[j] + n))
        out["untrained_mean"].append(to_c(mu[j])); out["untrained_noisy"].append(to_c(mu[j] + n))
        out["climatology"].append(np.asarray(clim, float))
    rmse = {s: float(np.sqrt(np.mean([(f - Yva[wi]) ** 2 for f, wi in zip(out[s], idx)]))) for s in SOURCES}
    return out, rmse


def paired(a, b, rng, n=4000):
    d = np.asarray(a) - np.asarray(b)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main(argv):
    data_dir, pto_path, out_dir, cfg_path = argv[:4]
    cfg = json.loads(Path(cfg_path).read_text())
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("FAIL-CLOSED: CUDA not available")
    dev = torch.device("cuda:0")
    _, tr = realdata.load_split(data_dir, "TRAIN")
    _, va = realdata.load_split(data_dir, "MODEL_SELECTION_VALIDATION")
    H, slack, W = int(cfg["H"]), int(cfg["slack"]), int(cfg.get("voi_windows", 60))
    _, Ytr, _ = realdata.windows(tr, horizon=H)
    Xva, Yva, _ = realdata.windows(va, horizon=H)
    idx = np.linspace(0, len(Xva) - 1, W).astype(int)
    fc, rmse = forecasts(Xva, Yva, Ytr, idx, pto_path, float(cfg["sigma_f"]), H, dev)
    fams = B.WORKFLOWS
    drho = np.random.default_rng(_sub(VOI_BASE, 3)).dirichlet(np.ones(4), size=W)
    searches = {"train": tuple(cfg["train_search"]), "eval": (30, 33)}
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cache, res, t0 = {}, {}, time.time()
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as pool:
        for sname, (pop, it) in searches.items():
            for src in SOURCES:
                for method, (_, _, _, kind) in METHODS.items():
                    jobs, keys = [], []
                    for j, wi in enumerate(idx):
                        rho = FIXED_RHO if kind == "fixed" else (drho[j].tolist() if kind else None)
                        jobs.append((method, fams[j % len(fams)], 0, fc[src][j], Yva[wi], H, slack, pop, it,
                                     _sub(VOI_BASE, 4, j, pop), rho, None))
                        keys.append(("VAL", int(wi), fams[j % len(fams)], 0, tuple(rho) if rho else None))
                    outs, _ = _with_cache(cache, jobs, keys, lambda js: list(pool.map(sample_quality, js)))
                    res[(sname, src, method)] = [dict(Q=o["Q"], fallback=o["fallback"], family=o["family"]) for o in outs]
                    print(f"{time.time() - t0:7.0f}s {sname} {src} {method} meanQ={np.mean([o['Q'] for o in outs]):.4f}", flush=True)
                (out / "voi_raw.json").write_text(json.dumps({"|".join(k): v for k, v in res.items()}))
    rng = np.random.default_rng(_sub(VOI_BASE, 5))
    summary = {"windows": [int(i) for i in idx], "rmse_by_source": rmse, "searches": searches, "rows": []}
    for (sname, src, method), v in res.items():
        q = [x["Q"] for x in v]
        ok = [x["fallback"] is None for x in v]
        tq = [x["Q"] for x in res[(sname, "truth", method)]]
        both = [a and (b["fallback"] is None) for a, b in zip(ok, res[(sname, "truth", method)])]
        d = paired([a for a, k in zip(q, both) if k], [b for b, k in zip(tq, both) if k], rng)
        summary["rows"].append({"search": sname, "source": src, "method": method, "mean_Q": float(np.mean(q)),
                                "fallbacks": int(len(q) - sum(ok)), "minus_truth": d[0], "ci95": d[1:],
                                "per_family": {f: float(np.mean([x["Q"] for x in v if x["family"] == f])) for f in fams}})
    summary.update(test_access=False, uses_H1=False, uses_H5=False, seconds=time.time() - t0)
    (out / "voi_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(rmse))


if __name__ == "__main__":
    main(sys.argv[1:])
