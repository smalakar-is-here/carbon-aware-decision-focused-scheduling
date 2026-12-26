"""DFL training for the four frozen DFL methods (GPU model; CPU search workers).

Per (method, held-out region r, seed): one training run (D-21).  Frozen pieces used
unchanged: production.execute_forecast_population_search (search on forecast only,
truth only for the post-search archive), archive_hv_loss (F27 HV term),
archive_preference_regret (F25), reinforce.gaussian_forecast_log_prob (F30-F33),
certified oracle (F24), F14 prediction loss, F28 alpha/beta.

Q by method (F27):
  RQ1_PARETO_DFL_HV                  Q = L_HV                              (w_HV=1, w_P=0)
  RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO Q = F25 regret at rho_fixed           (single objective)
  RQ2_PREFERENCE_AWARE_PARETO_DFL    Q = 0.5 L_HV + 0.5 F25(rho~Dir(1,1,1,1)), online rng 1e6+seed
  RQ2_PARETO_DFL_FIXED_RHO           Q = 0.5 L_HV + 0.5 F25(rho_fixed)
Loss per sample = alpha*L_pred + beta*(Q - b)*log p(y|h), b = 0 (frozen); batch mean; Adam.

D-24 (training-only conventions, declared before training): a sample whose search finds
no feasible initial population, or whose oracle is undefined/not accepted, gets Q = 1
(worst loss; OD-4 q = 1) and is counted in the run record.  Evaluation keeps the frozen
fail-closed semantics (separate module).

D-26 (training budget, bound from the non-outcome wave-1 benchmark before any DFL run):
* fixed training pool of P = 2048 TRAIN windows (start rows evenly spaced over all stride-1
  windows); pool position p carries family WORKFLOWS[p % 5]; each epoch takes the first M
  positions of a fresh minibatch_order permutation of the pool; identical for every method.
* oracle results are cached per (split, window, family, r, rho) inside a session.  Valid
  because the forecast budget row can never bind (forecast <= C_MAX, B = C_MAX*U2), so the
  certified truth oracle does not depend on the forecast (unit-tested).
* a run is started only if the remaining session budget exceeds 1.5x the longest finished
  run; skipped runs are written as SKIPPED records and re-queued, never silently dropped.

DIAGNOSTIC mode (cfg["diagnostic"] = True; never confirmatory evidence): seeds >= 1000 only,
outputs prefixed DIAG__<arm>__, per-run overrides from the plan entry's 4th element:
  M                  windows per epoch
  warm_start         path of a PtO state_dict loaded after the frozen model_init (adds an
                     epoch-0 VAL record = the PtO reference under this method's criterion)
  baseline           "zero" (frozen b = 0) or "loo" (leave-one-out batch mean of Q; amendment
                     candidate only)
  log_grads          per-step L2 norms of the alpha*L_pred and beta*REINFORCE gradients and
                     their cosine, averaged per epoch

AMENDMENT A1 (cfg["amendment"] = "A1"; adopted 2026-12-01 by the pre-registered diagnostic rule,
DFL_DIAGNOSTIC_PREREGISTRATION_2026-12-01.md section 9; fixed before TEST): confirmatory seeds 42..71 and
the frozen substreams; the model is initialised from the PtO seed-s selected checkpoint in
cfg["warm_dir"]/seed<s>/selected_checkpoint.pt, verified against warm_dir/MANIFEST.json (sha256); estimator,
budget and everything else unchanged.  Outputs are prefixed A1__.

Checkpoint criterion (once per epoch, VAL only): F28 value alpha*L_pred(VAL, mean forecast)
+ beta*mean Q over V fixed VAL windows with fixed noise/search/rho streams (CRN across epochs).

usage: python -m rq_campaign.dfl <data_dir> <out_dir> <config.json> <plan.json>
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import bindings as B
from . import realdata, scenarios

METHODS = {
    "RQ1_PARETO_DFL_HV": ("RQ1", 1.0, 0.0, None),
    "RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO": ("RQ1", 0.0, 1.0, "fixed"),
    "RQ2_PREFERENCE_AWARE_PARETO_DFL": ("RQ2", 0.5, 0.5, "dirichlet"),
    "RQ2_PARETO_DFL_FIXED_RHO": ("RQ2", 0.5, 0.5, "fixed"),
}
CRITERIA = {
    "RQ1_PARETO_DFL_HV": "validation_dfl_objective_pareto_hv",
    "RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO": "validation_dfl_objective_single_fixed_rho",
    "RQ2_PREFERENCE_AWARE_PARETO_DFL": "validation_f28_preference_aware_dfl_objective",
    "RQ2_PARETO_DFL_FIXED_RHO": "validation_f28_fixed_rho_dfl_objective",
}
FIXED_RHO = [0.25, 0.25, 0.25, 0.25]
ALPHA, BETA = 0.5, 0.5
CAMPAIGN = Path(__file__).resolve().parents[4] / "campaign"


def _campaign():
    if str(CAMPAIGN) not in sys.path:
        sys.path.insert(0, str(CAMPAIGN))
    from rng_mapping import substream_seed
    from backend_contracts import select_checkpoint
    return substream_seed, select_checkpoint


def _sub(base: int, *idx: int) -> int:
    return int(np.random.SeedSequence([int(base) % (2 ** 63), *[int(i) for i in idx]]).generate_state(1)[0])


def substreams(rq, seed, label, diagnostic, frozen_fn):
    """Frozen campaign seeds (42..71) use the frozen mapping unchanged.  Diagnostic seeds (>= 1000) use the
    same SHA-256 construction in a separate namespace, so they can never collide with a confirmatory stream."""
    if not diagnostic:
        return frozen_fn(rq, seed, label)
    if seed < 1000 or rq not in ("RQ1", "RQ2"):
        raise ValueError("diagnostic seeds must be >= 1000")
    msg = f"CarbonLGMH|RQ1_RQ2_DIAGNOSTIC|{rq}|{seed}|{label}".encode()
    return int.from_bytes(hashlib.sha256(msg).digest()[:8], "big")


def sample_quality(job):
    """CPU worker: build scenario, search on forecast, score on truth.  Returns Q and diagnostics."""
    from . import _paths
    from decision_focused.production import (execute_forecast_population_search, archive_hv_loss,
                                             archive_preference_regret)
    from optimization.carbonlgmh_scheduler import HybridConfig
    method, fam, r, chat, truth, H, slack, pop, it, sseed, rho, cached = job[:12]
    regions = job[12] if len(job) > 12 else None           # EXTENSION E1 problem variant; None = frozen
    _, w_hv, w_p, _ = METHODS[method]
    sc = scenarios.build_scenario(fam, chat, truth, heldout_region=r, horizon=H, slack=slack, regions=regions)
    out = {"family": fam, "fallback": None}
    t = time.perf_counter()
    try:
        import torch
        res = execute_forecast_population_search(torch.as_tensor(np.asarray(chat, dtype=float)), sc.carbon.realised, sc,
                                                 HybridConfig(population_size=pop, iterations=it), sseed)
    except RuntimeError as e:
        out.update(Q=1.0, fallback="search:" + str(e)[:80], s=time.perf_counter() - t)
        return out
    out["decodes"] = res["decoder_evaluations"]
    lhv = archive_hv_loss(res) if w_hv > 0 else None
    lp = None
    if w_p > 0:
        CO = _paths.certified_oracle()
        fsc = res["forecast_scenario"]

        def oracle_fn(rr):
            if cached is not None:
                return cached
            o = CO.certified_preference_oracle(fsc.workflow, fsc, res["forecast_carbon"], res["truth_carbon"],
                                               rr, CO.OracleConfig())
            out["oracle_rec"] = o
            return o
        try:
            lp = archive_preference_regret(res, [rho], oracle_fn)["mean"]
        except RuntimeError as e:
            out.update(Q=1.0, fallback="oracle:" + str(e)[:80], s=time.perf_counter() - t, L_HV=lhv)
            return out
    q = (w_hv * lhv if lhv is not None else 0.0) + (w_p * lp if lp is not None else 0.0)
    out.update(Q=float(q), L_HV=lhv, L_pref=lp, archive=res["forecast_archive_size"],
               truth_front=len(res["truth_front"]), s=time.perf_counter() - t)
    return out


POOL_SIZE = 2048


def train_pool(n_windows: int) -> np.ndarray:
    return np.unique(np.linspace(0, n_windows - 1, POOL_SIZE).round().astype(int))


def _with_cache(cache, jobs, keys, outs_fn):
    jobs = [j[:11] + (cache.get(k) if k[-1] is not None else None,) + tuple(j[12:]) for j, k in zip(jobs, keys)]
    outs = outs_fn(jobs)
    hits = sum(1 for j in jobs if j[11] is not None)
    for k, o in zip(keys, outs):
        rec = o.pop("oracle_rec", None)
        if rec is not None and k[-1] is not None:
            cache[k] = rec
    return outs, hits


def resolve_warm(cfg, seed, diagmode):
    """Initialisation source.  Frozen: none.  Diagnostic: cfg["warm_start"].  Amendment A1: PtO seed s from
    cfg["warm_dir"], sha256-verified against its MANIFEST.json.  Every other combination fails closed."""
    amend = cfg.get("amendment")
    if amend not in (None, "A1") or (amend and diagmode):
        raise SystemExit(f"FAIL-CLOSED: bad amendment {amend!r}")
    warm = cfg.get("warm_start")
    if warm and not diagmode:
        raise SystemExit("FAIL-CLOSED: warm start outside diagnostic mode")
    if amend == "A1":
        if seed not in range(42, 72):
            raise SystemExit("FAIL-CLOSED: A1 uses confirmatory seeds 42..71 only")
        wd = Path(cfg["warm_dir"]); warm = str(wd / f"seed{seed}" / "selected_checkpoint.pt")
        want = json.loads((wd / "MANIFEST.json").read_text())["sha256"][f"seed{seed}"]
        if hashlib.sha256(Path(warm).read_bytes()).hexdigest() != want:
            raise SystemExit(f"FAIL-CLOSED: PtO seed {seed} checkpoint hash mismatch")
    return amend, warm


def train_run(method, r, seed, data, cfg, sigma_f, sigma_r, out_dir, pool, cache=None):
    import torch
    from forecasting.model import CarbonLSTM
    from decision_focused.reinforce import gaussian_forecast_log_prob
    substream_seed, select_checkpoint = _campaign()
    if not torch.cuda.is_available():
        raise SystemExit("FAIL-CLOSED: CUDA not available; CPU training is prohibited")
    dev = torch.device("cuda:0")
    rq, _, _, rho_kind = METHODS[method]
    H, slack = int(cfg["H"]), int(cfg["slack"])
    pop, it = cfg["train_search"]
    M, V = int(cfg["train_windows_per_epoch"]), int(cfg["val_windows"])
    diagmode = bool(cfg.get("diagnostic", False))
    amend, warm = resolve_warm(cfg, seed, diagmode)
    arm = cfg.get("arm", "")
    baseline = cfg.get("baseline", "zero")
    if baseline not in ("zero", "loo") or (baseline != "zero" and not diagmode):
        raise SystemExit("FAIL-CLOSED: non-frozen baseline outside diagnostic mode")
    log_grads = bool(cfg.get("log_grads", False))
    epochs, bs = int(B.TRAIN["epochs"]), int(B.TRAIN["global_batch"])
    smoke = bool(cfg.get("smoke", False))
    if smoke:
        epochs = 2                                   # engineering smoke only; never used as evidence
    cache = {} if cache is None else cache
    (Xtr, Ytr), (Xva, Yva) = data
    S = {k: substreams(rq, seed, k, diagmode, substream_seed) for k in ("model_init", "minibatch_order", "forecast_noise", "scheduler_search",
                                                   "checkpoint_validation_forecast", "checkpoint_validation_scheduler")}
    torch.manual_seed(S["model_init"] % (2 ** 63)); torch.cuda.manual_seed_all(S["model_init"] % (2 ** 63))
    model = CarbonLSTM(B.LSTM["input_dim"], B.LSTM["hidden_dim"], H, 3).to(dev)
    if warm:
        model.load_state_dict(torch.load(warm, map_location=dev))
    opt = torch.optim.Adam(model.parameters(), lr=B.TRAIN["learning_rate"], weight_decay=B.TRAIN["weight_decay"])
    cmax = float(B.C_MAX)
    order = np.random.default_rng(S["minibatch_order"])
    pref_rng = np.random.default_rng(1_000_000 + seed)          # frozen online preference rule
    vidx = np.linspace(0, len(Xva) - 1, V).astype(int)
    vrho = np.random.default_rng(S["checkpoint_validation_scheduler"]).dirichlet(np.ones(4), size=V)
    fams = B.WORKFLOWS
    tpool = train_pool(len(Xtr))
    records, states, diag = [], {}, {"fallbacks": [], "samples": 0, "decodes": 0, "oracle_cache_hits": 0}
    t0 = time.time()
    gsample = 0

    def noise(base, *idx):
        g = torch.Generator(device=dev); g.manual_seed(_sub(base, *idx) % (2 ** 63))
        return torch.randn((H, 3), generator=g, device=dev)

    def validate(epoch):
        model.eval()
        with torch.no_grad():
            xv = torch.tensor(Xva / cmax, dtype=torch.float32, device=dev)
            muv = torch.cat([model(xv[i:i + 1024]) for i in range(0, len(xv), 1024)])
            vr = float(torch.sqrt(torch.mean((cmax * torch.sigmoid(muv) - torch.tensor(Yva, dtype=torch.float32, device=dev)) ** 2)))
            jobs, keys = [], []
            for j, wi in enumerate(vidx):
                y = muv[wi] + float(sigma_f) * noise(S["checkpoint_validation_forecast"], r, j)
                chat = (cmax * torch.sigmoid(y)).cpu().numpy().astype(float)
                rho = FIXED_RHO if rho_kind == "fixed" else (vrho[j].tolist() if rho_kind else None)
                jobs.append((method, fams[j % len(fams)], r, chat, Yva[wi], H, slack, pop, it,
                             _sub(S["checkpoint_validation_scheduler"], r, j), rho, None))
                keys.append(("VAL", int(wi), fams[j % len(fams)], r, tuple(rho) if rho else None))
        vouts, _ = _with_cache(cache, jobs, keys, lambda js: list(pool.map(sample_quality, js)))
        vq = float(np.mean([o["Q"] for o in vouts]))
        return {"criterion": CRITERIA[method], "scope": "model_selection_validation", "uses_test": False,
                "uses_H1": False, "uses_H5": False, "epoch": epoch, "value": ALPHA * vr / sigma_r + BETA * vq,
                "val_rmse": vr, "val_mean_Q": vq, "val_fallbacks": sum(1 for o in vouts if o["fallback"]),
                "elapsed_s": time.time() - t0}

    epoch0 = validate(0) if warm else None
    gradlog = []
    params = [q for q in model.parameters() if q.requires_grad]
    for epoch in range(1, epochs + 1):
        model.train()
        gl = []
        ppos = order.permutation(len(tpool))[:M]
        for b0 in range(0, M, bs):
            bpos = ppos[b0:b0 + bs]
            bidx = tpool[bpos]
            x = torch.tensor(Xtr[bidx] / cmax, dtype=torch.float32, device=dev)
            y_true = torch.tensor(Ytr[bidx], dtype=torch.float32, device=dev)
            mu = model(x)
            ys, jobs, keys = [], [], []
            for k in range(len(bidx)):
                y = (mu[k] + float(sigma_f) * noise(S["forecast_noise"], r, epoch, b0, k)).detach()
                ys.append(y)
                chat = (cmax * torch.sigmoid(y)).cpu().numpy().astype(float)
                rho = FIXED_RHO if rho_kind == "fixed" else (pref_rng.dirichlet(np.ones(4)).tolist() if rho_kind else None)
                fam = fams[int(bpos[k]) % len(fams)]
                jobs.append((method, fam, r, chat, Ytr[bidx[k]], H, slack, pop, it,
                             _sub(S["scheduler_search"], r, epoch, b0, k), rho, None))
                keys.append(("TRAIN", int(bidx[k]), fam, r, tuple(rho) if rho else None))
            gsample += len(bidx)
            outs, hits = _with_cache(cache, jobs, keys, lambda js: list(pool.map(sample_quality, js)))
            diag["oracle_cache_hits"] += hits
            opt.zero_grad()
            pred = torch.sqrt(torch.mean((cmax * torch.sigmoid(mu) - y_true) ** 2) + 1e-12) / sigma_r
            logps = torch.stack([gaussian_forecast_log_prob(mu[k], sigma_f, ys[k]) for k in range(len(bidx))])
            qs = torch.tensor([o["Q"] for o in outs], dtype=logps.dtype, device=dev)
            if baseline == "loo" and len(qs) > 1:
                b = (qs.sum() - qs) / (len(qs) - 1)
            else:
                b = torch.zeros_like(qs)                 # frozen b = 0
            rl = BETA * torch.mean((qs - b) * logps)
            if log_grads:
                gp = torch.autograd.grad(ALPHA * pred, params, retain_graph=True)
                gr = torch.autograd.grad(rl, params, retain_graph=True)
                fp = torch.cat([g.reshape(-1) for g in gp]); fr = torch.cat([g.reshape(-1) for g in gr])
                gl.append((float(fp.norm()), float(fr.norm()),
                           float(torch.dot(fp, fr) / (fp.norm() * fr.norm() + 1e-30))))
            loss = ALPHA * pred + rl
            loss.backward(); opt.step()
            diag["samples"] += len(outs); diag["decodes"] += sum(int(o.get("decodes", 0)) for o in outs)
            diag["fallbacks"] += [(epoch, b0, k, o["fallback"]) for k, o in enumerate(outs) if o["fallback"]]
        # ---- validation criterion (VAL only)
        rec = validate(epoch)
        if gl:
            a = np.asarray(gl)
            gradlog.append({"epoch": epoch, "pred_norm": float(a[:, 0].mean()), "rl_norm": float(a[:, 1].mean()),
                            "cosine": float(a[:, 2].mean()), "steps": len(gl)})
        records.append(rec)
        buf = io.BytesIO(); torch.save(model.state_dict(), buf); states[epoch] = buf.getvalue()
        print(json.dumps({"method": method, "r": r, "seed": seed, **rec}), flush=True)
    sel = select_checkpoint(method, records)
    pre = ("SMOKE__" if smoke else "") + (f"DIAG__{arm}__" if diagmode else "") + ("A1__" if amend else "")
    od = Path(out_dir) / (pre + f"{method}__r{r}__seed{seed}")
    od.mkdir(parents=True, exist_ok=True)
    ck = states[int(sel["epoch"])]
    (od / "selected_checkpoint.pt").write_bytes(ck)
    meta = {"method_id": method, "rq": rq, "heldout_region_index": r, "seed": seed, "config": cfg,
            "sigma_f": sigma_f, "sigma_R": sigma_r, "binding_hash": B.binding_hash(),
            "selected_epoch": int(sel["epoch"]), "selected_value": float(sel["value"]),
            "selected_checkpoint_sha256": hashlib.sha256(ck).hexdigest(), "records": records,
            "train_samples": diag["samples"], "train_decodes": diag["decodes"],
            "train_fallback_count": len(diag["fallbacks"]), "oracle_cache_hits": diag["oracle_cache_hits"],
            "diagnostic": diagmode, "arm": arm, "baseline": baseline, "warm_start": warm, "amendment": amend,
            "epoch0_reference": epoch0, "gradlog": gradlog, "M": M,
            "smoke": smoke, "train_pool_size": int(len(tpool)), "epochs_run": epochs, "train_fallbacks": diag["fallbacks"][:200],
            "code_sha": os.environ.get("CARBONLGMH_CODE_SHA"), "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "seconds": time.time() - t0, "test_access": False}
    (od / "training_record.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv):
    """argv: <data_dir> <out_dir> <config.json> <plan.json>; plan = [[method, r, seed], ...] run in order."""
    t_start = time.time()
    data_dir, out_dir, cfg_path = argv[0], argv[1], argv[2]
    raw = json.loads(Path(argv[3]).read_text())
    plan = [(e[0], int(e[1]), int(e[2]), (e[3] if len(e) > 3 else {})) for e in raw]
    cfg0 = json.loads(Path(cfg_path).read_text())
    for m, r, s, ov in plan:
        ok_seed = s >= 1000 if cfg0.get("diagnostic") else s in range(42, 72)
        if m not in METHODS or r not in (0, 1, 2) or not ok_seed or (ov and not cfg0.get("diagnostic")):
            raise SystemExit(f"FAIL-CLOSED: bad plan entry {(m, r, s, ov)}")
    cfg = json.loads(Path(cfg_path).read_text())
    for k in ("H", "slack", "train_search", "train_windows_per_epoch", "val_windows", "workers", "sigma_f"):
        if k not in cfg:
            raise SystemExit(f"FAIL-CLOSED: config missing {k}")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("FAIL-CLOSED: CUDA not available; CPU training is prohibited")
    _, tr = realdata.load_split(data_dir, "TRAIN")
    _, va = realdata.load_split(data_dir, "MODEL_SELECTION_VALIDATION")
    H = int(cfg["H"])
    sr = realdata.sigma_r(tr, H)
    Xtr, Ytr, _ = realdata.windows(tr, horizon=H)
    Xva, Yva, _ = realdata.windows(va, horizon=H)
    budget = float(cfg.get("session_budget_s", 41_000))
    longest, status, caches = 0.0, [], {}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as pool:
        for m, r, s, ov in plan:
            left = budget - (time.time() - t_start)
            if left < 1.5 * longest:
                status.append({"method": m, "r": r, "seed": s, "arm": ov.get("arm"), "status": "SKIPPED_SESSION_BUDGET", "left_s": left})
            else:
                t = time.time()
                try:
                    rc = dict(cfg, **ov)
                    if "M" in ov:
                        rc["train_windows_per_epoch"] = ov["M"]
                    meta = train_run(m, r, s, ((Xtr, Ytr), (Xva, Yva)), rc, float(cfg["sigma_f"]), sr, out_dir, pool,
                                     caches.setdefault(r, {}))
                    status.append({"method": m, "r": r, "seed": s, "arm": ov.get("arm"), "status": "DONE", "selected_epoch": meta["selected_epoch"],
                                   "seconds": meta["seconds"], "fallbacks": meta["train_fallback_count"]})
                except Exception as e:                   # recorded and re-queued by the operator; never hidden
                    status.append({"method": m, "r": r, "seed": s, "arm": ov.get("arm"), "status": "FAILED", "err": repr(e)[:400]})
                longest = max(longest, time.time() - t)
            (Path(out_dir) / "plan_status.json").write_text(json.dumps(status, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
