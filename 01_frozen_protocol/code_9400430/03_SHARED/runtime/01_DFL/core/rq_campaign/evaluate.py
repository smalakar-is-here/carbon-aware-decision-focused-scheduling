"""TEST-wave evaluation for the frozen H1/H5 endpoints (run only after all training is complete).

D-25 (declared before TEST is unsealed):
* Test windows: W = 52, start rows s_k = 167 k (k = 0..51) of TEST; history TEST[s:s+24],
  target TEST[s+24 : s+24+H].  The 167-h stride rotates weekday and hour.
* Deployment forecast: point forecast c_hat = C_MAX * sigmoid(mu_theta(h)) (no sampling).
* Search: frozen 30 x 33; seed = SeedSequence(substream(rq, seed, "scheduler_search"), TEST tag,
  family, r, k) - identical across methods of the same RQ (common random numbers).
* Evaluation scenario: all six machines (r only selects the trained DFL model).
* Oracle: certified F24 MILP per (family, window, rho).  Because every forecast is <= C_MAX and
  B = C_MAX*U2, the forecast budget row can never bind, so X_true(c_hat, c) = X_true(c): the
  oracle value does not depend on c_hat and is cached per (family, window, rho).
* H1 = mean over the 128 frozen Dirichlet(1,1,1,1) vectors (seed 20260924) of the mean over
  windows of F25; H5 = max over the 84 denominator-6 lattice vectors of the window mean.
  Frozen F25 code path (production.archive_preference_regret); an empty truth front gives 1.
* D-27: a non-accepted oracle is retried with 300 s, then 1800 s without presolve (same gap).
* Oracle not accepted / undefined for any required (family, window, rho) -> the run endpoint is
  NA (frozen protocol section 3).  No imputation.
* Secondary (labelled, OD-3): R_dep - archive member chosen on forecast values only
  (argmin g_rho(forecast_normalized), ties forecast f1 then index), scored on truth against the
  same oracle value; truth-infeasible or truth-budget-violating deployment scores 1.

usage:
  python -m rq_campaign.evaluate oracle <data_dir> <H> <out.jsonl> <shard> <n_shards>
  python -m rq_campaign.evaluate runs <data_dir> <H> <oracle_dir> <ckpt_root> <out_dir> <jobs.json> [A2]
  python -m rq_campaign.evaluate table <eval_dir> <out.csv> [UB|LB]
"""
from __future__ import annotations

import glob
import hashlib
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import bindings as B
from . import realdata, scenarios

W, STRIDE = 52, 167
SLACK = {24: 12, 72: 24}
FIXED_RHO = (0.25, 0.25, 0.25, 0.25)
# D-27 (pre-registered before TEST unseal): retry ladder for a non-accepted certified oracle.
# Acceptance gap (1e-6) and the MILP are unchanged; only solve effort / presolve differ.
LADDER = ({}, {"time_limit_seconds": 300.0}, {"time_limit_seconds": 1800.0, "presolve": False})
CAMPAIGN = Path(__file__).resolve().parents[4] / "campaign"


def h1_vectors():
    from decision_focused.preference import sample_preferences
    return [tuple(float(x) for x in v) for v in sample_preferences(np.ones(4), 128, seed=20260924)]


def h5_vectors():
    return [tuple(c / 6 for c in comb) for comb in itertools.product(range(7), repeat=4) if sum(comb) == 6]


PTO_RTAG = 3   # scheduler-seed region tag for PtO (r is None); regions are 0..2, SeedSequence needs >= 0


def rho_key(v):
    """Unit-record key of a rho: the oracle rounds rho to 12 decimals (see runs_main)."""
    return ",".join(repr(round(float(x), 12)) for x in v)


def all_rhos():
    return sorted(set(h1_vectors()) | set(h5_vectors()) | {FIXED_RHO})


def manifest_hash(vs):
    return hashlib.sha256(json.dumps([list(v) for v in vs]).encode()).hexdigest()


def test_windows(te, H):
    starts = [STRIDE * k for k in range(W)]
    if starts[-1] + B.HISTORY + H > te.shape[0]:
        raise RuntimeError("test window layout exceeds TEST")
    X = np.stack([te[s:s + B.HISTORY] for s in starts])
    Y = np.stack([te[s + B.HISTORY:s + B.HISTORY + H] for s in starts])
    return X, Y, starts


def _oracle_unit(args):
    from . import _paths
    fam, k, y, H, rhos = args
    CO = _paths.certified_oracle()
    sc = scenarios.build_scenario(fam, y, y, heldout_region=None, horizon=H, slack=SLACK[H])
    out = []
    for rho in rhos:
        t = time.perf_counter()
        tries = []
        for cfg in LADDER:                     # D-27: same certified oracle and acceptance gap, more solve effort
            try:
                o = CO.certified_preference_oracle(sc.workflow, sc, sc.carbon.forecast, sc.carbon.realised,
                                                   list(rho), CO.OracleConfig(**cfg))
                rec = {k_: o[k_] for k_ in ("status", "accepted_for_regret", "z_tilde", "UB", "LB", "relative_gap")}
            except Exception as e:
                rec = {"status": "EXCEPTION", "accepted_for_regret": False, "err": str(e)[:160]}
            tries.append({"cfg": cfg, "status": rec["status"], "accepted": bool(rec.get("accepted_for_regret"))})
            if rec.get("accepted_for_regret") or rec["status"] == "UNDEFINED_EMPTY_TRUTH_FEASIBLE_DOMAIN":
                break
        rec.update(family=fam, window=k, rho=list(rho), s=time.perf_counter() - t, tries=tries)
        out.append(rec)
    return out


def oracle_main(data_dir, H, out, shard, n_shards, workers=4):
    _, te = realdata.load_split(data_dir, "TEST", allow_test=True)
    _, Y, _ = test_windows(te, H)
    rhos = all_rhos()
    units = [(f, k) for f in B.WORKFLOWS for k in range(W)][shard::n_shards]
    with ProcessPoolExecutor(workers) as pool, open(out, "w") as fh:
        for recs in pool.map(_oracle_unit, [(f, k, Y[k], H, rhos) for f, k in units]):
            for r in recs:
                fh.write(json.dumps(r) + "\n")
            fh.flush()


def load_oracle(oracle_dir):
    cache = {}
    for p in glob.glob(os.path.join(oracle_dir, "**", "*.jsonl"), recursive=True):
        for line in open(p):
            r = json.loads(line)
            cache[(r["family"], int(r["window"]), tuple(round(x, 12) for x in r["rho"]))] = r
    return cache


# Amendment A2 (owner decision 2026-12-09, before any run was evaluated on TEST; see
# 00_CONTROL/TEST_ORACLE_RESIDUAL_NA_FINDING_2026-12-09.md).  Opt-in: without it the frozen NA rule is unchanged.
A2_MAX_GAP = 1e-5


def a2_admit(o):
    """A2: a record not accepted after D-27 is admitted iff final status OPTIMAL, finite LB <= UB and
    relative gap <= A2_MAX_GAP.  Returns (primary record with z~ = UB, sensitivity record with z~ = LB) or None."""
    if not o or o.get("accepted_for_regret") or o.get("status") != "OPTIMAL":
        return None
    ub, lb, gap = o.get("UB"), o.get("LB"), o.get("relative_gap")
    if ub is None or lb is None or gap is None:
        return None
    ub, lb, gap = float(ub), float(lb), float(gap)
    if not (np.isfinite(ub) and np.isfinite(lb) and np.isfinite(gap)) or lb > ub or gap > A2_MAX_GAP:
        return None
    prim = dict(o, accepted_for_regret=True, z_tilde=ub, a2="UB")
    sens = dict(o, accepted_for_regret=True, z_tilde=lb, a2="LB")
    return prim, sens


def apply_a2(ok):
    """Map {rho: oracle record} -> same map with A2-admitted records replaced by the primary (UB) record
    carrying the LB sensitivity record under '_a2_lb'."""
    out = {}
    for key, o in ok.items():
        adm = a2_admit(o)
        out[key] = o if adm is None else dict(adm[0], _a2_lb=adm[1])
    return out


def _f25_rdep(res, rho, o, archive_preference_regret, g_rho):
    o = {k_: v for k_, v in o.items() if k_ != "_a2_lb"}
    f25 = archive_preference_regret(res, [rho], lambda _r, o=o: o)["mean"]
    z = float(o["z_tilde"]); den = max(1 - z, 1e-8)
    ent = res["truth_archive_all"]
    if not ent:
        return f25, 1.0
    e = min(ent, key=lambda e: (g_rho(e["forecast_normalized"], rho), e["forecast_objectives"][0], e["archive_index"]))
    if (not e["truth_feasible"]) or e["truth_budget_violation"]:
        return f25, 1.0
    return f25, float(np.clip((g_rho(e["truth_normalized"], rho) - z) / den, 0, 1))


def _run_unit(args):
    """One (run, family, window): search on the point forecast, F25 and R_dep for all rhos."""
    import torch
    from decision_focused.production import execute_forecast_population_search, archive_preference_regret
    from decision_focused.preference import g_rho
    from optimization.carbonlgmh_scheduler import HybridConfig
    fam, k, chat, y, H, sseed, oracle = args
    sc = scenarios.build_scenario(fam, chat, y, heldout_region=None, horizon=H, slack=SLACK[H])
    try:
        res = execute_forecast_population_search(torch.as_tensor(chat), sc.carbon.realised, sc,
                                                 HybridConfig(population_size=30, iterations=33), sseed)
        failed = None
    except RuntimeError as e:
        res, failed = {"A_true": [], "truth_archive_all": []}, str(e)[:120]
    f25, rdep, na, a2 = {}, {}, [], {}
    for key, o in oracle.items():
        rho = list(key)
        if not o.get("accepted_for_regret"):
            na.append(key); continue
        f25[key], rdep[key] = _f25_rdep(res, rho, o, archive_preference_regret, g_rho)
        if "_a2_lb" in o:
            fl, rl = _f25_rdep(res, rho, o["_a2_lb"], archive_preference_regret, g_rho)
            a2[",".join(map(repr, key))] = {"f25_lb": fl, "rdep_lb": rl}
    u = {"family": fam, "window": k, "search_failed": failed, "decodes": res.get("decoder_evaluations"),
         "f25": {",".join(map(repr, kk)): v for kk, v in f25.items()},
         "rdep": {",".join(map(repr, kk)): v for kk, v in rdep.items()}, "na": len(na)}
    if a2:
        u["a2"] = a2
    return u


def _point_forecasts(ckpt, X, H):
    import torch
    from forecasting.model import CarbonLSTM
    if not torch.cuda.is_available():
        raise SystemExit("FAIL-CLOSED: CUDA not available")
    m = CarbonLSTM(B.LSTM["input_dim"], B.LSTM["hidden_dim"], H, 3).cuda()
    m.load_state_dict(torch.load(ckpt, map_location="cuda"))
    m.eval()
    with torch.no_grad():
        mu = m(torch.tensor(X / B.C_MAX, dtype=torch.float32, device="cuda"))
        return (B.C_MAX * torch.sigmoid(mu)).cpu().numpy().astype(np.float64)


def _rq_of(method):
    return "RQ2" if method.startswith("RQ2") else "RQ1"


def aggregate_model(units, h1v, h5v):
    """Per (model, family): H1 = mean_rho128 mean_k F25; H5 = max_lattice84 mean_k F25; NA if any oracle NA."""
    na = sum(u["na"] for u in units)
    if na or len(units) != W:
        return {"h1": None, "h5": None, "h1_rdep": None, "h5_rdep": None, "na_units": na, "n_windows": len(units)}
    def endpoint(field, vs, agg, lb=False):
        def val(u, v):
            key = rho_key(v)
            if lb and key in u.get("a2", {}):
                return u["a2"][key][field + "_lb"]
            return u[field][key]
        per_rho = [np.mean([val(u, v) for u in units]) for v in vs]
        return float(agg(per_rho))
    out = {"h1": endpoint("f25", h1v, np.mean), "h5": endpoint("f25", h5v, np.max),
           "h1_rdep": endpoint("rdep", h1v, np.mean), "h5_rdep": endpoint("rdep", h5v, np.max),
           "na_units": 0, "n_windows": len(units),
           "search_failures": sum(1 for u in units if u["search_failed"])}
    n_a2 = sum(len(u.get("a2", {})) for u in units)
    if n_a2:                                     # Amendment A2 sensitivity: z~ = LB for A2-admitted records only
        out.update(a2_records=n_a2,
                   h1_a2lb=endpoint("f25", h1v, np.mean, True), h5_a2lb=endpoint("f25", h5v, np.max, True),
                   h1_rdep_a2lb=endpoint("rdep", h1v, np.mean, True), h5_rdep_a2lb=endpoint("rdep", h5v, np.max, True))
    return out


def runs_main(data_dir, H, oracle_dir, ckpt_root, out_dir, jobs_path, workers=4, amendment=None):
    """jobs = [{"method", "r", "seed", "ckpt"}]; ckpt relative to ckpt_root.  r is None for PtO.
    amendment: None (frozen NA rule) or "A2" (gap-bounded acceptance, see A2_MAX_GAP)."""
    if amendment not in (None, "A2"):
        raise SystemExit(f"unknown amendment {amendment!r}")
    from .dfl import _sub
    if str(CAMPAIGN) not in sys.path:
        sys.path.insert(0, str(CAMPAIGN))
    from rng_mapping import substream_seed
    _, te = realdata.load_split(data_dir, "TEST", allow_test=True)
    X, Y, _ = test_windows(te, H)
    oracle = load_oracle(oracle_dir)
    rhos = [tuple(round(x, 12) for x in v) for v in all_rhos()]
    h1v, h5v = h1_vectors(), h5_vectors()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(Path(jobs_path).read_text())
    with ProcessPoolExecutor(workers) as pool:
        for job in jobs:
            m, r, seed = job["method"], job["r"], int(job["seed"])
            dest = out / f"{m}__r{r}__seed{seed}.json"
            if dest.exists():
                continue
            t0 = time.time()
            chat = _point_forecasts(os.path.join(ckpt_root, job["ckpt"]), X, H)
            base = substream_seed(_rq_of(m), seed, "scheduler_search")
            rtag = PTO_RTAG if r is None else int(r)
            fam_res = {}
            for fi, fam in enumerate(B.WORKFLOWS):
                args = []
                for k in range(W):
                    ok = {rh: oracle.get((fam, k, rh), {}) for rh in rhos}
                    if amendment == "A2":
                        ok = apply_a2(ok)
                    args.append((fam, k, chat[k], Y[k], H, _sub(base, 7_000_001, fi, rtag, k), ok))
                units = list(pool.map(_run_unit, args))
                fam_res[fam] = {"endpoints": aggregate_model(units, h1v, h5v), "units": units}
            rec = {"method_id": m, "heldout_region_index": r, "seed": seed, "H": H, "ckpt": job["ckpt"],
                   "oracle_manifest_sha256": manifest_hash(all_rhos()), "seconds": time.time() - t0,
                   "code_sha": os.environ.get("CARBONLGMH_CODE_SHA"), "families": fam_res}
            if amendment:
                rec["amendment"] = amendment
                rec["a2_max_gap"] = A2_MAX_GAP
            dest.write_text(json.dumps(rec))
            print(json.dumps({"done": dest.name, "s": round(rec["seconds"], 1),
                              "h1": {f: v["endpoints"]["h1"] for f, v in fam_res.items()}}), flush=True)


def build_runs_csv(eval_dir, out_csv, a2_variant="UB"):
    """Frozen run table for statistics/rq1_rq2_statistics.py (PtO, trained once per seed, is replicated
    across the three held-out-region blocks because its evaluation scenario does not depend on r).
    a2_variant="LB": Amendment A2 sensitivity table (z~ = LB for A2-admitted oracle records)."""
    if a2_variant not in ("UB", "LB"):
        raise ValueError(a2_variant)
    import csv
    rows = []
    for p in sorted(glob.glob(os.path.join(eval_dir, "**", "*.json"), recursive=True)):
        rec = json.loads(Path(p).read_text())
        if "families" not in rec:
            continue
        regs = [0, 1, 2] if rec["heldout_region_index"] is None else [int(rec["heldout_region_index"])]
        for fam, v in rec["families"].items():
            e = dict(v["endpoints"])
            if a2_variant == "LB" and e.get("a2_records"):
                for f_ in ("h1", "h5", "h1_rdep", "h5_rdep"):
                    e[f_] = e[f_ + "_a2lb"]
            for reg in regs:
                ok = e["h1"] is not None and e["h5"] is not None
                rows.append({"run_id": f"{rec['method_id']}__{fam}__region{reg}__seed{rec['seed']}",
                             "method_id": rec["method_id"], "workflow_family": fam, "heldout_region_index": reg,
                             "seed": rec["seed"], "completion_status": "COMPLETE" if ok else "NA_ENDPOINT",
                             "h1_expected_regret": e["h1"], "h5_worst_case_regret": e["h5"],
                             "h1_rdep_secondary": e["h1_rdep"], "h5_rdep_secondary": e["h5_rdep"],
                             "na_units": e["na_units"], "search_failures": e.get("search_failures"),
                             "a2_records": e.get("a2_records", 0), "amendment": rec.get("amendment", "")})
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "oracle":
        oracle_main(a[0], int(a[1]), a[2], int(a[3]), int(a[4]))
    elif cmd == "runs":
        runs_main(a[0], int(a[1]), a[2], a[3], a[4], a[5], amendment=a[6] if len(a) > 6 else None)
    elif cmd == "table":
        print(build_runs_csv(a[0], a[1], a[2] if len(a) > 2 else "UB"))
    else:
        raise SystemExit("unknown command")
