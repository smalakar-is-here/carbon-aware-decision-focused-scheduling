"""Non-outcome feasibility and throughput benchmark (DR-07; D-22 horizon rule).

TRAIN windows only; seasonal-naive persistence as forecast (no model, no method
comparison, no VAL/TEST).  Per unit (H, family, held-out region, window) it records:
Greedy-CA-ST success, frozen CarbonLGMH search initialisation success at the frozen
30 x 33 budget, decoder calls and wall time, certified-oracle status and time for the
fixed preference rho = (0.25,)*4, and optionally reduced-budget search times.

usage: python -m rq_campaign.benchmark <data_dir> <out_jsonl> <shard> <n_shards> [windows_per_shard]
"""
from __future__ import annotations

import json
import sys
import time
import traceback

import numpy as np

from . import _paths
from . import bindings as B
from . import realdata, scenarios
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler, HybridConfig

HORIZONS = {24: 12, 72: 24}          # H -> deadline slack (72 uses the frozen suite's "medium" 24)
REDUCED = ((10, 10), (20, 20))       # (population, iterations) throughput probes
GRID = 200                           # evenly spaced TRAIN windows


def persistence(x_hist: np.ndarray, H: int) -> np.ndarray:
    reps = int(np.ceil(H / x_hist.shape[0]))
    return np.tile(x_hist, (reps, 1))[:H]


def units(tr: np.ndarray, shard: int, n_shards: int, per_shard: int):
    out = []
    for H in HORIZONS:
        X, Y, starts = realdata.windows(tr, history=B.HISTORY, horizon=H)
        grid = np.linspace(0, len(starts) - 1, GRID).astype(int)
        mine = grid[shard::n_shards][:per_shard]
        for w in mine:
            for fam in B.WORKFLOWS:
                for r in (None, 0, 1, 2):
                    out.append((H, fam, r, int(w), X[w], Y[w], int(starts[w])))
    return out


def run_unit(H, fam, r, w, x, y, start):
    CO = _paths.certified_oracle()
    rec = {"H": H, "family": fam, "heldout_region": r, "window": w, "train_start_row": start}
    sc = scenarios.build_scenario(fam, persistence(x, H), y, heldout_region=r, horizon=H, slack=HORIZONS[H])
    rec["deadline"] = next(iter(sc.workflow.tasks.values())).deadline
    rec["n_machines"] = len(sc.machines)
    t = time.perf_counter()
    try:
        _paths.greedy_ca_st(sc)
        rec["greedy_ok"] = True
    except RuntimeError as e:
        rec["greedy_ok"] = False
        rec["greedy_err"] = str(e)[:120]
    rec["greedy_s"] = time.perf_counter() - t
    for pop, it in ((30, 33),) + REDUCED:
        key = f"search_{pop}x{it}"
        t = time.perf_counter()
        try:
            run = CarbonLGMHScheduler(sc, HybridConfig(population_size=pop, iterations=it), seed=1000 + w).run()
            rec[key] = {"ok": True, "decodes": int(run.decoder_evaluations), "archive": len(run.archive),
                        "init_attempts": getattr(run, "initialization_attempts", None),
                        "s": time.perf_counter() - t}
        except RuntimeError as e:
            rec[key] = {"ok": False, "err": str(e)[:120], "s": time.perf_counter() - t}
        if pop != 30 and not rec["search_30x33"]["ok"]:
            break
    t = time.perf_counter()
    try:
        o = CO.certified_preference_oracle(sc.workflow, sc, sc.carbon.forecast, sc.carbon.realised,
                                           [0.25] * 4, CO.OracleConfig())
        rec["oracle"] = {"status": o["status"], "accepted": bool(o["accepted_for_regret"]),
                         "gap": o["relative_gap"], "s": time.perf_counter() - t}
    except Exception as e:  # recorded, never silently dropped
        rec["oracle"] = {"status": "EXCEPTION", "err": str(e)[:120], "s": time.perf_counter() - t}
    return rec


def main(argv):
    data_dir, out, shard, n_shards = argv[0], argv[1], int(argv[2]), int(argv[3])
    per = int(argv[4]) if len(argv) > 4 else 10
    _, tr = realdata.load_split(data_dir, "TRAIN")
    with open(out, "w") as f:
        for u in units(tr, shard, n_shards, per):
            try:
                rec = run_unit(*u)
            except Exception:
                rec = {"H": u[0], "family": u[1], "heldout_region": u[2], "window": u[3],
                       "fatal": traceback.format_exc()[-400:]}
            rec["binding_hash"] = B.binding_hash()
            f.write(json.dumps(rec) + "\n")
            f.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
