"""Timing-only pilot (engineering; no regret value is computed or printed). TRAIN window 7 (not a design window)."""
import sys, time, json
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "code/03_SHARED/runtime/01_DFL/core")
import numpy as np
from rq_campaign import realdata, scenarios, bindings as B

def one(a):
    fam, pop, it = a
    import torch
    from decision_focused.production import execute_forecast_population_search
    from optimization.carbonlgmh_scheduler import HybridConfig
    _, tr = realdata.load_split("data", "TRAIN"); _, Y, _ = realdata.windows(tr, horizon=72)
    sc = scenarios.build_scenario(fam, Y[7], Y[7], horizon=72, slack=24)
    t = time.perf_counter()
    try:
        r = execute_forecast_population_search(torch.as_tensor(Y[7]), sc.carbon.realised, sc, HybridConfig(population_size=pop, iterations=it), 99)
        d = r["decoder_evaluations"]
    except RuntimeError as e:
        d = "fail: " + str(e)[:100]
    return {"fam": fam, "pop": pop, "it": it, "s": round(time.perf_counter() - t, 1), "decodes": d}

def orc(fam):
    from rq_campaign.evaluate import _oracle_unit
    _, tr = realdata.load_split("data", "TRAIN"); _, Y, _ = realdata.windows(tr, horizon=72)
    t = time.perf_counter(); r = _oracle_unit((fam, 7, Y[7], 72, [(0.25,)*4]))
    return {"fam": fam, "oracle_s": round(time.perf_counter() - t, 1), "status": r[0]["status"]}

if __name__ == "__main__":
    budgets = [tuple(map(int, b.split("x"))) for b in sys.argv[1].split(",")]
    with ProcessPoolExecutor(5) as p:
        for x in p.map(orc, B.WORKFLOWS): print(json.dumps(x), flush=True)
        for x in p.map(one, [(f, a, b) for (a, b) in budgets for f in B.WORKFLOWS]): print(json.dumps(x), flush=True)
