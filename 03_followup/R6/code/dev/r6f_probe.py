"""Diagnostic probe (not a result): CP-SAT status / time vs deterministic budget on a few R6-F instances."""
import sys, time, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import r6_common as R
C = R.C
R.install_tie_rule()
X, Y = C.load_all("/home/user/CARBONLGMH/data/TRAIN_NW_BY_BB_gCO2_per_kWh.csv")
npz = np.load("/tmp/H200_RUN_2026-12-18_R5_SOTA_SUITE/results/r5_train/predictions.npz")
budgets = [float(x) for x in sys.argv[1].split(",")]
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 30
out = []
for topo in ["chain", "diamond", "wide", "layered"]:
    base = R.p21.generate_synthetic_dag(topology=topo, num_tasks=NT, num_vms=6, rng_seed=700 + C.TOPOLOGIES.index(topo))
    i = 70
    true = R.p2b.replace_instance_carbon(base, Y[i])
    lo, hi = R.p21.compute_carbon_bounds(true)[:2]
    B = lo + 0.10 * (hi - lo)
    hat = R.p2b.replace_instance_carbon(base, npz["main__lstm_pto__42"][i])
    heft = R.p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat, B)
    for dt in budgets:
        a, info = R.cpsat_schedule(hat, B, det_time=dt, hint=list(heft.assignment))
        ev = R.p21.evaluate_assignment(hat, a, B)
        out.append({"N": NT, "topo": topo, "det": dt, "status": info["status"], "dec": info["decision"], "wall": round(info["wall_s"], 2),
                    "obj": info.get("objective"), "bound": info.get("bound"), "heft_carbon": heft.carbon_gco2e, "heft_ms": heft.makespan,
                    "cp_carbon": ev.carbon_gco2e, "cp_ms": ev.makespan, "B": B, "model_carbon": info.get("model_carbon_g")})
        print(json.dumps(out[-1]), flush=True)
