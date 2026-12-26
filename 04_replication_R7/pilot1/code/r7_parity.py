"""Parity: (A) stored R6-A rows, delay 0, 60 s slots; (B) original R1/R2 Python code on shifted 1-hour traces, N=24/60, V=8.
Reads the old TRAIN split only."""
import sys, time, numpy as np, pandas as pd
sys.dont_write_bytecode = True
CODE, ROWS = sys.argv[1:3]; sys.path.insert(0, CODE)
import r7_engine as G, r6_common as R
from dataclasses import replace
C, p21, p22, p2b = R.C, R.p21, R.p22, R.p2b; R.install_tie_rule()
def conv(b):
    dur = np.array([[p21.task_execution_time(t, v) for v in b.vms] for t in b.tasks]); pr = [list(t.predecessors) for t in b.tasks]
    return G.make(dur, [v.power_kw for v in b.vms], range(b.num_vms), pr, [[t.data_in[p] * 8. / 100. for p in t.predecessors] for t in b.tasks])
def tup(d): return d["dur"], d["pw"], d["vz"], d["ptr"], d["pi"], d["pc"]
def r7(d, true, hats, gam, D, slot):
    a = tup(d); L, U, kL = G.bounds(d["topo"], *a, true, D, slot); B = L + gam * max(0., U - L)
    J, tn, ts, en, es = G.bank(d["order"], d["topo"], *a, true, D, kL, slot, B, G.W); out = np.zeros(len(d["topo"]), np.int64); res = []
    for h in hats:
        k = G.decide(d["order"], d["topo"], *a, h, D, slot, B, out)
        res.append(G.score(out, k, d["topo"], *a, true, slot, B, J, tn, ts, en, es, d["tub"] + D * slot, G.W) + (k, "".join(map(str, out))))
    return B, res
t0 = time.time(); X, Y = C.load_all(CODE + "/TRAIN_NW_BY_BB_gCO2_per_kWh.csv"); nf, sp = C.split_indices(len(X)); z = np.load(CODE + "/predictions.npz")
o = pd.read_csv(ROWS, dtype={"assignment": str}); o = o[o.arm.isin(["pto", "ridge", "persistence", "patchtf_pto", "oracle"])]
P = {"pto": np.stack([z[f"main__lstm_pto__{s}"] for s in C.SEEDS]), "patchtf_pto": np.stack([z[f"main__patchtf_pto__{s}"] for s in C.SEEDS]), "ridge": z["main__ridge__0"][None], "persistence": z["main__persistence__0"][None], "oracle": Y[None]}
print("stored arms used:", sorted(o.arm.unique())); mx = mb = 0.; mf = ma = n = 0
for (t, g, w), q in o.groupby(["topology", "gamma", "window"]):
    d = conv(C.base_instance(t)) if (t not in globals().setdefault("cache", {})) else cache[t]; cache[t] = d
    B, res = r7(d, np.maximum(1., Y[sp + w]), [np.maximum(1., P[a][min(s, len(P[a]) - 1), sp + w]) for a, s in zip(q.arm, q.seed_idx)], g, 0, 60.)
    for (r, ok, ms, e, k, s), x in zip(res, q.itertuples()):
        n += 1; mx = max(mx, abs(r - x.r_bar)); mb = max(mb, abs(B - x.budget)); mf += ok != (str(x.feasible) in ("True", "1")); ma += s.zfill(30) != str(x.assignment).zfill(30)
print("A. rows %d max|dR| %.3g max|dB| %.3g feasibility mismatches %d assignment mismatches %d" % (n, mx, mb, mf, ma)); bad = mx > 1e-9 or mf or n == 0
rng = np.random.default_rng(5); mx = 0.; mf = n = 0
for N in (24, 60):
    for t in C.TOPOLOGIES:
        b = replace(p21.generate_synthetic_dag(t, N, 8, 11), slot_sec=3600.); b = replace(b, tasks=tuple(replace(x, work=x.work * 60) for x in b.tasks)); d = conv(b)
        true = np.maximum(1., 300 + 200 * np.sin(np.arange(72)[:, None] / 24 * 6.283 + np.arange(8)) + rng.normal(0, 40, (72, 8))); hat = np.maximum(1., true + rng.normal(0, 60, true.shape))
        for k in (0, 5):
            I = lambda m: p2b.replace_instance_carbon(b, m[k:]); ti = I(true); L, U = p21.compute_carbon_bounds(ti)[:2]; B = L + .1 * max(0, U - L)
            bk = p2b.build_oracle_bank(ti, B); s = p22.CarbonAwareHEFT(.5).schedule(I(hat), B); y = R.r2.score_strict(s, ti, B, bk, R.rc.makespan_upper_bound(ti))
            _, res = r7(d, true[k:], [hat[k:]], .1, 0, 3600.); r = res[0]; mx = max(mx, abs(r[0] - y["r_bar"]), abs(r[3] - y["realised_carbon_gco2e"]) / 1e3); mf += r[1] != y["feasible"]; n += 1
            # shifted start inside the engine equals an unshifted run on the cut trace
            a = np.zeros(N, np.int64); m, e, okk = G.schedule(.5, d["order"], d["topo"], *tup(d), hat, k, 3600., B, a); mf += list(a) != list(s.assignment); mx = max(mx, abs(m - s.makespan) / 1e3, abs(e - s.carbon_gco2e) / 1e3)
print("B. cases %d max diff %.3g mismatches %d" % (n, mx, mf)); bad = bad or mx > 1e-9 or mf
print("PARITY", "FAIL" if bad else "PASS", "%.0f s" % (time.time() - t0)); sys.exit(int(bool(bad)))
