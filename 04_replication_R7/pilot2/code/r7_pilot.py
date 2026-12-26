"""R7 pilot scoring on 2025-01..2025-06 (calibration period). Not a result: checks code, run time and expected precision."""
import sys, os, time, pickle, numpy as np
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import multiprocessing as mp, pandas as pd, r7_engine as G
OUT, STRIDE = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
AL = [.05, .1, .2, .3]; ETA = [.1, .2, .3, .4, .5, .6, .7, .8, .9]; GAM = [.05, .1, .15]; DL = [0, 6, 24]; H3 = ["persistence", "ridge", "pto"]
z = np.load(OUT + "/forecasts.npz"); WF = pickle.load(open(OUT + "/workflows.pkl", "rb")); Ys = np.maximum(1., z["Ys"]); ARM = []
def q(p, y, a):
    r = np.sort((y - p).reshape(-1, y.shape[-1]), 0); n = len(r); return r[min(n, int(np.ceil((n + 1) * (1 - a)))) - 1]
for k in H3 + ["spo_l1", "spo_l0"]:
    s = z[k + "__s"]; Q = z[k + "__q"]
    for j in range(len(s)):
        ARM.append((k, "raw", 1., j, np.maximum(1., s[j])))
        if k in H3:
            ARM += [(k, "margin", a, j, np.clip(s[j] + q(Q[j], z["Yq"], a), 1., 1200.)) for a in AL]; ARM += [(k, "cut", e, j, np.maximum(1., s[j])) for e in ETA]
ARM.append(("truth", "raw", 1., 0, Ys))
def job(a):
    i, w = a; d = WF[i]; t = d["dur"], d["pw"], d["vz"], d["ptr"], d["pi"], d["pc"]; tr = Ys[w]; out = np.zeros(len(d["topo"]), np.int64); R = []; t0 = time.time()
    for D in DL:
        L, U, kL = G.bounds(d["topo"], *t, tr, D, G.SLOT); tub = d["tub"] + D * G.SLOT
        for g in GAM:
            B = L + g * max(0., U - L); J, tn, ts, en, es = G.bank(d["order"], d["topo"], *t, tr, D, kL, G.SLOT, B, G.W)
            ceil = np.mean([max(0., x[0] * ((tub - tn) / ts) + x[1] * ((B - en) / es) - j) for x, j in zip(G.W, J)])
            for (k, kind, p, s, P) in ARM:
                o = G.decide(d["order"], d["topo"], *t, P[w], D, G.SLOT, B * (p if kind == "cut" else 1.), out)
                r, ok, ms, e = G.score(out, o, d["topo"], *t, tr, G.SLOT, B, J, tn, ts, en, es, tub, G.W); R.append((i, w, D, g, k, kind, p, s, r, ok, ms / 3600, e, o, B, L, U, ceil))
    return R, time.time() - t0
if __name__ == "__main__":
    t0 = time.time(); J = [(i, w) for w in range(0, len(Ys), STRIDE) for i in range(len(WF))]; J.sort(key=lambda a: -len(WF[a[0]]["topo"])); job(min(J, key=lambda a: len(WF[a[0]]["topo"])))
    with mp.get_context("fork").Pool(7) as p: X = p.map(job, J, chunksize=1)
    d = pd.DataFrame([r for x, _ in X for r in x], columns="wf w D gamma fc kind par seed r feas mk co2 start B L U ceil".split()); d["week"] = z["week"][d.w.values]; d.to_pickle(OUT + "/pilot_rows.pkl.gz")
    print("rows", len(d), "jobs", len(J), "wall s", round(time.time() - t0), "cpu s", round(sum(t for _, t in X)), "max finish h", round(d.mk.max(), 1))
