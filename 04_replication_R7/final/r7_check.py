"""Independent checks of the final main run. Reads locked files only; changes nothing.
1. Random final cells rescored with the ORIGINAL R1/R2/R4 Python code (no compiled engine), start delay handled by cutting the trace.
2. Statistics recomputed from the raw rows with plain numpy and a hand-written exact Wilcoxon distribution."""
import sys, pickle, time, numpy as np, pandas as pd
sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
import r7_final as F, r6_common as R
F.verify_lock(); p21, p22, p2b = R.p21, R.p22, R.p2b; R.install_tie_rule(); t0 = time.time()
d = pd.read_pickle("rows/main_F.pkl.gz"); wf = pickle.load(open("../out2/workflows.pkl", "rb")); mod = pickle.load(open("models/main.pkl", "rb"))
m = F.matrix("main", True); w, i = F.starts(m, "F"); M = m.values; P = F.predict(mod, F.feats(M, m.index, i)); Y = np.maximum(1., np.stack([M[j:j + 72] for j in i]))
def inst(x, tr):
    N, V = x["dur"].shape; pr = [list(map(int, x["pi"][x["ptr"][t]:x["ptr"][t + 1]])) for t in range(N)]; pc = [x["pc"][x["ptr"][t]:x["ptr"][t + 1]] for t in range(N)]; su = [[] for _ in range(N)]
    for t in range(N):
        for p in pr[t]: su[p].append(t)
    sp = np.array([13.5, 20.5] * 3) / 17.
    T = tuple(p21.DAGTask(t, float(x["dur"][t, 0] * sp[0]), tuple(pr[t]), tuple(sorted(su[t])), {p: float(c) * 100. / 8. for p, c in zip(pr[t], pc[t])}) for t in range(N))
    return p21.WorkflowInstance("r7", "real", T, tuple(p21.VMNode(v, float(sp[v]), float(x["pw"][v]), tuple(map(float, tr[:, x["vz"][v]])), 100.) for v in range(V)), 3600.)
rng = np.random.default_rng(99); small = [a for a, x in enumerate(wf) if len(x["topo"]) <= 110]; mx = mb = 0.; mf = ms = n = 0
for _ in range(36):
    a, b, D, g = int(rng.choice(small)), int(rng.integers(len(Y))), int(rng.choice([0, 6, 24], p=[.4, .4, .2])), float(rng.choice([.05, .1, .15])); tr = Y[b]; I = lambda z, k: inst(wf[a], z[k:])
    L = [p21.compute_carbon_bounds(I(tr, k))[0] for k in range(D + 1)]; k0 = int(np.argmin(L)); U = max(p21.compute_carbon_bounds(I(tr, 0))[1], L[k0] * 1.05 + 1e-6); B = L[k0] + g * max(0., U - L[k0]); C = []
    for k in {k0, 0}: s = p21.build_feasible_seed_schedule(I(tr, k), B); C.append((s.makespan + k * 3600., s.carbon_gco2e, s.feasible))
    for k in range(D + 1):
        for S in [p22.GreedyCAST()] + [p22.CarbonAwareHEFT(c) for c in (.9, .7, .5, .3, .1)]: s = S.schedule(I(tr, k), B); C.append((s.makespan + k * 3600., s.carbon_gco2e, s.feasible))
    C = np.array([c[:2] for c in C if c[2]]); lo, sp = C.min(0), np.maximum(C.max(0) + 1e-6 - C.min(0), 1e-9); Wt = np.array([[.1, .9], [.3, .7], [.5, .5], [.7, .3], [.9, .1]]); J = (((C - lo) / sp) @ Wt.T).min(0); tub = R.rc.makespan_upper_bound(I(tr, 0)) + D * 3600.
    q = d[(d.wf == a) & (d.w == b) & (d.D == D) & np.isclose(d.gamma, g)]; pick = q[q.seed == 0]
    for r in pick.itertuples():
        h = tr if r.fc == "truth" else np.maximum(1., P[r.fc][0][b]) if r.kind != "margin" else np.clip(P[r.fc][0][b] + mod["q"][r.fc][0], 1., 1200.); cap = B * (r.par if r.kind == "cut" else 1.); S = [p22.CarbonAwareHEFT(.5).schedule(I(h, k), cap) for k in range(D + 1)]
        X = np.array([(s.makespan + k * 3600., s.carbon_gco2e) for k, s in enumerate(S)]); ok = np.array([s.feasible for s in S])
        if ok.any(): z = X[ok]; v = ((X - z.min(0)) / np.maximum(z.max(0) - z.min(0), 1e-9)).mean(1); v[~ok] = np.inf
        else: v = X[:, 1]
        k = int(np.argmin(v)); e = p21.evaluate_assignment(I(tr, k), S[k].assignment, B); f = e.feasible; pt = np.array([e.makespan + k * 3600., e.carbon_gco2e]) if f else np.array([tub, B]); reg = np.maximum(0., Wt @ ((pt - lo) / sp) - J).mean()
        n += 1; mx = max(mx, abs(reg - r.r) / max(1., r.r)); mb = max(mb, abs(B - r.B) / B); mf += f != r.feas; ms += k != r.start
print("1. original-code rescoring: cells 36, schedules %d, max relative regret diff %.2g, max relative cap diff %.2g, feasibility mismatches %d, start mismatches %d  (%.0f s)" % (n, mx, mb, mf, ms, time.time() - t0), flush=True)
def exact_p(x):
    x = x[x != 0]; n = len(x); rk = np.empty(n); rk[np.argsort(abs(x))] = np.arange(1, n + 1); W = int(min(rk[x > 0].sum(), rk[x < 0].sum())); c = [1] + [0] * (n * (n + 1) // 2)
    for j in range(1, n + 1):
        for s in range(len(c) - 1, j - 1, -1): c[s] += c[s - j]
    return min(1., 2 * sum(c[:W + 1]) / 2 ** n)
d["fix"] = np.where(d.feas, d.r, 1.); out = []
for a, b in ((("ridge", "margin"), ("ridge", "raw")), (("ridge", "margin"), ("ridge", "cut")), (("spo_l1", "raw"), ("pto", "raw"))):
    f = lambda z: np.array([d.fix.values[(d.fc.values == z[0]) & (d.kind.values == z[1]) & (d.week.values == k)].mean() for k in range(73)]); x = f(a) - f(b); out.append((x.mean(), exact_p(x), (x < 0).sum(), (x > 0).sum()))
p = np.array([o[1] for o in out]); o3 = np.argsort(p); h = np.maximum.accumulate([min(1, (3 - j) * p[k]) for j, k in enumerate(o3)]); adj = dict(zip(o3, h))
for j, o in enumerate(out): print("2. Q%d mean %+.4f exact p %.3g Holm %.3g weeks better/worse %d/%d" % (j + 1, o[0], o[1], adj[j], o[2], o[3]))
