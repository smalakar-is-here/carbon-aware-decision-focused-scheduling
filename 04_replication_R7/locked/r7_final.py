"""R7 final study (plan V2). Usage, from ~/CARBONLGMH_R7/final:
  r7_final.py train CFG      fit on 2022-01..2024-06, tune on 2024-07..12; reads only files that end 2025-06-30
  r7_final.py score CFG S    dry run on the pilot period 2025-01..06
  r7_final.py score CFG F    final period 2025-07..2026-11; refuses to run unless LOCK.sha256 verifies"""
import sys, os, gzip, json, time, pickle, hashlib
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, multiprocessing as mp, torch, torch.nn as nn, r7_engine as G
LAG, H, SEEDS, DL, GAM, ALPHA = 72, 72, [42, 43, 44, 45, 46], [0, 6, 24], [.05, .1, .15], .05
CUT = {"ridge": .2, "pto": .1, "persistence": .4}; LEARN = ["pto", "spo_l1", "spo_l0"]; Z3 = ["50Hertz", "Amprion", "TransnetBW"]
CFG = {"main": (Z3, 627.), "oc394": (Z3, 394.), "oc860": (Z3, 860.), "four": (["50Hertz", "Amprion", "TenneT", "TransnetBW"], 627.), "uk": (["UK"], None)}
ONLY = {"only_" + z: i for i, z in enumerate(Z3)}      # one area at a time: main forecasts, all machines in that area
def verify_lock():
    L = [l.split(None, 1) for l in open("LOCK.sha256") if l.strip()]; assert len(L) >= 8, "lock is incomplete"
    for h, f in L: assert hashlib.sha256(open(f.strip().lstrip("*"), "rb").read()).hexdigest() == h, "changed after the lock: " + f
def load(name, final):
    s = json.load(gzip.open(f"../data/{name}_until_2025-06-30.json.gz"))
    if final:
        verify_lock(); n = json.load(gzip.open(f"../data/{name}_final_2025-07_2026-11.json.gz"))
        if name == "smard":
            for k, v in n.items(): s.setdefault(k, {}).update(v)
        else: s.update(n)
    return s
def matrix(cfg, final):
    zones, oc = CFG[cfg]; ix = pd.date_range("2021-12-27", "2026-11-30 23:00" if final else "2025-06-30 23:00", freq="h", tz="UTC")
    if cfg == "uk":
        q = pd.Series(load("uk_national", final), dtype=float); q.index = pd.to_datetime(q.index, utc=True); return pd.DataFrame({"UK": q.sort_index().resample("h").mean().reindex(ix).interpolate(limit=6)})
    EF = dict(lignite=1119., hard_coal=860., gas=394., other_conv=oc, nuclear=0., wind_off=0., wind_on=0., solar=0., hydro=0., biomass=0., other_ren=0.); s = load("smard", final); out = {}
    for z in zones:
        f = pd.DataFrame({k: pd.Series({pd.Timestamp(int(t), unit="ms", tz="UTC"): v for t, v in s[z + "|" + k].items()}, dtype=float).reindex(ix) for k in EF if z + "|" + k in s})
        miss = f.drop(columns="nuclear", errors="ignore").isna().any(axis=1); f["nuclear"] = f["nuclear"].fillna(0.) if "nuclear" in f else 0.
        ci = sum(f[k].fillna(0.) * EF[k] for k in f) / f.sum(axis=1, min_count=1); ci[miss] = np.nan; print(z, "missing hours", int(ci.isna().sum())); out[z] = ci.interpolate(limit=6)
    return pd.DataFrame(out)
def feats(M, ix, o):
    x = np.stack([M[i - LAG:i] for i in o]); t = ix[o]; h = t.hour.values / 24 * 2 * np.pi; w = t.dayofweek.values / 7 * 2 * np.pi; y = t.dayofyear.values / 366 * 2 * np.pi
    return x, np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h), np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w), np.sin(y), np.cos(y)], 1)
class Net(nn.Module):
    def __init__(s, z): super().__init__(); s.z = z; s.l = nn.LSTM(z, 64, batch_first=True); s.h = nn.Linear(74, H * z)
    def forward(s, x, c): return s.h(torch.cat([s.l(x)[0][:, -1], c], 1)).view(-1, H, s.z)
def spo(ch, ct):
    oh = lambda a: nn.functional.one_hot(a.argmin(1), a.shape[1]).to(a.dtype); zt = oh(ct); zs = oh(2 * ch.detach() - ct)
    return ((ct - 2 * ch) * zs + 2 * ch * zt - ct * zt).sum(1).mean()
def train(a):
    kind, seed, F, Q = a; torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed); xm, xs, ys = F[0].mean(), F[0].std(), F[2].mean(); T = lambda v: torch.tensor(v, dtype=torch.float32)
    X, C, Y = T((F[0] - xm) / xs), T(F[1]), T(F[2] / ys); Xq, Cq, Yq = T((Q[0] - xm) / xs), T(Q[1]), T(Q[2] / ys)
    lam = {"pto": None, "spo_l1": 1., "spo_l0": 0.}[kind]; EP = 40; warm = EP // 3; net = Net(Y.shape[2]); op = torch.optim.Adam(net.parameters(), lr=3e-3); best = (np.inf, None, -1)
    def loss(p, y, ep):
        m = ((p - y) ** 2).mean()
        return m if lam is None or ep < warm else spo(p.clamp(min=.05).mean(1), y.mean(1)) + lam * m
    for ep in range(EP):
        if ep == warm and lam is not None: best = (np.inf, None, -1)
        for b in np.array_split(rng.permutation(len(X)), int(np.ceil(len(X) / 256))):
            op.zero_grad(); l = loss(net(X[b], C[b]), Y[b], ep); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.); op.step()
        with torch.no_grad(): v = float(loss(net(Xq, Cq), Yq, ep))
        if v < best[0]: best = (v, {k: q.clone() for k, q in net.state_dict().items()}, ep)
    return kind, seed, {k: v.numpy() for k, v in best[1].items()}, best[2]
def gmat(A, n): return np.concatenate([((A[0] - n[0]) / n[1]).reshape(len(A[0]), -1), A[1], np.ones((len(A[0]), 1))], 1)
def predict(m, A):
    xm, xs, ys = m["norm"]; nz = A[0].shape[2]; torch.set_num_threads(1); P = {"persistence": np.tile(A[0][:, -24:], (1, 3, 1))[None], "ridge": np.clip((gmat(A, m["norm"]) @ m["ridge"] * ys).reshape(-1, H, nz), 1., 1200.)[None]}
    for k, S in m["nets"].items():
        R = []
        for sd in S:
            net = Net(nz); net.load_state_dict({q: torch.tensor(v) for q, v in sd.items()}); net = net.double().eval()
            with torch.no_grad(): R.append(np.clip(net(torch.tensor((A[0] - xm) / xs), torch.tensor(A[1])).numpy() * ys, 1., 1200.))
        P[k] = np.stack(R)
    return P
def starts(m, per):
    M, ix = m.values, m.index; wk, seed = (pd.date_range("2025-01-06", "2025-06-23", freq="7D", tz="UTC"), 20261224) if per == "S" else (pd.date_range("2025-07-07", "2026-11-23", freq="7D", tz="UTC"), 20261225)
    rng = np.random.default_rng(seed); so = []
    for i, w in enumerate(wk):
        for dd in (rng.integers(0, 3), rng.integers(3, 5)): so.append((i, ix.get_loc(w) + int(dd) * 24 + int(rng.integers(0, 24))))
    k = [(w, i) for w, i in so if i + H <= len(M) and not np.isnan(M[i - LAG:i + H]).any()]; print("starts drawn", len(so), "usable", len(k), "weeks", len({w for w, _ in k})); return map(np.array, zip(*k))
def do_train(cfg):
    t0 = time.time(); m = matrix(cfg, False); M, ix = m.values, m.index; at = lambda s: ix.get_loc(pd.Timestamp(s, tz="UTC")); ok = lambda o: np.array([i for i in o if not np.isnan(M[i - LAG:i + H]).any()])
    f = lambda o: feats(M, ix, o) + (np.stack([M[i:i + H] for i in o]),); F = f(ok(np.arange(at("2022-01-01"), at("2024-07-01") - H + 1, 5))); Q = f(ok(np.arange(at("2024-07-01"), at("2025-01-01") - H + 1, 5)))
    n = (F[0].mean(), F[0].std(), F[2].mean()); X = gmat(F, n); best = None
    for a in (1, 10, 100, 1e3, 1e4):
        reg = a * np.eye(X.shape[1]); reg[-1, -1] = 0; B = np.linalg.solve(X.T @ X + reg, X.T @ (F[2] / n[2]).reshape(len(X), -1)); e = ((np.clip((gmat(Q, n) @ B * n[2]).reshape(-1, H, M.shape[1]), 1., 1200.) - Q[2]) ** 2).mean()
        if best is None or e < best[0]: best = (e, a, B)
    learn = ["pto"] if cfg == "uk" else LEARN      # with one location SPO+ has nothing to rank
    with mp.get_context("fork").Pool(7) as p: res = p.map(train, [(k, s, F, Q) for k in learn for s in SEEDS], chunksize=1)
    d = {"norm": n, "ridge": best[2], "penalty": best[1], "nets": {k: [r[2] for r in res if r[0] == k] for k in learn}}; PQ = predict(d, Q); d["q"] = {}
    for k in CUT:
        d["q"][k] = [np.sort((Q[2] - p).reshape(-1, M.shape[1]), 0)[min(Q[2].size // M.shape[1], int(np.ceil((Q[2].size // M.shape[1] + 1) * (1 - ALPHA)))) - 1] for p in PQ[k]]
    os.makedirs("models", exist_ok=True); pickle.dump(d, open(f"models/{cfg}.pkl", "wb")); print(cfg, "penalty", best[1], "epochs", {k: [r[3] for r in res if r[0] == k] for k in learn}, "s", round(time.time() - t0))
    ref = {"main": "../out2/forecasts.npz", "four": "../out/forecasts.npz"}.get(cfg)
    if ref:
        z = np.load(ref); w, i = starts(m, "S"); PS = predict(d, feats(M, ix, i)); assert (z["origin"] == i).all()
        dm = max(max(abs(PS[k] - z[k + "__s"]).max(), abs(PQ[k] - z[k + "__q"]).max()) for k in PS); print("REPRODUCES PILOT FORECASTS: max abs diff", dm, "PASS" if dm < 1e-9 else "FAIL"); assert dm < 1e-9
def job(a):
    i, w = a; d = X["wf"][i]; t = d["dur"], d["pw"], X["vz"] if X["vz"] is not None else d["vz"], d["ptr"], d["pi"], d["pc"]; tr = X["Y"][w]; out = np.zeros(len(d["topo"]), np.int64); R = []
    for D in DL:
        L, U, kL = G.bounds(d["topo"], *t, tr, D, G.SLOT); tub = d["tub"] + D * G.SLOT
        for g in GAM:
            B = L + g * max(0., U - L); J = G.bank(d["order"], d["topo"], *t, tr, D, kL, G.SLOT, B, G.W)
            for (k, kind, p, s, P) in X["arms"]:
                o = G.decide(d["order"], d["topo"], *t, P[w], D, G.SLOT, B * (p if kind == "cut" else 1.), out); r, ok, ms, e = G.score(out, o, d["topo"], *t, tr, G.SLOT, B, *J, tub, G.W); R.append((i, w, D, g, k, kind, p, s, r, ok, ms / 3600, e, o, B))
    return R
def do_score(cfg, per):
    global X; t0 = time.time(); base = "main" if cfg in ONLY else cfg; m = matrix(base, per == "F"); w, i = starts(m, per); M = m.values; Y = np.maximum(1., np.stack([M[j:j + H] for j in i])); mod = pickle.load(open(f"models/{base}.pkl", "rb")); P = predict(mod, feats(M, m.index, i)); c = slice(None)
    if cfg in ONLY: c = slice(ONLY[cfg], ONLY[cfg] + 1)
    arms = []
    for k in P:
        for s in range(len(P[k])):
            p = P[k][s]; arms.append((k, "raw", 1., s, np.maximum(1., p)[..., c].copy()))
            if k in CUT: arms += [(k, "margin", ALPHA, s, np.clip(p + mod["q"][k][s], 1., 1200.)[..., c].copy()), (k, "cut", CUT[k], s, np.maximum(1., p)[..., c].copy())]
    Y = Y[..., c].copy(); arms.append(("truth", "raw", 1., 0, Y)); wf = pickle.load(open("../out/workflows.pkl" if cfg == "four" else "../out2/workflows.pkl", "rb")); X = dict(wf=wf, Y=Y, arms=arms, vz=np.zeros(6, np.int64) if Y.shape[2] == 1 else None)
    J = [(a, b) for b in range(len(Y)) for a in range(len(wf))]; J.sort(key=lambda a: -len(wf[a[0]]["topo"])); job(min(J, key=lambda a: len(wf[a[0]]["topo"])))
    with mp.get_context("fork").Pool(7) as p: R = [r for x in p.imap_unordered(job, J, chunksize=1) for r in x]
    d = pd.DataFrame(R, columns="wf w D gamma fc kind par seed r feas mk co2 start B".split()).sort_values(["wf", "w", "D", "gamma", "fc", "kind", "seed"]).reset_index(drop=True); d["week"] = w[d.w.values]; os.makedirs("rows", exist_ok=True); d.to_pickle(f"rows/{cfg}_{per}.pkl.gz")
    print(cfg, per, "rows", len(d), "latest finish h", round(d.mk.max(), 1), "forecast rmse", {k: round(float(np.sqrt(((v[..., c] - Y) ** 2).mean())), 1) for k, v in P.items()}, "s", round(time.time() - t0), flush=True)
    if per == "S" and cfg in ("main", "four"):
        o = pd.read_pickle("../out2/pilot_rows.pkl.gz" if cfg == "main" else "../out/pilot_rows.pkl.gz"); k = "wf w D gamma fc kind par seed".split(); q = d.merge(o, on=k, suffixes=("", "_o")); print("  against pilot rows: matched", len(q), "of", len(d), "max|dR| %.3g feasibility mismatches %d" % ((q.r - q.r_o).abs().max(), (q.feas != q.feas_o).sum()))
        if cfg == "main": assert len(q) == len(d) and (q.r - q.r_o).abs().max() < 1e-9
if __name__ == "__main__":
    torch.set_num_threads(1); do_train(sys.argv[2]) if sys.argv[1] == "train" else do_score(sys.argv[2], sys.argv[3])
