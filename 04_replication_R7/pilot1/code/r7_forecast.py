"""R7 data matrix, forecasters and calibration-period forecasts. Uses nothing after 2025-06-30.
Fit 2022-01..2024-06; Q = 2024-07..2024-12 (ridge penalty, early stopping, conformal quantiles); S = 2025-01..2025-06 (pilot scoring)."""
import sys, os, gzip, json, time, numpy as np, pandas as pd
import multiprocessing as mp
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import torch, torch.nn as nn
D, OUT = sys.argv[1:3]; LAG, H = 72, 72; SEEDS = [42, 43, 44, 45, 46]
# g/kWh, direct: UBA Climate Change 16/2026, Table 4 (lignite, hard coal, gas); renewables and nuclear 0. other_conv: ASSUMPTION, mean of hard coal and gas.
EF = dict(lignite=1119., hard_coal=860., gas=394., other_conv=627., nuclear=0., wind_off=0., wind_on=0., solar=0., hydro=0., biomass=0., other_ren=0.)
def matrix():
    s = json.load(gzip.open(D + "/smard_until_2025-06-30.json.gz")); ix = pd.date_range("2021-12-27", "2025-06-30 23:00", freq="h", tz="UTC"); out = {}; rep = {}
    for z in ["50Hertz", "Amprion", "TenneT", "TransnetBW"]:
        f = pd.DataFrame({k: pd.Series({pd.Timestamp(int(t), unit="ms", tz="UTC"): v for t, v in s[z + "|" + k].items()}, dtype=float).reindex(ix) for k in EF if z + "|" + k in s})
        g = f.drop(columns="nuclear", errors="ignore"); miss = g.isna().any(axis=1); f["nuclear"] = f["nuclear"].fillna(0.) if "nuclear" in f else 0.
        gen = f.sum(axis=1, min_count=1); ci = sum(f[k].fillna(0.) * EF[k] for k in f) / gen; ci[miss] = np.nan; rep[z] = int(ci.isna().sum()); out[z] = ci.interpolate(limit=6)
    m = pd.DataFrame(out); print("hours", len(m), "missing before fill", rep, "after", m.isna().sum().to_dict()); print(m.describe().round(0).to_string()); return m
def feats(M, ix, o):
    x = np.stack([M[i - LAG:i] for i in o]); t = ix[o]; h = t.hour.values / 24 * 2 * np.pi; w = t.dayofweek.values / 7 * 2 * np.pi; y = t.dayofyear.values / 366 * 2 * np.pi
    return x, np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h), np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w), np.sin(y), np.cos(y)], 1)
class Net(nn.Module):
    def __init__(s, z): super().__init__(); s.z = z; s.l = nn.LSTM(z, 64, batch_first=True); s.h = nn.Linear(74, H * z)
    def forward(s, x, c): return s.h(torch.cat([s.l(x)[0][:, -1], c], 1)).view(-1, H, s.z)
def spo(ch, ct):
    """SPO+ on horizon-mean intensity. All locations hold the same VMs, so the R1 LP puts all energy in the cleanest one; energy cancels in the paper's normaliser."""
    oh = lambda a: nn.functional.one_hot(a.argmin(1), a.shape[1]).to(a.dtype); zt = oh(ct); zs = oh(2 * ch.detach() - ct)
    return ((ct - 2 * ch) * zs + 2 * ch * zt - ct * zt).sum(1).mean()
def train(a):
    kind, seed, F, Q, mats = a; torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed); t0 = time.time()
    xm, xs, ys = F[0].mean(), F[0].std(), F[2].mean(); T = lambda v: torch.tensor(v, dtype=torch.float32)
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
    net.load_state_dict(best[1]); net = net.double().eval()
    with torch.no_grad(): P = [np.clip(net(torch.tensor((x - xm) / xs), torch.tensor(c)).numpy() * ys, 1., 1200.) for x, c in mats]
    return kind, seed, P, best[2], time.time() - t0
if __name__ == "__main__":
    t0 = time.time(); m = matrix(); M = m.values; ix = m.index; assert ix.max() < pd.Timestamp("2025-07-01", tz="UTC")
    ok = lambda o: np.array([i for i in o if not np.isnan(M[i - LAG:i + H]).any()]); at = lambda s: ix.get_loc(pd.Timestamp(s, tz="UTC"))
    fit = ok(np.arange(at("2022-01-01"), at("2024-07-01") - H + 1, 5)); qo = ok(np.arange(at("2024-07-01"), at("2025-01-01") - H + 1, 5))
    rng = np.random.default_rng(20261224); so = []
    wk = pd.date_range("2025-01-06", "2025-06-23", freq="7D", tz="UTC")   # Monday weeks whose windows end by 30 June
    for i, w in enumerate(wk):
        for k, dd in enumerate((rng.integers(0, 3), rng.integers(3, 5))): so.append((i, ix.get_loc(w) + int(dd) * 24 + int(rng.integers(0, 24))))
    so = [(w, i) for w, i in so if i + H <= len(M) and not np.isnan(M[i - LAG:i + H]).any()]; sw, si = map(np.array, zip(*so))
    f = lambda o: feats(M, ix, o) + (np.stack([M[i:i + H] for i in o]),); F, Q, S = f(fit), f(qo), f(si); print("origins fit/Q/S", len(fit), len(qo), len(si), "weeks", len(set(sw)))
    pred = {"persistence": [np.tile(x[:, -24:], (1, 3, 1))[None] for x in (Q[0], S[0])]}
    xm, xs, ys = F[0].mean(), F[0].std(), F[2].mean(); g = lambda A: np.concatenate([((A[0] - xm) / xs).reshape(len(A[0]), -1), A[1], np.ones((len(A[0]), 1))], 1); X = g(F); R = []
    for a in (1, 10, 100, 1e3, 1e4):
        reg = a * np.eye(X.shape[1]); reg[-1, -1] = 0; B = np.linalg.solve(X.T @ X + reg, X.T @ (F[2] / ys).reshape(len(X), -1)); h = lambda A: np.clip((g(A) @ B * ys).reshape(-1, H, 4), 1., 1200.); R.append((((h(Q) - Q[2]) ** 2).mean(), a, h(Q), h(S)))
    b = min(R, key=lambda r: r[0]); print("ridge penalty", b[1]); pred["ridge"] = [b[2][None], b[3][None]]
    with mp.get_context("fork").Pool(7) as p: res = p.map(train, [(k, s, F, Q, [(Q[0], Q[1]), (S[0], S[1])]) for k in ("pto", "spo_l1", "spo_l0") for s in SEEDS], chunksize=1)
    for k in ("pto", "spo_l1", "spo_l0"):
        r = [q for q in res if q[0] == k]; pred[k] = [np.stack([q[2][j] for q in r]) for j in (0, 1)]; print(k, "best epochs", [q[3] for q in r], "train s", [round(q[4]) for q in r])
    print("%-12s %8s %8s | %8s %8s | S-period rank accuracy of cleanest location (hourly)" % ("arm", "Q bias", "Q rmse", "S bias", "S rmse"))
    for k, (q, s) in pred.items(): print("%-12s %8.1f %8.1f | %8.1f %8.1f | %.3f" % (k, (q - Q[2]).mean(), np.sqrt(((q - Q[2]) ** 2).mean()), (s - S[2]).mean(), np.sqrt(((s - S[2]) ** 2).mean()), (s.argmin(-1) == S[2].argmin(-1)).mean()))
    np.savez_compressed(OUT + "/forecasts.npz", week=sw, origin=si, Yq=Q[2], Ys=S[2], **{k + "__" + n: v[j] for k, v in pred.items() for j, n in enumerate(("q", "s"))}); m.to_csv(OUT + "/ci_until_2025-06-30.csv.gz"); print("seconds", round(time.time() - t0))
