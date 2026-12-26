"""R7 analysis fixed before the lock. Usage: r7_final_report.py S|F"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
per = sys.argv[1]; pd.set_option("display.width", 220); rng = np.random.default_rng(7)
Q = [("Q1 Ridge+margin - Ridge", "ridge/margin", "ridge/raw"), ("Q2 Ridge+margin - Ridge+cut", "ridge/margin", "ridge/cut"), ("Q3 anchored SPO+ - LSTM PtO", "spo_l1/raw", "pto/raw")]
def load(c):
    d = pd.read_pickle(f"rows/{c}_{per}.pkl.gz"); d["arm"] = d.fc + "/" + d.kind; d["fix"] = np.where(d.feas, d.r, 1.); d["met"] = 100. * d.feas; return d
def weekly(d, v): return d.groupby(["arm", "week", "wf", "w", "D", "gamma"])[v].mean().groupby(["arm", "week"]).mean().unstack(0)
def boot(x, block=1):
    n = len(x); k = int(np.ceil(n / block)); s = rng.integers(0, n, (10000, k)); i = ((s[..., None] + np.arange(block)) % n).reshape(10000, -1)[:, :n]; return np.percentile(x[i].mean(1), [2.5, 97.5])
def pval(x): x = x[np.abs(x) > 1e-12]; return wilcoxon(x, method="exact").pvalue if len(x) else 1.
def holm(p):
    o = np.argsort(p); a = np.empty(len(p)); r = 0.
    for j, i in enumerate(o): r = max(r, min(1., (len(p) - j) * p[i])); a[i] = r
    return a
def main(d, tag, verdict):
    for v, nm in (("fix", "fixed-penalty regret (PRIMARY)" if verdict else "fixed-penalty regret"), ("r", "paper's strict regret")):
        W = weekly(d, v); q = [z for z in Q if z[1] in W and z[2] in W]; X = [(W[a] - W[b]).values for _, a, b in q]; p = [pval(x) for x in X]; h = holm(np.array(p)); print(f"[{tag}] {nm}, {len(W)} weeks")
        for (n, a, b), x, p0, p1 in zip(q, X, p, h):
            c, c4 = boot(x), boot(x, 4); s = "significant" if p1 < .05 else "no meaningful difference" if v == "fix" and c[0] > -.05 and c[1] < .05 else "inconclusive"
            print("  %-28s %+.4f  95%% CI [%+.4f, %+.4f]  4-week-block CI [%+.4f, %+.4f]  median %+.4f  p %.2g  Holm %.2g  weeks better/worse %d/%d  %s" % (n, x.mean(), *c, *c4, np.median(x), p0, p1, (x < 0).sum(), (x > 0).sum(), (s + (" (within +/-0.05)" if s == "significant" and c[0] > -.05 and c[1] < .05 else "")) if verdict else ""))
def table(d):
    g = d.groupby(["arm"]); t = pd.DataFrame({"fixed R": weekly(d, "fix").mean(), "strict R": weekly(d, "r").mean(), "cap met %": weekly(d, "met").mean(), "finish h": g.mk.mean()})
    b = d[d.arm == "truth/raw"].set_index(["wf", "w", "D", "gamma"]).co2; e = d.join(b.rename("b"), on=["wf", "w", "D", "gamma"]); t["co2 vs truth % (mean of ratios)"] = 100 * ((e.co2 / e.b).groupby(e.arm).mean() - 1); print(t.sort_values("fixed R").round(3).to_string())
if __name__ == "__main__":
    d = load("main"); print("PERIOD", per, "rows", len(d), "feasible with regret above 1: %.2f%%" % (100 * (d[d.feas].r > 1).mean())); main(d, "main", True); print(); table(d)
    print("\nBy delay, workflow group and season (secondary, no tests): mean weekly fixed-penalty difference")
    f = lambda q: "  ".join("%s %+.3f" % (n[:2], (weekly(q, "fix")[a] - weekly(q, "fix")[b]).mean()) for n, a, b in Q)
    for D in (0, 6, 24): print("  delay %2d h  " % D, f(d[d.D == D]))
    for g in (.05, .1, .15): print("  slack %.2f  " % g, f(d[d.gamma == g]))
    x = [[(lambda W: (W[a] - W[b]).mean())(weekly(d[d.wf != i], "fix")) for _, a, b in Q] for i in sorted(d.wf.unique())]; print("  leave one workflow out, range:", [(round(min(c), 3), round(max(c), 3)) for c in zip(*x)])
    print("\nother arms against LSTM PtO, fixed penalty"); W = weekly(d, "fix"); print((W.sub(W["pto/raw"], axis=0)).mean().round(3).to_dict())
    for c in ("four", "oc394", "oc860", "only_50Hertz", "only_Amprion", "only_TransnetBW", "uk"):
        if os.path.exists(f"rows/{c}_{per}.pkl.gz"): print(); q = load(c); main(q, c + " (secondary)", False); print("   cap met %:", weekly(q, "met").mean().round(1).to_dict())
