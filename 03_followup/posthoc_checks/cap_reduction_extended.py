"""Extends the cap-reduction grid of review_check.py below 0.50 (0.45 ... 0.25). EVAL/VAL_CAL only; TEST not read; nothing trained.
Usage: cap_reduction_extended.py CODE_DIR REVIEW_CHECK_ROWS OUT_CSV"""
import sys, os
A = sys.argv; sys.argv = [A[0], A[1], "", ""]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import review_check as rc
rc.H = [.45, .4, .35, .3, .25]
def job(j):
    for t in rc.G["arms"]:
        for k in list(rc.G["arms"][t]):
            if k not in rc.HARM: del rc.G["arms"][t][k]
    return rc.job(j)
if __name__ == "__main__":
    import multiprocessing as mp, pandas as pd, numpy as np
    rc.setup(); G = rc.G; jobs = [(t, g, w, 60.) for t in G["C"].TOPOLOGIES for g in rc.GAM for w in range(G["nf"], G["n"])]
    with mp.Pool(6, initializer=rc.setup) as p: rows = [r for c in p.imap_unordered(job, jobs, chunksize=4) for r in c]
    cols = "slot topology gamma window arm h seed r feas mk co2".split(); new = pd.DataFrame(rows, columns=cols); new.sort_values(cols[:7]).to_csv(A[3], index=False)
    old = pd.read_csv(A[2]); d = pd.concat([old[old.slot == 60], new]); ev = d[d.window >= G["sp"]]; val = d[d.window < G["sp"]]
    m = lambda x: x[x.arm.isin(rc.HARM)].groupby(["arm", "h"])
    vt = m(val).r.mean().unstack(); print("VAL_CAL regret\n", vt.round(4).to_string()); print("EVAL regret\n", m(ev).r.mean().unstack().round(4).to_string()); print("EVAL feasible\n", (100 * m(ev).feas.mean().unstack()).round(1).to_string())
    R = G["R"].rc
    def test(a, b):
        x = a.groupby(["topology", "gamma", "window"]).r.mean() - b.groupby(["topology", "gamma", "window"]).r.mean(); c = [v.tolist() for _, v in x.groupby(level=[0, 1])]
        q = R.holm([R.wilcoxon_p(v) for v in c]); return "%d/%d" % (sum(np.mean(v) < 0 and p < .05 for v, p in zip(c, q)), sum(np.mean(v) > 0 and p < .05 for v, p in zip(c, q)))
    s = lambda a, h: ev[(ev.arm == a) & (ev.h == h)]
    for a in rc.HARM[:-1]:
        h = float(vt.loc[a].idxmin()); hb = float(m(ev).r.mean().unstack().loc[a].idxmin()); cf = s(a.replace("tf_pto", "tf") + "_conf0.05", 1.)
        print("%s VAL_CAL choice %.2f: EVAL %.4f feas %.1f | vs pto %s | margins vs cut %s (margin %.4f) | EVAL-best %.2f %.4f" % (a, h, s(a, h).r.mean(), 100 * s(a, h).feas.mean(), test(s(a, h), s("pto", 1.)), test(cf, s(a, h)), cf.r.mean(), hb, s(a, hb).r.mean()))
