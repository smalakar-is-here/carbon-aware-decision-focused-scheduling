"""Pilot summary. Calibration-period data only; not a result. Margin level and cap cut are chosen on odd weeks and read on even weeks, and vice versa."""
import sys, numpy as np, pandas as pd
d = pd.read_pickle(sys.argv[1]); pd.set_option("display.width", 200)
print("rows", len(d), "workflows", d.wf.nunique(), "windows", d.w.nunique(), "weeks", d.week.nunique(), "latest finish h", round(d.mk.max(), 1), "infeasible true-trace %", round(100 * (1 - d[d.fc == "truth"].feas.mean()), 1))
c = d.drop_duplicates(["wf", "w", "D", "gamma"]); print("\npenalty regret if the cap is missed, quantiles 5/25/50/75/95/max:", c.ceil.quantile([.05, .25, .5, .75, .95, 1]).round(2).tolist())
print("cap range (U-L)/L median by delay:", ((c.U - c.L) / c.L).groupby(c.D).median().round(3).to_dict(), "| true-trace start delay mean h:", d[d.fc == "truth"].groupby("D").start.mean().round(1).to_dict())
d["odd"] = d.week % 2; P = []
for (fc, kind), g in d[d.kind != "raw"].groupby(["fc", "kind"]):
    m = g.groupby(["odd", "par"]).r.mean()
    for o in (0, 1):
        b = m[1 - o].idxmin(); print("chosen", fc, kind, "on half", 1 - o, "->", b); P.append(g[(g.odd == o) & (g.par == b)])
s = pd.concat([d[d.kind == "raw"]] + P); s["arm"] = s.fc + "/" + s.kind
s["cr"] = np.where(s.feas, s.r, 1.)      # alternative: a missed cap costs a fixed regret of 1
print("\nmean strict regret, median regret, % cap met, emissions vs truth arm %, by arm")
base = s[s.arm == "truth/raw"].co2.sum() / len(s[s.arm == "truth/raw"])
print(pd.DataFrame({"R": s.groupby("arm").r.mean(), "R if met": s[s.feas].groupby("arm").r.mean(), "fixed-penalty R": s.groupby("arm").cr.mean(), "feas%": 100 * s.groupby("arm").feas.mean(), "co2%": 100 * (s.groupby("arm").co2.mean() / base - 1), "finish h": s.groupby("arm").mk.mean()}).round(3).sort_values("R").to_string())
print("\nfeasible % by delay"); print((100 * s.groupby(["arm", "D"]).feas.mean().unstack()).round(1).to_string())
print("\nmain contrasts: weekly mean difference; projected 95% half-width for 74 weeks = 1.96*SD/sqrt(74) (assumes weeks independent)")
for name, a, b in (("Q1 ridge margin - raw", "ridge/margin", "ridge/raw"), ("Q2 ridge margin - cut", "ridge/margin", "ridge/cut"), ("Q3 spo_l1 - pto", "spo_l1/raw", "pto/raw")):
    for v in ("r", "cr"):
        w = s.groupby(["arm", "week", "wf", "D", "gamma"])[v].mean(); x = (w[a] - w[b]).groupby("week").mean(); sd = x.std(); pw = (w[a] - w[b]).groupby("wf").mean()
        print("  %-24s %-14s mean %+.4f SD %.4f half-width@74 %.4f | lag-1 corr %+.2f | largest workflow share of |diff| %.0f%%" % (name, "strict" if v == "r" else "fixed-penalty", x.mean(), sd, 1.96 * sd / 74 ** .5, x.autocorr(), 100 * pw.abs().max() / pw.abs().sum()))
