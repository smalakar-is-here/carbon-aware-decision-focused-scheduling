"""Quick start: recompute the main results of the article from the stored result rows.
Usage (from the archive root):  python reproduce_key_results.py
Needs Python 3.10+, numpy, pandas, scipy. Takes about a minute. Exit code 0 means every value agrees with the article."""
import sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

bad = 0
def check(name, got, want, tol):
    global bad
    ok = abs(got - want) <= tol
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {name:<62} {got:>12.5g}   article {want:g}")

def holm(p):
    p = np.asarray(p); o = np.argsort(p); a = np.empty(len(p)); r = 0.0
    for j, i in enumerate(o):
        r = max(r, min(1.0, (len(p) - j) * p[i])); a[i] = r
    return a

print("1. Perfect information (M4C)")
d = pd.read_csv("01_frozen_protocol/m4c/results/M4C_RQ3_CONFIRMATORY_PAIRED_450.csv")
x = d.truth_carbon_clgmh - d.truth_carbon_greedy
check("pairs", len(x), 450, 0); check("CarbonLGMH emits less", (x < -1e-9).sum(), 0, 0)
check("CarbonLGMH emits more", (x > 1e-9).sum(), 384, 0); check("mean difference, gCO2e", x.mean(), 17.77, .005)

print("2. Multi-regime pairs (M4D)")
d = pd.read_csv("01_frozen_protocol/m4d/results/CarbonLGMH_M4D_PREINFERENCE/M4D_PRIMARY_PAIRED.csv")
x = (d.CarbonLGMH_truth_carbon - d.Greedy_truth_carbon)[d.paired_complete == 1].dropna()
check("completed pairs", len(x), 3990, 0); check("CarbonLGMH emits less", (x < -1e-9).sum(), 0, 0)
check("CarbonLGMH emits more", (x > 1e-9).sum(), 3502, 0); check("mean difference, gCO2e", x.mean(), 21.95, .005)

print("3. H1 and H5 on TEST")
for f, w1, w5, p1, p5 in (("frozen", .01713, -.000097, 1.0, .151), ("a1", -.000013, -.000254, .511, .121)):
    r = pd.read_csv(f"01_frozen_protocol/test_results/runs_{f}_pto_UB.csv"); k = ["workflow_family", "heldout_region_index", "seed"]; ps = []
    for h, a, b, c, w in (("H1", "RQ1_PARETO_DFL_HV", "RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO", "h1_expected_regret", w1),
                          ("H5", "RQ2_PREFERENCE_AWARE_PARETO_DFL", "RQ2_PARETO_DFL_FIXED_RHO", "h5_worst_case_regret", w5)):
        g = lambda m: r[r.method_id == m].set_index(k)[c]
        e = (g(a) - g(b)); check(f"{h} {f}: mean regret difference", e.mean(), w, 6e-6)
        ps.append(wilcoxon(e.groupby(level=k[:2]).mean(), alternative="less", method="exact").pvalue)
    q = holm(ps); check(f"H1 {f}: Holm p", q[0], p1, 6e-4); check(f"H5 {f}: Holm p", q[1], p5, 6e-4)

print("4. Frozen recipes on TEST, 12 binding cells (R6)")
d = pd.read_csv("03_followup/R6/results/r6d/r6d_test_rows.csv.gz", usecols=["gamma", "arm", "r_bar", "feasible"])
d = d[d.gamma.round(3).isin([.05, .10, .15])]; m = d.groupby("arm").r_bar.mean(); f = 100 * d.groupby("arm").feasible.mean()
for a, r, c in (("ridge_conf0.05", .8990, 78.4), ("pto_conf0.05", 1.1657, 69.9), ("ridge", 1.4306, 40.4), ("spo_l1", 1.5551, 40.1), ("pto", 1.5699, 39.6)):
    check(f"{a}: mean strict regret", m[a], r, 6e-5); check(f"{a}: caps met, %", f[a], c, .06)

print("5. Locked replication on new data (R7)")
d = pd.read_csv("04_replication_R7/final/rows_csv/main_F.csv.gz"); d["arm"] = d.fc + "/" + d.kind; d["fix"] = np.where(d.feas, d.r, 1.0)
W = d.groupby(["arm", "week"]).fix.mean().unstack(0); check("weeks", len(W), 73, 0); ps = []
for q, a, b, w in (("Q1 Ridge + margin - Ridge", "ridge/margin", "ridge/raw", -.1608), ("Q2 Ridge + margin - Ridge + cap cut", "ridge/margin", "ridge/cut", .0089),
                   ("Q3 anchored SPO+ - LSTM PtO", "spo_l1/raw", "pto/raw", .0352)):
    e = W[a] - W[b]; check(q, e.mean(), w, 6e-5); ps.append(wilcoxon(e, method="exact").pvalue)
q = holm(ps); check("Q1 Holm p", q[0], 7.4e-13, 1e-13); check("Q2 Holm p", q[1], .012, 5e-4); check("Q3 Holm p", q[2], .0017, 5e-5)
for c, w in (("only_50Hertz", .088), ("only_Amprion", .064), ("only_TransnetBW", .130), ("uk", .051)):
    d = pd.read_csv(f"04_replication_R7/final/rows_csv/{c}_F.csv.gz", usecols=["fc", "kind", "week", "r", "feas"]); d = d[(d.fc == "ridge") & d.kind.isin(["raw", "margin"])]
    d["fix"] = np.where(d.feas, d.r, 1.0); W = d.groupby(["kind", "week"]).fix.mean().unstack(0); check(f"Q1 with all machines in one area: {c}", (W.margin - W.raw).mean(), w, 6e-4)

print("\nAll values agree with the article." if not bad else f"\n{bad} value(s) differ from the article."); sys.exit(bool(bad))
