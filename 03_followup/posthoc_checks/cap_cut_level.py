"""Run R7: what the cap cut means. The rows store the share of the cap that is KEPT (column par: 0.2 Ridge, 0.1 LSTM, 0.4 persistence); r7_final.py plans with
B * par and scores against B. The cap is B = L + gamma (U - L), where L is the lowest emission reference under the actual carbon intensity, so L follows from the
caps of two values of gamma. The script reports how often the reduced cap lies below L. It only reads stored rows and scores nothing.
Run from the archive root: python 03_followup/posthoc_checks/cap_cut_level.py"""
import pandas as pd
for f in ("main", "four", "oc394", "oc860"):
    d = pd.read_csv(f"04_replication_R7/final/rows_csv/{f}_F.csv.gz"); K = ["wf", "w", "D"]
    b = d.drop_duplicates(K + ["gamma"]).set_index(K + ["gamma"]).B.unstack(); g = sorted(b.columns); L = b[g[0]] - g[0] * (b[g[1]] - b[g[0]]) / (g[1] - g[0])
    assert ((b[g[2]] - (L + g[2] * (b[g[1]] - b[g[0]]) / (g[1] - g[0]))).abs() / b[g[2]]).max() < 1e-6
    for fc in ("ridge", "pto", "persistence"):
        c = d[(d.kind == "cut") & (d.fc == fc)]; p = c.par.unique(); assert len(p) == 1; R = pd.concat([p[0] * b[x] < L for x in g])
        print(f"{f:6s} {fc:12s} share of the cap kept {p[0]:.1f} | reduced cap below the lowest emission reference in {100 * R.mean():.1f}% of {len(R)} cases | kept shares that would leave every cap reachable: {(L / b[g[0]]).max():.3f} and above")
