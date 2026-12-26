#!/usr/bin/env python3
"""Post-hoc, exploratory, TRAIN split only (EVAL + VAL_CAL). TEST is never read; nothing is trained.
Uses the stored R5 forecasts and the unmodified R6 scorer (CA-HEFT(0.5), strict J_ceil, rel_tol_1e-09).
 A. Cap haircut: the scheduler is given h*B with the raw forecast, scoring still uses B. h* is the grid value with the
    lowest mean regret over the 12 binding cells on VAL_CAL (17 windows); EVAL (29 windows) only scores it.
 B. Tail: the slot length is raised so that schedules end inside the 24-slot trace; forecasts are unchanged.
Usage: review_check.py CODE_DIR R6A_ROWS OUT_DIR"""
import sys, os, json, statistics as st
from dataclasses import replace
CODE, ROWS, OUT = sys.argv[1:4]
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
sys.dont_write_bytecode = True
sys.path.insert(0, CODE)
import numpy as np
H = [1.0, .95, .9, .85, .8, .75, .7, .65, .6, .55, .5]
GAM = [.05, .10, .15]; SEEDS = [42, 43, 44, 45, 46]; SLOTS = [60., 180., 300.]
HARM = ["pto", "ridge", "persistence", "patchtf_pto", "oracle"]
G = {}

def setup():
    import r6_common as R
    C = R.C; R.install_tie_rule()
    X, Y = C.load_all(CODE + "/TRAIN_NW_BY_BB_gCO2_per_kWh.csv")
    nf, sp = C.split_indices(len(X)); VAL = slice(nf, sp)
    z = np.load(CODE + "/predictions.npz"); P = lambda *k: z["__".join(("main",) + k)]
    base = {"pto": np.stack([P("lstm_pto", str(s)) for s in SEEDS]), "patchtf_pto": np.stack([P("patchtf_pto", str(s)) for s in SEEDS]),
            "ridge": P("ridge", "0")[None], "persistence": P("persistence", "0")[None], "oracle": Y[None]}
    conf = lambda a: np.stack([C.apply_margin(p, C.conformal_q(p[VAL], Y[VAL], .05)) for p in a])
    arms = {}
    for t in C.TOPOLOGIES:
        d = dict(base)
        for k in ("pto", "patchtf_pto", "ridge", "persistence"): d[k.replace("tf_pto", "tf") + "_conf0.05"] = conf(base[k])
        for n, k in (("spo_l1", "lstm_spo_l1"), ("spo_l0", "lstm_spo_l0"), ("lstm_fy_l0", "lstm_fy_l0"), ("r3raw", "r3raw")):
            d[n] = np.stack([P(k, t, str(s)) for s in SEEDS])
        d["spo_l1_conf0.05"] = conf(d["spo_l1"]); arms[t] = d
    G.update(R=R, C=C, Y=Y, nf=nf, sp=sp, n=len(X), arms=arms, bases={t: C.base_instance(t) for t in C.TOPOLOGIES})

def job(j):
    t, g, w, slot = j; R, C = G["R"], G["C"]; b = replace(G["bases"][t], slot_sec=slot)
    true = R.p2b.replace_instance_carbon(b, G["Y"][w]); lo, hi = R.p21.compute_carbon_bounds(true)[:2]
    B = lo + g * max(0., hi - lo); bank = R.p2b.build_oracle_bank(true, B); tub = R.rc.makespan_upper_bound(true); out = []
    for arm, a in G["arms"][t].items():
        if w < G["sp"] and arm not in HARM: continue
        for h in (H if arm in HARM and slot == 60. else [1.]):
            for s in range(len(a)):
                sch = R.p22.CarbonAwareHEFT(carbon_weight=.5).schedule(R.p2b.replace_instance_carbon(b, a[s, w]), h * B)
                sc = R.r2.score_strict(sch, true, B, bank, tub)
                out.append((slot, t, g, w, arm, h, s, sc["r_bar"], bool(sc["feasible"]), sc["realised_makespan_s"], sc["realised_carbon_gco2e"]))
    return out

if __name__ == "__main__":
    import multiprocessing as mp, pandas as pd, time
    t0 = time.time(); setup(); C, sp, nf, n = G["C"], G["sp"], G["nf"], G["n"]
    jobs = [(t, g, w, 60.) for t in C.TOPOLOGIES for g in GAM for w in range(nf, n)] + \
           [(t, g, w, s) for s in SLOTS[1:] for t in C.TOPOLOGIES for g in GAM for w in range(sp, n)]
    with mp.Pool(6, initializer=setup) as p: rows = [r for c in p.imap_unordered(job, jobs, chunksize=4) for r in c]
    d = pd.DataFrame(rows, columns="slot topology gamma window arm h seed r feas mk co2".split()).sort_values(["slot", "topology", "gamma", "window", "arm", "h", "seed"])
    d.to_csv(OUT + "/review_check_rows.csv.gz", index=False)
    ev = d[d.window >= sp].copy(); ev["window"] -= sp
    o = pd.read_csv(ROWS, usecols="topology gamma window seed_idx arm r_bar feasible".split()).rename(columns={"seed_idx": "seed"})
    m = ev[(ev.slot == 60) & (ev.h == 1)].merge(o, on=["topology", "gamma", "window", "arm", "seed"])
    print("PARITY with stored R6-A rows: n=%d, max|dR|=%.3g, feasibility mismatches=%d, arms=%d" % (len(m), (m.r - m.r_bar).abs().max(), (m.feas != (m.feasible.astype(str).isin(["True", "1"]))).sum(), m.arm.nunique()))
    wm = lambda q: q.groupby(["topology", "gamma", "window"]).r.mean()
    def test(a, b):
        x = wm(a) - wm(b); cells = [(k, v.droplevel([0, 1]).tolist()) for k, v in x.groupby(level=[0, 1])]
        adj = G["R"].rc.holm([G["R"].rc.wilcoxon_p(v) for _, v in cells])
        return x.mean(), sum(np.mean(v) < 0 and p < .05 for (_, v), p in zip(cells, adj)), sum(np.mean(v) > 0 and p < .05 for (_, v), p in zip(cells, adj))
    e60 = ev[ev.slot == 60]; val = d[(d.slot == 60) & (d.window < sp)]
    print("\nA. CAP HAIRCUT\nVAL_CAL mean regret by h:"); vt = val.groupby(["arm", "h"]).r.mean().unstack(); print(vt.round(4).to_string())
    print("EVAL mean regret by h (descriptive):"); print(e60[e60.arm.isin(HARM)].groupby(["arm", "h"]).r.mean().unstack().round(4).to_string())
    print("EVAL feasible % by h:"); print((100 * e60[e60.arm.isin(HARM)].groupby(["arm", "h"]).feas.mean().unstack()).round(1).to_string())
    for arm in HARM:
        hs = float(vt.loc[arm].idxmin()); cut = e60[(e60.arm == arm) & (e60.h == hs)]; raw = e60[(e60.arm == arm) & (e60.h == 1)]
        print("%s: h*=%.2f EVAL R=%.4f feas=%.1f%% | vs raw d=%.4f B/W=%d/%d" % ((arm, hs, cut.r.mean(), 100 * cut.feas.mean()) + test(cut, raw)), end="")
        if arm != "oracle":
            cn = arm.replace("tf_pto", "tf") + "_conf0.05"; cf = e60[(e60.arm == cn) & (e60.h == 1)]
            print(" | conformal R=%.4f feas=%.1f%%, conformal minus haircut d=%.4f B/W=%d/%d" % ((cf.r.mean(), 100 * cf.feas.mean()) + test(cf, cut)), end="")
            ref = e60[(e60.arm == "pto") & (e60.h == 1)]; print(" | haircut vs LSTM-PtO d=%.4f B/W=%d/%d" % test(cut, ref), end="")
        print()
    print("\nB. SLOT LENGTH (EVAL, h=1)")
    for s in SLOTS:
        q = ev[(ev.slot == s) & (ev.h == 1)]; ref = q[q.arm == "pto"]
        print("slot %.0f s: %.1f%% of schedules outlast the 24 slots" % (s, 100 * (q.mk > 24 * s).mean()))
        for arm in sorted(q.arm.unique(), key=lambda a: q[q.arm == a].r.mean()):
            a = q[q.arm == arm]; x = test(a, ref) if arm != "pto" else (0, 0, 0)
            print("   %-22s R=%.4f feas=%5.1f%% window B/W vs pto %d/%d" % (arm, a.r.mean(), 100 * a.feas.mean(), x[1], x[2]))
        for k in ("ridge", "pto", "persistence", "patchtf_pto"):
            print("   %s conformal vs own base: d=%.4f B/W=%d/%d" % ((k,) + test(q[q.arm == k.replace("tf_pto", "tf") + "_conf0.05"], q[q.arm == k])))
    # M2: R2 noise criterion with the scheduler's own regret on the truth removed (same 8 windows, gamma 0.05)
    print("\nC. CA-HEFT regret on the true trace, first 8 EVAL windows, gamma 0.05:")
    q = e60[(e60.arm == "oracle") & (e60.h == 1) & (e60.gamma == .05) & (e60.window < 8)].groupby("topology").r.mean()
    for t, dv, sg in (("diamond", 1.3225654575578558, .011742635678004173), ("wide", 1.3215887978981165, .0011037230018115791), ("chain", 1.5092621862774331, .08151028086615754), ("layered", 1.257251182019799, .06840831667818174)):
        print("   %-8s truth regret %.4f, PtO regret %.4f, difference %.4f, sigma %.4f, SNR %.1f -> %.1f" % (t, q[t], dv, dv - q[t], sg, dv / sg, (dv - q[t]) / sg))
    print("\nTEST read: no. Models trained: 0. Rows: %d. Seconds: %.0f" % (len(d), time.time() - t0))
