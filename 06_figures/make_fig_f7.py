"""Fig. 6 (fig_f7_r5_sota_suite.pdf) redrawn from stored R5 results. usage: make_fig_f7.py <R5_run_dir> <out_pdf>
(a) r5c_phase_loro_results.json; (b), (c) values of Tables 10 and 12 of the paper (R5_TABLES.md)."""
import json, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
run, out = sys.argv[1:3]
r = json.load(open(run + "/results/r5_score/r5c_phase_loro_results.json", encoding="utf-8"))
c = sorted((x for x in r["phase_cells"] if x["topology"] == "chain"), key=lambda x: x["gamma"]); assert len(c) == 6
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7.5, "axes.linewidth": .6, "pdf.fonttype": 42})
B, O, G, V, P, K, S = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7F7F7F", "#56B4E9"
f, ax = plt.subplots(1, 3, figsize=(7.16, 2.45), gridspec_kw={"width_ratios": [1, 1.25, 1]})
for k, l, col, m in (("r3raw", "SPO+ ($\\lambda$=0.15)", V, "s"), ("pto", "LSTM PtO", B, "o"), ("pto_conf_star", "PtO + margin ($\\alpha$=0.05)", G, "^"), ("oracle", "CA-HEFT, true trace", "k", "d")):
    ax[0].plot(range(6), [x[k + "__r_bar_mean"] for x in c], "-" + m, color=col, ms=3.2, lw=1, label=l)
ax[0].axvspan(3.5, 5.3, color=O, alpha=.13, lw=0); ax[0].text(4.4, 1.0, "margin worse\nthan PtO", ha="center", fontsize=6.6)
ax[0].set_xticks(range(6), [f"{x['gamma']:.2f}" for x in c]); ax[0].set_xlim(-.3, 5.3); ax[0].set_xlabel("Cap slack fraction $\\gamma$"); ax[0].set_ylabel("Mean strict regret $\\bar{R}$"); ax[0].legend(fontsize=6.2, frameon=False); ax[0].set_title("(a) Phase diagram, chain", fontsize=8)
rows = [("SPO+ ($\\lambda$=1) + margin", .8009, .0546, 85.4, G), ("PtO + margin", .8079, .0567, 85.3, G), ("Ridge", 1.0317, 0, 53.7, S), ("PatchTF PtO", 1.0863, .0734, 57.1, S), ("SPO+ ($\\lambda$=1)", 1.2560, .0387, 42.1, B), ("LSTM PtO (ref.)", 1.2686, .0491, 40.3, K), ("Fenchel-Young ($\\lambda$=0)", 1.7729, .0958, 7.8, V), ("SPO+ ($\\lambda$=0.15)", 1.8623, .0187, 4.7, V)]
for i, (l, m, sd, fe, col) in enumerate(rows):
    ax[1].barh(i, m, .66, color=col); ax[1].errorbar(m, i, xerr=sd or None, color="k", lw=.8, capsize=2)
    ax[1].text(2.08, i, f"{m:.2f} ({fe:.1f}%)", va="center", fontsize=6.6)
ax[1].axvline(1.2686, color="k", ls="--", lw=.7); ax[1].set_yticks(range(8), [x[0] for x in rows]); ax[1].invert_yaxis(); ax[1].set_xlim(0, 2.95); ax[1].set_xticks([0, .5, 1, 1.5, 2]); ax[1].set_xlabel("Pooled $\\bar{R}$ $\\pm$ SD (feasible %)"); ax[1].set_title("(b) Arms, 12 binding cells", fontsize=8)
for j, (l, y, col) in enumerate((("LSTM", [0, 3500/768, 5300/768, 22900/768], B), ("TCN", [0, 3900/768, 9200/768, 37100/768], O), ("PatchTF", [0, 5800/768, 8000/768, 37100/768], P))):
    ax[2].bar([i + (j - 1) * .27 for i in range(4)], y, .25, color=col, label=l)
    for i in range(1, 4): ax[2].text(i + (j - 1) * .27, y[i] + 1, f"{y[i]:.1f}", ha="center", fontsize=6, rotation=90, va="bottom")
ax[2].text(0, 1, "0.0", ha="center", fontsize=6.6); ax[2].set_xticks(range(4), ["FP64/32\n(5 modes)", "TF32", "FP16", "BF16"]); ax[2].set_ylim(0, 60); ax[2].set_ylabel("Schedules flipped (%)"); ax[2].legend(fontsize=6.4, frameon=False, loc="upper left"); ax[2].set_title("(c) Precision flips", fontsize=8)
for x in ax: x.spines[["top", "right"]].set_visible(False); x.tick_params(labelsize=6.6)
f.tight_layout(pad=.3, w_pad=.8); f.savefig(out)
