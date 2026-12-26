"""Fig. F8 (Paper 2, Run R6 closeout): built only from the locked R6 result JSONs.

usage: python make_fig_f8_r6.py <R6_run_dir> <out_pdf>
(a) EVAL (R6-A, n=145/cell) vs sealed TEST (R6-D, n=480/cell) pooled mean strict regret, 12 binding cells;
(b) R6-G soft-penalty sweep: pooled mean dR vs pto as a function of beta (beta=inf is strict J_ceil);
(c) R6-F enum8: CA-HEFT(0.5) vs provably optimal exhaustive solver (N=8), same instances.
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run, out = sys.argv[1], sys.argv[2]
J = lambda p: json.load(open(os.path.join(run, "results", p), encoding="utf-8"))
a, d, g, f = J("r6a/r6a_results.json"), J("r6d/r6d_test_results.json"), J("r6g/r6g_results.json"), J("r6f/r6f_enum8_results.json")

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
BLUE, ORANGE, GREEN, RED, PURPLE, GREY, SKY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7F7F7F", "#56B4E9"
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.45), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})

# (a) EVAL vs TEST
arms = ["r3raw", "lstm_fy_l0", "patchtf_pto", "persistence", "pto", "spo_l1", "ridge",
        "pto_conf0.05", "patchtf_conf0.05", "ridge_conf0.05"]
lab = {"r3raw": "SPO+ $\\lambda$=0.15", "lstm_fy_l0": "FY $\\lambda$=0", "patchtf_pto": "PatchTF-PtO",
       "persistence": "Persistence", "pto": "LSTM-PtO (ref.)", "spo_l1": "SPO+ $\\lambda$=1", "ridge": "Ridge",
       "pto_conf0.05": "PtO + conf.", "patchtf_conf0.05": "PatchTF + conf.", "ridge_conf0.05": "Ridge + conf."}
ev = {}
for fam in ("R6A", "R5A_rescored", "R5B_rescored"):
    for k, v in a["results"][fam]["pooled"].items():
        ev.setdefault(k, v["r_bar_mean"])
te = {k: v["r_bar_mean"] for k, v in d["results"]["binding"]["pooled"].items()}
sa = d["results"]["binding"]["seedavg_summary"]
for i, k in enumerate(arms):
    col = GREEN if "conf" in k else (GREY if k == "pto" else BLUE)
    ax[0].plot([ev[k], te[k]], [i, i], color=col, lw=0.9, alpha=0.6)
    ax[0].plot(ev[k], i, "o", ms=3.6, mfc="white", mec=col, mew=0.9)
    ax[0].plot(te[k], i, "o", ms=3.6, color=col)
    if k in sa:
        s = sa[k]
        ax[0].text(2.33, i, f"{s['cells_sig_better_holm05']}/{s['cells_sig_worse_holm05']}", va="center", ha="right", fontsize=6.5)
ax[0].text(2.33, len(arms) - 0.25, "TEST\nB/W", ha="right", va="bottom", fontsize=6.2)
ax[0].set_yticks(range(len(arms)), [lab[k] for k in arms])
ax[0].axvline(te["pto"], color=GREY, ls=":", lw=0.7)
ax[0].set_xlim(0.45, 2.36); ax[0].set_ylim(-0.6, len(arms) + 0.6)
ax[0].set_xlabel("Pooled mean strict regret $\\bar{R}$ (12 binding cells)")
ax[0].plot([], [], "o", mfc="white", mec="k", ms=3.6, label="EVAL (TRAIN split)")
ax[0].plot([], [], "o", color="k", ms=3.6, label="Held-out TEST")
ax[0].legend(loc="lower left", fontsize=6.0, frameon=False, handletextpad=0.2)
ax[0].set_title("(a) EVAL vs. held-out TEST (R6-A, R6-D)", fontsize=7.8)

# (b) soft-penalty sweep
betas = [b for b in g["betas"] if str(b) != "inf"]
xs = list(range(len(betas))) + [len(betas) + 0.6]
xl = [("0" if float(b) == 0 else f"{float(b):g}") for b in betas] + ["$\\infty$"]
keys = [str(b) if str(b) in g["per_beta"] else f"{float(b)}" for b in betas] + ["inf"]
for k, col, nm in [("ridge_conf0.05", GREEN, "Ridge + conf."), ("pto_conf0.05", SKY, "PtO + conf."),
                   ("patchtf_conf0.05", PURPLE, "PatchTF + conf."), ("ridge", BLUE, "Ridge"),
                   ("spo_l1", ORANGE, "SPO+ $\\lambda$=1")]:
    ys = [100.0 * (g["per_beta"][kb]["pooled"][k]["r_bar_mean"] / g["per_beta"][kb]["pooled"]["pto"]["r_bar_mean"] - 1.0) for kb in keys]
    ax[1].plot(xs[:-1], ys[:-1], "-o", color=col, ms=2.6, lw=0.9, label=nm)
    ax[1].plot(xs[-1], ys[-1], "s", color=col, ms=3.2)
ax[1].axhline(0, color=GREY, lw=0.6, ls=":")
ax[1].set_xticks(xs, xl)
ax[1].set_xlabel("Soft-penalty weight $\\beta$ ($\\infty$ = strict $J_{\\mathrm{ceil}}$)")
ax[1].set_ylabel("$\\bar{R}$ relative to LSTM-PtO (%)")
ax[1].legend(fontsize=6.0, frameon=False, loc="lower left")
ax[1].set_title("(b) Soft vs. hard carbon cap (R6-G)", fontsize=7.8)

# (c) exact solver vs CA-HEFT
fa = ["pto", "r3raw", "spo_l1", "pto_conf0.05", "ridge", "ridge_conf0.05"]
fl = {"pto": "LSTM-PtO", "r3raw": "SPO+ $\\lambda$=0.15", "spo_l1": "SPO+ $\\lambda$=1", "pto_conf0.05": "PtO + conf.",
      "ridge": "Ridge", "ridge_conf0.05": "Ridge + conf."}
hf = f["results"]["caheft_arms_vs_pto"]["pooled"]; ex = f["results"]["exact_enum_arms_vs_pto"]["pooled"]
for i, k in enumerate(fa):
    ax[2].barh(i + 0.19, hf[k]["r_bar_mean"], 0.36, color=SKY, label="CA-HEFT(0.5)" if i == 0 else None)
    ax[2].barh(i - 0.19, ex[k]["r_bar_mean"], 0.36, color=BLUE, label="Exact (6$^8$ enumeration)" if i == 0 else None)
ax[2].set_yticks(range(len(fa)), [fl[k] for k in fa])
ax[2].invert_yaxis()
ax[2].set_xlabel("Pooled mean strict regret $\\bar{R}$ ($N=8$)")
ax[2].set_xlim(0, 2.45)
ax[2].legend(fontsize=5.8, frameon=False, loc="lower right", handlelength=1.2)
ax[2].set_title("(c) Exact vs. CA-HEFT (R6-F)", fontsize=7.8)

for x in ax:
    x.spines["top"].set_visible(False); x.spines["right"].set_visible(False)
    x.tick_params(labelsize=6.6)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(out)
print("wrote", out)
