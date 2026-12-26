# H200 Campaign Results — R4 (`H200_RUN_2026-12-18_R4_BASELINES_PAIRWISE_TIEBREAK`)

**Tier:** 2 (vNext). Not part of `v4.1-FRZ` (commit `9400430`), which is untouched.
**Scope:** P2-2 baselines (GreedyCAST, CarbonAwareHEFT(0.5), FeasibilityFirstNSGA2) at full R2 scale, re-run with the R3-verified pairwise relative tie-break `|a − b| ≤ 1e-9·max(1, |a|, |b|)`.
**Data:** TRAIN split only. The sealed TEST split was not read.
**R1, R2 and R3:** not modified. After R4, their local checksum lists re-verify with no failures (R1 `results_SHA256SUMS_20261218.txt`, R2 and R3 `SHA256SUMS.txt`). On the server, R2 files were only read or copied (`cp -p`).

## How the rule was applied without modifying any shared file

- **Own copies.** The R4 folder holds its own copies of the R1 modules and of the R2 `p2_2_full.py`, `p2_1_full.py` and `r2_common.py`. They are byte-identical to R2 (`R4_REUSED_SHA256SUMS.txt` is computed from the R2 folder; `r1_modules.sha256` is checked by the runner).
- **Runtime patch only.** `p2_2_r4_pairwise.py` installs the rule in memory: it replaces the name `lexicographic_compare` in `p2_1_feasibility_seeding` and in `p2_2_baselines_caheft_nsga2`, in the parent process and in every Pool worker. No file is edited.
- **What the patch covers.** Those two module namespaces are the only places that use the tie-break key: the CA-HEFT VM choice, the GreedyCAST VM choice, the L/U carbon bounds, the feasibility-first seeder and the NSGA-II final pick.
- **Proof the workers used it.** Each worker writes into its records which function it called. All 480 records of both pairwise variants show `lex_pairwise`, from 5 worker PIDs.
- **Three variants, run in one job:**
  1. `abs_repro`: R1 absolute ε = 1e-12, nothing patched. This is the reproduction control.
  2. `tiebreak`: the pairwise relative rule. **This is the primary variant.**
  3. `tiebreak_and_domination`: as `tiebreak`, plus the NSGA-II constraint-domination test with the same relative tolerance. R1 `_dominates` uses an absolute `self.eps = 1e-12` on carbon, makespan and violation; this is a separate tolerance from the tie-break.

## Execution record

| Item | Value |
|---|---|
| Remote dir | `~/CARBONLGMH/phase2_vnext_h200_R4_BASELINES_PAIRWISE_TIEBREAK/` |
| Queue | dedicated CarbonLGMH Task Spooler queue `TS_SOCKET=/tmp/ts_carbonlgmh.sock`. The default queue was busy with another project's job (tsp 15), which was not touched |
| Smoke | job 0 `[…_R4_BASELINES_PAIRWISE_TIEBREAK_SMOKE]`, exit 0, 3.1 s |
| Production | job 1 `[H200_RUN_2026-12-18_R4_BASELINES_PAIRWISE_TIEBREAK]`, 05:06:21 → 05:18:37 UTC, **735.39 s, exit 0**, 5 CPU workers, `nice 10` |
| Grid | 2 sources × 4 topologies × sizes {24, 48} × 10 instances × f {0.05, 0.10, 0.15} = 480 records; G + H + NSGA-II pop 120 / gen 40 / seeds {42, 43} = **1,920 schedules per variant** |
| Step times | abs_repro 185.3 s, tiebreak 184.7 s, tiebreak_and_domination 363.1 s |
| Download check | `results_h200_vnext_R4/SHA256SUMS.txt` (12 files) OK; SMOKE OK; `code/R4_CODE_SHA256SUMS.txt` OK |

## Results

| Run | Tie rule | Feasible | NSGA-II vs CA-HEFT makespan, pooled W/L/T | Holm-sig better / worse (of 24 cells) | Schedules identical to R2 (G / H / N42 / N43, of 480) |
|---|---|---|---|---|---|
| R2 | abs 1e-12 | 1920/1920 | 347/133/0 | 13 / 2 | — |
| R4 abs_repro | abs 1e-12 | **1920/1920** | 347/133/0 | 13 / 2 | 480 / 480 / 480 / 480 |
| **R4 tiebreak** | **pairwise rel. 1e-9** | **1920/1920** | **347/133/0** | **13 / 2** | **480 / 480 / 480 / 480** |
| R4 tiebreak_and_domination | pairwise rel. 1e-9 + relative domination | 1920/1920 | 347/133/0 | 13 / 2 | 480 / 480 / 480 / 480 |

What the table shows:
- **Feasibility (P2-2a): PASS.** All 1,920 schedules meet the budget in every variant.
- **Schedules unchanged.** The pairwise rule gives **bit-identical** schedules to R2: makespan and carbon are equal as floats in 1,920/1,920 schedules. All 144 statistical tests (24 cells × 3 algorithm pairs × 2 metrics) have identical W/L/T and identical Holm p-values. The same holds when the NSGA-II domination tolerance is also made relative. On this grid the old absolute ε never decided a schedule, so the R2 P2-2 numbers are valid under the corrected rule.
- **NSGA-II vs CA-HEFT, makespan:** NSGA-II wins 347 and loses 133 of 480 paired instances. It is Holm-significantly better in 13/24 cells (min p_Holm 1.4e-4) and significantly worse in 2/24: synthetic diamond f = 0.05 (5/15/0, p_Holm 0.0477) and co2map_train chain f = 0.15 (2/18/0, p_Holm 0.0044).
- **Other pairs (tiebreak variant, identical in all three):**

| Pair | Metric | pooled W/L/T (first named) | Holm-sig better / worse (of 24) |
|---|---|---|---|
| NSGA-II vs CA-HEFT | carbon | 222/258/0 | 2 / 3 |
| NSGA-II vs GreedyCAST | makespan | 426/54/0 | 18 / 0 |
| NSGA-II vs GreedyCAST | carbon | 212/268/0 | 1 / 2 |
| CA-HEFT vs GreedyCAST | makespan | 395/79/6 | 16 / 0 |
| CA-HEFT vs GreedyCAST | carbon | 231/244/5 | 3 / 1 |

- **Verdict P2-2 under the pairwise tie-break: PASS.** All schedules are feasible, the results are bit-identical to R2, and the NSGA-II vs CA-HEFT conclusion is unchanged.

## Drop-in LaTeX

Summary (verbatim from `results_h200_vnext_R4/r4_summary_latex_rows.tex`):

```latex
% R4 P2-2 summary (1,920 schedules per run; makespan, NSGA-II (N) vs CA-HEFT (H), 24 cells, Holm per metric)
% Run & tie rule & feasible & pooled W/L/T (N) & sig. better / worse & schedules identical to R2 (G/H/N42/N43 of 480)
R2 & abs $10^{-12}$ & 1920/1920 & 347/133/0 & 13/2 & -- \\
R4 abs\_repro & abs $10^{-12}$ & 1920/1920 & 347/133/0 & 13/2 & 480/480/480/480 \\
R4 tiebreak & pairwise rel.\ $10^{-9}$ & 1920/1920 & 347/133/0 & 13/2 & 480/480/480/480 \\
R4 tiebreak\_and\_domination & pairwise rel.\ $10^{-9}$ + rel.\ domination & 1920/1920 & 347/133/0 & 13/2 & 480/480/480/480 \\
```

Per-cell rows (verbatim from `results_h200_vnext_R4/p2_2_r4_tiebreak/p2_2_full_latex_rows.tex`; numerically identical to the R2 P2-2 rows):

```latex
% R4 (tiebreak) P2-2 full: Source & Topology & f & Feas G/H/N & Makespan(s) G & H & N & E/B G & H & N & W/L/T N-vs-H (makespan) & p_Holm
synthetic & wide & 0.05 & 100/100/100\% & 4371.5 & 4246.9 & 4232.2 & 0.9851 & 0.9882 & 0.9962 & 11/9/0 & 1.0000 \\
synthetic & wide & 0.10 & 100/100/100\% & 3834.6 & 3198.5 & 3085.6 & 0.9912 & 0.9938 & 0.9911 & 16/4/0 & 1.0000 \\
synthetic & wide & 0.15 & 100/100/100\% & 3641.4 & 2774.9 & 2231.1 & 0.9918 & 0.9926 & 0.9835 & 20/0/0 & 0.0001 \\
synthetic & layered & 0.05 & 100/100/100\% & 3928.0 & 3723.4 & 3847.5 & 0.9795 & 0.9924 & 0.9935 & 10/10/0 & 1.0000 \\
synthetic & layered & 0.10 & 100/100/100\% & 3071.9 & 2762.7 & 2576.5 & 0.9845 & 0.9932 & 0.9918 & 20/0/0 & 0.0001 \\
synthetic & layered & 0.15 & 100/100/100\% & 2960.6 & 2575.2 & 2079.4 & 0.9888 & 0.9926 & 0.9921 & 20/0/0 & 0.0001 \\
synthetic & diamond & 0.05 & 100/100/100\% & 4055.3 & 3590.7 & 3960.8 & 0.9889 & 0.9926 & 0.9917 & 5/15/0 & 0.0477 \\
synthetic & diamond & 0.10 & 100/100/100\% & 3380.7 & 2866.9 & 2737.0 & 0.9902 & 0.9910 & 0.9876 & 17/3/0 & 0.0118 \\
synthetic & diamond & 0.15 & 100/100/100\% & 3335.7 & 2773.5 & 2211.5 & 0.9890 & 0.9899 & 0.9866 & 20/0/0 & 0.0001 \\
synthetic & chain & 0.05 & 100/100/100\% & 4538.3 & 4510.8 & 4548.5 & 0.9884 & 0.9833 & 0.9914 & 9/11/0 & 0.8739 \\
synthetic & chain & 0.10 & 100/100/100\% & 4412.2 & 4230.0 & 4214.9 & 0.9924 & 0.9922 & 0.9858 & 11/9/0 & 1.0000 \\
synthetic & chain & 0.15 & 100/100/100\% & 4301.6 & 3922.3 & 3949.3 & 0.9922 & 0.9944 & 0.9865 & 10/10/0 & 0.8921 \\
co2map\_train & wide & 0.05 & 100/100/100\% & 3214.2 & 3160.5 & 2981.6 & 0.9758 & 0.9717 & 0.9957 & 18/2/0 & 0.0036 \\
co2map\_train & wide & 0.10 & 100/100/100\% & 2710.2 & 2579.0 & 2350.2 & 0.9763 & 0.9663 & 0.9859 & 17/3/0 & 0.0140 \\
co2map\_train & wide & 0.15 & 100/100/100\% & 2381.4 & 2033.9 & 1931.9 & 0.9778 & 0.9733 & 0.9831 & 13/7/0 & 0.8507 \\
co2map\_train & layered & 0.05 & 100/100/100\% & 2889.2 & 2735.2 & 2308.2 & 0.9779 & 0.9715 & 0.9851 & 19/1/0 & 0.0002 \\
co2map\_train & layered & 0.10 & 100/100/100\% & 2431.1 & 2402.9 & 1946.4 & 0.9633 & 0.9653 & 0.9853 & 20/0/0 & 0.0001 \\
co2map\_train & layered & 0.15 & 100/100/100\% & 2162.4 & 1987.3 & 1608.1 & 0.9773 & 0.9829 & 0.9870 & 19/1/0 & 0.0002 \\
co2map\_train & diamond & 0.05 & 100/100/100\% & 2804.9 & 2736.9 & 2314.4 & 0.9624 & 0.9651 & 0.9898 & 17/3/0 & 0.0054 \\
co2map\_train & diamond & 0.10 & 100/100/100\% & 2373.3 & 2311.0 & 1931.9 & 0.9693 & 0.9640 & 0.9856 & 16/4/0 & 0.0238 \\
co2map\_train & diamond & 0.15 & 100/100/100\% & 1982.3 & 1878.5 & 1576.0 & 0.9706 & 0.9631 & 0.9836 & 20/0/0 & 0.0001 \\
co2map\_train & chain & 0.05 & 100/100/100\% & 3284.5 & 3277.9 & 3159.1 & 0.9669 & 0.8764 & 0.9638 & 14/6/0 & 0.1532 \\
co2map\_train & chain & 0.10 & 100/100/100\% & 2902.1 & 2815.9 & 2922.6 & 0.9619 & 0.8689 & 0.9324 & 3/17/0 & 0.2031 \\
co2map\_train & chain & 0.15 & 100/100/100\% & 2693.8 & 2524.4 & 2789.7 & 0.9564 & 0.8117 & 0.9212 & 2/18/0 & 0.0044 \\
```

## Caveat

The tolerance comparator is not transitive. In this grid it is used only through `min()` and `<` scans, and those gave bit-identical results to R1's rule. That is an empirical result for this grid, not a proof for arbitrary inputs.

## Files

- `results_h200_vnext_R4/` (12 files + `SHA256SUMS.txt`):
  - `p2_2_r4_{abs_repro,tiebreak,tiebreak_and_domination}/` (JSON with all 480 records and 144 tests, LaTeX);
  - `r4_comparison.json`, `r4_summary_latex_rows.tex`;
  - `logs/`.
- `results_h200_vnext_R4_SMOKE/`: smoke outputs (not for citation).
- `code/`: all scripts, `r1_modules/`, `R4_REUSED_SHA256SUMS.txt`, `R4_CODE_SHA256SUMS.txt`.
- `logs/`: production and smoke logs, `r4_tsp_info.txt`.
