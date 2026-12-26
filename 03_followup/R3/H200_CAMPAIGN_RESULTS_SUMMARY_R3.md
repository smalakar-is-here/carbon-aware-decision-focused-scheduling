# H200 Campaign Results — R3 (`H200_RUN_2026-12-18_R3_REL_EPS_AND_VALCAL`)

**Tier:** 2 (vNext). Not part of the `v4.1-FRZ` confirmatory evidence (commit `9400430`), which is untouched.
**Scope:** two items only: (1) P2-1c relative tie-break; (2) P2-2b held-out VAL_CAL calibration. The T4 row was skipped on instruction, because the locked v4.1-FRZ H200-vs-T4 result (10,201 ULP) already covers it.
**Data:** TRAIN split only (`~/CARBONLGMH/data/TRAIN_NW_BY_BB_gCO2_per_kWh.csv`, 21,888 hourly rows). The sealed TEST split was never read, and the runner refuses any path matching `*TEST*` or `*data_test*`.
**R1 (`H200_RUN_2026-12-18/`) and R2 (`H200_RUN_2026-12-18_R2_NO_FALLBACK_LEAK/`):** not modified, locally or on the server. R2 result files were read as reference inputs only. Local R2 `SHA256SUMS.txt` and R1 `results_SHA256SUMS_20261218.txt` both re-verified with no failures after R3.

## Execution record

| Item | Value |
|---|---|
| Server | gpu-110-110, NVIDIA H200-1-18C MIG 1g.18gb, Python 3.12.3, torch 2.11.0+cu130 |
| Remote dir | `~/CARBONLGMH/phase2_vnext_h200_R3_REL_EPS_AND_VALCAL/` |
| Smoke | tsp job 13 `[H200_RUN_2026-12-18_R3_REL_EPS_AND_VALCAL_SMOKE]`, exit 0, 15.2 s |
| Production | tsp job 14 `[H200_RUN_2026-12-18_R3_REL_EPS_AND_VALCAL]`, 04:45:11 → 04:48:44 UTC, **213.54 s, exit 0** |
| Step times | P2-1c tie tests 21.8 s, seeding invariance 122.4 s, P2-2b FP32 39.0 s, TF32 25.0 s |
| Reused code | `r1_modules/` (sha-checked against `r1_modules.sha256`); R2 `p2_1_full.py`, `p2_2b_r2_nonrewarded.py`, `r2_common.py` (byte-identical to R2, `R2_REUSED_SHA256SUMS.txt` OK) |
| New code | `p2_1_r3_rel_eps.py`, `p2_2b_r3_valcal.py`, `run_r3.sh`, `launch_r3.sh` (`code/R3_CODE_SHA256SUMS.txt`) |
| Download check | `results_h200_vnext_R3/SHA256SUMS.txt` (11 files) OK; SMOKE OK; code OK; r1_modules OK |

## Reproduction checks (all executed, all exact)

| Check | Result |
|---|---|
| R1 absolute key (ε = 1e-12) flip counts vs R2 audit, 8 perturbation cells | identical in 8/8 |
| R2 P2-1 seeding grid (480 instance×f records, 7 fields) re-run with R1 comparator | 0 mismatches |
| `pto_full` (PtO on all 67 R2 training windows) strict R̄ and feasibility vs R2 `pto` | max abs diff 0.0 in 12/12 cells, FP32 and TF32 |

---

## 1. P2-1c relative tie-break

Same stress test as R2: generator seed 20261218, the same 100,000 (cost, makespan) pairs, perturbations of ±4.4e-16 and 1/2/4 ULP in both directions, and the same flip definition (a flip is when a tied pair is not ordered by task id).

**Finding on the literal substitution.** If `eps_rel = k·max(1,|x|)` is put directly into the R1 key `round(x/eps)`, the key equals `round(1/k)` for every x ≥ 1, i.e. it is the same constant for all values. That comparator never flips, but it also cannot tell any two values ≥ 1 apart:
- its agreement with the true float order is 50.2%;
- it resolves 0% of pairs at any relative gap;
- in the seeding grid it changes 480/480 populations, all 480 U bounds and 219/480 L bounds, by 31% on average.

The literal form must not be used. R3 therefore tested two well-defined relative variants:

- **rel_binade_k**: a valid key, `(e, round(x/g_e))` with `g_e = k·2^floor(log2 max(1,x))`, so `k|x|/2 < g_e ≤ k|x|`.
- **rel_tol_k**: a pairwise comparator. Two fields tie iff `|a−b| ≤ k·max(1,|a|,|b|)`; ties fall through to the next field and finally to the task-id tuple.

| Comparator | flips 1 / 2 / 4 ULP (neg / pos) | flips at adversarial grid boundaries (max) | resolves rel. gap 1e-7 | raw-order agreement | seeding identical to R1 (of 480) |
|---|---|---|---|---|---|
| abs 1e-12 (R1) | 0.405/28.847 · 0.845/50.565 · 1.609/80.318 % | 50.075% | 100% | 100% | reference |
| rel_literal 1e-9 / 1e-8 | 0 · 0 · 0 % | 0% | **0%** | **50.235%** | 0/480 populations (1e-9) |
| rel_binade 1e-9 | 0 · 0 · 0 % | **50.018%** | 100% | 100% | 480/480 |
| rel_binade 1e-8 | 0 · 0 · 0 % | **49.828%** | 100% | 100% | 480/480 |
| **rel_tol 1e-9** | **0 · 0 · 0 %** | **0%** | 100% | 100% | **480/480** |
| rel_tol 1e-8 | 0 · 0 · 0 % | 0% | 100% | 100% | 480/480 |

What each row shows:
- **All relative variants** give 0.000% flips on the R2 random-pair test at 1, 2 and 4 ULP for both k = 1e-9 and k = 1e-8, and 0 at ±4.4e-16.
- **Binade grid:** 0% on random pairs is a property of where random points land, not a guarantee. On values placed at grid-cell boundaries, the key still flips in about 50% of cases. This holds for any rounding key: every non-constant key has jump points.
- **Pairwise tolerance:** the only variant with 0 flips on both the random and the boundary-adversarial tests. At k = 1e-9 it resolves every pair whose relative gap is ≥ 1e-8, 96.6% at exactly 1e-9 and none at 1e-10. At k = 1e-8 it resolves pairs from a gap of 1e-7 upward.
- **Seeding invariance:** with rel_binade or rel_tol monkey-patched into the R1 seeder, the full R2 P2-1 grid (2 sources × 4 topologies × sizes {24, 48} × 10 instances × 3 f, pop 120) gives identical L, U, elites and whole populations in 480/480 cases. Infeasible seeded schedules stay at 0.
- **Verdict P2-1c:** **PASS with `rel_tol`, k = 1e-9.** Zero flips at 1–4 ULP, including adversarial boundary points; resolution down to a relative gap of 1e-8; schedules identical to R1 on the whole seeding grid. k = 1e-8 is not needed.

Caveats:
- A tolerance comparator is not transitive, so it is not a strict weak order. R1 code that passes the key to `sorted()` or `min()` (e.g. `p2_1:597`, `p2_2:419`) needs `functools.cmp_to_key` and a statement that ties are rare, or a sort by raw value with tolerance used only for tie detection.
- CA-HEFT and NSGA-II (P2-2) were **not** re-run with the new comparator. That is outside R3's scope.

**Drop-in LaTeX (verbatim from `p2_1_r3_rel_eps/p2_1_r3_rel_eps_latex_rows.tex`):**

```latex
% R3 P2-1c tie-flip stress test (100,000 random pairs, R2 arrays; flips at 1/2/4 ULP, neg / pos) & max flip, adversarial boundary & resolution at rel. gap 1e-7 & agreement with raw float order
% Comparator & 1 ULP & 2 ULP & 4 ULP & boundary (max) & resolved @1e-7 & raw-order agreement
abs\_1e-12 & 0.405\% / 28.847\% & 0.845\% / 50.565\% & 1.609\% / 80.318\% & 50.075\% & 100.000\% & 100.000\% \\
rel\_literal\_1e-09 & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 0.000\% & 0.000\% & 50.235\% \\
rel\_binade\_1e-09 & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 50.018\% & 100.000\% & 100.000\% \\
rel\_tol\_1e-09 & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 0.000\% & 100.000\% & 100.000\% \\
rel\_literal\_1e-08 & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 0.000\% & 0.000\% & 50.235\% \\
rel\_binade\_1e-08 & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 49.828\% & 100.000\% & 100.000\% \\
rel\_tol\_1e-08 & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 0.000\% / 0.000\% & 0.000\% & 100.000\% & 100.000\% \\

% R3 seeding invariance vs R1 abs 1e-12 (R2 P2-1 grid): Comparator & infeasible seeded & identical L & identical elite & identical population (of N)
rel\_literal\_1e-09 & 0 & 261/480 & 0/480 & 0/480 \\
rel\_binade\_1e-09 & 0 & 480/480 & 480/480 & 480/480 \\
rel\_tol\_1e-09 & 0 & 480/480 & 480/480 & 480/480 \\
rel\_binade\_1e-08 & 0 & 480/480 & 480/480 & 480/480 \\
rel\_tol\_1e-08 & 0 & 480/480 & 480/480 & 480/480 \\
```

---

## 2. P2-2b held-out VAL_CAL calibration

**Split (chronological, audited in the JSON, `no_row_overlap = true`).** The R2 evaluation windows (29 windows, CSV rows 15,402–21,887) sit in the last ~30% of the TRAIN CSV. A 75/25 split of the whole CSV would therefore put VAL_CAL on top of the evaluation windows. The split was applied to the 67 R2 *training* windows instead, so every evaluation window stays identical and strictly later:

| Part | Windows | CSV rows | Use |
|---|---|---|---|
| TRAIN_FIT (first 75%) | 0–49 (50) | 0–11,311 | forecaster training |
| VAL_CAL (last 25%) | 50–66 (17) | 11,494–15,220 | calibration fit only, on out-of-sample predictions |
| EVAL (= R2) | 67–95 (29) | 15,402–21,887 | scoring (identical arrays to R2) |

**Method.**
- **Calibration:** per-VM OLS scale+offset (`y = a + b·ŷ`, R2 function), fitted on the TRAIN_FIT models' VAL_CAL predictions.
- **Scoring:** R2 non-rewarded J_ceil scoring with no repair, CA-HEFT(0.5), the same oracle bank, 4 topologies × γ {0.05, 0.10, 0.15} × 5 seeds × 29 windows = 145 pairs per cell.
- **Statistics:** W/L/T at tolerance 1e-12; two-sided Wilcoxon signed-rank; Holm across the 12 cells within each comparison.

Arms:
- `pto_fit`, `dfl_fit`: trained on TRAIN_FIT.
- `pto_valcal`, `dfl_valcal`: held-out calibrated.
- `dfl_iscal`: R2-style in-sample calibration on the same TRAIN_FIT model.
- `pto_full`: the R2 PtO, reproduced exactly.

### Forecast bias and MAE on EVAL (gCO2/kWh, mean over 4 topologies × 5 seeds, FP32)

| Arm | eval bias | eval MAE |
|---|---|---|
| PtO raw / VAL_CAL-cal / in-sample-cal | −1.38 / −7.40 / −4.89 | 109.47 / 119.87 / 108.30 |
| DFL raw / VAL_CAL-cal / in-sample-cal | −73.96 / −33.67 / −34.30 | 148.98 / 135.73 / 127.69 |

On VAL_CAL itself, PtO over-predicts by +11.7 and DFL under-predicts by −39.3. The VAL_CAL fit therefore shifts PtO downward, which on EVAL makes PtO's feasibility collapse from 35.2–48.3% to 6.9–28.3% (pto_valcal, Table F). Held-out calibration roughly halves DFL's under-prediction, the same as in-sample calibration does, but it does not remove it.

### Results (FP32; TF32 has the same significance pattern in every family, with pooled W/L/T differing by at most 1 pair)

| Comparison (A vs B) | cells A lower R̄ | Holm-sig better / worse (of 12) | pooled W/L/T (A) | feasible-only Holm-sig better / worse |
|---|---|---|---|---|
| **DFL-valcal vs PtO (TRAIN_FIT)**, primary | **0/12** | **0 / 11** | 121 / 572 / 1047 | 2 / 0 |
| DFL-valcal vs PtO-valcal | 7/12 | 1 / 1 | 77 / 103 / 1560 | 0 / 2 |
| DFL-valcal vs PtO-full (R2 PtO) | 0/12 | 0 / 11 | 106 / 479 / 1155 | 1 / 0 |
| DFL vs PtO (both TRAIN_FIT, raw) | 0/12 | 0 / 11 | 53 / 630 / 1057 | 2 / 0 |
| DFL-valcal vs DFL in-sample-cal | 0/12 | 0 / 11 | 99 / 276 / 1365 | 4 / 0 |

What the table shows:
- **Primary result:** with held-out calibration, Surrogate-DFL still has higher strict regret than PtO in **12/12 cells**, Holm-significant in **11/12**. The exception is chain γ = 0.15: ΔR̄ = +0.129, p_Holm = 0.0520. DFL-valcal realised feasibility is 5.5–11.0%, or 31.0% at chain 0.15, against 35.2–48.3% for PtO.
- **Feasible-only subset:** this subset is small (7–15 pairs per cell, 45 at chain 0.15). DFL-valcal has lower R̄ in 11/12 cells, significant in 2 (chain 0.10, p_Holm 0.0013; chain 0.15, p_Holm < 1e-4). Both arms are feasible only in the easiest windows, and DFL-valcal is feasible in 5–11% of pairs, so this does not offset the strict result.
- **DFL-valcal vs PtO-valcal** is mostly ties: 1,560/1,740 pairs, because both arms usually violate the budget and are scored at J_ceil. One significant cell each way: better at chain 0.15 (p 0.0430), worse at diamond 0.05 (p 0.0007).
- **Held-out vs in-sample calibration:** held-out is worse than the R2-style in-sample calibration in 11/12 cells. In-sample calibration over a period closer in level to EVAL is not leakage here, because EVAL is later than both. But it does mean the R2 DFL-cal numbers were the more favourable calibration for DFL.
- **Verdict P2-2b (VAL_CAL):** held-out mean/scale calibration does **not** rescue Surrogate-DFL. The R2 conclusion (DFL worse than PtO under non-rewarded scoring) holds with no in-sample calibration.

### Drop-in LaTeX (verbatim from `p2_2b_r3_valcal_h200_fp32/p2_2b_r3_valcal_latex_table_rows.tex`; TF32 rows are in the `_tf32` folder)

```latex
% R3 Table E (fp32): held-out VAL_CAL-calibrated Surrogate-DFL vs PtO (both trained on TRAIN_FIT), strict non-rewarded regret
% Topology & gamma & Rbar PtO & Rbar DFL-valcal & dRbar & Rmax PtO & Rmax DFL-valcal & W/L/T (DFL-valcal) & p_Holm
diamond & 0.05 & 1.6334 & 2.1749 & +0.5415 & 2.7040 & 3.4135 & 6/56/83 & $<10^{-4}$ \\
diamond & 0.10 & 1.3627 & 1.7024 & +0.3397 & 2.1846 & 2.6390 & 10/42/93 & $<10^{-4}$ \\
diamond & 0.15 & 1.1503 & 1.5740 & +0.4237 & 1.7908 & 2.3856 & 5/49/91 & $<10^{-4}$ \\
wide & 0.05 & 1.4669 & 2.1335 & +0.6666 & 2.4909 & 3.4135 & 9/57/79 & $<10^{-4}$ \\
wide & 0.10 & 1.0614 & 1.6069 & +0.5455 & 1.7776 & 2.4739 & 12/58/75 & $<10^{-4}$ \\
wide & 0.15 & 0.9694 & 1.4317 & +0.4622 & 1.5553 & 2.1585 & 9/54/82 & $<10^{-4}$ \\
chain & 0.05 & 1.8257 & 2.6660 & +0.8403 & 3.0377 & 4.3910 & 9/47/89 & $<10^{-4}$ \\
chain & 0.10 & 1.2885 & 2.0711 & +0.7826 & 2.0329 & 3.3341 & 15/39/91 & $<10^{-4}$ \\
chain & 0.15 & 0.8755 & 1.0044 & +0.1288 & 1.3858 & 1.5744 & 23/19/103 & 0.0520 \\
layered & 0.05 & 1.4383 & 1.9000 & +0.4617 & 2.3784 & 2.9878 & 10/46/89 & $<10^{-4}$ \\
layered & 0.10 & 1.1308 & 1.5533 & +0.4225 & 1.8084 & 2.3817 & 8/52/85 & $<10^{-4}$ \\
layered & 0.15 & 1.0196 & 1.3772 & +0.3576 & 1.5734 & 2.0526 & 5/53/87 & $<10^{-4}$ \\

% R3 Table F (fp32): realised feasibility and mean violation (gCO2e), TRAIN_FIT models
% Topology & gamma & Feas PtO & Feas DFL & Feas DFL-valcal & Feas PtO-valcal & Viol PtO & Viol DFL & Viol DFL-valcal
diamond & 0.05 & 41.4\% & 1.4\% & 6.2\% & 10.3\% & 3.1129 & 10.4450 & 8.3457 \\
diamond & 0.10 & 35.2\% & 2.1\% & 10.3\% & 9.0\% & 3.0433 & 10.3041 & 8.4310 \\
diamond & 0.15 & 37.2\% & 2.1\% & 5.5\% & 9.0\% & 3.1790 & 10.4625 & 8.5134 \\
wide & 0.05 & 45.5\% & 0.0\% & 10.3\% & 11.7\% & 4.0358 & 13.9847 & 11.0518 \\
wide & 0.10 & 48.3\% & 0.7\% & 9.7\% & 6.9\% & 3.9545 & 13.9890 & 11.5401 \\
wide & 0.15 & 43.4\% & 2.8\% & 10.3\% & 7.6\% & 4.2206 & 14.0708 & 11.6499 \\
chain & 0.05 & 37.9\% & 0.0\% & 10.3\% & 7.6\% & 5.2371 & 8.8902 & 9.4693 \\
chain & 0.10 & 36.6\% & 13.8\% & 11.0\% & 11.7\% & 3.9972 & 5.6659 & 6.1646 \\
chain & 0.15 & 43.4\% & 31.7\% & 31.0\% & 28.3\% & 1.7804 & 2.3428 & 2.5243 \\
layered & 0.05 & 36.6\% & 0.0\% & 8.3\% & 6.9\% & 4.0983 & 13.4933 & 10.5328 \\
layered & 0.10 & 40.0\% & 0.0\% & 9.7\% & 8.3\% & 3.9085 & 13.3969 & 10.7329 \\
layered & 0.15 & 38.6\% & 2.1\% & 8.3\% & 7.6\% & 3.7935 & 13.1889 & 10.7983 \\

% R3 Table G (fp32): feasible-only paired regret, DFL-valcal vs PtO (both realised-feasible)
% Topology & gamma & n_both & dRbar & W/L/T & p_Holm
diamond & 0.05 & 7 & -0.6656 & 4/3/0 & 1.0000 \\
diamond & 0.10 & 14 & -0.1771 & 9/5/0 & 0.4449 \\
diamond & 0.15 & 8 & -0.0975 & 5/3/0 & 1.0000 \\
wide & 0.05 & 15 & -0.1840 & 9/6/0 & 1.0000 \\
wide & 0.10 & 14 & -0.2285 & 12/2/0 & 0.1343 \\
wide & 0.15 & 15 & -0.0627 & 9/6/0 & 1.0000 \\
chain & 0.05 & 14 & -0.1047 & 8/6/0 & 1.0000 \\
chain & 0.10 & 15 & -0.5438 & 14/1/0 & 0.0013 \\
chain & 0.15 & 45 & -0.0610 & 23/1/21 & $<10^{-4}$ \\
layered & 0.05 & 9 & -0.1051 & 7/2/0 & 1.0000 \\
layered & 0.10 & 12 & -0.0280 & 6/6/0 & 1.0000 \\
layered & 0.15 & 10 & +0.0047 & 3/7/0 & 1.0000 \\

% R3 Table H (fp32): DFL-valcal vs PtO-valcal and vs PtO-full (R2 PtO, 67 windows), strict
% Topology & gamma & dRbar vs PtO-valcal & W/L/T & p_Holm & dRbar vs PtO-full & W/L/T & p_Holm
diamond & 0.05 & +0.1675 & 0/15/130 & 0.0007 & +0.3873 & 6/43/96 & $<10^{-4}$ \\
diamond & 0.10 & +0.0164 & 2/13/130 & 0.6660 & +0.2404 & 9/34/102 & $<10^{-4}$ \\
diamond & 0.15 & +0.0502 & 2/11/132 & 0.1343 & +0.3690 & 4/42/99 & $<10^{-4}$ \\
wide & 0.05 & +0.1402 & 8/13/124 & 1.0000 & +0.5973 & 8/53/84 & $<10^{-4}$ \\
wide & 0.10 & -0.0269 & 7/9/129 & 1.0000 & +0.4817 & 11/47/87 & $<10^{-4}$ \\
wide & 0.15 & -0.0219 & 11/7/127 & 1.0000 & +0.4263 & 7/47/91 & $<10^{-4}$ \\
chain & 0.05 & -0.0508 & 10/6/129 & 0.4559 & +0.8230 & 10/44/91 & $<10^{-4}$ \\
chain & 0.10 & +0.0085 & 6/6/133 & 1.0000 & +0.4834 & 15/30/100 & 0.0022 \\
chain & 0.15 & -0.0273 & 9/0/136 & 0.0430 & +0.0830 & 14/12/119 & 0.1291 \\
layered & 0.05 & -0.0201 & 9/6/130 & 1.0000 & +0.3821 & 10/38/97 & $<10^{-4}$ \\
layered & 0.10 & -0.0104 & 6/10/129 & 1.0000 & +0.3519 & 7/45/93 & $<10^{-4}$ \\
layered & 0.15 & -0.0113 & 7/7/131 & 1.0000 & +0.2769 & 5/44/96 & $<10^{-4}$ \\
```

---

## Verdicts

| Gate | R3 verdict | Evidence |
|---|---|---|
| P2-1c (tie-break) | **PASS with `rel_tol` k = 1e-9**. The literal `round(x/eps_rel)` substitution is degenerate and the binade grid fails at boundaries | §1 table; 0/0/0 flips random and adversarial; 480/480 seeding-identical |
| P2-2b (held-out calibration) | **DFL not rescued**: worse than PtO in 12/12 cells, Holm-significant in 11/12 (FP32 and TF32) | Table E; pooled W/L/T 121/572/1047 |

## Files

- `results_h200_vnext_R3/` (11 files + `SHA256SUMS.txt`): `p2_1_r3_rel_eps/`, `p2_2b_r3_valcal_h200_fp32/`, `p2_2b_r3_valcal_h200_tf32/` (JSON, per-pair CSV, LaTeX), `logs/`
- `results_h200_vnext_R3_SMOKE/`: smoke outputs (tiny configuration, not for citation)
- `code/`: all scripts run, `r1_modules/`, sha lists
- `logs/`: production and smoke logs, `r3_tsp_info.txt` (tsp -i 14 and 13)

## Not done (outside the R3 scope)

- CA-HEFT and NSGA-II (P2-2) re-run with the `rel_tol` comparator.
- Integrating the comparator into the R1 modules. That would be a code change to Tier-2 vNext; the R1 modules stay byte-identical here.
