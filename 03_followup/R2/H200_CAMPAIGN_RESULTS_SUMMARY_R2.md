# H200 Phase-2 `vNext` R2 — `H200_RUN_2026-12-18_R2_NO_FALLBACK_LEAK` (Tier-2, exploratory)

**Supersedes for Paper 2:** the R1 P2-2b table (`H200_RUN_2026-12-18/`), which is retained unchanged as evidence of the fallback leak. Nothing here touches `v4.1-FRZ` (`9400430`) or the sealed TEST split.
**Every number below comes from the retained files in this folder.** All 20 production result files, the smoke files and the code were SHA-256-verified after download against `SHA256SUMS.txt` / `R2_CODE_SHA256SUMS.txt` written on the VM. A re-check after this run showed `H200_RUN_2026-12-18/` still byte-identical to its own checksum list.

## 1. Execution record

| Item | Value |
|---|---|
| Host / GPU | `gpu-110-110`, `NVIDIA H200-1-18C MIG 1g.18gb` (shared slice; other projects' processes untouched); Python 3.12.3, torch 2.11.0+cu130 |
| Remote dir | `~/CARBONLGMH/phase2_vnext_h200_R2_NO_FALLBACK_LEAK/`; R1 dirs only read |
| R1 code used | `r1_modules/` = byte-identical copies of the 4 turnkey modules (SHA-256 `f829e6d5…`, `565af73f…`, `f811773f…`, `0332217b…`); R2 adds only new driver scripts (`code/`) |
| Data | `data/TRAIN_NW_BY_BB_gCO2_per_kWh.csv` only (TRAIN split). The runner refuses any path containing `TEST`/`data_test`. |
| Smoke | `SMOKE_MODE=1 bash run_r2.sh` → exit 0 (`results_h200_vnext_R2_SMOKE/`, `logs/p2_vnext_R2_smoke_20261218.log`) |
| Production | Task Spooler **job 9**, label `H200_RUN_2026-12-18_R2_NO_FALLBACK_LEAK`, started 22:14:24, ended 22:22:08 (VM clock), **run time 463.57 s, exit 0** (`logs/p2_vnext_R2_tsp_job9_20261218.info`, `logs/p2_vnext_R2_production_20261218.log`) |
| Failed queue attempts | Jobs 1, 2, 4 and 8 died in 0.01 s, before any output, because of a bug in my runner: `OUT=…$([[ $SMOKE == 1 ]] && echo _SMOKE)` returns 1 under `set -e` when `SMOKE=0`. Fixed, then job 9 queued. Jobs 3, 5, 6 and 7 were one-line Task Spooler probes. None of these touched data. |

**Integrity check on the R2 scoring code.** For every cell, R2 also recomputes the R1 (leaky) score from the same forecasts and schedules. It matches the R1 production JSONs **exactly to 6 decimals in 12/12 cells, for both FP32 and TF32** (max abs diff 0.0). So the R2 forecasts and schedules are the R1 ones, CUDA training was reproducible across runs, and every R1→R2 difference comes from scoring alone.

## 2. Verdicts

| Gate | R2 verdict | Measured |
|---|---|---|
| **P2-1a** seeded fallback (full scale) | **PASS** | 0 / 57,600 seeded individuals infeasible (2 carbon sources × 4 topologies × sizes {24, 48} × 10 instances × 3 f × pop 120). Naive random init: 99.998% infeasible. Holds **by construction** (B ≥ L and the seeder accepts only feasible moves), so it is an implementation check, not an empirical finding. |
| **P2-1b** wide @ pop 120 | **PASS** | Elite seed feasible in 100% of wide instances; populations 100% feasible (≥ 90% required); mean ≥ 33.65 distinct assignments per 120-member population (minimum cell mean). |
| **P2-1c** tie-flip immunity | **FAIL** | The R1 test can never fail: at a cost of 12.35, +4.4e-16 leaves the value unchanged (`base + 4.4e-16 == base`). On 100,000 random pairs the ε = 1e-12 key flips at 4.4e-16 in 1 case (cost −4.4e-16 / makespan +4.4e-16), and at **1 / 2 / 4 ULP in 0.41 / 0.85 / 1.61%** (cost down, makespan up) and **28.8 / 50.6 / 80.3%** (cost up, makespan down). Cause: one ULP of a makespan of about 500–3,000 s is 1.1e-13 to 4.5e-13, a sizeable fraction of ε = 1e-12. A 1e-12 absolute grid therefore cannot absorb makespan rounding. (The raw float key flips in 100% of the cases where the perturbation makes B strictly better.) Fix: a relative or coarser ε for makespan. That is a protocol change; not made. |
| **P2-2a** baseline integrity (full scale) | **PASS** | 1,920 / 1,920 schedules feasible (GreedyCAST, CA-HEFT and NSGA-II with 2 seeds; same grid as P2-1 minus pop; NSGA-II pop 120 × 40 gens). |
| **P2-2 quality** (paired, Holm over 24 cells × 3 pairs per metric) | **Reported** | Makespan, NSGA-II vs CA-HEFT: W/L/T 347/133/0; NSGA-II significantly better in 13/24 cells, significantly worse in 2 (synthetic diamond 0.05, p_Holm 0.0477; CO2Map chain 0.15, p 0.0044). NSGA-II vs GreedyCAST: 426/54/0, better in 18/24, never significantly worse. CA-HEFT vs GreedyCAST: 395/79/6, better in 16/24. Carbon: all three sit just under B (E/B 0.81–0.996); significant carbon differences in at most 3/24 cells per pair. NSGA-II seed spread (2 seeds): mean 41.3 s of makespan. |
| **P2-2b** DFL vs PtO, non-rewarded scoring | **Surrogate-DFL LOSES to PtO in 12/12 cells** (FP32 and TF32) | See §3. |
| **P2-2b** calibrated DFL | **Calibration does not remove the gap**; DFL-cal still significantly worse than PtO in 9/12 cells (FP32 and TF32) | See §3.3. |
| **P2-2c** solver-noise SNR (strict scoring) | **PASS 4/4** | σ_MH ≤ 0.10·ΔVoI on all topologies (SNR_MH 18.4–1,197 FP32; 10.2–1,197 TF32). ΔVoI is now 1.26–1.51 because violations are scored at J_ceil. |
| **P2-3** trained checkpoint | **PASS**; bit-reproducible across two processes | §4. |

## 3. P2-2b with non-rewarded fallback scoring

**Scoring.** No repair. If the realised carbon exceeds the budget (E(π; c) > B), each preference w is scored at J_ceil(w) = w_T·(T_ub − t_min)/t_span + w_E·(B − e_min)/e_span. Here T_ub = Σ_tasks (slowest duration + largest incoming transfer time), which bounds the makespan of any assignment under the simulator (`r2_common.makespan_upper_bound`). Every feasible schedule has E ≤ B, so J_ceil ≥ J(π) for all feasible π, and violating can never lower regret. The oracle bank, preference grid, CA-HEFT decision rule, forecasts and data split are the R1 code, unchanged. n = 145 pairs per cell (29 eval windows × 5 seeds). Wilcoxon signed-rank (two-sided, non-zero differences). Holm across the 12 cells within each comparison and metric family. W/L/T counts DFL wins with tolerance 1e-12.

### 3.1 Headline (strict, FP32)
- **Surrogate-DFL has higher regret than PtO in every cell.** ΔR̄ ranges from +0.1019 (chain 0.15) to +0.9937 (chain 0.05), all 12 with p_Holm ≤ 0.0047. Totals over 1,740 pairs: W/L/T = **31 / 537 / 1,172**. Minimax regret R_max is also higher for DFL in all 12 cells. Ties are pairs where both arms violate and get the same ceiling.
- **Mechanism: DFL forecasts under-predict carbon.** Mean signed eval bias (forecast − truth) is **−76.1 gCO2/kWh** for DFL (range −81.7 to −67.9 across topology × seed) against **−0.48** for PtO (range −4.8 to +5.9). MAE is 150.2 vs 111.3. SPO+ only constrains the relative ordering of VM costs, so the absolute level drifts low. CA-HEFT then plans against a budget it believes it meets, and the realised carbon overshoots.
- **Realised feasibility (1 − fallback):** PtO 26.9–42.1%; DFL 0.0–8.3% in 11 cells (29.0% at chain 0.15). Mean violation: PtO 1.95–5.88 gCO2e; DFL 2.50–15.34 gCO2e per pair.
- **Feasible-only subset (both arms feasible):** n_both = 0 in 6 cells, 1–9 in 5 cells, and 42 at chain 0.15. On these few pairs DFL's mean ΔR̄ is negative (−0.0125 to −0.4092), but **no cell is significant after Holm** (smallest p_Holm 0.0938). The subset is strongly selected (DFL is feasible only on easy windows), so it does not support a DFL advantage.
- **R1 → R2:** the R1 "DFL wins in 4/12 cells" came entirely from the truth-informed repair. With the repair removed, the sign reverses in all 12 cells.

### 3.2 FP32 vs TF32 training
The significance pattern is identical: 12/12 for DFL vs PtO, and the same 9/12 for DFL-cal vs PtO. Mean regrets differ by at most 0.001012 (diamond 0.05). Feasibility rates are identical for DFL and DFL-cal, and within 0.007 for PtO-cal. P2-2c σ_MH differs only for chain (0.0815 vs 0.1480), because the NSGA-II runs see the slightly different PtO forecasts. At this scale, training precision does not change any decision-level conclusion.

### 3.3 Does mean/scale calibration rescue Surrogate-DFL? — No
Calibration is a per-VM affine map y = a + b·ŷ fitted by OLS on the training windows only, using in-sample predictions. All training windows are chronologically before every eval window. The same map is also applied to PtO as a control.
- DFL eval bias drops from −76.1 to **−33.6 gCO2/kWh** (MAE 150.2 → 129.1). The in-sample fit does not fully transfer to the later eval windows. PtO-cal bias is −6.0 (MAE 111.1).
- DFL-cal feasibility rises to **13.1–31.0%**, still below PtO (26.9–42.1%). Mean violation falls to 2.28–8.79 gCO2e.
- **DFL-cal vs PtO (strict): ΔR̄ > 0 in all 12 cells, significant in 9/12** (not significant: chain 0.10, chain 0.15, layered 0.05). Totals W/L/T **170 / 411 / 1,159**.
- On the feasible-only subset (n_both 14–45), DFL-cal is significantly better than PtO in 3 cells (chain 0.05, chain 0.10, layered 0.05) and significantly worse in 1 (diamond 0.15). The same selection caveat applies.
- Like-for-like control, DFL-cal vs PtO-cal (strict): DFL-cal is significantly worse in 4 cells (diamond 0.10, 0.15; wide 0.05, 0.10) and significantly better in 2 (chain 0.10; layered 0.05). The rest are not significant (JSON field `dfl_cal_vs_pto_cal_*`).
- **Honest outcome:** a mean/scale correction recovers part of the feasibility lost by SPO+. Under strict scoring, calibrated Surrogate-DFL still ties or loses to PtO in every cell and never significantly beats it. With this surrogate (budget-free per-task LP relaxation), this decision rule (CA-HEFT 0.5) and these binding budgets, decision-focused training does not pay off.

## 4. P2-3 on a trained PtO checkpoint

The checkpoint is `pto_lstm_diamond_seed42_fp32.pt` (SHA-256 `db690066…e774`): the R1 `CarbonLSTMForecaster` trained in FP32 on CUDA, with weights exactly FP32-representable. Inputs are the first 64 TRAIN windows, standardised with the checkpoint statistics. Batch 64, 30 repeats, 3 warm-up runs. Outputs are compared in network units; absolute error is converted to gCO2/kWh with y_scale = 442.93. The audit ran as two independent processes, A and B, and **all four SHA-256 digests are identical across A and B** (and across the 30 repeats).

| Mode | Max ULP | Median ULP | P95 ULP | Max abs err (gCO2/kWh) | Median ms (A / B) | SHA-256 (16) |
|---|---|---|---|---|---|---|
| cpu_fp64_1t (ref) | 0 | 0 | 0 | 0 | 2.282 / 2.240 | e9eb930571135bd2 |
| cpu_fp32_1t | 10 | 1 | 3 | 0.000353 | 0.629 / 0.630 | 2ceb109b7f97bd32 |
| cuda_fp32 (TF32 off) | 154 | 6 | 32 | 0.001553 | 8.948 / 9.327 | c55917c440dd4a45 |
| cuda_tf32 | 11,786 | 837 | 4,095.25 | 0.177565 | 9.305 / 9.331 | af73fbe83c87fe2c |

On the trained network, TF32 drift is about 77× the FP32 drift (max ULP) and reaches 0.18 gCO2/kWh. The random-weight R1 audit gave 918,812 / 8,164 max ULP. That workload's outputs sit near zero, which inflates ULP counts. The trained-checkpoint numbers are the ones to cite. The T4 row is still open.

## 5. What R2 does not settle
- J_ceil is a valid but loose ceiling (T_ub is a sum over all tasks), so violating pairs are penalised heavily. The W/L/T counts and the feasibility rates do not depend on the ceiling's size.
- Calibration was fitted in-sample on training windows. A held-out calibration slice, or VAL-split calibration, was not tried.
- P2-1/P2-2 use the R1 synthetic DAG generator. In the `co2map_train` source, hourly TRAIN values are mapped onto the generator's 120 × 60 s slots, so the trace is real but the time scale is the generator's.
- The P2-1c failure and its fix (a relative or coarser ε for makespan) need your decision before any re-run.

## 6. Drop-in IEEEtran LaTeX rows (verbatim from the generated files)

**P2-2b R2, H200 FP32 (Tables A–D)** — `p2_2b_r2_h200_fp32/p2_2b_r2_latex_table_rows.tex`
```latex
% R2 Table A (fp32): strict non-rewarded regret, Surrogate-DFL vs PtO
% Topology & gamma & Rbar PtO & Rbar DFL & dRbar & Rmax PtO & Rmax DFL & W/L/T (DFL) & p_Holm
diamond & 0.05 & 1.7876 & 2.3032 & +0.5156 & 2.9086 & 3.6413 & 2/46/97 & $<10^{-4}$ \\
diamond & 0.10 & 1.4620 & 1.8242 & +0.3622 & 2.3159 & 2.8250 & 2/41/102 & $<10^{-4}$ \\
diamond & 0.15 & 1.2050 & 1.6064 & +0.4013 & 1.8678 & 2.4246 & 3/43/99 & $<10^{-4}$ \\
wide & 0.05 & 1.5362 & 2.3837 & +0.8475 & 2.6078 & 3.8041 & 0/61/84 & $<10^{-4}$ \\
wide & 0.10 & 1.1252 & 1.7776 & +0.6524 & 1.8458 & 2.7269 & 0/58/87 & $<10^{-4}$ \\
wide & 0.15 & 1.0054 & 1.5536 & +0.5482 & 1.5733 & 2.3178 & 1/53/91 & $<10^{-4}$ \\
chain & 0.05 & 1.8430 & 2.8367 & +0.9937 & 3.0499 & 4.6495 & 1/50/94 & $<10^{-4}$ \\
chain & 0.10 & 1.5878 & 2.1014 & +0.5137 & 2.5330 & 3.3755 & 11/31/103 & 0.0004 \\
chain & 0.15 & 0.9214 & 1.0233 & +0.1019 & 1.4574 & 1.5974 & 10/16/119 & 0.0047 \\
layered & 0.05 & 1.5179 & 1.9915 & +0.4736 & 2.4867 & 3.1033 & 0/44/101 & $<10^{-4}$ \\
layered & 0.10 & 1.2014 & 1.6419 & +0.4406 & 1.9086 & 2.4853 & 0/48/97 & $<10^{-4}$ \\
layered & 0.15 & 1.1003 & 1.4443 & +0.3440 & 1.6875 & 2.1304 & 1/46/98 & $<10^{-4}$ \\

% R2 Table B (fp32): feasible-only paired regret (both arms realised-feasible)
% Topology & gamma & n_both & Rbar PtO & Rbar DFL & dRbar & W/L/T (DFL) & p_Holm
diamond & 0.05 & 0 & -- & -- & -- & 0/0/0 & -- \\
diamond & 0.10 & 2 & 0.6929 & 0.2976 & -0.3953 & 2/0/0 & 1.0000 \\
diamond & 0.15 & 3 & 0.4570 & 0.2989 & -0.1581 & 3/0/0 & 1.0000 \\
wide & 0.05 & 0 & -- & -- & -- & 0/0/0 & -- \\
wide & 0.10 & 0 & -- & -- & -- & 0/0/0 & -- \\
wide & 0.15 & 1 & 0.4745 & 0.2173 & -0.2572 & 1/0/0 & 1.0000 \\
chain & 0.05 & 1 & 0.6024 & 0.1933 & -0.4092 & 1/0/0 & 1.0000 \\
chain & 0.10 & 9 & 0.3647 & 0.1692 & -0.1955 & 8/1/0 & 0.0938 \\
chain & 0.15 & 42 & 0.1935 & 0.1810 & -0.0125 & 10/3/29 & 1.0000 \\
layered & 0.05 & 0 & -- & -- & -- & 0/0/0 & -- \\
layered & 0.10 & 0 & -- & -- & -- & 0/0/0 & -- \\
layered & 0.15 & 0 & -- & -- & -- & 0/0/0 & -- \\

% R2 Table C (fp32): realised feasibility (1 - fallback) and mean violation (gCO2e, all pairs)
% Topology & gamma & Feas PtO & Feas DFL & Feas DFL-cal & Viol PtO & Viol DFL & Viol DFL-cal
diamond & 0.05 & 31.7\% & 1.4\% & 13.1\% & 3.7572 & 11.0161 & 6.2747 \\
diamond & 0.10 & 29.7\% & 1.4\% & 13.8\% & 3.9448 & 10.8409 & 6.3913 \\
diamond & 0.15 & 31.7\% & 2.1\% & 15.9\% & 4.0100 & 10.8995 & 6.5536 \\
wide & 0.05 & 42.1\% & 0.0\% & 20.7\% & 4.7306 & 15.1405 & 8.3248 \\
wide & 0.10 & 40.0\% & 0.0\% & 17.2\% & 4.9027 & 15.1441 & 8.7206 \\
wide & 0.15 & 37.2\% & 0.7\% & 20.7\% & 5.1177 & 15.3370 & 8.7935 \\
chain & 0.05 & 35.2\% & 0.7\% & 20.7\% & 5.8812 & 9.8395 & 7.8974 \\
chain & 0.10 & 26.9\% & 8.3\% & 17.9\% & 4.4452 & 6.1944 & 5.5796 \\
chain & 0.15 & 37.9\% & 29.0\% & 31.0\% & 1.9534 & 2.4966 & 2.2777 \\
layered & 0.05 & 30.3\% & 0.0\% & 20.7\% & 4.7725 & 14.2711 & 8.0003 \\
layered & 0.10 & 33.1\% & 0.0\% & 16.6\% & 4.6485 & 14.1832 & 8.2538 \\
layered & 0.15 & 31.7\% & 0.7\% & 19.3\% & 4.7604 & 14.2459 & 8.5784 \\

% R2 Table D (fp32): calibrated Surrogate-DFL (DFL-cal) vs PtO, strict regret
% Topology & gamma & Rbar DFL-cal & dRbar vs PtO & W/L/T & p_Holm & n_both & feas-only dRbar & p_Holm(feas)
diamond & 0.05 & 2.0475 & +0.2600 & 10/36/99 & 0.0011 & 14 & -0.2679 & 0.7845 \\
diamond & 0.10 & 1.6496 & +0.1876 & 9/38/98 & 0.0009 & 16 & -0.0594 & 1.0000 \\
diamond & 0.15 & 1.4640 & +0.2590 & 6/45/94 & $<10^{-4}$ & 18 & +0.1872 & 0.0005 \\
wide & 0.05 & 1.8451 & +0.3089 & 13/37/95 & $<10^{-4}$ & 29 & -0.0496 & 1.0000 \\
wide & 0.10 & 1.4976 & +0.3723 & 13/46/86 & $<10^{-4}$ & 24 & +0.0025 & 1.0000 \\
wide & 0.15 & 1.3087 & +0.3033 & 12/44/89 & $<10^{-4}$ & 28 & +0.0660 & 0.7845 \\
chain & 0.05 & 2.3241 & +0.4812 & 19/28/98 & 0.0122 & 27 & -0.1835 & 0.0018 \\
chain & 0.10 & 1.9748 & +0.3870 & 21/24/100 & 0.3217 & 20 & -0.1564 & 0.0036 \\
chain & 0.15 & 1.0040 & +0.0826 & 12/14/119 & 0.3217 & 45 & -0.0160 & 0.1240 \\
layered & 0.05 & 1.6256 & +0.1077 & 22/22/101 & 0.3217 & 25 & -0.0921 & 0.0029 \\
layered & 0.10 & 1.4014 & +0.2000 & 17/36/92 & 0.0016 & 19 & -0.1511 & 0.2809 \\
layered & 0.15 & 1.2445 & +0.1442 & 16/41/88 & 0.0113 & 17 & +0.0457 & 0.7213 \\
```

**P2-2b R2, H200 TF32 (Tables A–D)** — `p2_2b_r2_h200_tf32/p2_2b_r2_latex_table_rows.tex`
```latex
% R2 Table A (tf32): strict non-rewarded regret, Surrogate-DFL vs PtO
% Topology & gamma & Rbar PtO & Rbar DFL & dRbar & Rmax PtO & Rmax DFL & W/L/T (DFL) & p_Holm
diamond & 0.05 & 1.7866 & 2.3032 & +0.5166 & 2.9090 & 3.6413 & 2/46/97 & $<10^{-4}$ \\
diamond & 0.10 & 1.4620 & 1.8242 & +0.3622 & 2.3151 & 2.8250 & 2/41/102 & $<10^{-4}$ \\
diamond & 0.15 & 1.2060 & 1.6064 & +0.4003 & 1.8688 & 2.4246 & 3/43/99 & $<10^{-4}$ \\
wide & 0.05 & 1.5360 & 2.3837 & +0.8476 & 2.6076 & 3.8041 & 0/61/84 & $<10^{-4}$ \\
wide & 0.10 & 1.1257 & 1.7776 & +0.6519 & 1.8460 & 2.7269 & 0/58/87 & $<10^{-4}$ \\
wide & 0.15 & 1.0053 & 1.5536 & +0.5483 & 1.5732 & 2.3178 & 1/53/91 & $<10^{-4}$ \\
chain & 0.05 & 1.8428 & 2.8367 & +0.9938 & 3.0496 & 4.6495 & 1/50/94 & $<10^{-4}$ \\
chain & 0.10 & 1.5887 & 2.1014 & +0.5127 & 2.5349 & 3.3755 & 11/31/103 & 0.0004 \\
chain & 0.15 & 0.9215 & 1.0233 & +0.1018 & 1.4574 & 1.5972 & 10/16/119 & 0.0056 \\
layered & 0.05 & 1.5179 & 1.9915 & +0.4736 & 2.4867 & 3.1033 & 0/44/101 & $<10^{-4}$ \\
layered & 0.10 & 1.2014 & 1.6419 & +0.4406 & 1.9086 & 2.4853 & 0/48/97 & $<10^{-4}$ \\
layered & 0.15 & 1.1004 & 1.4443 & +0.3439 & 1.6875 & 2.1304 & 1/46/98 & $<10^{-4}$ \\

% R2 Table B (tf32): feasible-only paired regret (both arms realised-feasible)
% Topology & gamma & n_both & Rbar PtO & Rbar DFL & dRbar & W/L/T (DFL) & p_Holm
diamond & 0.05 & 0 & -- & -- & -- & 0/0/0 & -- \\
diamond & 0.10 & 2 & 0.6929 & 0.2976 & -0.3953 & 2/0/0 & 1.0000 \\
diamond & 0.15 & 3 & 0.4570 & 0.2989 & -0.1581 & 3/0/0 & 1.0000 \\
wide & 0.05 & 0 & -- & -- & -- & 0/0/0 & -- \\
wide & 0.10 & 0 & -- & -- & -- & 0/0/0 & -- \\
wide & 0.15 & 1 & 0.4745 & 0.2151 & -0.2594 & 1/0/0 & 1.0000 \\
chain & 0.05 & 1 & 0.6024 & 0.1933 & -0.4092 & 1/0/0 & 1.0000 \\
chain & 0.10 & 9 & 0.3639 & 0.1692 & -0.1947 & 8/1/0 & 0.0938 \\
chain & 0.15 & 42 & 0.1936 & 0.1809 & -0.0127 & 10/3/29 & 1.0000 \\
layered & 0.05 & 0 & -- & -- & -- & 0/0/0 & -- \\
layered & 0.10 & 0 & -- & -- & -- & 0/0/0 & -- \\
layered & 0.15 & 0 & -- & -- & -- & 0/0/0 & -- \\

% R2 Table C (tf32): realised feasibility (1 - fallback) and mean violation (gCO2e, all pairs)
% Topology & gamma & Feas PtO & Feas DFL & Feas DFL-cal & Viol PtO & Viol DFL & Viol DFL-cal
diamond & 0.05 & 31.7\% & 1.4\% & 13.1\% & 3.7578 & 11.0214 & 6.2734 \\
diamond & 0.10 & 29.7\% & 1.4\% & 13.8\% & 3.9539 & 10.8502 & 6.3878 \\
diamond & 0.15 & 31.7\% & 2.1\% & 15.9\% & 4.0127 & 10.8824 & 6.5712 \\
wide & 0.05 & 42.1\% & 0.0\% & 20.7\% & 4.7333 & 15.1526 & 8.3245 \\
wide & 0.10 & 40.0\% & 0.0\% & 17.2\% & 4.8938 & 15.1452 & 8.7220 \\
wide & 0.15 & 37.2\% & 0.7\% & 20.7\% & 5.1148 & 15.3266 & 8.8019 \\
chain & 0.05 & 35.2\% & 0.7\% & 20.7\% & 5.8844 & 9.8410 & 7.8964 \\
chain & 0.10 & 26.9\% & 8.3\% & 17.9\% & 4.4434 & 6.1912 & 5.5796 \\
chain & 0.15 & 37.9\% & 29.0\% & 31.0\% & 1.9534 & 2.4966 & 2.2777 \\
layered & 0.05 & 30.3\% & 0.0\% & 20.7\% & 4.7657 & 14.2893 & 8.0011 \\
layered & 0.10 & 33.1\% & 0.0\% & 16.6\% & 4.6363 & 14.1827 & 8.2569 \\
layered & 0.15 & 31.7\% & 0.7\% & 19.3\% & 4.7689 & 14.2606 & 8.5772 \\

% R2 Table D (tf32): calibrated Surrogate-DFL (DFL-cal) vs PtO, strict regret
% Topology & gamma & Rbar DFL-cal & dRbar vs PtO & W/L/T & p_Holm & n_both & feas-only dRbar & p_Holm(feas)
diamond & 0.05 & 2.0475 & +0.2610 & 10/36/99 & 0.0011 & 14 & -0.2679 & 0.7845 \\
diamond & 0.10 & 1.6496 & +0.1876 & 9/38/98 & 0.0009 & 16 & -0.0594 & 1.0000 \\
diamond & 0.15 & 1.4640 & +0.2580 & 6/45/94 & $<10^{-4}$ & 18 & +0.1808 & 0.0005 \\
wide & 0.05 & 1.8451 & +0.3091 & 13/37/95 & $<10^{-4}$ & 29 & -0.0489 & 1.0000 \\
wide & 0.10 & 1.4976 & +0.3719 & 13/46/86 & $<10^{-4}$ & 24 & +0.0026 & 1.0000 \\
wide & 0.15 & 1.3087 & +0.3034 & 12/44/89 & $<10^{-4}$ & 28 & +0.0659 & 0.7845 \\
chain & 0.05 & 2.3241 & +0.4813 & 19/28/98 & 0.0118 & 27 & -0.1828 & 0.0023 \\
chain & 0.10 & 1.9748 & +0.3860 & 21/24/100 & 0.3217 & 20 & -0.1560 & 0.0036 \\
chain & 0.15 & 1.0040 & +0.0826 & 12/14/119 & 0.3217 & 45 & -0.0161 & 0.1240 \\
layered & 0.05 & 1.6256 & +0.1077 & 22/22/101 & 0.3217 & 25 & -0.0921 & 0.0029 \\
layered & 0.10 & 1.4014 & +0.2000 & 17/36/92 & 0.0016 & 19 & -0.1511 & 0.2809 \\
layered & 0.15 & 1.2445 & +0.1442 & 16/41/88 & 0.0113 & 17 & +0.0439 & 0.7213 \\
```

**P2-1 full** — `p2_1_full/p2_1_full_latex_rows.tex`
```latex
% R2 P2-1 full: Source & Topology & f & instances & Seeded fallback & Naive-random fallback & Elite feasible
synthetic & wide & 0.05 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & wide & 0.10 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & wide & 0.15 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & layered & 0.05 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & layered & 0.10 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & layered & 0.15 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & diamond & 0.05 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & diamond & 0.10 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & diamond & 0.15 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & chain & 0.05 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & chain & 0.10 & 20 & 0.0\% & 100.0\% & 100.0\% \\
synthetic & chain & 0.15 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & wide & 0.05 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & wide & 0.10 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & wide & 0.15 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & layered & 0.05 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & layered & 0.10 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & layered & 0.15 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & diamond & 0.05 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & diamond & 0.10 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & diamond & 0.15 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & chain & 0.05 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & chain & 0.10 & 20 & 0.0\% & 100.0\% & 100.0\% \\
co2map\_train & chain & 0.15 & 20 & 0.0\% & 100.0\% & 100.0\% \\

% R2 P2-1 tie-flip audit (100,000 random pairs): Perturbation & flips eps-quantised & flips raw float
abs\_4.4e-16\_neg & 1 (0.001\%) & 6092 (6.092\%) \\
abs\_4.4e-16\_pos & 0 (0.000\%) & 0 (0.000\%) \\
ulp\_1\_neg & 405 (0.405\%) & 100000 (100.000\%) \\
ulp\_1\_pos & 28847 (28.847\%) & 0 (0.000\%) \\
ulp\_2\_neg & 845 (0.845\%) & 100000 (100.000\%) \\
ulp\_2\_pos & 50565 (50.565\%) & 0 (0.000\%) \\
ulp\_4\_neg & 1609 (1.609\%) & 100000 (100.000\%) \\
ulp\_4\_pos & 80318 (80.318\%) & 0 (0.000\%) \\
```

**P2-2 full (G = GreedyCAST, H = CA-HEFT, N = FF-NSGA-II; W/L/T and p_Holm are N vs H on makespan)** — `p2_2_full/p2_2_full_latex_rows.tex`
```latex
% R2 P2-2 full: Source & Topology & f & Feas G/H/N & Makespan(s) G & H & N & E/B G & H & N & W/L/T N-vs-H (makespan) & p_Holm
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

**P2-3 trained checkpoint (Table T6, run B; run A digests identical)** — `p2_3_trained_ckpt/run_B/p2_3_trained_ckpt_audit_results.json`
```latex
% Auto-generated by p2_3_deterministic_forecast_audit.py (Phase-2 vNext Gate P2-3)
% Columns: Configuration | Max ULP vs FP64-Ref | SHA-256 Repeat Match | Median (ms) | P95 (ms) | Overhead vs Ref
\texttt{cpu\_fp64\_1t} & 0 & 100\% & 2.240 & 2.326 & 1.00$\times$ \\
\texttt{cpu\_fp32\_1t} & 10 & 100\% & 0.630 & 0.656 & 0.28$\times$ \\
\texttt{cuda\_fp32} & 154 & 100\% & 9.327 & 9.347 & 4.16$\times$ \\
\texttt{cuda\_tf32} & 11786 & 100\% & 9.331 & 9.353 & 4.17$\times$ \\
```

Format notes: `$<10^{-4}$` marks p_Holm < 1e-4. In Tables A/B/D, W/L/T counts DFL (or DFL-cal) wins/losses/ties against PtO. Regret values are in normalised preference units and can exceed 1 under ceiling scoring.
