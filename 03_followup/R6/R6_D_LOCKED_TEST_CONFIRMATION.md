# R6-D: one-shot locked confirmation on the sealed TEST split

**Status:** executed once, 2026-12-18, on the H200 (tsp job 3 of the private queue `/tmp/ts_carbonlgmh.sock`).

The numbers below come from `results/r6d/r6d_test_results.json`. Full 4-decimal tables are in `R6_TABLES.md`, section R6-D.

**Scope.** This is a Tier-2 vNext (Paper 2) robustness confirmation. It is separate from the v4.1-FRZ RQ1/RQ2 confirmatory results, which remain the frozen authority and were not touched: guard hashes before and after were equal. The TEST file is the same sealed file used by the 2026-12-10 v4.1-FRZ TEST evaluation (R6-E sha256 `a0842abb…06dc`, matches the registered value). It was read on the H200 only and was never copied off the server.

## Protocol (zero tuning, zero peeking, zero re-runs)

### 1. Freeze before TEST

`r6d_freeze.py` wrote `R6_D_FROZEN_RECIPES.json` (sha256 `3dc67a26ad28ddd677d22af053442580fc76154569797ec326f8a9fa4cb9428e`, 2026-12-18T10:06:33Z). It records:
- the 12 arm recipes;
- the common conventions;
- the hashes of the selection evidence: R5 λ* = 1.0, α*(PtO) = 0.05, ridge α = 10.0, and the R6-B PatchTF configs;
- the sha256 of every code file.

All recipes were fixed by R5/R6-B evidence on TRAIN/VAL only.

### 2. Verify, then retrain on TRAIN

`r6d_test.py` re-verified the freeze hash and the 16 code hashes, all unchanged. It then retrained every learned recipe on TRAIN: 5 seeds (42–46), 4 topology-specific DFL models per seed where applicable.

TRAIN-window predictions were **bit-identical** to the stored R5/R6-B predictions: 90/90 models (pto 5, patchtf_pto 5, r3raw 20, spo_l1 20, lstm_fy_l0 20, patchtf_spo_l1 20), max |Δ| = 0.0. So the models evaluated on TEST are exactly the models selected on TRAIN.

### 3. Conformal margins from TRAIN VAL_CAL only

Margins used α = 0.05. Ridge α = 10.0 equals the frozen value.

### 4. One-shot TEST evaluation

A start marker was written before TEST was opened, and the script refuses to run again. TEST was loaded once: 96 windows, schema `timestamp_utc, NW, BY, BB`. It was scored once: 86,400 rows.

Scoring:
- CA-HEFT(0.5) on the forecast instance;
- budget = L + γ(U − L) from the true instance;
- strict non-rewarded J_ceil, CPU-FP64-1T, tie rule `rel_tol_1e-09`.

Statistics:
- two-sided paired Wilcoxon + Holm @ 0.05 over the 12 binding cells (4 topologies × γ ∈ {0.05, 0.10, 0.15});
- **pooled** test: n = 480 per cell (5 seeds × 96 windows);
- **seed-averaged** test: n = 96 independent windows per cell.

## D.1 Binding family (12 cells) vs `pto`

Lower R̄ (mean normalised regret) is better. "Holm b/w" is the number of cells significantly better/worse than `pto`.

| arm | R̄ | feasible rate | pooled Holm b/w | seed-avg Holm b/w | seed-avg mean ΔR̄ |
|---|---|---|---|---|---|
| pto (ref) | 1.5699 | 0.3964 | — | — | — |
| persistence | 1.6256 | 0.4957 | 3/2 | 1/0 | +0.0557 |
| **pto_conf0.05** | **1.1657** | **0.6990** | **11/0** | **11/0** | **−0.4042** |
| r3raw | 2.0889 | 0.0972 | 0/12 | 0/11 | +0.5189 |
| spo_l1 | 1.5551 | 0.4012 | 1/1 | 0/0 | −0.0148 |
| **spo_l1_conf0.05** | **1.1669** | **0.6972** | **11/0** | **11/0** | **−0.4031** |
| lstm_fy_l0 | 1.8891 | 0.1611 | 1/9 | 0/9 | +0.3191 |
| ridge | 1.4306 | 0.4036 | 4/0 | 3/0 | −0.1393 |
| **ridge_conf0.05** | **0.8990** | **0.7839** | **12/0** | **12/0** | **−0.6710** |
| patchtf_pto | 1.7048 | 0.2884 | 0/8 | 0/1 | +0.1348 |
| **patchtf_conf0.05** | **1.1697** | **0.6780** | **12/0** | **12/0** | **−0.4003** |
| patchtf_spo_l1 | 1.7031 | 0.2915 | 1/9 | 0/3 | +0.1332 |

Each conformal arm also beats its own point-forecast base on TEST (seed-averaged Holm b/w, mean ΔR̄):

| comparison | seed-avg Holm b/w | mean ΔR̄ |
|---|---|---|
| ridge_conf0.05 vs ridge | 9/0 | −0.5316 |
| patchtf_conf0.05 vs patchtf_pto | 12/0 | −0.5351 |
| spo_l1_conf0.05 vs spo_l1 | 11/0 | −0.3882 |

All three are 12/0 or 11/0 in the pooled test.

## D.2 Phase diagram on TEST (24 cells, γ ∈ {0.02, 0.05, 0.10, 0.15, 0.25, 0.40})

| arm | R̄ | feasible rate | pooled Holm b/w (of 24) | seed-avg Holm b/w (of 24) | seed-avg mean ΔR̄ |
|---|---|---|---|---|---|
| pto (ref) | 1.7426 | 0.4424 | — | — | — |
| pto_conf0.05 | 1.3130 | 0.7293 | 21/2 | 21/2 | −0.4296 |
| ridge_conf0.05 | 1.0793 | 0.7951 | 24/0 | 22/0 | −0.6632 |

`pto_conf0.05` is significantly **worse** than `pto` in 2 of the 24 cells, both very loose budgets. Both the pooled and the seed-averaged tests put them in the same two cells: chain at γ = 0.25 (0.3673 vs 0.2803) and γ = 0.40 (0.0946 vs 0.0852). This is the expected price of conservatism when the budget barely binds. `ridge_conf0.05` has no worse cell.

## D.3 Realised carbon at γ = 0.10 (gCO2e per workflow, TEST)

| arm | gCO2e/workflow |
|---|---|
| ridge_conf0.05 | 22.3022 |
| pto_conf0.05 | 23.5952 |
| spo_l1_conf0.05 | 23.6477 |
| patchtf_conf0.05 | 24.3468 |
| persistence | 26.6553 |
| ridge | 27.0662 |
| pto | 29.1380 |
| spo_l1 | 29.1896 |
| patchtf_spo_l1 | 29.8396 |
| patchtf_pto | 30.5106 |
| lstm_fy_l0 | 32.1255 |
| r3raw | 34.7031 |

## What TEST confirms and what it does not

### Confirmed on unseen data

1. **Conformal calibration.** One-sided split-conformal calibration (α = 0.05, fitted on TRAIN VAL_CAL) is the decisive upgrade. It holds on all four backbones (LSTM-PtO, LSTM-SPO+, ridge, PatchTST-style transformer): Holm-significantly better than `pto` in 11–12 of 12 cells, with no significantly worse cell in the binding family. It also roughly doubles the feasible rate (0.40 → 0.68–0.78).
2. **Ranking.** `ridge_conf0.05` is the best arm on TEST: R̄ 0.8990, feasible 78.4 %, 12/0 in both tests, and lowest realised carbon at γ = 0.10. This matches the TRAIN/EVAL ranking from R6-A.

### Null and negative findings, reported as found

1. **DFL adds nothing on top of PtO.** `spo_l1` is statistically indistinguishable from `pto` in the seed-averaged test (0/0; pooled 1/1). With conformal calibration added, `spo_l1_conf0.05` (1.1669) ≈ `pto_conf0.05` (1.1657).
2. **Fenchel–Young and R3-raw DFL are significantly worse than `pto`:** `lstm_fy_l0` is 0/9 and `r3raw` is 0/11 (seed-averaged).
3. **The transformer backbone does not help.** `patchtf_pto` is worse than LSTM `pto` in the pooled test (0/8). In the seed-averaged test only 1 cell is worse, so the backbone gap is fragile under the independent-window test.
4. **Persistence:** pooled 3/2, seed-averaged 1/0. Its mean regret is slightly higher than `pto`'s (+0.0557), but its feasible rate is higher.
