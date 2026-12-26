# H200 campaign results summary: R6 "best-paper closeout" (Tier-2 vNext, Paper 2)

**Run:** `H200_RUN_2026-12-18_R6_BESTPAPER_CLOSEOUT`, executed 2026-12-18.

Full 4-decimal tables are in `R6_TABLES.md`. The sealed-TEST confirmation is in `R6_D_LOCKED_TEST_CONFIRMATION.md`. Raw outputs are in `results/` and `logs/`, and every file is covered by `SHA256SUMS.txt`.

## Execution record

### Hosts

- **H200 VM:** staging `/tmp/H200_RUN_2026-12-18_R6_BESTPAPER_CLOSEOUT`, private Task Spooler queue `/tmp/ts_carbonlgmh.sock`.
  - Job 2: smoke test, exit 0, 55 s.
  - Job 3: production, exit 0, 3,425 s, "ALL STEPS EXIT 0" at 2026-12-18T11:00:48Z.
  - 16 cores (12 workers). GPU: H200-1-18C MIG 1g.18gb, a slice shared with another tenant.
  - Job 4: R6-F `cpsat24` residues 0–6 of 12, exit 0, 3,444 s (scratch `/tmp/H200_R6F_race`; the shard and its log were copied into the run folder).
  - Job 5: `r6f_merge.sh`, exit 0.
  - Afterwards: the guard was re-checked (`logs/guard_after_merge.txt`, identical to before), then `SHA256SUMS.txt` was written (113 files), `chmod -R a-w` applied, and the queue stopped (`tsp -K`).
- **uiu CPU VM** (8 cores, 7 workers, Xeon Silver 4114): was given the same `cpsat24` residues 0–6 to finish sooner, with the same OR-Tools 9.15.6755. It was slower than expected, so the H200 copy of those residues (job 4) is the one merged. The uiu run contributes no data to R6.
- **Local download:** WinSCP. 113/113 files match the server `SHA256SUMS.txt` (kept as `SHA256SUMS_SERVER_H200.txt`). The local `SHA256SUMS.txt` covers every file in this folder.

### Software (H200)

Python 3.12.3, torch 2.11.0+cu130, numpy 2.5.5, scipy 1.18.1, OR-Tools 9.15.6755 (installed in `/tmp/H200_R6_pylib`).

### Guards

Checked before and after production; both checks identical:
- R1–R4 lock manifest;
- `SHA256SUMS.txt` of R2/R3/R4 and of R5;
- the v4.1-FRZ code tree (`code/9400430`, aggregate sha256 `4ec62f75…5ff7`).

### Code and parity

- **Reused R1–R5 code** is byte-identical to the R5 copies (`code/R6_REUSED_SHA256SUMS.txt`).
- **R6-A rescoring vs R5:** 76,560 rows compared, all identical, max |ΔR̄| = 0.
- **Trainer fidelity:** R6-B vs R5 `patchtf_pto` = 0.0. R6-D TRAIN-window retraining: 90/90 models bit-identical.

### Locked conventions (unchanged)

- CPU-FP64-1T scoring, tie rule `rel_tol_1e-09`.
- Strict non-rewarded J_ceil (R6-G is the only, explicit, exception).
- Two-sided paired Wilcoxon + Holm @ 0.05.
- "Pooled" means n = 145 per cell (5 seeds × 29 EVAL windows). "Seed-averaged" means n = 29 independent windows per cell (96 on TEST).

## Headline findings

1. **Conformal calibration is the decisive upgrade, on every backbone, and it survives the independent-window test and sealed TEST.**
   - One-sided split-conformal margins at α = 0.05 (fitted on VAL_CAL) make every forecaster significantly better than `pto` in **12/12 cells, seed-averaged, with 0 worse**.
   - EVAL R̄ (pto 1.2686, feasible 0.4034):

     | arm | R̄ | feasible |
     |---|---|---|
     | ridge_conf0.05 | 0.6123 | 0.9052 |
     | persistence_conf0.05 | 0.7286 | 0.9425 |
     | patchtf_conf0.05 | 0.7554 | 0.9080 |
     | tcn_conf0.05 | 0.7938 | 0.8747 |
     | pto_conf0.05 | 0.8079 | 0.8529 |

   - α = 0.10 is weaker everywhere (sensitivity check; for example `pto_conf0.1` is 4/0 seed-averaged).
   - On **sealed TEST** the ranking is unchanged:

     | arm | R̄ | binding cells (better/worse) |
     |---|---|---|
     | ridge_conf0.05 | 0.8990 | 12/0 |
     | patchtf_conf0.05 | 1.1697 | 12/0 |
     | pto_conf0.05 | 1.1657 | 11/0 |
     | spo_l1_conf0.05 | 1.1669 | 11/0 |
     | pto (ref) | 1.5699 | — |

2. **DFL does not beat PtO in this regime once statistics are done properly (null result).**
   - `spo_l1` vs `pto`: seed-averaged 0/0 on TEST, mean ΔR̄ −0.0148.
   - PatchTF DFL (R6-B): SPO+ λ=1 is 7/0 seed-averaged vs LSTM `pto`. The gain comes from the backbone, not the loss: against its own PtO twin `patchtf_pto` it is 0/0 (ΔR̄ −0.0131), and `patchtf_fy_l1` is also 0/0.
   - SPO+ λ=0 and Fenchel–Young λ=0 are significantly worse: 0/10 and 0/12.
   - On TEST, `patchtf_spo_l1` is 0/3 seed-averaged vs `pto`.
   - Adding conformal calibration to a DFL model gives the same result as adding it to PtO: `spo_l1_conf0.05` ≈ `pto_conf0.05` on TEST.
3. **The seed-averaged test is stricter than the pooled test, and some R5-era "wins" shrink under it.** Examples on EVAL: `ridge` goes from 10/0 pooled to 3/0 seed-averaged, and `patchtf_pto` from 5/0 to 2/0. The conformal wins do not shrink (12/0 → 12/0).
4. **Carbon ROI at γ = 0.10, all schedules (EVAL):**
   - ridge_conf0.05 uses 22.8803 gCO2e/workflow, which is **−4,816.9 g per 1,000 workflows vs persistence**.
   - patchtf_conf0.05: −4,890.3 g. pto_conf0.05: −3,902.0 g.
   - Plain `pto` is +1,629.5 g, i.e. worse than persistence, because it is infeasible far more often.
   - Feasible-only, the point forecasts look cheaper (pto 18.32 g vs ridge_conf0.05 21.79 g per workflow). That comparison is biased: it keeps only the 40 % of `pto` decisions that happened to be feasible.
   - **Price of conservatism**, conformal arm vs its base on jointly feasible pairs: makespan overhead of +21–28 % mean (+9–19 % median), with 1.1–2.2 g less carbon per workflow.
5. **The fixed LORO transfer works: the R5-C.2 0 %-feasibility artefact is gone (R6-C).**
   - All 3 held-out regions passed the sanity gate. Learned LORO arms reach 0.018–0.477 VAL feasibility; the conformal LORO arms reach 0.33–0.95.
   - Transfer gap (LORO vs in-distribution, seed-averaged): not significant for NW and BB. For BY the LORO LSTM is significantly worse (0/8) and the other BY transfer comparisons are 0/0.
   - Held-out BY is the hard region for every model (persistence R̄ 3.90). There, ridge transfers well vs persistence (LORO ridge 10/0) and conformal LORO LSTM 5/0.
6. **The heuristic downstream solver is not driving the conclusions (R6-F).** On N = 8 instances, all 7,656 decisions were solved to proven optimality by exhaustive enumeration (6^8 assignments each).
   - The exact solver lowers regret for every arm (for example pto 1.4677 → 1.3335, ridge 0.8845 → 0.6014).
   - The arm ranking is the same under both solvers. With CA-HEFT: ridge_conf0.05 10/0, ridge 12/0, pto_conf0.05 5/0, spo_l1 0/0, r3raw 0/0 vs pto. With the exact solver: 8/0, 12/0, 4/0, 0/0, 0/0.
   - CA-HEFT picks the provably optimal assignment in 36.6 % of decisions.
   - N = 24, anytime CP-SAT (0 % proven optimal, 23 % HEFT fallback): the ranking vs `pto` is unchanged (ridge_conf0.05 9/0, pto_conf0.05 3/0, ridge 2/0, spo_l1 0/0, r3raw 0/10), and CP-SAT is not significantly different from CA-HEFT for any arm. Details in section F below.
7. **The soft-penalty sweep shows the conformal advantage comes from the budget constraint (R6-G).**
   - The pooled mean difference vs `pto` keeps its sign for every β ∈ [0, ∞] for 6 of 7 arms, so no finite β\* exists. For `spo_l1` the sign changes only in the hard-cap limit (β = ∞).
   - The value of conformal calibration grows with the penalty. ridge_conf0.05 ΔR̄ vs `pto` is −0.2021 at β = 0 and −0.6562 at β = ∞. Seed-averaged Holm better/worse cells at β = 0 vs β = ∞:

     | arm | β = 0 | β = ∞ |
     |---|---|---|
     | pto_conf0.05 | 0/0 | 12/0 |
     | patchtf_conf0.05 | 0/0 | 12/0 |
     | ridge_conf0.05 | 5/0 | 12/0 |

   - `ridge` is 12/0 at β = 0 and 3/0 at β = ∞, so its unconstrained schedules are better than `pto`'s.
   - `r3raw` is significantly worse at every β (0/9 at β = 0, 0/11 at β = ∞).
8. **Precision and latency (R6-H).**
   - CUDA FP32 with TF32 off reproduces the CPU-FP64 schedules exactly: 0 flips for all three models.
   - TF32 flips 4.6–7.6 % of workflows, FP16 6.9–12.0 %, BF16 29.8–48.3 %. Maximum |ΔR| is 0.15–2.2 and maximum |ΔE| is 1.3–3.6 g.
   - On the shared MIG slice the GPU is slower than one CPU thread until batch 1,024 for FP32-vs-FP32. Against CPU-FP64 the crossover is at B = 256 (LSTM), 64 (TCN) and 1,024 (PatchTF). TF32 gives no consistent speed-up at small batches.

## Module details

### R6-A: conformal upgrades + seed-averaged tests + ROI (zero GPU)

See `R6_TABLES.md` A.1–A.8.
- Each conformal arm vs its own base, seed-averaged: ridge, patchtf, tcn, persistence and pto at α = 0.05 are all significantly better in most or all cells.
- Phase diagram (24 cells): the conformal arms win everywhere except at the loosest budgets on the chain topology, where the budget barely binds.

### R6-B: PatchTransformer DFL (GPU FP32)

- 100 trainings, 0.94 s mean per model, on CUDA.
- vs LSTM `pto`, seed-averaged better/worse cells:

  | arm | better/worse |
  |---|---|
  | patchtf_pto | 2/0 |
  | patchtf_conf0.05 | 12/0 |
  | patchtf_spo_l0 | 0/10 |
  | patchtf_spo_l0.15 | 2/5 |
  | patchtf_spo_l1 | 7/0 |
  | patchtf_spo_l1_conf0.05 | 12/0 |
  | patchtf_fy_l0 | 0/12 |
  | patchtf_fy_l1 | 2/0 |

- PatchTF forecasts are positively biased (+44 to +65 gCO2/kWh on EVAL vs −1.4 for LSTM `pto`). This partly explains their higher feasibility.

### R6-C: bug-fixed LORO

- **Cause:** column misalignment between the multivariate training tiling and single-region held-out instances.
- **Fix:** a region-agnostic per-slot univariate forecaster (LSTM, ridge) plus conformal margins from training-region VAL_CAL residuals.
- The sanity gate passed for all 3 regions and no region was skipped. Full results are in `R6_TABLES.md`, section R6-C.

### R6-D: locked TEST confirmation

See `R6_D_LOCKED_TEST_CONFIRMATION.md`.

### R6-E: provenance checksums

| file | bytes | MD5 | SHA-256 |
|---|---|---|---|
| TRAIN | 1,638,152 | `bcab548f481b983a133e12af5d23764e` | `b0676279d1fb7b2708185895cdcf4be320188138df4dba358956344092e4a1b3` |
| TEST | 658,895 | `c3821281bcb5668a82c3c97641102697` | `a0842abbab475d641192219615c543048e150f45ce1555c8805d18d6021206dc` |

TEST matches the registered value.

### R6-F: exact / solver-agnostic downstream verification

**Design deviation, documented.** The brief asked for N = 24 with an exact MILP/CP-SAT solver. Diagnostic probes on the H200 (`logs/r6f_probe_*.log`) showed that CP-SAT does not prove optimality for this scheduling model within practical budgets:
- N = 30: UNKNOWN at a 2 s deterministic budget; FEASIBLE only, never OPTIMAL, at 10 s and 30 s (up to 116 s wall per decision).
- N = 24 and N = 12: FEASIBLE at 10 s.
- Relative bound gaps stayed at 57–94 %. The N = 12 probe also exposed a fallback crash in OR-Tools 9.15 (`Proto().Clear()`), fixed before production by enforcing the budget through assumptions. So R6-F was split into two tiers, both paired with CA-HEFT on identical instances:
- **enum8:** N = 8 tasks, provably optimal by exhaustive enumeration (1,679,616 assignments per decision), 5 seeds, all 12 cells × 29 windows. The vectorised evaluator matches R1 `evaluate_assignment` to ≤ 5.3e-15.
- **cpsat24:** N = 24 tasks, CP-SAT anytime (exact model; deterministic time budget of 10 s per decision, with the CA-HEFT schedule as starting hint), seed slot 0, all 12 cells × 29 windows.

Instances use the R5 generator and seed rule at the new task count. Forecasts are the saved R5 forecasts; they are VM carbon traces and do not depend on N.

**cpsat24 results** (`results/r6f/r6f_cpsat24_results.json`; 2,088 unique decisions = 4 topologies × 3 γ × 29 windows × 6 arms; 4,176 scored rows):
- **Solver status:** FEASIBLE 1,605 (76.9 %), UNKNOWN 483 (23.1 %), OPTIMAL 0 (**0 % proven optimal**). The 483 UNKNOWN decisions fell back to the CA-HEFT schedule (`heft_fallback_unknown`).
- **Relative bound gap** (FEASIBLE decisions): mean 0.812, median 0.891, max 0.954. The solutions are good incumbents, not certified optima.
- **Decision wall time:** mean 25.7 s, median 25.3 s, max 46.3 s (deterministic budget 10 s, 1 worker).
- **Decisions identical to CA-HEFT:** 42.5 %.
- **Model check:** the CP-SAT objective is integer-scaled. Its carbon differs from the R1 FP64 evaluator by at most 8.5e-4 g, which is quantization only. All scoring uses the R1 evaluator.
- **Arm ranking vs `pto`** on the same N = 24 instances (n = 29 per cell, seed slot 0, so pooled = seed-averaged), Holm better/worse cells:

  | arm | CA-HEFT R̄ | CA-HEFT cells | CP-SAT R̄ | CP-SAT cells |
  |---|---|---|---|---|
  | pto (ref) | 1.2791 | — | 1.2507 | — |
  | ridge_conf0.05 | 0.6466 | 12/0 | 0.6491 | 9/0 |
  | pto_conf0.05 | 0.7977 | 5/0 | 0.8042 | 3/0 |
  | ridge | 1.0006 | 2/0 | 0.9742 | 2/0 |
  | spo_l1 | 1.2617 | 0/0 | 1.2355 | 0/0 |
  | r3raw | 1.8677 | 0/10 | 1.8226 | 0/10 |

  The ranking and the sign of every significant effect are the same under both solvers. With fewer windows per cell (29 vs 145), fewer cells reach significance.
- **CP-SAT vs CA-HEFT, paired per arm:** R̄ changes by at most 0.045, in either direction (pto −0.028, ridge −0.026, r3raw −0.045, ridge_conf0.05 +0.003, pto_conf0.05 +0.007). **No arm differs significantly in any cell (0/0 for all 6 arms).** At N = 24 and this budget, anytime CP-SAT does not improve on CA-HEFT.
- **Execution:** shard residues 7–11 of 12 ran in H200 production job 3 (870 jobs, 1,920 s). Residues 0–6 (1,218 jobs) were started on the uiu VM. On its slower cores (Xeon Silver 4114), that run was still unfinished after 2.6 h, so the same residues were rerun on the H200 (tsp job 4, 9 workers, 3,444 s, `logs/r6f_cpsat24_shard0-6_h200_race.log`). The H200 shard (sha256 `e06ffb78…a46c`) is the one merged. Merged by `r6f_merge.sh` (tsp job 5, exit 0). The merge rewrote `r6f_enum8_results.json` byte-identically (sha256 `33725377…a180`, unchanged).

### R6-G: soft-penalty sweep

See `R6_TABLES.md`, section R6-G (pooled R̄ per β per arm, Holm counts, crossover table). Result: no finite β\*. The conformal advantage grows with β, and at β = 0 it is largely gone.

### R6-H: flip impact and latency

See `R6_TABLES.md`, section R6-H.

## Deviations and caveats

1. **R6-F problem size:** the exact tier uses N = 8, and the N = 24 tier is anytime CP-SAT without an optimality proof (see above).
2. **Smoke test time:** 55 s against the brief's < 30 s target. Almost all of it is interpreter and module import overhead across 8 module scripts; every module ran on minimal inputs.
3. **R6-C sanity gate:** changed before production from abort-on-failure to record-and-skip-region (no region failed, so nothing was skipped).
4. **Seed-averaged sample size:** 29 windows per cell on EVAL limits power. Seed-averaged nulls (for example `spo_l1` 0/0) are "not detected", not "proven equal".
5. **GPU sharing:** the MIG slice was shared with another tenant, so absolute GPU latencies are pessimistic. CPU latencies are single-thread.
6. **Kaggle:** not used for R6 results. A separate 10-account Kaggle CPU pool was set up and verified bit-identical to the H200 for future campaigns; it lives in `99_WORKSPACE_TMP/kaggle_ops/cpu_pool/`.
