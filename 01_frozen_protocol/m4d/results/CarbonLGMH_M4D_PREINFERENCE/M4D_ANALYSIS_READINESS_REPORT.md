# CarbonLGMH M4D Analysis Readiness Report

## Status
PRE-INFERENCE IMPLEMENTATION ONLY. No M4D campaign run was repeated, no raw artifact was modified, no model was fitted, no p-value was calculated, and no H3/H4 interpretation was performed.

## Immutable sources
- M4D execution package SHA256: `b250ff8d1846516455872f61d0bd474a1ea5710d5f59eb5dba4c8174b64ac205`
- Frozen grid SHA256: `f450c30a512a4a08b0914c05c8259f7bfdf044a6f2b15170b2da615c991a0184`
- Final execution manifest SHA256: `52c0b149558fb3fc1a4f9ec8e2895db9dda564cbf7156492078b5a0334f74d2f`
- Forensic classification: `Legitimate Greedy baseline failure on a feasible instance`

## Readiness gate

| Check | Result | Evidence |
|---|---|---|
| Dataset construction | **PASS** | `M4D_PRIMARY_PAIRED.csv` has 3,990 rows; `M4D_COMPLETION.csv` has 4,050 rows. |
| Sign convention | **PASS** for derived analysis layer | Every `DeltaE` equals CarbonLGMH truth carbon − Greedy truth carbon. Untouched historical helper/config contain the opposite sign and are flagged in the sign audit. |
| Completeness accounting | **PASS** | 4,050 planned; 3,990 paired-complete; 60 failed after retry; 135 cells; 133 fully completed cells; 2 zero-completion cells. |
| Duplicate detection | **PASS** | No duplicated `(scenario_id, seed)` in either derived dataset. |
| Support accounting | **PASS** | Failed cells have zero numeric `DeltaE` rows; no extrapolated or imputed values were created. |
| Moderator construction | **PASS** | `T_tight`, `V_c`, and `mean_CI` match the frozen grid; interaction is computed only as `T_tight*V_c` when needed by the candidate engine. |
| Unit-of-analysis handling | **PASS (pre-fit structural audit)** | Scenario cell remains the statistical condition; seeds are repeated observations within cells. Candidate metadata retains frozen base-block and crossed-seed random-effects plan and never labels 3,990 rows as independent scenario conditions. |

## Exact integrity accounting
- Planned scenario-seed executions: **4,050**
- Completed paired executions: **3,990**
- Failed after retry: **60**
- Frozen scenario cells: **135**
- Fully completed cells: **133**
- Structurally failed cells: **2**
- Seeds per cell: **30 (42–71)**
- Duplicate scenario-seed rows in completion data: **0**
- Duplicate scenario-seed rows in primary data: **0**
- Missing raw method rows among manifest entries marked completed: **0**
- Failed rows included in primary dataset: **0**

Failed cells are exactly:
- `mixed__region_0__deadline_medium__var_high`
- `mixed__region_0__deadline_high__var_high`

## Support audit
The primary continuous dataset contains numeric `DeltaE` only where both frozen methods returned preserved schedule-level outcomes. It contains **no rows** for either failed cell. The full completion dataset retains all 60 failed scenario-seed executions with `G_complete=0`, `paired_complete=0`, and `failure_reason=GREEDY_NO_FEASIBLE_PLACEMENT_TASK_7`.

## Unit / independence audit
The frozen design declares scenario cell = workflow × region × deadline × variability as the statistical condition and seed as the repeated stochastic CarbonLGMH realization within that condition. The existing `m4d_analysis.py` does not fit a model; its metadata correctly identifies repeated seed-within-cell structure and the frozen random-effects plan of a base-scenario-block random intercept plus a crossed seed random intercept where supported.

The existing helper is **preparation-only** and therefore does not yet implement a covariance estimator to audit empirically. Relative to the frozen configuration, its declared grouping plan is consistent: base scenario block is the random-intercept grouping factor and seed is a crossed repeated stochastic factor. The candidate engine preserves three separate identifiers for later fitting:
1. `scenario_id` — scenario-cell identity and repeated-measurement cluster for integrity/aggregation;
2. `base_scenario_block_id` — workflow × region blocking group specified in the frozen random-effects plan;
3. `seed` — repeated stochastic realization, crossed across scenario cells.

A later iid OLS fit that ignores this structure would not satisfy the frozen analysis plan. No such fit was performed here.

## Regression-specification sanity check
The fixed-effect candidate design is:

`DeltaE ~ T_tight * V_c + C(workflow_family) + C(carbon_region)`

with the frozen random-effects plan retained separately.

### Coding checks
- `workflow_family`: categorical, five levels; never encoded as an ordinal numeric predictor.
- `carbon_region`: categorical label, three levels; candidate formula uses categorical coding rather than a numeric linear trend.
- `T_tight`: continuous frozen moderator.
- `V_c`: continuous frozen moderator.
- `T_tight × V_c`: deterministic interaction only; not a separately generated moderator.
- `mean_CI`: exactly `[220.0]` in the primary data and therefore invariant; retained only as a matching/balance diagnostic and not fitted as a covariate.
- Outcome fields are not used to construct predictors or grouping variables.

### Design-rank diagnostics (no outcome model fitted)
- Fixed-effect columns including intercept: **10**
- Matrix rank: **10**
- Full rank: **yes**
- Raw design condition number: **636.062331**
- Standardized non-intercept condition number: **6.229673**
- corr(T_tight, V_c) = -0.013325
- corr(T_tight, T_tight×V_c) = 0.345503
- corr(V_c, T_tight×V_c) = 0.873766

The matrix is full rank on the 3,990-row completion-supported dataset. Repeated moderator values are expected by design because 30 seeds share the same scenario-cell moderators. This is not duplicate-data corruption. There are 14 distinct `T_tight` values across the 15 workflow × deadline combinations because `fork_join/high` and `mixed/medium` both equal `0.25`; this equality is present in the frozen grid and is not a coding error. `V_c` has exactly the three frozen regime values and is intentionally repeated across workflows, regions, deadlines, and seeds.

### Frozen moderator values
`V_c` unique values: `[0.0, 0.017777777777777778, 0.04938271604938271]`.

`T_tight` is deterministic by workflow/deadline combination and invariant across region, variability, and seed within a given workflow/deadline cell. Values are preserved exactly from the frozen grid.

## Pre-specified sensitivity support counts
No sensitivity model was fitted. The candidate engine prepares these row sets only:

| Analysis set | Rows / cells |
|---|---:|
| Primary conditional seed-level | 3,990 rows / 133 observed cells |
| Cell-aggregated sensitivity | 133 cell summaries, each from 30 completed seeds |
| Common-support A: remove `mixed × region0 × var_high` | 3960 rows / 132 cells |
| Common-support B: remove all `mixed × region0` | 3780 rows / 126 cells |

## Sign-convention blocking note
The immutable harness helper/config metadata contains the old Greedy − CarbonLGMH sign. The new derived datasets and candidate engine use the now-authoritative CarbonLGMH − Greedy sign. Raw results, grid, source, and historical M4B/M4C artifacts were not edited.

## Inference state
- model_fit_performed = **false**
- p_values_computed = **false**
- H3_interpreted = **false**
- H4_interpreted = **false**
