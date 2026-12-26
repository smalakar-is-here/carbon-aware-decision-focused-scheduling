# M4D Analysis Data Dictionary

## Scope
These are **derived analysis-layer artifacts only**. The immutable M4D raw execution package is not modified. The frozen schedule-level contrast is:

`DeltaE = CarbonLGMH_truth_carbon - Greedy_truth_carbon`.

`DeltaE` is defined only for jointly completed pairs. No value is reconstructed for the 60 Greedy non-completions.

## M4D_PRIMARY_PAIRED.csv
Exactly **3,990 rows**, one per jointly completed scenario-seed pair.

| Field | Type | Definition |
|---|---|---|
| `scenario_id` | string | Frozen M4D scenario cell identifier: workflow × region × deadline × variability. |
| `base_scenario_block_id` | string | Workflow × carbon-region blocking identifier from the frozen grid. |
| `workflow_family` | categorical string | One of `chain`, `fork_join`, `diamond`, `wide`, `mixed`. |
| `carbon_region` | categorical integer label | Frozen region label 0, 1, or 2. Treat as categorical in modeling. |
| `deadline_regime` | categorical string | `low`, `medium`, or `high`. |
| `T_tight` | numeric | Frozen deadline-tightness value = critical-path slots / common deadline. |
| `variability_regime` | categorical string | `low`, `medium`, or `high`. |
| `V_c` | numeric | Frozen carbon-intensity variability measure `mean_k Var_t(c/450)`. |
| `mean_CI` | numeric | Mean-carbon balance diagnostic. Frozen at 220.0 in all M4D cells; not a fitted covariate. |
| `seed` | integer | CarbonLGMH stochastic replication seed, 42–71. Repeated observation within scenario cell. |
| `CarbonLGMH_truth_carbon` | numeric | Preserved truth-carbon outcome from the immutable CarbonLGMH method row. |
| `Greedy_truth_carbon` | numeric | Preserved truth-carbon outcome from the immutable Greedy-CA-ST method row. |
| `DeltaE` | numeric | `CarbonLGMH_truth_carbon - Greedy_truth_carbon`. |
| `paired_complete` | binary integer | Always 1 in this dataset. |

## M4D_COMPLETION.csv
Exactly **4,050 rows**, one per planned scenario-seed execution, including the 60 structural Greedy non-completions.

| Field | Type | Definition |
|---|---|---|
| `scenario_id` | string | Frozen M4D scenario cell identifier. |
| `base_scenario_block_id` | string | Workflow × carbon-region blocking identifier. |
| `workflow_family` | categorical string | Frozen workflow family. |
| `carbon_region` | categorical integer label | Frozen region label; categorical for analysis. |
| `deadline_regime` | categorical string | Frozen deadline regime. |
| `T_tight` | numeric | Frozen deadline-tightness moderator. |
| `variability_regime` | categorical string | Frozen CI-variability stratum. |
| `V_c` | numeric | Frozen CI-variability moderator. |
| `mean_CI` | numeric | Mean-carbon balance diagnostic. |
| `seed` | integer | Planned seed 42–71. |
| `G_complete` | binary integer | 1 if frozen Greedy returned a complete schedule; 0 for the documented non-completions. |
| `paired_complete` | binary integer | 1 if both preserved method rows exist and the paired contrast is defined; otherwise 0. |
| `failure_reason` | string/NA | Blank for completed pairs; `GREEDY_NO_FEASIBLE_PLACEMENT_TASK_7` for the 60 audited failures. |

The completion dataset deliberately contains **no schedule-level `DeltaE` column**. This prevents accidental coercion of structural Greedy non-completion into a fabricated continuous outcome.

## Structural support
The following two scenario cells have no numeric `DeltaE` rows:

- `mixed__region_0__deadline_medium__var_high`
- `mixed__region_0__deadline_high__var_high`

All seeds 42–71 are present in `M4D_COMPLETION.csv` for those cells with `G_complete=0`, `paired_complete=0`, and the audited failure reason.
