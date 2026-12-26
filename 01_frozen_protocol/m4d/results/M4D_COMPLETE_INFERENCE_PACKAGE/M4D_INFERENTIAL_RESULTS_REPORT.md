# CarbonLGMH M4D — Inferential Results Report

**Primary validity gate: PASS.**

The frozen primary dataset contained 3,990 jointly completed pairs. The 60 audited Greedy non-completions were not reconstructed or assigned numeric DeltaE values. The model used the frozen sign convention `DeltaE = CarbonLGMH truth carbon - Greedy truth carbon`.

## 1. Primary validity gate
| check | status |
| --- | --- |
| crossed_random_effects_structure | PASS |
| result_converged | PASS |
| fixed_effects_finite | PASS |
| fixed_effect_SEs_finite | PASS |
| log_likelihood_finite | PASS |
| residual_variance_finite_positive | PASS |
| variance_components_finite_nonnegative | PASS |
| fixed_effect_design_full_rank | PASS |
| fixed_effect_covariance_finite | PASS |
| theta_H3_variance_positive_finite | PASS |
| theta_H4_variance_positive_finite | PASS |
| no_fatal_hessian_information_failure | PASS |

## 2. Primary H3/H4 contrasts
| estimand | estimate | SE | z | raw_one_sided_p | Holm_adjusted_p | CI95_low | CI95_high | Holm_reject_directional_H0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H3 | 8.18265 | 3.23731 | 2.52761 | 0.994258 | 1 | 1.83764 | 14.5277 | False |
| H4 | 271.784 | 12.2113 | 22.2568 | 1 | 1 | 247.851 | 295.718 | False |

- **H3:** estimated contrast 8.18265; 95% CI [1.83764, 14.5277]; raw one-sided p=0.994258; Holm-adjusted p=1. The estimate is positive (opposite to the preregistered directional alternative); under the frozen Holm rule, do not reject the directional null.
- **H4:** estimated contrast 271.784; 95% CI [247.851, 295.718]; raw one-sided p=1; Holm-adjusted p=1. The estimate is positive (opposite to the preregistered directional alternative); under the frozen Holm rule, do not reject the directional null.

These conclusions apply only to the jointly completed support represented by the 3,990 paired observations; no numeric DeltaE is extrapolated into the two Greedy non-completion cells.

## 3. Primary fixed effects
| term | estimate | SE | z | CI95_low | CI95_high |
| --- | --- | --- | --- | --- | --- |
| Intercept | 25.7654 | 4.16593 | 6.18479 | 17.6004 | 33.9305 |
| C(workflow_family)[T.diamond] | 2.7311 | 4.75514 | 0.574348 | -6.58879 | 12.051 |
| C(workflow_family)[T.fork_join] | -0.672821 | 4.7634 | -0.141248 | -10.0089 | 8.66328 |
| C(workflow_family)[T.mixed] | 6.24712 | 4.75796 | 1.31298 | -3.07831 | 15.5725 |
| C(workflow_family)[T.wide] | 18.9409 | 4.76371 | 3.97608 | 9.60419 | 28.2776 |
| C(carbon_region)[T.1] | -25.2795 | 3.68412 | -6.86173 | -32.5002 | -18.0587 |
| C(carbon_region)[T.2] | -11.4147 | 3.68412 | -3.09835 | -18.6355 | -4.19396 |
| T_tight | -10.7248 | 4.23041 | -2.53517 | -19.0162 | -2.43336 |
| V_c | 48.0891 | 34.6021 | 1.38977 | -19.7298 | 115.908 |
| T_tight:V_c | 860.177 | 125.103 | 6.87574 | 614.98 | 1105.38 |

## 4. Variance components
| component | variance | residual_variance | variance_to_residual_ratio | near_boundary_ratio_lt_1e-6 |
| --- | --- | --- | --- | --- |
| base_scenario_block | 33.0032 | 243.442 | 0.135569 | False |
| seed | 7.17337 | 243.442 | 0.0294664 | False |
| residual | 243.442 | 243.442 | 1 | False |

## 5. Sensitivity analyses
| analysis | estimand | estimate | SE | CI95_low | CI95_high | raw_one_sided_p | direction | converged | warning_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Primary_3990 | H3 | 8.18265 | 3.23731 | 1.83764 | 14.5277 | 0.994258 | positive | True | 0 |
| Primary_3990 | H4 | 271.784 | 12.2113 | 247.851 | 295.718 | 1 | positive | True | 0 |
| S1_cell_aggregated_133 | H3 | 8.18306 | 12.0643 | -15.4625 | 31.8287 | 0.751205 | positive | True | 7 |
| S1_cell_aggregated_133 | H4 | 271.788 | 45.5092 | 182.592 | 360.985 | 1 | positive | True | 7 |
| S2_common_support_A_3960 | H3 | 7.92276 | 3.25369 | 1.54565 | 14.2999 | 0.992554 | positive | True | 0 |
| S2_common_support_A_3960 | H4 | 273.756 | 12.3914 | 249.469 | 298.042 | 1 | positive | True | 0 |
| S3_common_support_B_3780 | H3 | 8.14608 | 3.27058 | 1.73586 | 14.5563 | 0.993626 | positive | True | 0 |
| S3_common_support_B_3780 | H4 | 256.809 | 12.1847 | 232.928 | 280.691 | 1 | positive | True | 0 |

Sensitivity analyses are reported in the frozen order and are not used to replace the primary model.
S1 converged but emitted numerical warnings including a singular random-effects covariance and a non-positive-definite Hessian; its point estimates are retained as required, but its SE/CI/p-value are flagged as numerically unstable. S2 and S3 converged without warnings.

## 6. Completion endpoint
| dimension | level | planned_executions | complete | non_complete | completion_rate | scenario_cells | zero_completion_cells |
| --- | --- | --- | --- | --- | --- | --- | --- |
| overall | all | 4050 | 3990 | 60 | 0.985185 | 135 | 2 |
| workflow_family | chain | 810 | 810 | 0 | 1 | 27 | 0 |
| workflow_family | diamond | 810 | 810 | 0 | 1 | 27 | 0 |
| workflow_family | fork_join | 810 | 810 | 0 | 1 | 27 | 0 |
| workflow_family | mixed | 810 | 750 | 60 | 0.925926 | 27 | 2 |
| workflow_family | wide | 810 | 810 | 0 | 1 | 27 | 0 |
| carbon_region | 0 | 1350 | 1290 | 60 | 0.955556 | 45 | 2 |
| carbon_region | 1 | 1350 | 1350 | 0 | 1 | 45 | 0 |
| carbon_region | 2 | 1350 | 1350 | 0 | 1 | 45 | 0 |
| deadline_regime | high | 1350 | 1320 | 30 | 0.977778 | 45 | 1 |
| deadline_regime | low | 1350 | 1350 | 0 | 1 | 45 | 0 |
| deadline_regime | medium | 1350 | 1320 | 30 | 0.977778 | 45 | 1 |
| variability_regime | high | 1350 | 1290 | 60 | 0.955556 | 45 | 2 |
| variability_regime | low | 1350 | 1350 | 0 | 1 | 45 | 0 |
| variability_regime | medium | 1350 | 1350 | 0 | 1 | 45 | 0 |
| zero_completion_cell | mixed__region_0__deadline_high__var_high | 30 | 0 | 30 | 0 | 1 | 1 |
| zero_completion_cell | mixed__region_0__deadline_medium__var_high | 30 | 0 | 30 | 0 | 1 | 1 |

No inferential completion hypothesis was added to the H3/H4 family.

## 7. Diagnostics
The complete diagnostic record is in `M4D_MODEL_DIAGNOSTICS.md`. Diagnostic plots, random-effect displays, residual summaries, and leave-one-cell-out influence results are preserved without deleting observations.

## 8. Audit trail
- Protocol SHA256: `4e903c96f591ad6c628c2769c3292450793f02410e906fa95ac0536863137872`
- Primary data SHA256: `df45e1c57e18754979d72903c73d404308feb6868f8fcc79b645a1ec67f871bf`
- Completion data SHA256: `858d15cc034cddbda821e47e9c1964455fd26ea8e85a9099ed12c09845dc904c`
- Python: `3.13.5`
- Statsmodels: `0.14.6`
- NumPy: `2.3.5`
- SciPy: `1.17.0`
- Patsy: `1.0.2`
- Primary model elapsed time: `1.419` seconds
- Optimizer sequence: `['lbfgs', 'bfgs', 'cg']`
- Primary warnings captured: `0`
- Raw campaign artifacts were not modified or rerun.
