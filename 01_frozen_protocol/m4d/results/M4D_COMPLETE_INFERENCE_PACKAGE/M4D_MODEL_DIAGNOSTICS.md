# M4D Model Diagnostics

**Primary validity gate:** PASS
**Primary convergence:** True
**Primary fit elapsed:** 1.419 seconds

## Validity-gate checks
- crossed_random_effects_structure: **PASS**
- result_converged: **PASS**
- fixed_effects_finite: **PASS**
- fixed_effect_SEs_finite: **PASS**
- log_likelihood_finite: **PASS**
- residual_variance_finite_positive: **PASS**
- variance_components_finite_nonnegative: **PASS**
- fixed_effect_design_full_rank: **PASS**
- fixed_effect_covariance_finite: **PASS**
- theta_H3_variance_positive_finite: **PASS**
- theta_H4_variance_positive_finite: **PASS**
- no_fatal_hessian_information_failure: **PASS**

## Random-effects / boundary diagnostics
- base_scenario_block: variance=33.00320498; variance/residual=0.135568972912; near-boundary=False.
- seed: variance=7.17337189232; variance/residual=0.0294664309224; near-boundary=False.
- Statsmodels boundary/singularity warnings: 0.

## Residual diagnostics
- Conditional residual mean: 5.25908472994e-14.
- Conditional residual SD: 15.5244278195.
- Standardized residual skewness: 0.471610738326.
- Standardized residual excess kurtosis: 0.701006854078.
- Residual/fitted correlation: 0.00823368938647.
- Residual/T_tight correlation: -6.3245115459e-15.
- Residual/V_c correlation: -2.19809090374e-15.
- Maximum absolute mean residual by seed: 1.5999327946 (seed 56).
- Residual spread summaries by workflow, region, deadline, and variability are saved in `M4D_RESIDUAL_SPREAD_SUMMARY.csv`.
- Required residual and Q-Q figures are in `M4D_FIGURES/`.

## Leave-one-cell-out influence diagnostics
- Refits attempted: 133; converged: 130; non-converged: 3; refit errors: 0.
- LOO refits used the frozen model/REML/optimizer sequence and were initialized at the primary fit parameter vector for numerical efficiency; this changes initialization only, not the refit model.
- Non-converged LOO refit: `chain__region_1__deadline_high__var_high`; warnings: ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals || ConvergenceWarning: Retrying MixedLM optimization with bfgs || ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals || ConvergenceWarning: Retrying MixedLM optimization with cg || ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals || ConvergenceWarning: MixedLM optimization failed, trying a different optimizer may help. || ConvergenceWarning: Gradient optimization failed, |grad| = 46.020248
- Non-converged LOO refit: `fork_join__region_1__deadline_low__var_high`; warnings: ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals || ConvergenceWarning: Retrying MixedLM optimization with bfgs || ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals || ConvergenceWarning: Retrying MixedLM optimization with cg || ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals || ConvergenceWarning: MixedLM optimization failed, trying a different optimizer may help. || ConvergenceWarning: Gradient optimization failed, |grad| = 32.491212
- Non-converged LOO refit: `wide__region_1__deadline_high__var_high`; warnings: ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals || ConvergenceWarning: Retrying MixedLM optimization with bfgs || ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals || ConvergenceWarning: Retrying MixedLM optimization with cg || ConvergenceWarning: Maximum Likelihood optimization failed to converge. Check mle_retvals || ConvergenceWarning: MixedLM optimization failed, trying a different optimizer may help. || ConvergenceWarning: Gradient optimization failed, |grad| = 55.423593 || ConvergenceWarning: The Hessian matrix at the estimated parameter values is not positive definite.
- H3: largest absolute leave-one-cell-out change = 1.19153 primary SE, at `wide__region_0__deadline_high__var_low` (signed 1.19153 SE).
- H4: largest absolute leave-one-cell-out change = 0.885057 primary SE, at `fork_join__region_0__deadline_low__var_high` (signed -0.885057 SE).
- Influence diagnostics are descriptive only; no scenario cell was removed.

## Sensitivity-fit numerical diagnostics
- S1_cell_aggregated_133: converged=True; warnings=7; elapsed=0.012s.
  - RuntimeWarning: divide by zero encountered in log
  - RuntimeWarning: divide by zero encountered in divide
  - RuntimeWarning: divide by zero encountered in divide
  - RuntimeWarning: invalid value encountered in scalar add
  - UserWarning: Random effects covariance is singular
  - RuntimeWarning: divide by zero encountered in divide
  - ConvergenceWarning: The Hessian matrix at the estimated parameter values is not positive definite.
- S2_common_support_A_3960: converged=True; warnings=0; elapsed=1.224s.
- S3_common_support_B_3780: converged=True; warnings=0; elapsed=1.194s.

## Warnings captured during primary fit
- None.
