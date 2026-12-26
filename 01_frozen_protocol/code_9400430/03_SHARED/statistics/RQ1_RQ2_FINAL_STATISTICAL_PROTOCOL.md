# CarbonLGMH RQ1/RQ2 Final Pre-Outcome Statistical Protocol

**Status: FROZEN PRE-OUTCOME BY THE 2026-10-03 SPRINT. No RQ1/RQ2 outcome was inspected or generated while specifying this protocol.**

## 1. Confirmatory endpoints

### H1 / RQ1
For each completed `(workflow_family, heldout_region_index, seed, method)` run, compute F25 regret on every frozen H1 preference vector and every predeclared held-out test window. For each preference vector, take the arithmetic mean over all required held-out test windows. Then take the arithmetic mean over all 128 frozen H1 preference vectors. This is the run-level **H1 expected preference regret**. Lower is better.

Primary H1 contrast: `RQ1_PARETO_DFL_HV - RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO`.

`RMSE_PTO_IDENTICAL_DOWNSTREAM` is a prespecified secondary RQ1 benchmark. It receives the same descriptive paired summaries and confidence interval but does not replace the H1 primary contrast.

### H5 / RQ2
For each completed run, compute F25 regret on every frozen H5 lattice vector and every predeclared held-out test window. For each preference vector, take the arithmetic mean over the required test windows. Then take the **maximum across all 84 frozen denominator-6 simplex vectors**. No interpolation and no continuous preference optimization are allowed. This is the run-level **H5 worst-case preference regret**. Lower is better.

Primary H5 contrast: `RQ2_PREFERENCE_AWARE_PARETO_DFL - RQ2_PARETO_DFL_FIXED_RHO`.

## 2. Pairing and stochastic replications

A scenario block is exactly `(workflow_family, heldout_region_index)`, yielding 15 blocks. The same 30 frozen seeds (`42..71`) are paired across methods within each block. A primary paired difference is `treatment endpoint - comparator endpoint`; negative values favour H1/H5.

For primary inference, first compute the 30 paired run differences inside each scenario block and take their arithmetic mean. This yields exactly 15 block-level paired differences per hypothesis. The 30 replications are therefore used to stabilize each block estimate rather than being treated as 450 independent scenario units.

## 3. Missing/oracle-failure handling

No preference, test window, seed, or scenario block may be silently dropped. If any required oracle call for a run fails its certified acceptance gate, or any required run is FAIL/NA/missing, that run endpoint is NA. If any of the 30 seed pairs needed for a primary block is incomplete, the block is incomplete. If any of the 15 primary blocks is incomplete, the confirmatory hypothesis test is **NOT RUN / INVALID CAMPAIGN**. No imputation is permitted.

## 4. Primary tests

For H1 and H5 separately, apply a **one-sided Wilcoxon signed-rank test** to the 15 block-level mean paired differences with alternative `difference < 0`. Zero block differences are removed using the standard Wilcoxon zero convention. At least 10 non-zero block differences are required; otherwise the hypothesis test is NA.

The two primary raw p-values (H1 and H5) form one confirmatory family. Control family-wise error at `alpha=0.05` with **Holm step-down correction** across exactly these two hypotheses.

A hypothesis is supported only if:
1. its Holm-adjusted p-value is `< 0.05`; and
2. the observed mean paired difference is negative.

No carbon, nHV, RMSE, or other endpoint may substitute for the frozen H1/H5 preference-regret endpoints.

## 5. Effect sizes and confidence intervals

For each primary contrast report:
- mean paired difference across all 450 complete run pairs;
- median paired difference across all 450 complete run pairs;
- mean and median of the 15 block-level paired differences;
- matched-pairs rank-biserial correlation based on the 15 block-level differences;
- **95% cluster bootstrap confidence interval** for the mean paired difference, resampling the 15 scenario blocks with replacement and carrying all 30 paired seed differences within each selected block. Use 10,000 bootstrap replicates and statistics RNG seed `20261003`.

This bootstrap is for interval estimation; the Wilcoxon/Holm rule above is the confirmatory decision rule.

## 6. Secondary RQ1 RMSE/PtO benchmark

`RQ1_PARETO_DFL_HV` versus `RMSE_PTO_IDENTICAL_DOWNSTREAM` is reported as a prespecified secondary comparison using paired differences and the same cluster-bootstrap 95% CI. It does not enter the two-hypothesis Holm family and cannot by itself establish H1.

## 7. Campaign validity gates

Statistical analysis refuses to run unless all of the following match the frozen manifests: 5 workflows, 3 region indices, seeds 42..71, method identities, H1/H5 preference hashes, data/split/config/code hashes, output schema, and `authorized=true` final receipt. All primary runs must be `COMPLETE` and all oracle records contributing to regret must be accepted. Any mismatch yields `INVALID_CAMPAIGN` before a p-value is computed.
