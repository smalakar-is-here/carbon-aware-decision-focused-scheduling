# CarbonLGMH V4.1-FRZ M4B Progress Report

## Status
M4B_SCENARIO_PILOT_VALIDATED; confirmatory 15x30 campaign not complete.

## Corrected frozen-code implementation
The prior M3 implementation was found to omit the frozen W->kW conversion and PUE in f1/f2/forecast-carbon accounting and used an inconsistent analytic normalization bound. Those code paths were corrected before M4B results were generated. The decoder was also aligned to the frozen S2/S3/S8 semantics: precedence-eligible task priority uses descending pi, machine ranking uses descending A, and temporal candidate selection follows the frozen lexicographic target rule.

The initial-population temporal-key sampling uses a feasible-biased Beta(1,8) heuristic. This is an engineering initialization choice, not a change to the latent-domain or decoder equations, and should remain documented as such.

## Validation
- Full test suite: 54 passed.
- M2 DFL smoke: PASS.
- M3 preference smoke: PASS; repeated seed 42 output was identical.
- M4 first faithful tiny search comparison: PASS.
- 15 scenario blocks (5 workflow families x 3 carbon profiles): 3 scenario-suite tests passed.
- Every default M4B scenario block has a forecast-feasible Greedy-CA-ST reference.

## RQ3 preliminary pilot
Perfect forecast (forecast = truth), seed 42, one replication per 15 blocks, population=8, iterations=10.

For this preliminary pilot, deltaE is defined as Greedy-CA-ST truth carbon minus CarbonLGMH truth carbon. Negative values therefore mean CarbonLGMH used more carbon in that run.

Mean deltaE: -36.380220
Median deltaE: -29.441400
Blocks with deltaE > 0: 0 / 15
Blocks with deltaE = 0: 0 / 15
Blocks with deltaE < 0: 15 / 15

This is a pilot observation only. It is not a confirmatory result and is not evidence of general superiority or inferiority.

## Confirmatory protocol still required
The frozen statistical plan calls for 15 scenario blocks x 30 matched end-to-end replications, fixed train/validation/test settings, held-out preferences, and the designated baselines. That campaign has not been represented as complete here.
