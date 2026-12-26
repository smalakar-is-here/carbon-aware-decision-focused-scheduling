# v4.1-FRZ Migration Status

Current engineering milestone: M4C confirmatory-harness construction.

Implemented and regression-tested:
- frozen task/machine/carbon/scenario data model;
- full-duration F1-F4 objective engine with frozen units and PUE handling;
- feasibility-preserving decoder and hard forecast-carbon budget;
- truth recomputation and analytic normalization;
- preference-uncertainty engineering layer and tiny-instance oracle smoke path;
- stochastic forecast / REINFORCE engineering path;
- frozen CarbonLGMH search core and Greedy-CA-ST baseline;
- 5-workflow x 3-carbon-region M4B scenario suite;
- M4C one-block-one-seed runner, perfect-information firewall, locked budget checks, canonical outputs, and reproducibility tests.

Not executed in this milestone:
- full 15 x 30 confirmatory campaign;
- RQ3 p-values or other confirmatory inference;
- post-confirmatory tuning of either method.
