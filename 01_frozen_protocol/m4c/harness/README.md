# CarbonLGMH v4.1-FRZ Implementation

Separate implementation namespace for the frozen v4.1-FRZ formulation. The historical prototype is not modified.

Current status: **M4C confirmatory RQ3 harness implemented and validation-ready**. The locked M4B search budget is enforced as `population_size=30`, `iterations=33`, `decoder_evaluations=1020`; the exact 15 scenario blocks are frozen; and the runner executes exactly one block x one approved seed per invocation under perfect information (`c_hat = c`) for CarbonLGMH and Greedy-CA-ST.

The full 15 x 30 confirmatory campaign has **not** been executed and no confirmatory statistical inference is included in this package.

Primary entry point:

```bash
python -m experiments.m4c_confirmatory --block chain__region_0 --seed 42
```
