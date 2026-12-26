# CarbonLGMH V4.1-FRZ — M4A Search-Core Milestone

## Purpose

M4A moves beyond the M3 DFL/preference engineering smoke and implements the frozen production-search architecture on top of the existing feasibility-preserving decoder. This remains an engineering milestone; it is not benchmark evidence.

## Implemented

- `optimization/carbonlgmh_scheduler.py`
  - `(pi,A,tau)` latent search vector
  - deterministic initialization with rejection limit
  - fixed positive reference directions, cycled by iteration
  - augmented Tchebycheff leader score
  - modified GJO with frozen escape-energy schedule and Mantegna random vector
  - standalone Mantegna Levy diversification
  - JAYA best/worst update with Tchebycheff acceptance
  - 30/20/50 phase schedule
  - projection to `[0,1]^d`
  - forecast-feasible decoding
  - additive epsilon-box archive with no truncation
  - deterministic seed handling

- `baselines/greedy_ca_st.py`
  - constraint-aligned Greedy-CA-ST baseline
  - same precedence, capacity, horizon and forecast-budget constraints
  - deadline-feasible candidate restriction when available
  - incremental forecast-carbon minimisation
  - deterministic tie breaking

- `experiments/m4_first_faithful.py`
  - perfect-information isolation (`forecast == truth`)
  - direct CarbonLGMH-vs-Greedy pilot

## Frozen-math implementation correction found during M4A preflight

The earlier M3 package had an untested dimensional inconsistency in the objective/constraint implementation: power was treated as watts without the frozen `/1000` W→kW conversion, and PUE was omitted from carbon accounting. The frozen formulation explicitly requires `p_ij/1000`, PUE-adjusted facility energy, and full-duration carbon accumulation.

M4A corrects this in:

- `evaluation/objectives.py`
- `evaluation/normalization.py`
- `scheduler/state.py`
- `scheduler/frozen_decoder.py`

A regression test was added in `tests/test_units_frozen.py`.

This correction is a code-to-mathematics consistency repair; it does not alter the research question.

## Validation

- M1/M2/M3 regression suite: **51 passed**
- M2 DFL smoke with seed 42: **PASS**
- M3 preference-aware smoke with seed 42: **PASS**, repeated output identical
- M4 search tests: **PASS**
- M4 Greedy-CA-ST test: **PASS**
- M4 perfect-information pilot with seed 42: **PASS** and reproducible

The first tiny perfect-information pilot produced equal best truth-carbon values for CarbonLGMH and Greedy-CA-ST. This is a pilot observation only; no superiority claim is made.

## Scope boundary

The full confirmatory campaign is not yet run. The frozen research protocol calls for scenario-block experiments (5 workflow families × 3 held-out carbon regions = 15 blocks), 30 end-to-end replications per block, held-out chronological carbon windows, and the specified baseline/comparator family. Those experiments should start only after the remaining benchmark harness and dataset adapters are implemented and validated.
