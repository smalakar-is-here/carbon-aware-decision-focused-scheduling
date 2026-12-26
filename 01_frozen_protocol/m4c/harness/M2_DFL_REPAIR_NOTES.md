# V4.1-FRZ M2 DFL Repair Notes

This package is a repaired implementation candidate based on the recovered V4.1-FRZ source snapshot.

## Scope
- M1 scheduling/decoder semantics retained.
- Forecast is explicitly injected into the forecast-time scenario consumed by the frozen decoder.
- Stochastic forecast sampling and log-probability are implemented.
- Truth-evaluated hypervolume loss is implemented for the M2 base case (`w_HV=1`, `w_P=0`).
- REINFORCE score-function training signal is implemented; no pathwise gradient is taken through the discrete decoder.
- Explicit M2B-T8/T9/T10/T13 tests are included.
- Preference uncertainty, oracle/regret, GJO, Levy, JAYA, and full benchmark loops are intentionally not included.

## Local verification
`pytest -q tests` -> 32 passed.

`python -m experiments.dfl_smoke --seed 42` was run twice and produced byte-identical terminal output.
