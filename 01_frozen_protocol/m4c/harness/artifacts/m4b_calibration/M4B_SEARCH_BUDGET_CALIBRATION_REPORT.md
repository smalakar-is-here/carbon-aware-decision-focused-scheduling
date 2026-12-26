# CarbonLGMH V4.1-FRZ — M4B Search-Budget Calibration

## Purpose
Calibration of population/iteration allocation before the confirmatory RQ3 campaign. Calibration uses perfect information (`forecast = truth`) on representative scenario blocks and equal decoder-evaluation budgets, so population/iteration shapes are compared at approximately the same search-evaluation cost.

## Frozen calibration design
- Representative workflow families: `chain`, `diamond`, `wide`
- Representative carbon profiles/regions: `0`, `1`, `2`
- Seeds: `42, 43, 44`
- 9 matched runs per candidate configuration; 27 total runs
- RQ3 metric: `deltaE = greedy_truth_carbon - min_truth_carbon(hybrid archive)`
- Equal decoder-evaluation budget: `1020`

## Candidate allocations
| Population | Iterations | Decoder evaluations |
|---:|---:|---:|
| 10 | 101 | 1020 |
| 20 | 50 | 1020 |
| 30 | 33 | 1020 |

## Results
| Population | Iterations | Mean deltaE | Median deltaE | Positive | Zero | Negative | Mean runtime (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 101 | -53.185921 | -33.309528 | 0/9 | 0/9 | 9/9 | 3.1548 |
| 20 | 50 | -26.537571 | -13.571488 | 0/9 | 2/9 | 7/9 | 3.4254 |
| 30 | 33 | -23.959688 | -11.965560 | 0/9 | 0/9 | 9/9 | 2.9111 |

## Decision
The search-budget shape is locked for the next confirmatory campaign as:

```text
population_size = 30
iterations = 33
nominal decoder-evaluation budget = 1020
```

Reason: among the equal-evaluation candidates tested here, `30x33` produced the least-negative mean and median `deltaE`, while also having the lowest measured mean runtime. This is a calibration decision, not a confirmatory performance claim.

## Lock rule
The chosen search budget must not be retuned after observing confirmatory RQ3 outcomes.

## Files
- Complete equal-budget calibration CSV: `M4B_SEARCH_BUDGET_EQUAL_EVAL_CALIBRATION_COMPLETE.csv`
- Budget lock specification: `M4B_SEARCH_BUDGET_LOCK.json`
