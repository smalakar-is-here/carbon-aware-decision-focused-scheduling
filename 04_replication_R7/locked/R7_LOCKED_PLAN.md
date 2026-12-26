# R7 replication study: LOCKED PLAN (2026-12-24)

This is plan V2, approved by the user on 2026-12-24 ("all permission given"), plus the notes in the last section. File hashes are in `LOCK.sha256`.

Replaces `R7_REPLICATION_PLAN_DRAFT.md`. Written 2026-12-24 after two pilots on data up to 2025-06-30. The final period (2025-07 to 2026-11) has not been scored. On 2026-12-23 an availability check did read sample weeks from it, looking only at gaps and at maximum generation (Germany), and at missing values (UK).

**Purpose.** Test the exploratory Paper 2 findings on new carbon data, real workflows and real time units. `v4.1-FRZ`, H1-H5, RQ1/RQ2 and the old `TEST` split are not touched.

## What the pilots showed (planning information, not results)
| | Pilot 1: four areas | Pilot 2: three areas |
|---|---|---|
| Ridge + margin minus plain Ridge, paper's regret | -0.267 (SD 0.245) | -0.520 (SD 1.676) |
| Same, fixed-penalty regret | -0.201 (SD 0.156) | -0.173 (SD 0.131) |
| Ridge + margin minus Ridge + cap cut, fixed penalty | +0.013 (SD 0.081) | +0.005 (SD 0.035) |
| Anchored SPO+ minus LSTM PtO, fixed penalty | +0.027 (SD 0.055) | +0.050 (SD 0.081) |
| Largest penalty for one missed cap | 210 | 822 |

SD is over 25 weekly means. The margin level and cap cut were chosen on half of the weeks and read on the other half.

Engine check: 17,400 stored R6-A rows reproduced, largest regret difference 5.7e-14, all schedules identical; 16 one-hour-step cases match the original code.

## Changes from the first draft, with reasons
1. **TenneT is dropped.** It was the cleanest area in 98.6% of hours from 2024-07 to 2025-06, so location choice did not test the forecast. Without it, the cleanest area differs from the day before in 24% of hours.
2. **The main measure is fixed-penalty regret: a missed cap costs 1.** The paper's penalty grows with the workflow (middle value 1.07, maximum 822), so a few cases dominate the mean. Both measures pointed the same way for Q1 and Q3 in both pilots. For Q2, both differences were small and changed sign in pilot 1. The paper's measure is still reported for every question.
3. **The `nextflow/ro-crate` family is absent.** All 101 of its workflows have over 1,000 tasks or could outlast the 72-hour trace.

## Data and setup
- Carbon: SMARD hourly generation for 50Hertz, Amprion and TransnetBW, times direct factors from UBA Climate Change 16/2026, Table 4: lignite 1,119, hard coal 860, gas 394 g/kWh; renewables and nuclear 0; pumped storage left out. "Other conventional" has no published value there and is **assumed** to be 627 (midpoint of hard coal and gas). Imports are ignored.
- Workflows: the 29 already selected by fixed seed from 15 families (WfInstances commit `b7f6dff7`).
- Six machines, one slow and one fast per area; 1-hour carbon steps; start delay up to 0, 6 or 24 hours; cap slack 0.05, 0.10, 0.15.
- Two start times per week, drawn by fixed seed, from 2025-07 to 2026-11 (about 74 weeks).
- Forecasters exactly as trained in pilot 2 (fit 2022-01 to 2024-06, tuned on 2024-07 to 2024-12): same hour yesterday, Ridge, LSTM PtO, anchored SPO+, unanchored SPO+; five seeds per LSTM arm. No retraining.
- Settings from pilot 2, by lowest fixed-penalty regret:

| | Margin level (alpha) | Cap cut |
|---|---|---|
| Ridge | 0.05 | 0.2 |
| LSTM PtO | 0.05 | 0.1 |
| Same hour yesterday | 0.05 | 0.4 |

Cuts below about 0.5 give nearly the same regret. They amount to asking for almost the lowest-carbon schedule.

## Main questions (Holm over these three)
| | Comparison | What would agree with the paper |
|---|---|---|
| Q1 | Ridge + margin vs plain Ridge | Margin better |
| Q2 | Ridge + margin vs Ridge + cap cut | No meaningful difference |
| Q3 | Anchored SPO+ vs LSTM PtO | No meaningful difference |

- Unit: calendar week, averaged over workflows, delays, caps and seeds. Two-sided exact Wilcoxon test; 95% bootstrap interval over weeks.
- "No meaningful difference" only if the whole interval is within +/-0.05. Pilot 2 suggests an interval half-width of about 0.03 (Q1), 0.01 (Q2) and 0.02 (Q3).
- Q3 may well contradict the paper: anchored SPO+ was slightly worse in both pilots.
- If the two measures disagree in direction or significance, both are reported and the question is called unresolved.

**Secondary, labelled as such:** paper's strict regret; share meeting the cap; emissions; finish time; results by delay; four areas including TenneT; "other conventional" at 394 and 860; one area at a time; UK. The one-area and UK versions are not coded yet and will be tested on data before 2025-07 first.

## Rules
1. After approval: finish the final-run script, test it on pilot data, then record SHA-256 hashes of this plan, code, forecasters' settings and workflows.
2. Only then download and score the final period, once. A rerun is allowed only for a proven bug, and both results are kept.
3. All three answers go in the paper. If any contradicts it, the abstract and conclusions change.

## Compute
All on `uiu`. Pilot 2 took 7 minutes to train and 20 minutes to score 50 start times with 109 forecast runs each. The final run has about 148 start times and 32 forecast runs each, so well under an hour for the main analysis.

## Limits that will remain
Simulated scheduling on recorded run times; one country for the main tests; generation-based carbon intensity; most selected workflows need under 10 task-hours; machine speeds and power are assumed.

## Notes added before the lock (no final data scored)
1. Pilot 2 had not saved its trained models. They were retrained with the same seeds; forecasts match pilot 2 to 6e-11, and all 417,600 dry-run rows match its scores exactly.
2. The final period has 73 calendar weeks: start weeks 2025-07-07 to 2026-11-23, two starts each, seed 20261225. Starts with missing data are dropped and counted.
3. Margin quantiles are computed on 2024-07 to 2024-12 at alpha 0.05 (the pilot choice). Cap cuts are fixed as in the table above. Secondary runs use the same alpha and cuts.
4. One-area runs use the main forecasts with all six machines in that area. The UK run has no SPO+ arms, because with one location SPO+ has nothing to rank.
5. **Expected limit, seen in the dry run (2025-01 to 2025-06):** with one location the margin did not help. Fixed-penalty difference to plain Ridge: 50Hertz alone +0.073, UK +0.029. If this holds in the final period, the paper must say that conservative planning pays when work can be placed across areas, and not in general.
6. Full dry-run analysis for the main design: Q1 -0.180, Q2 +0.001, Q3 +0.050. Unlike the pilot table, this uses one fixed setting for all weeks, chosen on the same weeks.
7. Also fixed: 95% intervals from 10,000 resamples of weeks (seed 7), 4-week blocks as a check, leave-one-workflow-out ranges. "Significant" means Holm p < 0.05 over the three questions.
8. Time estimate corrected: about 25 minutes per run and eight runs, so 3 to 4 hours in total.
