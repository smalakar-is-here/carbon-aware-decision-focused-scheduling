# CarbonLGMH M4C RQ3 Confirmatory Campaign Report

Completed: 2026-09-23T20:14:01.456982+00:00

## Campaign integrity

- Scenario blocks: 15 (5 workflow families × 3 carbon profiles/regions)
- Replications: 30 seeds per block (42–71)
- Paired method runs: 450; method rows: 900
- Perfect-information isolation: `c_hat = c` for both methods
- Locked CarbonLGMH search budget: 30 population × 33 iterations = 1,020 decoder evaluations
- All 900 method rows: feasible = true; truth budget violation = false
- No parameter retuning, seed selection, or confirmatory tuning was performed

## M4C primary RQ3 observation: realised-carbon difference

The frozen RQ3 definition uses `ΔE = truth_carbon(Greedy-CA-ST) - truth_carbon(CarbonLGMH)`; positive values favour CarbonLGMH.

- Run-level mean ΔE: **-17.767579 gCO₂e**
- Run-level median ΔE: **-10.837600 gCO₂e**
- Run-level quartiles: Q1 = -23.702675, Q3 = -3.246150
- ΔE < 0: 384/450 runs
- ΔE ≈ 0: 66/450 runs
- ΔE > 0: 0/450 runs (none beyond numerical tolerance)
- Block-level median ΔE < 0 in 15/15 blocks; zero in 0; positive in 0.

Thus, within this frozen medium-deadline, perfect-information campaign, the recorded CarbonLGMH truth-carbon value was never above Greedy-CA-ST when expressed through the positive-advantage ΔE convention; the block medians were negative in all 15 blocks. This is an empirical result of this campaign, not a universal claim about CarbonLGMH.

## nHV and service metrics

- Mean ΔnHV (Greedy − CarbonLGMH): 0.044756; median: 0.040999.
- Greedy had a higher block-median nHV in 14/15 blocks; CarbonLGMH was higher in 1/15; no block-median tie.
- CarbonLGMH had a nonzero SLA-violation rate in 5.56% of paired runs; Greedy-CA-ST had 0.00%.
- Median runtime per run: CarbonLGMH 1.501154s; Greedy-CA-ST 0.004891s. Runtime is descriptive; the two methods do not share the same internal evaluation machinery.

## Regime limitations

The current M4C configuration has only `deadline_regime = medium`. Therefore H3 (deadline-tightness moderation) cannot be estimated from this campaign. The three carbon profiles provide flat/diurnal/high-variance variation, but the preregistered H4 moderator analysis should not be promoted to a formal confirmatory test from this medium-deadline-only campaign.

## Preference-regret limitation

`L_pref` remains deferred for all 900 method rows because the handoff supplied only the tiny exhaustive oracle, while the frozen confirmatory formulation requires a sound high-budget/certified reference solver and reported approximation gap for preference regret. No replacement scientific oracle was invented during M4C.

## Correct next milestone

1. Preserve this 15×30 campaign as the frozen medium-deadline RQ3 record; do not retune from its outcomes.
2. Build the preregistered deadline/CI-variance moderator extension needed to test H3/H4.
3. Separately complete the scalable preference-reference solver required for L_pref, RQ1 and RQ2.
4. Keep the current campaign data as an immutable result artifact.
