# CarbonLGMH v4.1-FRZ — M4D Moderator Harness

This package extends the frozen M4C RQ3 harness only to construct the H3/H4 moderator experiment. It does **not** alter the frozen mathematical formulation, CarbonLGMH search budget, scheduler, decoder, objective functions, Greedy-CA-ST baseline, or M4C historical results.

## Frozen M4D design

- Workflows: `chain`, `fork_join`, `diamond`, `wide`, `mixed`
- Legacy carbon-profile blocks: regions `0`, `1`, `2`
- Deadline tightness: `low`, `medium`, `high`
- CI variability: `low`, `medium`, `high`
- Scenario blocks: `5 × 3 × 3 × 3 = 135`
- Replications: seeds `42..71`, 30 per scenario block
- Perfect information for both methods: `c_hat = c`
- CarbonLGMH: population `30`, iterations `33`, decoder evaluations `1020`
- Methods: `CarbonLGMH`, `Greedy-CA-ST`

### H3 deadline construction

The inherited M4C slack choices are reused rather than retuned:

- low tightness → 30 slack slots (legacy `loose`)
- medium tightness → 24 slack slots (legacy `medium`, matching M4C)
- high tightness → 12 slack slots (legacy `tight`)

For each workflow, all task deadlines are set deterministically to `min(H, critical_path_slots + slack_slots)`. The logged continuous moderator is

`T_tight = critical_path_slots / common_deadline_slots`,

so larger values are tighter. The legacy-equivalent `slack_ratio` is also logged.

### H4 variability construction

`V_c = mean_k Var_t(c[k,t] / c_CI_max)` with `c_CI_max = 450`.

The three predeclared temporal standard-deviation levels are 0, 60, and 100 gCO2e/kWh, producing `V_c = 0`, `0.017777777777...`, and `0.049382716049...`. All cells are mean-matched to exactly `220 gCO2e/kWh`; mean CI is therefore a balance diagnostic rather than a fitted covariate. Legacy profile shapes are standardized and amplitude-scaled; the legacy flat profile uses the documented deterministic 24-hour sine fallback because its original temporal variance is zero. No clipping is permitted.

## One-cell runner

One invocation executes one moderator scenario block × one seed and runs the two methods as a paired comparison on identical scenario copies:

```bash
python -m experiments.m4d_moderator \
  --workflow chain \
  --region 0 \
  --deadline low \
  --variability medium \
  --seed 42
```

Outputs go to `results/m4d_moderator/` by default. The runner refuses silent overwrite and refuses M4C output roots.

## Analysis preparation only

`experiments/m4d_analysis.py` creates a paired scenario-level design dataset using

`deltaE = truth_carbon(Greedy-CA-ST) - truth_carbon(CarbonLGMH)`

and records the planned model structure `deltaE ~ T_tight * V_c + workflow + carbon_region`, with base-scenario and seed random-intercept planning. It does **not** fit the model or calculate p-values.

Historical M4C evidence is copied byte-for-byte under `artifacts/m4c_immutable/` and SHA256-checked by every M4D run.
