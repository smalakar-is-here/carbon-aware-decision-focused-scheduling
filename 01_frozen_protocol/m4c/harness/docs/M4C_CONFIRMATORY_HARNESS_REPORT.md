# CarbonLGMH v4.1-FRZ — M4C Confirmatory Harness Construction & Validation Report

## Scope

M4C is **confirmatory-harness construction and validation only**. No 15×30 confirmatory campaign, RQ3 hypothesis test, p-value, seed selection, or post-confirmatory tuning was performed.

The handoff package was inspected recursively before implementation. The M4B lock is authoritative for the search budget:

- population size: **30**
- iterations: **33**
- decoder evaluations: **1020**

The confirmatory runner fails closed if any of these values differ.

## Handoff provenance inspected

The supplied M4C handoff contains the M4B implementation ZIP plus the search-budget lock, equal-evaluation calibration CSV, calibration report, and handoff README. The calibration artifacts are copied under `artifacts/m4b_calibration/` so the runner can validate the lock in-package.

Frozen artifact SHA256 values:

- `M4B_SEARCH_BUDGET_LOCK.json`: `db9a3b3e1fba91f2960533d278b192496f0d46f2783452ea4d58fef0361ae542`
- `M4B_SEARCH_BUDGET_EQUAL_EVAL_CALIBRATION_COMPLETE.csv`: `6a6af348f1594fb2ca2d6077fd345f1c24a8ccd37355c0abffa5e1cd100f2b3b`
- `M4B_SEARCH_BUDGET_CALIBRATION_REPORT.md`: `95d252a24355cc59fab0aea8bb119163ecb019efe101c412289291fddbb5fa89`
- `README_HANDOFF.txt`: `10703e8a3ed6876db4ec96756c211a34d334cb522584380abaf792108980f97f`

## Reused callable APIs

M4C reuses the handed-off implementation rather than duplicating scheduling logic.

- Scenario generation: `experiments.scenario_suite.build_scenario(...)`, `scenario_blocks(...)`
- CarbonLGMH: `optimization.carbonlgmh_scheduler.CarbonLGMHScheduler(...).run()` with `HybridConfig`
- Frozen decoder: `scheduler.frozen_decoder.decode(z, scenario)`
- Constraint validation: `scheduler.state.check_constraints(schedule, scenario, forecast=...)`
- Greedy comparator: `baselines.greedy_ca_st.greedy_ca_st(scenario)`
- Truth objectives: `evaluation.objectives.direct_f1`, `direct_f2`, `direct_f3`, `direct_f4`
- Analytic normalization: `evaluation.normalization.bounds`, `normalize`

The existing Greedy-CA-ST implementation was not weakened. For each precedence-eligible task it enumerates feasible machine/start placements using the same constraints, restricts to SLA-feasible completions when available, then minimizes incremental forecast carbon with deterministic tie breaks by completion and facility energy (and existing final deterministic start/machine ordering).

## Frozen scenario-block set

| Block ID | Workflow family | Carbon region | Carbon profile |
|---|---|---:|---|
| `chain__region_0` | chain | 0 | flat |
| `chain__region_1` | chain | 1 | diurnal |
| `chain__region_2` | chain | 2 | highvar |
| `fork_join__region_0` | fork_join | 0 | flat |
| `fork_join__region_1` | fork_join | 1 | diurnal |
| `fork_join__region_2` | fork_join | 2 | highvar |
| `diamond__region_0` | diamond | 0 | flat |
| `diamond__region_1` | diamond | 1 | diurnal |
| `diamond__region_2` | diamond | 2 | highvar |
| `wide__region_0` | wide | 0 | flat |
| `wide__region_1` | wide | 1 | diurnal |
| `wide__region_2` | wide | 2 | highvar |
| `mixed__region_0` | mixed | 0 | flat |
| `mixed__region_1` | mixed | 1 | diurnal |
| `mixed__region_2` | mixed | 2 | highvar |

Validation requires exactly 15 unique IDs, all five workflow families, all three regions, and valid metadata.

## Perfect-information firewall and fair comparison

The M4C runner constructs one canonical scenario and deep-copies it for both methods. It asserts that both copies have the same workflow, machines, regional carbon traces, horizon, carbon budget, and scientific metadata. It separately asserts `forecast == realised` before either method runs. Thus RQ3 uses `c_hat = c` for CarbonLGMH and Greedy-CA-ST from the same signal.

Both methods are evaluated afterward with the same direct truth-objective functions and truth constraint checker. CarbonLGMH's full truth-evaluated archive is retained. Truth-infeasible/budget-violating archive members are removed before truth nondominance and nHV calculation.

## Fixed CarbonLGMH parameters

In addition to the locked budget, the handed-off fixed search parameters are frozen in `experiments/m4c_confirmatory_config.json`:

- phase fractions: `rho_G=0.30`, `rho_L=0.20`, `rho_J=0.50`
- Lévy stability: `beta_L=1.5`
- Lévy step scale: `gamma_L=0.20`
- GJO scale: `kappa_G=0.50`
- Tchebycheff augmentation: `rho_T=0.05`
- epsilon archive width: `epsilon=0.05`
- initialization attempt cap: `max_initial_attempts=20000`
- initial tau distribution: `Beta(1,8)`
- four fixed reference directions: permutations of `[0.7,0.1,0.1,0.1]`

The 30 replication seeds are pre-registered as integers 42 through 71. The scenario-generation seed is fixed to 42 so the scenario block is the statistical unit and the repeated-run seed controls stochastic CarbonLGMH search rather than silently changing the workload instance.

## Truth metrics and output schema

Each method emits one deterministic-column-order CSV row containing at least the required M4C fields:

`scenario_block_id, workflow_family, carbon_region, seed, method, population_size, iterations, decoder_evaluations, truth_carbon, truth_energy, truth_sla, truth_makespan, L_pref, nHV, runtime_seconds, feasible, truth_budget_violation, archive_size`.

Additional provenance fields include scenario/config/carbon/archive hashes, truth archive size, carbon budget, horizon, delta, and a deterministic result fingerprint.

`nHV` uses the frozen analytic normalization and reference `r_HV=(1+eta,...,1+eta)`, `eta=0.01`. `evaluation/confirmatory_metrics.py` supplies a deterministic exact 4-D hypervolume routine and is regression-tested against the existing frozen small-archive implementation.

### Preference metric status

`L_pref` is deliberately present in the schema but left null with status `DEFERRED_NO_FROZEN_SCALABLE_REFERENCE_ORACLE_IN_HANDOFF`. The handed-off M3 oracle is explicitly a tiny-instance exhaustive oracle, while v4.1-FRZ's preference regret requires a frozen high-budget/certified reference with its approximation treatment. M4C therefore preserves the full truth archive but does **not** invent a new confirmatory reference oracle during harness construction.

## Output layout

Canonical confirmatory output root is `results/m4c_confirmatory/`. Each invocation writes exactly one block × one seed into its own run directory with:

- `CarbonLGMH.csv`
- `Greedy-CA-ST.csv`
- `CarbonLGMH_truth_archive.json`
- `Greedy-CA-ST_truth_archive.json`
- `config_snapshot.json`
- `output_schema_snapshot.json`
- `run_metadata.json`
- `run.log`

The runner uses fail-on-existing-directory semantics and never silently overwrites a prior run.

## Validation performed

### Test suite

Command:

```bash
pytest -q tests
```

Result: **64 passed**.

The M4C tests cover the 15-block Cartesian product, metadata validation, each locked-budget field, perfect-information firewall, identical scenario inputs, actual 1020 decoder evaluations, one-run schema, no silent overwrite, deterministic repeatability, different-seed allowance, and nHV equivalence.

### Required one-block validation

Command used twice:

```bash
python -m experiments.m4c_confirmatory --block chain__region_0 --seed 42
```

The first and second validation outputs were retained separately under `results/m4c_validation/seed42_run1/` and `seed42_run2/` so the canonical runner could be invoked twice without disabling overwrite protection.

Seed 42 scientific outputs:

| Method | truth carbon | truth energy | truth SLA | truth makespan | nHV | decoder evals | archive |
|---|---:|---:|---:|---:|---:|---:|---:|
| CarbonLGMH | 118.39060000000002 | 0.5991 | 0.8333333333333334 | 72.0 | 0.29761348808935706 | 1020 | 2 |
| Greedy-CA-ST | 100.6383 | 0.50985 | 0.0 | 7.0 | 0.39342872339683876 | 0 | 1 |

Both were truth-feasible and neither violated the truth carbon budget.

CarbonLGMH seed-42 deterministic fingerprint on both runs: `fb9cdf0a134a2f38ce4b6d8ddc17c4e4e5f50ae873bc7716c095ca85da2ed872`.

Greedy-CA-ST seed-42 deterministic fingerprint on both runs: `2d9510a6003873c41d46a71063fc2e4123cead253bdc1b3cacfd721ae00e4d66`.

Only measured `runtime_seconds` differs between repeats, as expected for wall-clock timing; deterministic scientific/provenance fields and truth archives match.

### Different-seed validation

Command:

```bash
python -m experiments.m4c_confirmatory --block chain__region_0 --seed 43
```

Seed 43 scientific outputs:

| Method | truth carbon | truth energy | truth SLA | truth makespan | nHV | decoder evals | archive |
|---|---:|---:|---:|---:|---:|---:|---:|
| CarbonLGMH | 108.39629999999998 | 0.5580499999999999 | 0.0 | 8.0 | 0.349883100317732 | 1020 | 1 |
| Greedy-CA-ST | 100.6383 | 0.50985 | 0.0 | 7.0 | 0.39342872339683876 | 0 | 1 |

The stochastic CarbonLGMH result differs under seed 43, which is permitted. The deterministic Greedy scientific result remains unchanged.

## Source audit

No scheduling core was rewritten. The final core hashes remain identical to the M4B handoff:

- `baselines/greedy_ca_st.py`: `70a76853e50d96d321b38cefedfba00cef57e2865d466fe5acb110fe627bff55`
- `optimization/carbonlgmh_scheduler.py`: `ecf583a83b32aca1689cfb9b12c4f6516d0487d6658be17a6c4b48a7539b54d7`
- `scheduler/frozen_decoder.py`: `705d4a7c7d2cc0866ea4c9c051dfd51ddc8b9f5be431e3b6b1373e64e7a7d033`
- `scheduler/state.py`: `09b07643d8b6fda78a517c324224778656449f7ac6e2dfcc455a3cd30c6abd40`
- `experiments/scenario_suite.py`: `adff446c1f2fa830326618742649795613c8b9c821815fe986028fc89321d295`
- `evaluation/objectives.py`: `9927fe262daa9e1f7e4edceb7c3c2f0ab548cea611fec414a191c5e586cc5b54`
- `evaluation/normalization.py`: `5ea493c3ab144c86f06faffdcc34d18bd488d9dd0bb369532548a2d5f8762307`

Audit conclusions:

- locked 30×33=1020 budget: enforced and tested
- exactly 15 blocks: enforced and tested
- one-block/one-seed runner: implemented
- `c_hat=c`: asserted for both methods and tested
- identical scenario/constraints/truth evaluation: asserted and tested
- Greedy-CA-ST: reused without weakening
- no confirmatory outcome used for tuning: confirmed
- machine-readable output with deterministic schema: implemented
- repeatability: validated
- full 15×30 confirmatory inference: **not run**

## Remaining step

The next scientific step is to launch the frozen **15 scenario blocks × 30 pre-registered seeds** campaign by invoking the one-block/one-seed runner 450 times without changing `experiments/m4c_confirmatory_config.json`, and only afterward perform the pre-specified RQ3 statistical analysis.
