# M4D Sign-Convention Audit

## Frozen analysis authority
Required pre-inference definition:

`DeltaE = truth_carbon(CarbonLGMH) - truth_carbon(Greedy-CA-ST)`

Raw execution files are unchanged. This is an analysis-layer definition only.

## Old definition found in the frozen harness
The existing helper records the opposite sign:

`deltaE = truth_carbon(Greedy-CA-ST) - truth_carbon(CarbonLGMH)`

### M4D analysis-layer locations where the sign matters

| File / function | Existing definition | Required candidate-layer change |
|---|---|---|
| `experiments/m4d_analysis.py` → `pair_method_rows()` | `float(gr["truth_carbon"]) - float(cl["truth_carbon"])` | Candidate analysis layer must compute `float(cl["truth_carbon"]) - float(gr["truth_carbon"])`. Original source remains unedited. |
| `experiments/m4d_analysis.py` → `write_analysis_dataset()` metadata | Response string says Greedy − CarbonLGMH | Candidate metadata must state CarbonLGMH − Greedy. |
| `experiments/m4d_moderator_config.json` → `analysis_harness.response` | Greedy − CarbonLGMH | This frozen campaign configuration remains immutable; downstream analysis specification explicitly supersedes its sign metadata for M4D inference. |
| `README_M4D.md` analysis description | Greedy − CarbonLGMH | Historical harness documentation remains unchanged; readiness documentation records the new frozen analysis authority. |

### Related historical locations not to rewrite
`experiments/m4_rq3_pilot.py`, M4B calibration artifacts, and M4C immutable paired results use the older Greedy − CarbonLGMH convention. They are historical evidence/calibration artifacts and are **not** rewritten. Mixing their historical `deltaE` values directly with M4D `DeltaE` would therefore be a sign error.

### Secondary delta fields
The old helper also computes `delta_nHV`, `delta_energy`, `delta_sla`, and `delta_makespan` as Greedy − CarbonLGMH. This audit freezes **only the carbon moderator response sign requested here**. The candidate pre-inference dataset does not silently redefine those secondary contrasts.

## Proposed exact change for later inferential code
Use the machine-readable field `DeltaE` and enforce:

```python
DeltaE = float(carbonlgmh_row["truth_carbon"]) - float(greedy_row["truth_carbon"])
```

Before any fit, validate row-wise that:

```python
abs(DeltaE - (CarbonLGMH_truth_carbon - Greedy_truth_carbon)) <= 1e-12
```

## Exact candidate-layer diff
No immutable source file is edited at this stage. If the historical helper is later superseded by an analysis-layer copy, the sign-sensitive changes are exactly:

```diff
- "deltaE": float(gr["truth_carbon"]) - float(cl["truth_carbon"]),
+ "DeltaE": float(cl["truth_carbon"]) - float(gr["truth_carbon"]),

- "response": "deltaE = truth_carbon(Greedy-CA-ST) - truth_carbon(CarbonLGMH)",
+ "response": "DeltaE = truth_carbon(CarbonLGMH) - truth_carbon(Greedy-CA-ST)",
```

The model formula changes only the response field name/sign authority; moderator construction is unchanged:

```text
DeltaE ~ T_tight * V_c + C(workflow_family) + C(carbon_region)
```

The current source locations are `experiments/m4d_analysis.py:120` and `experiments/m4d_analysis.py:144`; the stale sign metadata also appears in `experiments/m4d_moderator_config.json:223` and `README_M4D.md:56`. The M4D test file checks that analysis preparation performs no inference but does not currently assert the direction of `deltaE`; the candidate engine therefore performs a row-wise sign assertion before any future model object can be built.

## Audit result
**PASS** for the new derived datasets and candidate engine: all 3,990 `DeltaE` values use CarbonLGMH − Greedy.  
**BLOCKING MISMATCH IDENTIFIED** in the untouched historical helper/config metadata: they retain the opposite sign and must not be used unmodified for M4D inference.
