# CarbonLGMH M4D — Final Pre-Inference Statistical Specification

**Status:** FROZEN PRE-INFERENCE PROTOCOL.  
**Model fitting performed:** No.  
**P-values calculated:** No.  
**H3/H4 conclusions drawn:** No.  
**Raw campaign artifacts modified:** No.

## 1. Immutable analysis inputs

The inferential stage will use the already-frozen derived data only:

- Primary continuous dataset: `M4D_PRIMARY_PAIRED.csv`, exactly 3,990 jointly completed scenario-seed pairs.
- Completion dataset: `M4D_COMPLETION.csv`, exactly 4,050 planned scenario-seed executions.
- The 60 Greedy non-completions remain structural non-completions. Their Greedy schedule-level outcomes and all paired contrasts remain undefined/NA. No imputation, penalty, reconstruction, replacement scheduler, or zero-filling is permitted.
- Outcome sign convention: `DeltaE = CarbonLGMH_truth_carbon - Greedy_truth_carbon`.
- Primary conditional estimand is defined on `paired_complete = 1` support.

The two structurally non-completing cells remain excluded only from the continuous paired-outcome dataset:

- `mixed__region_0__deadline_medium__var_high`
- `mixed__region_0__deadline_high__var_high`

They remain present in the 4,050-row completion dataset.

## 2. Exact primary model

The primary fixed-effect mean model is

\[
\Delta E_i = \beta_0 + \beta_T T_i + \beta_V V_i + \beta_{TV}T_iV_i
+ \gamma_{W(i)} + \delta_{R(i)} + b_{B(i)} + u_{S(i)} + \epsilon_i,
\]

where:

- \(T_i = T_{\text{tight},i}\), unchanged from the frozen M4D grid;
- \(V_i = V_{c,i}\), unchanged from the frozen M4D grid;
- `workflow_family` is a categorical fixed effect;
- `carbon_region` is a categorical fixed effect;
- \(b_B \sim N(0,\tau_B^2)\) is a globally defined random intercept for `base_scenario_block_id`;
- \(u_S \sim N(0,\tau_S^2)\) is a globally crossed random intercept for `seed`;
- \(\epsilon_i \sim N(0,\sigma^2)\) is the residual term.

Formula:

```python
MODEL_FORMULA = "DeltaE ~ T_tight * V_c + C(workflow_family) + C(carbon_region)"
```

Exact statsmodels random-effects representation:

```python
smf.mixedlm(
    MODEL_FORMULA,
    data=df,
    groups=np.ones(len(df), dtype=int),
    re_formula="0",
    vc_formula={
        "base_scenario_block": "0 + C(base_scenario_block_id)",
        "seed": "0 + C(seed)",
    },
)
```

This represents

\[
\operatorname{Cov}(Y_i,Y_j)=
\tau_B^2 I(B_i=B_j)+
\tau_S^2 I(S_i=S_j)+
\sigma^2 I(i=j).
\]

No alternative nested-seed parameterization is permitted for the primary model.

## 3. Moderator support constants frozen before fitting

The primary paired dataset contains 133 completed scenario cells, each with exactly 30 seeds. Therefore the row-weighted and equal-cell-weighted moderator means are identical.

Freeze the following reference values, computed only from moderator columns and before model fitting:

\[
T_* = 0.2600569796927384,
\]

\[
V_* = 0.02198087812122897.
\]

These values are used only to define prespecified interaction-aware contrasts. They are not estimated from the outcome.

Observed primary-support ranges are:

\[
0.1176470588235294 \le T_{\text{tight}} \le 0.4782608695652174,
\]

\[
0 \le V_c \le 0.0493827160493827.
\]

## 4. Exact interpretation of the uncentered coefficients

The raw frozen coding is retained. No centering is applied in the fitted primary model.

### \(\beta_T\)

\[
\beta_T = \left.\frac{\partial E(\Delta E)}{\partial T}\right|_{V=0}.
\]

Thus \(\beta_T\) is the deadline-tightness slope specifically at the **observed low-variability level** \(V_c=0\). It is not the overall H3 estimand.

### \(\beta_V\)

\[
\beta_V = \left.\frac{\partial E(\Delta E)}{\partial V}\right|_{T=0}.
\]

Because \(T_{\text{tight}}=0\) is outside the observed support, \(\beta_V\) is a slope evaluated at an unobserved reference value. It is therefore not used directly as the H4 confirmatory estimand.

### \(\beta_{TV}\)

\[
\beta_{TV}
= \frac{\partial}{\partial V}\left(\frac{\partial E(\Delta E)}{\partial T}\right)
= \frac{\partial}{\partial T}\left(\frac{\partial E(\Delta E)}{\partial V}\right).
\]

It quantifies how the deadline slope changes with variability, equivalently how the variability slope changes with deadline tightness. It is retained as the interaction parameter but is not, by itself, the primary H3 or H4 test.

## 5. Centered alternative considered but not adopted

An algebraically equivalent centered parameterization would be

\[
T_c=T-T_*, \qquad V_c^{(c)}=V-V_*.
\]

Under that reparameterization:

\[
\beta_T^{(c)}=\beta_T+V_*\beta_{TV},
\]

\[
\beta_V^{(c)}=\beta_V+T_*\beta_{TV},
\]

while \(\beta_{TV}\) and all fitted values remain unchanged.

Centering would therefore change only coefficient interpretation, not the scientific estimand or fitted model space. The protocol nevertheless retains the original raw moderator coding and uses explicit linear contrasts, avoiding any change to the frozen formula.

## 6. Exact H3 estimand and test

With `DeltaE = CarbonLGMH - Greedy`, lower DeltaE means lower CarbonLGMH truth carbon relative to Greedy. Define search benefit on the carbon endpoint as \(B=-\Delta E\).

H3 states that benefit increases with deadline tightness. The prespecified H3 estimand is the **average deadline-tightness slope over the observed primary completion support**. Because the interaction is linear, this is exactly the simple slope at the completion-support mean of \(V_c\):

\[
\theta_{H3}
= E_V\left[\frac{\partial E(\Delta E)}{\partial T}\right]
= \beta_T + V_*\beta_{TV}.
\]

Frozen numeric contrast:

\[
\boxed{\theta_{H3}=\beta_T+0.02198087812122897\,\beta_{TV}}.
\]

Directional hypotheses:

\[
H_{0,H3}: \theta_{H3}\ge 0,
\]

\[
H_{A,H3}: \theta_{H3}<0.
\]

A negative slope is the direction consistent with increasing search benefit under the frozen DeltaE sign.

Primary H3 test: one-degree-of-freedom, one-sided Wald normal test of this exact linear contrast from the full prespecified mixed model.

## 7. Exact H4 estimand and test

H4 states that benefit increases with carbon-intensity variability. The prespecified H4 estimand is the **average variability slope over the observed primary completion support**. Under the linear interaction model this is exactly the simple slope at the completion-support mean of \(T_{\text{tight}}\):

\[
\theta_{H4}
= E_T\left[\frac{\partial E(\Delta E)}{\partial V}\right]
= \beta_V + T_*\beta_{TV}.
\]

Frozen numeric contrast:

\[
\boxed{\theta_{H4}=\beta_V+0.2600569796927384\,\beta_{TV}}.
\]

Directional hypotheses:

\[
H_{0,H4}: \theta_{H4}\ge 0,
\]

\[
H_{A,H4}: \theta_{H4}<0.
\]

Primary H4 test: one-degree-of-freedom, one-sided Wald normal test of this exact linear contrast from the same full mixed model.

## 8. Why the primary tests are interaction-aware contrasts

The following are **not** the primary confirmatory tests:

- raw \(\beta_T\) alone, because it answers H3 only at \(V_c=0\);
- raw \(\beta_V\) alone, because it evaluates H4 at the unobserved value \(T_{\text{tight}}=0\);
- a joint test of \((\beta_T,\beta_{TV})\) or \((\beta_V,\beta_{TV})\), because such a test is non-directional and answers whether any component of the corresponding effect block differs from zero, not whether the prespecified average moderator slope is in the hypothesized direction;
- post-hoc simple slopes, regions of significance, or outcome-selected thresholds.

The primary tests are the two prespecified simple-slope/average-marginal linear contrasts in Sections 6 and 7.

## 8A. Inferential frameworks considered before lock

| Candidate framework | Exact target | Null / alternative capability | Assumptions / limitations | Protocol decision |
|---|---|---|---|---|
| Raw coefficient Wald test | `beta_T` or `beta_V` | Directional one-parameter test | `beta_T` is only the deadline slope at `V_c=0`; `beta_V` is the variability slope at unobserved `T_tight=0` | Not used as primary H3/H4 test |
| Joint Wald or LRT block | `(beta_T, beta_TV)` or `(beta_V, beta_TV)` | Tests whether a two-parameter block is zero | Non-directional; does not directly test whether the average moderator slope is negative. A fixed-effect LRT also requires ML fits of nested fixed-effect models | Not used as primary H3/H4 test |
| Prespecified simple-slope / average-marginal contrast with Wald inference | `beta_T + V_* beta_TV` for H3; `beta_V + T_* beta_TV` for H4 | Directly supports the directional alternatives `< 0` | Requires the prespecified linear interaction model and its model-based fixed-effect covariance; uses asymptotic normal inference | **Frozen primary framework** |
| Post-hoc simple slopes / regions of significance | Slopes chosen after inspecting the fitted interaction | Can answer local exploratory questions | Selection depends on observed results and changes the confirmatory question | Prohibited for confirmatory H3/H4 |

The locked framework is therefore a **prespecified interaction-aware slope contrast, tested by a one-degree-of-freedom Wald normal statistic**. The contrast defines the estimand; the Wald statistic defines the inferential mechanism.

## 9. Estimation and fixed-effect inference engine

### Estimation

The primary model will be estimated by restricted maximum likelihood (REML):

```python
result = model.fit(
    reml=True,
    method=["lbfgs", "bfgs", "cg"],
    full_output=True,
    disp=False,
)
```

The optimizer sequence is a numerical convergence rule only; every attempt uses the identical model, data, likelihood target, fixed effects, and random-effects structure. No data-dependent model selection is permitted.

REML is frozen because the primary inferential targets are fixed linear contrasts from one prespecified fixed-effect model, not likelihood-ratio comparisons among models with different fixed-effect structures.

### Covariance estimator

Use the model-based fixed-effect covariance matrix returned by the fitted `MixedLM` likelihood/Hessian. Do not substitute an OLS sandwich covariance, cluster-robust covariance, or another post-hoc covariance estimator for the primary test.

### Test distribution and denominator degrees of freedom

Statsmodels MixedLM does not provide a Satterthwaite or Kenward-Roger denominator-degrees-of-freedom procedure for this crossed variance-component fit. Therefore no denominator df will be invented.

For each prespecified contrast \(L^T\beta\):

\[
SE(L^T\hat\beta)=\sqrt{L^T\widehat{\operatorname{Var}}(\hat\beta)L},
\]

\[
z=\frac{L^T\hat\beta}{SE(L^T\hat\beta)}.
\]

Use the asymptotic standard normal distribution (`use_t=False`). For the directional alternatives \(\theta<0\), the raw one-sided p-value, when inference is later authorized, is

\[
p=\Phi(z).
\]

The generic coefficient-wise two-sided `MixedLMResults.pvalues` output is not the H3/H4 decision statistic.

### Confidence intervals

For both \(\theta_{H3}\) and \(\theta_{H4}\), report an unadjusted two-sided 95% Wald confidence interval:

\[
\hat\theta \pm 1.959963984540054\,SE(\hat\theta).
\]

These intervals quantify effect-estimate precision. Confirmatory multiplicity decisions are based on the Holm-adjusted one-sided tests below; the 95% intervals are not claimed to be simultaneous family-wise intervals.

### Likelihood-ratio tests

Likelihood-ratio tests are not the primary H3/H4 tests. A fixed-effect LRT would require ML rather than REML for comparison of models with different fixed effects, and a block LRT would not directly encode the directional H3/H4 slope hypotheses.

## 10. Multiplicity rule

H3 and H4 form one two-hypothesis confirmatory family. Family-wise type-I error is frozen at \(\alpha=0.05\).

Apply Holm's step-down procedure to the two **one-sided** raw Wald p-values:

1. Order them \(p_{(1)}\le p_{(2)}\).
2. The hypothesis corresponding to \(p_{(1)}\) is rejected only if \(p_{(1)}\le 0.025\).
3. Only if that rejection occurs, the second hypothesis is rejected if \(p_{(2)}\le 0.05\).

Equivalently, report Holm-adjusted p-values. No decision will be based on unadjusted p-values alone.

The interaction coefficient \(\beta_{TV}\) is not added as a third confirmatory hypothesis. It may be reported with its estimate and pointwise confidence interval as part of model interpretation, but it does not expand the H3/H4 multiplicity family.

## 11. Exact convergence and validity gate

The primary inferential results may be interpreted only if all of the following are satisfied:

1. The model object passes the already-completed crossed-random-effects structural validation: one top-level group, 15 global base-block indicator columns on the primary data, and 30 global seed indicator columns.
2. `result.converged` is `True` after the prespecified optimizer sequence.
3. Fixed-effect estimates, fixed-effect standard errors, log-likelihood, residual variance, and both variance-component estimates are finite.
4. The fixed-effect design matrix remains full column rank.
5. The extracted fixed-effect covariance matrix is finite and yields strictly positive finite variances for both frozen H3/H4 contrasts.
6. No fatal Hessian/information-matrix failure prevents valid fixed-effect covariance estimation.
7. No source, row, moderator, factor coding, or random-effect structure is changed to obtain convergence.

If any item 1–6 fails, the primary inferential gate is **FAIL** and H3/H4 confirmatory conclusions are withheld pending a separately documented numerical/statistical audit. The model is not silently simplified.

### Boundary/singularity handling

For each variance component compute the descriptive ratio

\[
r_j=\hat\tau_j^2/\hat\sigma^2.
\]

A component is flagged as numerically near-boundary if `r_j < 1e-6` or if statsmodels issues a boundary/singularity warning. Such a flag is reported explicitly. It does not authorize dropping that random effect from the primary model and does not by itself delete observations. If the model otherwise passes the validity gate, the primary specification remains the frozen crossed model and the boundary flag is carried into interpretation and sensitivity reporting.

## 12. Post-fit diagnostics, frozen before fitting

### Diagnostics that block primary inference if failed

- optimizer non-convergence under the frozen optimizer sequence;
- non-finite fixed effects, standard errors, variance estimates, likelihood, or contrast variances;
- unusable/non-finite fixed-effect covariance matrix;
- loss of fixed-effect identifiability/full rank;
- incorrect crossed-random-effects design;
- corrupted row counts, support, factor coding, or moderator values.

### Diagnostics that do not authorize deletion or model replacement

The following are mandatory diagnostic reports but do not, by themselves, justify deleting observations or changing the primary model:

- residual-versus-fitted plots;
- residuals versus `T_tight` and `V_c`;
- residual spread stratified by workflow, region, deadline regime, and variability regime to assess heteroskedasticity;
- Q-Q plot of standardized conditional residuals;
- Q-Q/display of base-block and seed BLUPs, interpreted cautiously because there are only 15 base-block levels and 30 seed levels;
- remaining seed-pattern diagnostics using mean conditional residual by seed;
- scenario-cell influence diagnostics using leave-one-cell-out refits, recording the change in \(\theta_{H3}\) and \(\theta_{H4}\) relative to the primary full-data standard errors;
- variance-component boundary/singularity flags.

Influence diagnostics are descriptive. No cell is removed because it is influential. Any material instability is reported and compared against the already-frozen sensitivity analyses.

## 13. Sensitivity-analysis hierarchy

The order is frozen and must not be changed after viewing results.

### Primary — 3,990-pair crossed-random-effects model

Data: all 3,990 jointly completed seed-level pairs.  
Random effects: global base-scenario-block intercept plus global crossed seed intercept.  
Purpose: primary conditional moderator inference on the observed paired-completion support.

### Sensitivity 1 — 133-cell seed-aggregated analysis

Data: one mean `DeltaE` per each of the 133 completed scenario cells.  
Random effects: base-scenario-block random intercept only; seed is absent because it has been averaged within cell.  
Purpose: assess dependence of the moderator conclusions on seed-level pseudo-replication/within-cell weighting versus cell-level aggregation.

### Sensitivity 2 — Common-support A

Data: 3,960 seed-level rows after removing the entire `mixed × region0 × var_high` stratum, including its successful low-deadline cell.  
Random effects: same globally crossed base-block and seed structure as primary.  
Purpose: assess sensitivity to the localized asymmetric support hole created by the two structurally non-completing high-variability cells.

### Sensitivity 3 — Common-support B

Data: 3,780 seed-level rows after removing the entire `mixed × region0` base scenario block.  
Random effects: same crossed seed structure and remaining global base-block variance component.  
Purpose: assess sensitivity to any leverage from the entire base block containing the structural Greedy non-completions.

### Contrast invariance across sensitivities

All four analyses use the same frozen contrast reference constants from the primary support:

- `T_ref = 0.2600569796927384`
- `V_ref = 0.02198087812122897`

The sensitivity analyses therefore evaluate the same H3/H4 slope contrasts rather than changing the estimand by re-centering each subset.

Sensitivity analyses are not promoted to primary based on their results and do not alter the Holm family for the two primary H3/H4 tests.

## 14. Completion endpoint

The 4,050-row completion dataset is reported separately from the continuous DeltaE model. Greedy completion is defined as:

\[
G_{complete}=1 \text{ if the frozen Greedy baseline returns a complete validated schedule, otherwise }0.
\]

The 60 structural non-completions remain `G_complete=0` and `paired_complete=0`. Completion is summarized over the full 135-cell design, with cell-level completion emphasized because Greedy is deterministic for a fixed scenario. No fabricated schedule-level outcome is assigned to a non-completion.

No additional completion-regression hypothesis test is added to the H3/H4 confirmatory family at this gate.

## 15. Locked specification summary

**A. Exact primary model formula**  
`DeltaE ~ T_tight * V_c + C(workflow_family) + C(carbon_region)`

**B. Exact random-effect structure**  
One global top-level group; variance components `0 + C(base_scenario_block_id)` and `0 + C(seed)`; covariance \(\tau_B^2I(B_i=B_j)+\tau_S^2I(S_i=S_j)+\sigma^2I(i=j)\).

**C. Exact H3 test**  
One-sided Wald normal test of \(\theta_{H3}=\beta_T+0.02198087812122897\beta_{TV}\), with \(H_0:\theta_{H3}\ge0\) versus \(H_A:\theta_{H3}<0\).

**D. Exact H4 test**  
One-sided Wald normal test of \(\theta_{H4}=\beta_V+0.2600569796927384\beta_{TV}\), with \(H_0:\theta_{H4}\ge0\) versus \(H_A:\theta_{H4}<0\).

**E. Exact interaction interpretation**  
\(\beta_{TV}\) is the change in the deadline slope per unit increase in \(V_c\), equivalently the change in the variability slope per unit increase in \(T_{tight}\). It is not itself the primary H3/H4 decision statistic.

**F. Exact confidence interval**  
Pointwise two-sided 95% model-based Wald interval for each frozen contrast using the standard-normal critical value 1.959963984540054.

**G. Exact multiplicity rule**  
Holm step-down FWER control at 0.05 across the two one-sided H3/H4 primary contrast tests.

**H. Exact convergence/validity rule**  
REML fit with optimizer sequence `lbfgs`, `bfgs`, `cg`; require convergence, finite and identifiable fixed-effect/variance estimates, usable fixed-effect covariance, and positive finite contrast variances. Failure of the gate withholds confirmatory inference; no silent model simplification is allowed. Boundary variance components are flagged but do not authorize deleting a frozen random effect.

**I. Exact sensitivity order**  
1. Primary 3,990-pair crossed model.  
2. 133-cell seed-aggregated sensitivity.  
3. Common-support A, 3,960 rows.  
4. Common-support B, 3,780 rows.

**J. Exact Methods/Statistics paragraph**  

> M4D moderator inference was pre-specified on the 3,990 scenario-seed executions for which both frozen schedulers returned validated schedule-level outcomes; the 60 audited Greedy non-completions remained undefined for paired carbon contrasts and were retained separately in the full 4,050-execution completion dataset. The primary outcome was \(\Delta E=\) CarbonLGMH truth carbon minus Greedy-CA-ST truth carbon. A linear mixed-effects model specified \(\Delta E\) as a function of deadline tightness, carbon-intensity variability, their interaction, workflow family, and carbon region, with globally crossed random intercepts for base scenario block and seed represented in statsmodels as variance components under one constant top-level group. The confirmatory H3 and H4 estimands were prespecified interaction-aware average moderator slopes on the observed paired-completion support: \(\theta_{H3}=\beta_T+V_*\beta_{TV}\) and \(\theta_{H4}=\beta_V+T_*\beta_{TV}\), where \(V_*=0.02198087812122897\) and \(T_*=0.2600569796927384\). Because lower \(\Delta E\) denotes lower CarbonLGMH truth carbon relative to Greedy, the directional alternatives were \(\theta_{H3}<0\) and \(\theta_{H4}<0\). The model was specified for REML estimation, and the two hypotheses were assigned one-sided model-based Wald normal tests with Holm family-wise error control at 0.05; pointwise two-sided 95% Wald confidence intervals were prespecified for both slope contrasts. Model convergence, fixed-effect identifiability, finite covariance estimation, variance-component boundary behavior, residual structure, seed dependence, heteroskedasticity, and scenario-cell influence were prespecified diagnostics. Sensitivity analyses were ordered a priori as a 133-cell seed-aggregated analysis, common-support exclusion of the mixed/region-0/high-variability stratum, and exclusion of the complete mixed/region-0 base block, with the same H3/H4 contrasts retained throughout.

## 16. Gate status

This document freezes the inferential specification **before any model fit or effect estimate is inspected**.

- Dataset gate: PASS (previously frozen)
- Sign-convention gate: PASS (previously frozen)
- Crossed-random-effects implementation gate: PASS for the corrected one-global-group variance-component representation
- Final inferential-specification gate: PASS at protocol level
- Model fit: NOT PERFORMED
- P-values: NOT CALCULATED
- H3/H4 conclusions: NOT MADE
