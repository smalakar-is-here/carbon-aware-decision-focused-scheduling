#!/usr/bin/env python3
"""Candidate pre-inference M4D analysis engine.

IMPORTANT: this file does not fit a statistical model when run in its default
mode.  It validates the frozen derived datasets, creates the four pre-specified
analysis subsets in memory, and records the future mixed-model specification.
No p-values or hypothesis decisions are produced.

Frozen primary contrast:
    DeltaE = CarbonLGMH_truth_carbon - Greedy_truth_carbon
"""
from __future__ import annotations
import argparse, csv, math
from collections import Counter, defaultdict
from pathlib import Path

FAILED_CELLS = {
    "mixed__region_0__deadline_medium__var_high",
    "mixed__region_0__deadline_high__var_high",
}
SEEDS = set(range(42,72))
MODEL_FORMULA = "DeltaE ~ T_tight * V_c + C(workflow_family) + C(carbon_region)"
RANDOM_EFFECTS_PLAN = {
    "group": "base_scenario_block_id",
    "group_effect": "random intercept",
    "crossed_seed_effect": "random intercept for seed if supported by the chosen mixed-model implementation",
    "statistical_unit": "scenario_id (workflow x region x deadline x variability)",
    "repeated_unit": "seed within scenario_id",
}


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate(primary, completion):
    assert len(primary) == 3990
    assert len(completion) == 4050
    assert len({(r["scenario_id"], r["seed"]) for r in primary}) == 3990
    assert len({(r["scenario_id"], r["seed"]) for r in completion}) == 4050
    assert all(int(r["paired_complete"]) == 1 for r in primary)
    assert not any(r["scenario_id"] in FAILED_CELLS for r in primary)
    for r in primary:
        expected=float(r["CarbonLGMH_truth_carbon"])-float(r["Greedy_truth_carbon"])
        assert math.isclose(float(r["DeltaE"]), expected, rel_tol=0.0, abs_tol=1e-12)
    by_cell=defaultdict(list)
    for r in completion:
        by_cell[r["scenario_id"]].append(r)
    assert len(by_cell) == 135
    assert all({int(x["seed"]) for x in rows} == SEEDS for rows in by_cell.values())
    zero={sid for sid,rows in by_cell.items() if sum(int(x["paired_complete"]) for x in rows)==0}
    full={sid for sid,rows in by_cell.items() if sum(int(x["paired_complete"]) for x in rows)==30}
    assert zero == FAILED_CELLS and len(full)==133
    for r in completion:
        failed=r["scenario_id"] in FAILED_CELLS
        if failed:
            assert int(r["G_complete"])==0 and int(r["paired_complete"])==0
            assert r["failure_reason"]=="GREEDY_NO_FEASIBLE_PLACEMENT_TASK_7"
        else:
            assert int(r["G_complete"])==1 and int(r["paired_complete"])==1
    return True


def pre_specified_subsets(primary):
    """Return row sets only.  This function does NOT fit models."""
    primary_rows=list(primary)
    by_cell=defaultdict(list)
    for r in primary_rows:
        by_cell[r["scenario_id"]].append(r)
    cell_level=[]
    for sid,rows in sorted(by_cell.items()):
        if len(rows)!=30:
            raise RuntimeError(f"{sid}: expected 30 completed seeds")
        first=rows[0]
        cell_level.append({
            "scenario_id":sid,
            "base_scenario_block_id":first["base_scenario_block_id"],
            "workflow_family":first["workflow_family"],
            "carbon_region":first["carbon_region"],
            "deadline_regime":first["deadline_regime"],
            "T_tight":float(first["T_tight"]),
            "variability_regime":first["variability_regime"],
            "V_c":float(first["V_c"]),
            "mean_CI":float(first["mean_CI"]),
            "DeltaE_mean":sum(float(r["DeltaE"]) for r in rows)/30.0,
            "n_seeds":30,
        })
    common_A=[r for r in primary_rows if not (
        r["workflow_family"]=="mixed" and int(r["carbon_region"])==0 and r["variability_regime"]=="high"
    )]
    common_B=[r for r in primary_rows if not (
        r["workflow_family"]=="mixed" and int(r["carbon_region"])==0
    )]
    return {
        "primary_3990": primary_rows,
        "cell_aggregated_133": cell_level,
        "common_support_A": common_A,
        "common_support_B": common_B,
    }



def build_seed_level_mixed_model(rows):
    """Build, but DO NOT fit, the frozen seed-level mixed-model object.

    A later inference stage may explicitly call ``model.fit(...)`` after a separate
    authorization.  This function is never called by ``main`` in the pre-inference
    stage.
    """
    import pandas as pd
    import statsmodels.formula.api as smf
    df=pd.DataFrame(list(rows)).copy()
    df["DeltaE"]=df["DeltaE"].astype(float)
    df["T_tight"]=df["T_tight"].astype(float)
    df["V_c"]=df["V_c"].astype(float)
    df["workflow_family"]=pd.Categorical(df["workflow_family"])
    df["carbon_region"]=pd.Categorical(df["carbon_region"])
    df["base_scenario_block_id"]=pd.Categorical(df["base_scenario_block_id"])
    df["seed"]=pd.Categorical(df["seed"])
    model=smf.mixedlm(
        MODEL_FORMULA,
        data=df,
        groups=df["base_scenario_block_id"],
        re_formula="1",
        vc_formula={"seed": "0 + C(seed)"},
    )
    return model


def build_cell_level_sensitivity_model(cell_rows):
    """Build, but DO NOT fit, the 133-cell aggregated sensitivity model.

    Seed has already been aggregated within each completed scenario cell, so the
    crossed seed component is absent in this sensitivity only.
    """
    import pandas as pd
    import statsmodels.formula.api as smf
    df=pd.DataFrame(list(cell_rows)).copy().rename(columns={"DeltaE_mean":"DeltaE"})
    df["workflow_family"]=pd.Categorical(df["workflow_family"])
    df["carbon_region"]=pd.Categorical(df["carbon_region"])
    df["base_scenario_block_id"]=pd.Categorical(df["base_scenario_block_id"])
    return smf.mixedlm(
        MODEL_FORMULA, data=df, groups=df["base_scenario_block_id"], re_formula="1"
    )


def completion_report(completion):
    """Descriptive completion accounting only; no completion inference."""
    total=len(completion)
    g=sum(int(r["G_complete"]) for r in completion)
    by_cell=defaultdict(list)
    for r in completion: by_cell[r["scenario_id"]].append(r)
    return {
        "planned": total,
        "greedy_completed": g,
        "greedy_noncompleted": total-g,
        "scenario_cells": len(by_cell),
        "fully_completed_cells": sum(sum(int(x["G_complete"]) for x in rs)==30 for rs in by_cell.values()),
        "zero_completion_cells": sorted(sid for sid,rs in by_cell.items() if sum(int(x["G_complete"]) for x in rs)==0),
    }

def future_mixed_model_specification():
    """Metadata only: no model object is created and no fit is performed."""
    return {
        "formula": MODEL_FORMULA,
        "fixed_effect_coding": {
            "workflow_family": "categorical",
            "carbon_region": "categorical",
            "T_tight": "continuous frozen moderator",
            "V_c": "continuous frozen moderator",
            "interaction": "T_tight:V_c",
        },
        "random_effects": RANDOM_EFFECTS_PLAN,
        "primary_estimand": "conditional on paired_complete=1",
        "fit_performed": False,
        "p_values_computed": False,
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--completion", required=True)
    args=ap.parse_args()
    primary=read_rows(args.primary); completion=read_rows(args.completion)
    validate(primary, completion)
    subsets=pre_specified_subsets(primary)
    spec=future_mixed_model_specification()
    creport=completion_report(completion)
    print("validation=PASS")
    for k,v in subsets.items(): print(f"{k}_rows={len(v)}")
    print(f"completion_planned={creport['planned']}")
    print(f"completion_noncompleted={creport['greedy_noncompleted']}")
    print(f"formula={spec['formula']}")
    print("model_fit_performed=false")
    print("p_values_computed=false")

if __name__ == "__main__":
    main()
