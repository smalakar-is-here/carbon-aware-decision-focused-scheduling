from __future__ import annotations
import json, hashlib
from pathlib import Path
import numpy as np

METHOD_IDS = (
    "RQ1_PARETO_DFL_HV",
    "RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO",
    "RMSE_PTO_IDENTICAL_DOWNSTREAM",
    "RQ2_PREFERENCE_AWARE_PARETO_DFL",
    "RQ2_PARETO_DFL_FIXED_RHO",
)
FIXED_RHO=[0.25,0.25,0.25,0.25]

def validate_identity(cfg):
    mid=cfg["method_id"]
    if mid not in METHOD_IDS: raise ValueError("unknown method")
    if mid=="RQ1_PARETO_DFL_HV":
        assert cfg["f27"]=={"w_HV":1.0,"w_P":0.0} and cfg["pareto_archive"] is True
    elif mid=="RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO":
        assert cfg["rho_fixed"]==FIXED_RHO and cfg["pareto_archive"] is False
    elif mid=="RMSE_PTO_IDENTICAL_DOWNSTREAM":
        assert cfg["training_kind"]=="PREDICTION_ONLY_RMSE" and cfg["f28"] is None
    elif mid=="RQ2_PREFERENCE_AWARE_PARETO_DFL":
        assert cfg["online_preference"]=="Dirichlet(1,1,1,1)" and cfg["f27"]=={"w_HV":0.5,"w_P":0.5}
    elif mid=="RQ2_PARETO_DFL_FIXED_RHO":
        assert cfg["rho_fixed"]==FIXED_RHO and cfg["pareto_archive"] is True and cfg["f27"]=={"w_HV":0.5,"w_P":0.5}
    if mid!="RMSE_PTO_IDENTICAL_DOWNSTREAM":
        assert cfg["f28"]=={"alpha":0.5,"beta":0.5}
    if cfg.get("campaign_authorized") is not False:
        raise ValueError("prebinding method config must not authorize campaign")
    return True

CHECKPOINT_CRITERIA = {
 "RQ1_PARETO_DFL_HV":"validation_dfl_objective_pareto_hv",
 "RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO":"validation_dfl_objective_single_fixed_rho",
 "RMSE_PTO_IDENTICAL_DOWNSTREAM":"validation_normalized_rmse",
 "RQ2_PREFERENCE_AWARE_PARETO_DFL":"validation_f28_preference_aware_dfl_objective",
 "RQ2_PARETO_DFL_FIXED_RHO":"validation_f28_fixed_rho_dfl_objective",
}
def select_checkpoint(method_id, records):
    crit=CHECKPOINT_CRITERIA[method_id]
    good=[]
    for r in records:
        if r.get("criterion")!=crit: raise ValueError("criterion mismatch")
        if r.get("scope")!="model_selection_validation": raise ValueError("wrong split")
        if r.get("uses_test") or r.get("uses_H1") or r.get("uses_H5"): raise ValueError("leakage")
        v=float(r["value"])
        if not np.isfinite(v): raise ValueError("nonfinite criterion")
        good.append((v,int(r["epoch"]),r))
    if not good: raise ValueError("no checkpoint records")
    good.sort(key=lambda x:(x[0],x[1]))
    return good[0][2]

def run_id(method_id,workflow,region_index,seed):
    if method_id not in METHOD_IDS: raise ValueError("wrong method")
    if seed not in range(42,72): raise ValueError("wrong seed")
    return f"{method_id}__{workflow}__region{region_index}__seed{seed}"

def select_fixed_rho_decision(truth_front, rho=FIXED_RHO):
    if not truth_front: raise ValueError("empty truth front")
    r=np.asarray(rho,float)
    if r.shape!=(4,) or np.any(r<0) or not np.isclose(r.sum(),1): raise ValueError("bad rho")
    scored=[]
    for e in truth_front:
        x=np.asarray(e["truth_normalized"],float)
        scored.append((float(x@r), int(e.get("archive_index",0)), e))
    scored.sort(key=lambda x:(x[0],x[1]))
    return scored[0][2]
