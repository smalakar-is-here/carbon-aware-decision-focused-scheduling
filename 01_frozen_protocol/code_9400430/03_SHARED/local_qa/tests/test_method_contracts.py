import json
from pathlib import Path
import pytest
from backend_contracts import validate_identity,select_checkpoint,run_id,select_fixed_rho_decision
ROOT=Path(__file__).resolve().parents[2]
CF=ROOT/"campaign/method_configs"
def test_all_identities():
    fs=list(CF.glob("*.json"));assert len(fs)==5
    for p in fs: assert validate_identity(json.loads(p.read_text()))
def test_wrong_method_and_seed():
    with pytest.raises(ValueError):run_id("WRONG","chain",0,42)
    with pytest.raises(ValueError):run_id("RQ1_PARETO_DFL_HV","chain",0,41)
def test_checkpoint_earliest_tie_and_firewall():
    rec=[{"epoch":1,"criterion":"validation_normalized_rmse","scope":"model_selection_validation","value":.2},
         {"epoch":2,"criterion":"validation_normalized_rmse","scope":"model_selection_validation","value":.1},
         {"epoch":3,"criterion":"validation_normalized_rmse","scope":"model_selection_validation","value":.1}]
    assert select_checkpoint("RMSE_PTO_IDENTICAL_DOWNSTREAM",rec)["epoch"]==2
    bad=[dict(rec[0],uses_test=True)]
    with pytest.raises(ValueError):select_checkpoint("RMSE_PTO_IDENTICAL_DOWNSTREAM",bad)
def test_fixed_rho_selection_is_singleton():
    front=[{"archive_index":1,"truth_normalized":[.2,.2,.2,.2]},{"archive_index":2,"truth_normalized":[.1,.3,.3,.3]}]
    x=select_fixed_rho_decision(front)
    assert x["archive_index"] in {1,2}
