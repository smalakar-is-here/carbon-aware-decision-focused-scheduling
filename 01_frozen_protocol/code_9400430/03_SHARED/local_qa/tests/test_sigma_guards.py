import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pytest,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"sigma_f"))
from sigma_f_calibration import calibrate,canon_hash
RULE=json.loads((ROOT/"sigma_f/FINAL_SIGMA_F_RULE_PREBINDING.json").read_text())
def base(tmp_path):
    ck=tmp_path/"c.pt";ck.write_bytes(b"checkpoint")
    team={"source_identity":{"final_data_gate_status":"PASS"},
      "chronology":{"strictly_chronological_nonoverlap_verified":True,
        "model_selection_validation":{"start_utc":"2023-01-01T00:00:00Z","end_utc":"2023-01-31T23:00:00Z"},
        "sigma_calibration":{"start_utc":"2023-02-01T00:00:00Z","end_utc":"2023-02-28T23:00:00Z"},
        "test":{"start_utc":"2023-03-01T00:00:00Z","end_utc":"2023-03-31T23:00:00Z"}},
      "c_max":{"numeric_value":1000.0,"fixed_before_test_evaluation":True,"definition":"engineering fixture"},
      "calibration_split_sha256":"a"*64}
    prov={"c_max_binding_sha256":canon_hash(team["c_max"]),"calibration_split_sha256":"a"*64,
          "reference_checkpoint_sha256":hashlib.sha256(b"checkpoint").hexdigest(),
          "uses_test":False,"uses_H1":False,"uses_H5":False}
    npz=tmp_path/"x.npz";np.savez(npz,truth_c=np.array([[200.,300.],[400.,500.]]),g_theta=np.zeros((2,2)),
         timestamps_utc=np.array(["2023-02-01T00:00:00Z","2023-02-02T00:00:00Z"]))
    return team,prov,npz,ck
def expect_fail(team,prov,npz,ck):
    with pytest.raises(RuntimeError):calibrate(RULE,team,prov,npz,ck)
def test_valid_fixture_machinery_only(tmp_path):
    t,p,n,c=base(tmp_path);o=calibrate(RULE,t,p,n,c);assert o["status"]=="PASS_VALIDATION_ONLY_CALIBRATION" and o["sigma_f"]>0
def test_wrong_split_hash(tmp_path):
    t,p,n,c=base(tmp_path);p["calibration_split_sha256"]="b"*64;expect_fail(t,p,n,c)
def test_forbidden_test_h1_h5(tmp_path):
    for k in ("uses_test","uses_H1","uses_H5"):
        t,p,n,c=base(tmp_path);p[k]=True;expect_fail(t,p,n,c)
def test_boundaries(tmp_path):
    for val in (0.0,1000.0):
        t,p,n,c=base(tmp_path);np.savez(n,truth_c=np.array([[val]]),g_theta=np.array([[0.]]),timestamps_utc=np.array(["2023-02-01T00:00:00Z"]));expect_fail(t,p,n,c)
def test_nonfinite_and_empty(tmp_path):
    t,p,n,c=base(tmp_path);np.savez(n,truth_c=np.array([[200.]]),g_theta=np.array([[np.nan]]),timestamps_utc=np.array(["2023-02-01T00:00:00Z"]));expect_fail(t,p,n,c)
    t,p,n,c=base(tmp_path);np.savez(n,truth_c=np.empty((0,1)),g_theta=np.empty((0,1)),timestamps_utc=np.array([],dtype="U"));expect_fail(t,p,n,c)
def test_sigma_zero(tmp_path):
    t,p,n,c=base(tmp_path);truth=np.array([[200.]])
    g=np.log(truth/(1000-truth));np.savez(n,truth_c=truth,g_theta=g,timestamps_utc=np.array(["2023-02-01T00:00:00Z"]));expect_fail(t,p,n,c)
def test_wrong_checkpoint_and_cmax_hash(tmp_path):
    t,p,n,c=base(tmp_path);p["reference_checkpoint_sha256"]="0"*64;expect_fail(t,p,n,c)
    t,p,n,c=base(tmp_path);p["c_max_binding_sha256"]="0"*64;expect_fail(t,p,n,c)
def test_chronology_overlap_and_outside_timestamp(tmp_path):
    t,p,n,c=base(tmp_path);t["chronology"]["sigma_calibration"]["start_utc"]="2023-01-15T00:00:00Z";expect_fail(t,p,n,c)
    t,p,n,c=base(tmp_path);np.savez(n,truth_c=np.array([[200.]]),g_theta=np.array([[0.]]),timestamps_utc=np.array(["2023-03-05T00:00:00Z"]));expect_fail(t,p,n,c)
