#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,hashlib,math
from pathlib import Path
from datetime import datetime,timezone
import numpy as np

def sha_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def canon_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def fail(msg): raise RuntimeError("SIGMA_F_FAIL_CLOSED: "+msg)
def dt(s):
    if s is None: fail("missing chronology boundary")
    return datetime.fromisoformat(str(s).replace("Z","+00:00")).astimezone(timezone.utc)
def interval(x):
    return dt(x["start_utc"]),dt(x["end_utc"])

def calibrate(rule,team,prov,npz_path,checkpoint_path):
    if team.get("source_identity",{}).get("final_data_gate_status")!="PASS": fail("Team-1 data gate not PASS")
    chron=team.get("chronology",{})
    if not chron.get("strictly_chronological_nonoverlap_verified"): fail("chronology/non-overlap not verified")
    v0,v1=interval(chron["model_selection_validation"])
    c0,c1=interval(chron["sigma_calibration"])
    t0,t1=interval(chron["test"])
    if not (v1 < c0 and c1 < t0): fail("validation/calibration/test chronology overlaps or is not strictly ordered")
    cmax=team.get("c_max",{}).get("numeric_value")
    if not isinstance(cmax,(int,float)) or not math.isfinite(cmax) or cmax<=0: fail("c_max invalid/unfrozen")
    if not team.get("c_max",{}).get("fixed_before_test_evaluation"): fail("c_max not fixed before test")
    if prov.get("c_max_binding_sha256") != canon_hash(team["c_max"]): fail("wrong c_max binding hash")
    if prov.get("calibration_split_sha256") != team.get("calibration_split_sha256"): fail("wrong calibration split hash")
    cpsha=sha_file(checkpoint_path)
    if prov.get("reference_checkpoint_sha256")!=cpsha: fail("wrong checkpoint hash")
    if prov.get("uses_test") or prov.get("uses_H1") or prov.get("uses_H5"): fail("forbidden test/H1/H5 access")
    d=np.load(npz_path,allow_pickle=False)
    if set(d.files)!={"truth_c","g_theta","timestamps_utc"}: fail("NPZ keys must be truth_c,g_theta,timestamps_utc")
    c=np.asarray(d["truth_c"],float);g=np.asarray(d["g_theta"],float);ts=np.asarray(d["timestamps_utc"])
    if c.shape!=g.shape or c.size==0: fail("empty or shape mismatch")
    if ts.size != c.shape[0]: fail("timestamp row count mismatch")
    if not np.all(np.isfinite(c)) or not np.all(np.isfinite(g)): fail("nonfinite values")
    if np.any(c<=0): fail("c<=0")
    if np.any(c>=cmax): fail("c>=c_max")
    for raw in ts:
        x=dt(str(raw))
        if x<c0 or x>c1: fail("calibration input contains timestamp outside dedicated calibration split")
    e=np.log(c/(cmax-c))-g
    if not np.all(np.isfinite(e)): fail("nonfinite residual")
    sigma=float(np.sqrt(np.mean(e*e)))
    if not math.isfinite(sigma) or sigma<=0: fail("sigma_f<=0 or nonfinite")
    return {"status":"PASS_VALIDATION_ONLY_CALIBRATION","sigma_f":sigma,"residual_count":int(e.size),
            "c_max_binding_sha256":canon_hash(team["c_max"]),"calibration_split_sha256":team["calibration_split_sha256"],
            "reference_checkpoint_sha256":cpsha,"calibration_input_sha256":sha_file(npz_path),
            "test_access":False,"H1_access":False,"H5_access":False}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rule",required=True);ap.add_argument("--team1-binding",required=True)
    ap.add_argument("--calibration-provenance",required=True);ap.add_argument("--calibration-input-npz",required=True)
    ap.add_argument("--reference-checkpoint",required=True);ap.add_argument("--output",required=True)
    ap.add_argument("--execute-after-freeze",action="store_true")
    a=ap.parse_args()
    if not a.execute_after_freeze: fail("numeric calibration disabled until freeze")
    rule=json.loads(Path(a.rule).read_text());team=json.loads(Path(a.team1_binding).read_text());prov=json.loads(Path(a.calibration_provenance).read_text())
    out=calibrate(rule,team,prov,a.calibration_input_npz,a.reference_checkpoint)
    Path(a.output).write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(json.dumps(out,indent=2,sort_keys=True))
if __name__=="__main__":main()
