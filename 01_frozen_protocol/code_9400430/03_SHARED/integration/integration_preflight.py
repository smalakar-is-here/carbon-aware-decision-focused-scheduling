#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
METHODS=["RQ1_PARETO_DFL_HV","RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO","RMSE_PTO_IDENTICAL_DOWNSTREAM","RQ2_PREFERENCE_AWARE_PARETO_DFL","RQ2_PARETO_DFL_FIXED_RHO"]
def sh(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--team1-binding");ap.add_argument("--rq1-budget");ap.add_argument("--rq2-budget")
    ap.add_argument("--sigma-result");ap.add_argument("--oracle-receipt");ap.add_argument("--backend-dir")
    ap.add_argument("--final-config");ap.add_argument("--output",required=True)
    a=ap.parse_args();b=[];e={}
    if not a.team1_binding or not Path(a.team1_binding).is_file(): b.append("missing_team1_binding")
    else:
        t=json.loads(Path(a.team1_binding).read_text());src=t.get("source_identity",{})
        if src.get("filename")!="co2map_2020-2024-07.zip" or src.get("doi")!="10.5281/zenodo.13987372" or str(src.get("provider_md5","")).lower()!="037e347dc7b7439d14e577f548d73c1f":b.append("wrong_CO2Map_source_identity")
        if src.get("engineering_fixture") is True:b.append("synthetic_fixture_cannot_authorize")
        if src.get("final_data_gate_status")!="PASS":b.append("team1_gate_not_PASS")
        if not t.get("H_compatibility",{}).get("compatible"):b.append("H_not_bound")
        if not t.get("chronology",{}).get("strictly_chronological_nonoverlap_verified"):b.append("chronology_not_verified")
        for k in ["region_index_order","feature_order","slot_duration_hours","N_train","c_max","calibration_split_sha256","derived_dataset_sha256","preprocessing","reconstruction_status","provenance_manifest_sha256"]:
            if t.get(k) in (None,""):b.append("missing_"+k)
        e["team1_binding_sha256"]=sh(a.team1_binding)
    for rq,p in [("RQ1",a.rq1_budget),("RQ2",a.rq2_budget)]:
        if not p or not Path(p).is_file():b.append("missing_"+rq+"_budget_receipt")
        else:
            x=json.loads(Path(p).read_text())
            if x.get("status")!="OWNER_APPROVED_FOR_FREEZE":b.append(rq+"_budget_not_owner_approved")
            e[rq.lower()+"_budget_sha256"]=sh(p)
    if not a.sigma_result or not Path(a.sigma_result).is_file():b.append("missing_sigma_result")
    else:
        x=json.loads(Path(a.sigma_result).read_text())
        if x.get("status")!="PASS_VALIDATION_ONLY_CALIBRATION" or not isinstance(x.get("sigma_f"),(int,float)) or x["sigma_f"]<=0:b.append("sigma_not_PASS")
        e["sigma_sha256"]=sh(a.sigma_result)
    if not a.oracle_receipt or not Path(a.oracle_receipt).is_file():b.append("missing_oracle_receipt")
    else:
        x=json.loads(Path(a.oracle_receipt).read_text())
        if x.get("status")!="PASS":b.append("oracle_not_PASS")
        e["oracle_sha256"]=sh(a.oracle_receipt)
    if not a.backend_dir or not Path(a.backend_dir).is_dir():b.append("missing_backend_receipts")
    else:
        d=Path(a.backend_dir)
        for m in METHODS:
            p=d/(m+"_BACKEND_FINALIZATION_RECEIPT.json")
            if not p.is_file():b.append("missing_backend:"+m);continue
            x=json.loads(p.read_text())
            if x.get("status")!="PASS_FINAL_BACKEND" or x.get("method_id")!=m:b.append("backend_not_final:"+m)
    if not a.final_config or not Path(a.final_config).is_file():b.append("missing_final_config")
    else:
        x=json.loads(Path(a.final_config).read_text())
        if x.get("status")!="FROZEN":b.append("final_config_not_FROZEN")
        e["final_config_sha256"]=sh(a.final_config)
    ok=not b
    out={"status":"AUTHORIZED" if ok else "BLOCKED","authorized":ok,"campaign_authorized":ok,
         "blockers":b,"evidence_hashes":e,"scientific_outcomes_read":False,"H1_H5_read":False,
         "first_scientific_run_if_authorized":"RQ1_PARETO_DFL_HV__chain__region0__seed42"}
    Path(a.output).write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(json.dumps(out,indent=2,sort_keys=True))
if __name__=="__main__":main()
