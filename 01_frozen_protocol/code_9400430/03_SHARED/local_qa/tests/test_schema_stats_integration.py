import json,subprocess,sys
from pathlib import Path
import jsonschema
ROOT=Path(__file__).resolve().parents[2]
def test_output_schema_valid_failure_and_invalid_hash():
    s=json.loads((ROOT/"statistics/FINAL_RQ1_RQ2_OUTPUT_SCHEMA.json").read_text())
    good={"run_id":"fixture","status":"BLOCKED","code":"ENGINEERING_FIXTURE","message":"not scientific"}
    jsonschema.Draft202012Validator(s).validate(good)
    bad={"run_id":"fixture","status":"NOPE","code":"X","message":"x"}
    import pytest
    with pytest.raises(jsonschema.ValidationError):jsonschema.Draft202012Validator(s).validate(bad)
def test_statistics_firewall_unauthorized(tmp_path):
    r=tmp_path/"r.json";r.write_text(json.dumps({"authorized":False}))
    c=tmp_path/"runs.csv";c.write_text("run_id,method_id,workflow_family,heldout_region_index,seed,completion_status,h1_expected_regret,h5_worst_case_regret\\n")
    o=tmp_path/"out.json"
    p=subprocess.run([sys.executable,str(ROOT/"statistics/rq1_rq2_statistics.py"),"--runs-csv",str(c),"--authorization-receipt",str(r),"--output",str(o)],capture_output=True,text=True)
    assert p.returncode!=0 and not o.exists()
def test_integration_missing_inputs_fail_closed(tmp_path):
    o=tmp_path/"receipt.json"
    p=subprocess.run([sys.executable,str(ROOT/"integration/integration_preflight.py"),"--output",str(o)],capture_output=True,text=True)
    assert p.returncode==0
    x=json.loads(o.read_text());assert x["authorized"] is False and x["status"]=="BLOCKED"
