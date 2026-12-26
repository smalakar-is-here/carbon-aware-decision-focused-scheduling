import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
def test_local_oracle_evidence_pass():
    d=ROOT/"01_TEAM1/LOCAL_ORACLE_PASS_EVIDENCE"
    s=json.loads((d/"ORACLE_VALIDATION_STATUS.json").read_text())
    tiny=json.loads((d/"ORACLE_TINY_EQUIVALENCE.json").read_text())
    sc=json.loads((d/"ORACLE_SCALABILITY_VALIDATION.json").read_text())
    assert s["status"]=="PASS" and tiny["all_pass"] and sc["all_pass"]
