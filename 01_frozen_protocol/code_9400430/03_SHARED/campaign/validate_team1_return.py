#!/usr/bin/env python3
import argparse,json,hashlib
from pathlib import Path
EXPECTED={"filename":"co2map_2020-2024-07.zip","doi":"10.5281/zenodo.13987372","provider_md5":"037e347dc7b7439d14e577f548d73c1f"}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--manifest",required=True);a=ap.parse_args()
 x=json.loads(Path(a.manifest).read_text());s=x.get("source_identity",{})
 for k,v in EXPECTED.items():
  if str(s.get(k,"")).lower()!=str(v).lower():raise SystemExit("TEAM1_RETURN_FAIL: "+k)
 if s.get("final_data_gate_status")!="PASS":raise SystemExit("TEAM1_RETURN_FAIL: gate not PASS")
 for k in ["region_index_order","feature_order","slot_duration_hours","H_compatibility","chronology","N_train","c_max","calibration_split_sha256","derived_dataset_sha256","preprocessing","reconstruction_status","provenance_manifest_sha256"]:
  if x.get(k) is None:raise SystemExit("TEAM1_RETURN_FAIL: missing "+k)
 print("TEAM1_RETURN_VALIDATION_PASS")
if __name__=="__main__":main()
