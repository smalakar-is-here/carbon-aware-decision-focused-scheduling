#!/usr/bin/env python3
"""R6-E: MD5 and SHA-256 of the CO2Map split CSVs used in R1-R6 (TRAIN: R1-R6; TEST: R6-D only).
Reads raw bytes only (no parsing). TEST hash is compared with the value registered in ~/CARBONLGMH/README.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys


def digests(p):
    m, s = hashlib.md5(), hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            m.update(b)
            s.update(b)
    st = os.stat(p)
    return {"path": str(p), "bytes": st.st_size, "md5": m.hexdigest(), "sha256": s.hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--test-csv", default=None)
    ap.add_argument("--readme", default="/home/user/CARBONLGMH/README.md")
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {"TRAIN": {**digests(a.train_csv), "used_in": "R1, R2, R3, R4, R5, R6 (A, B, C, D-training, F, G, H)"}}
    if a.test_csv:
        res["TEST"] = {**digests(a.test_csv), "used_in": "R6-D only (one-shot locked confirmation); v4.1-FRZ RQ1/RQ2 TEST evaluation (2026-12-10) used the same file"}
        txt = pathlib.Path(a.readme).read_text(encoding="utf-8") if pathlib.Path(a.readme).exists() else ""
        mt = re.search(r"TEST split \(sha256 ([0-9a-f]+)\.\.\.([0-9a-f]+)\)", txt)
        if mt:
            res["TEST"]["registered_sha256_prefix_suffix"] = [mt.group(1), mt.group(2)]
            res["TEST"]["matches_registered"] = res["TEST"]["sha256"].startswith(mt.group(1)) and res["TEST"]["sha256"].endswith(mt.group(2))
    (out / "r6e_checksums.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
