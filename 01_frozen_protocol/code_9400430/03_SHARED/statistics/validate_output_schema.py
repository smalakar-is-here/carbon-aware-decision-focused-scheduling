#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import jsonschema
ap=argparse.ArgumentParser();ap.add_argument('--schema',required=True);ap.add_argument('--artifact',required=True);args=ap.parse_args()
schema=json.loads(Path(args.schema).read_text());obj=json.loads(Path(args.artifact).read_text());jsonschema.Draft202012Validator(schema).validate(obj);print('SCHEMA_VALIDATION_PASS')
