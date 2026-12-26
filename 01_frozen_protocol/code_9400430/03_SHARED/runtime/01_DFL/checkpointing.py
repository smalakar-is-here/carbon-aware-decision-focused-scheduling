from __future__ import annotations
from pathlib import Path
import hashlib,json,random
import numpy as np
import torch
class CheckpointMismatch(RuntimeError): pass
def canonical_hash(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def file_sha256(path):
 h=hashlib.sha256();
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def save_checkpoint(path,model,metadata):
 payload={'metadata':dict(metadata),'model_state':model.state_dict(),'torch_rng_state':torch.get_rng_state(),'numpy_rng_state':np.random.get_state(),'python_rng_state':random.getstate()};torch.save(payload,path);return file_sha256(path)
def load_checkpoint(path,model,expected_metadata):
 payload=torch.load(path,map_location='cpu',weights_only=False);got=payload['metadata']
 for k,v in expected_metadata.items():
  if got.get(k)!=v: raise CheckpointMismatch(f'{k}: checkpoint={got.get(k)!r} expected={v!r}')
 model.load_state_dict(payload['model_state']);return payload
