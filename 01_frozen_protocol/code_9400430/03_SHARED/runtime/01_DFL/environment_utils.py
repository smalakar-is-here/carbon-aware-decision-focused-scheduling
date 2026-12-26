from __future__ import annotations
import os,platform,sys,json,hashlib
from pathlib import Path
import numpy as np, scipy, pandas as pd, torch
from packaging.version import Version

def environment_manifest():
 return {'python':platform.python_version(),'python_full':sys.version,'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'torch':torch.__version__,'torch_cuda_version':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'gpu_count':torch.cuda.device_count(),'gpu_models':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],'cudnn_version':torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}
def verify_expected_versions(config_path):
 cfg=json.loads(Path(config_path).read_text())
 env=environment_manifest(); mins=cfg['minimums']; observed={'python':env['python'],'torch':env['torch'].split('+')[0],'numpy':env['numpy'],'scipy':env['scipy'],'pandas':env['pandas']}
 checks={k:{'minimum':str(v),'observed':str(observed[k]),'pass':Version(str(observed[k]))>=Version(str(v))} for k,v in mins.items()}
 if not all(x['pass'] for x in checks.values()): raise RuntimeError('Environment version gate failed: '+json.dumps(checks,sort_keys=True))
 return {'policy':cfg.get('policy'),'checks':checks,'pass':True}
def require_gpu(allow_cpu_engineering=False):
 env=environment_manifest()
 if env['gpu_count']==0 and not allow_cpu_engineering: raise RuntimeError('GPU REQUIRED for Team 2 Kaggle preflight. Select a Kaggle GPU accelerator. Scientific configuration must not be changed to compensate.')
 return env
def ddp_guidance():
 n=torch.cuda.device_count()
 return {'gpu_count':n,'ddp_supported':n>1,'engineering_fallback':'single GPU' if n==1 else ('torchrun/DDP available' if n>1 else 'CPU only if --allow-cpu-engineering'),'example':f'torchrun --standalone --nproc_per_node={n} ddp_preflight.py' if n>1 else None}
