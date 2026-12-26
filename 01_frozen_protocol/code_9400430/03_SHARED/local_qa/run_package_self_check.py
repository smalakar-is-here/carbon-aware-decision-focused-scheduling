#!/usr/bin/env python3
from pathlib import Path
import json,hashlib,py_compile,ast,base64,subprocess,sys,re,os
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[2]
def skip_generated(p): return '__pycache__' in p.parts or '.pytest_cache' in p.parts or p.suffix.lower()=='.pyc'
def main():
 counts={'py':0,'json':0,'notebooks':0,'cells':0,'embedded':0}
 for p in ROOT.rglob('*.py'):
  if skip_generated(p):continue
  py_compile.compile(str(p),doraise=True);counts['py']+=1
 for p in ROOT.rglob('*.json'):
  if skip_generated(p):continue
  json.loads(p.read_text());counts['json']+=1
 for p in ROOT.rglob('*.ipynb'):
  nb=nbf.read(p,as_version=4);counts['notebooks']+=1
  for c in nb.cells:
   if c.cell_type=='code':compile(c.source,str(p),'exec');counts['cells']+=1
  obj=json.loads(p.read_text())
  for c in obj['cells']:
   src=''.join(c.get('source',[])) if c['cell_type']=='code' else ''
   if '_PAYLOAD' in src and '_EXPECTED_SHA256' in src:
    m=ast.parse(src);pl=ex=None
    for node in ast.walk(m):
     if isinstance(node,ast.Assign):
      for t in node.targets:
       if isinstance(t,ast.Name) and t.id=='_PAYLOAD':pl=ast.literal_eval(node.value)
       if isinstance(t,ast.Name) and t.id=='_EXPECTED_SHA256':ex=ast.literal_eval(node.value)
    if pl is not None and ex is not None:
     for rel,b64 in pl.items():assert hashlib.sha256(base64.b64decode(b64)).hexdigest()==ex[rel]
     counts['embedded']+=1
 for p in ROOT.rglob('*'):
  if p.is_file() and not skip_generated(p):
   assert p.suffix.lower()!='.zip',f'nested zip: {p}'
   assert p.name!='co2map_2020-2024-07.zip'
 text_ext={'.py','.json','.md','.txt','.ipynb','.csv','.yaml','.yml','.toml','.ini','.sh'};bad=[];cred=[]
 local_markers=['/mnt'+'/data/','/home'+'/oai/']
 for p in ROOT.rglob('*'):
  if not p.is_file() or skip_generated(p) or p.suffix.lower() not in text_ext:continue
  s=p.read_text(errors='ignore')
  if any(m in s for m in local_markers):bad.append(str(p.relative_to(ROOT)))
  if re.search(r'(?i)(api[_-]?key|secret[_-]?key|password)\s*[=:]\s*[\"\'][^<\s][^\"\']+[\"\']',s):cred.append(str(p.relative_to(ROOT)))
 assert not bad,'local absolute paths: '+str(bad);assert not cred,'possible credentials: '+str(cred)
 b=json.loads((ROOT/'07_MANIFESTS/SCIENTIFIC_BOUNDARY.json').read_text());assert b['campaign_authorized'] is False and not b['RQ1_RQ2_campaign_executed'] and not b['H1_H5_generated'] and not b['final_scientific_LSTM_fit']
 a=json.loads((ROOT/'04_COMPLETED_LOCAL_QA/outputs/FINAL_RQ1_RQ2_AUTHORIZATION_RECEIPT.json').read_text());assert a['authorized'] is False
 tasks=json.loads((ROOT/'05_TEAM_REQUIRED_OUTPUTS/TEAM_REQUIRED_TASKS.json').read_text())
 for t in tasks['tasks']:
  if t.get('status')=='REQUIRED_NOW':assert (ROOT/t['notebook']).is_file(),t['notebook']
 expected={'00_START_HERE','01_TEAM1','02_TEAM2','03_SHARED','04_COMPLETED_LOCAL_QA','05_TEAM_REQUIRED_OUTPUTS','06_MANUAL_ACTIONS','07_MANIFESTS'};assert {p.name for p in ROOT.iterdir() if p.is_dir()}==expected
 env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(ROOT/'03_SHARED/campaign'),str(ROOT/'03_SHARED/runtime/01_DFL'),str(ROOT/'03_SHARED/runtime/01_DFL/core')])
 p=subprocess.run([sys.executable,'-m','pytest','-q',str(ROOT/'03_SHARED/local_qa/tests')],capture_output=True,text=True,env=env,timeout=240);assert p.returncode==0,p.stdout+'\n'+p.stderr
 print(json.dumps({'status':'PASS','counts':counts,'pytest':p.stdout.strip(),'campaign_authorized':False},indent=2))
if __name__=='__main__':main()
