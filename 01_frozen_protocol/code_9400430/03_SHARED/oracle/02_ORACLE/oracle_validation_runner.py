#!/usr/bin/env python3
"""Engineering-only certified-oracle validation. NO H1/H5 and NO campaign."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
CORE=ROOT/'core'
sys.path.insert(0,str(CORE))
from decision_focused.certified_oracle import OracleConfig, certified_preference_oracle
from decision_focused.oracle import tiny_exhaustive_oracle
from experiments.scenario_suite import build_scenario
from models.carbon_trace import CarbonTrace
from models.machine import Machine
from models.scenario import Scenario
from models.workflow import Task,Workflow
from scheduler.state import check_constraints

RHO={'equal':[.25,.25,.25,.25],'carbon_vertex':[1.,0.,0.,0.],'asymmetric':[.1,.2,.3,.4]}

def build_tiny_case():
 task=Task(0,{0:1,1:1},1,2);wf=Workflow({0:task},[])
 machines=[Machine(0,0,2,1.0,{0:1.0}),Machine(1,1,2,1.0,{0:1.0})]
 realised={(0,t):.90 for t in range(3)}|{(1,t):.10 for t in range(3)}
 forecast={(0,t):.10 for t in range(3)}|{(1,t):.90 for t in range(3)}
 return Scenario(wf,machines,CarbonTrace(realised,forecast),1,3,10.0)

def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,o):Path(p).write_text(json.dumps(o,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def two(edges):
 tasks={0:Task(0,{0:1,1:2},1,4),1:Task(1,{0:2,1:1},1,4)};wf=Workflow(tasks,list(edges));ms=[Machine(0,0,1,1.,{0:1.,1:1.2}),Machine(1,1,1,1.1,{0:.9,1:1.1})];forecast={(0,t):.2+.05*t for t in range(4)}|{(1,t):.5-.05*t for t in range(4)};truth={(0,t):.4-.04*t for t in range(4)}|{(1,t):.1+.06*t for t in range(4)};return Scenario(wf,ms,CarbonTrace(truth,forecast),1,4,100.,ci_max=1.)
def rec_case(name,sc,rid,rho):
 ex=tiny_exhaustive_oracle(sc.workflow,sc,sc.carbon.forecast,sc.carbon.realised,rho,max_candidates=200000)
 milp=certified_preference_oracle(sc.workflow,sc,sc.carbon.forecast,sc.carbon.realised,rho,OracleConfig(time_limit_seconds=5.,mip_rel_gap=0.,accepted_relative_gap=1e-9))
 violations=check_constraints(milp['selected_solution'],sc,forecast=True,partial=False) if milp.get('selected_solution') else ['no-solution']
 ok=bool(ex['feasible'] and milp['status']=='OPTIMAL' and milp['accepted_for_regret'] and abs(milp['UB']-ex['oracle_value'])<=1e-9 and abs(milp['LB']-ex['oracle_value'])<=1e-9 and milp['relative_gap']<=1e-9 and milp['objective_agreement_error']<=1e-9 and not violations)
 return {'case':name,'rho_id':rid,'rho':rho,'exhaustive':ex['oracle_value'],'UB':milp['UB'],'LB':milp['LB'],'absolute_gap':milp['absolute_gap'],'relative_gap':milp['relative_gap'],'status':milp['status'],'accepted':milp['accepted_for_regret'],'objective_agreement_error':milp['objective_agreement_error'],'hard_constraint_violations':len(violations),'pass':ok}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output-dir',default='/kaggle/working/ORACLE_VALIDATION_OUTPUT');args=ap.parse_args();out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
 tiny=[]
 for name,sc in [('one_task_two_machine',build_tiny_case()),('two_task_independent',two([])),('two_task_chain',two([(0,1)]))]:
  for rid,rho in RHO.items():tiny.append(rec_case(name,sc,rid,rho))
 tiny_pass=all(x['pass'] for x in tiny);dump(out/'ORACLE_TINY_EQUIVALENCE.json',{'engineering_only':True,'n':len(tiny),'all_pass':tiny_pass,'records':tiny})
 reps=[('chain',0,'flat'),('diamond',1,'diurnal'),('mixed',2,'highvar')];scale=[]
 cfg=OracleConfig(time_limit_seconds=15.,mip_rel_gap=1e-6,accepted_relative_gap=1e-4)
 for wf,reg,profile in reps:
  sc=build_scenario(wf,reg,seed=42,deadline_regime='medium',carbon_profile=profile,perfect_forecast=True);r=certified_preference_oracle(sc.workflow,sc,sc.carbon.forecast,sc.carbon.realised,RHO['equal'],cfg);v=check_constraints(r['selected_solution'],sc,forecast=True,partial=False) if r.get('selected_solution') else ['no-solution'];ok=bool(r['LB']<=r['UB']+1e-10 and r['relative_gap']<=cfg.accepted_relative_gap and r['accepted_for_regret'] and r['objective_agreement_error']<=1e-8 and not v);scale.append({'workflow':wf,'region':reg,'profile':profile,'UB':r['UB'],'LB':r['LB'],'absolute_gap':r['absolute_gap'],'relative_gap':r['relative_gap'],'status':r['status'],'accepted_for_regret':r['accepted_for_regret'],'runtime_seconds':r['runtime_seconds'],'node_count':r['node_count'],'variables':r['variable_count'],'constraints':r['constraint_count'],'objective_agreement_error':r['objective_agreement_error'],'hard_constraint_violations':len(v),'pass':ok})
 scale_pass=all(x['pass'] for x in scale);dump(out/'ORACLE_SCALABILITY_VALIDATION.json',{'engineering_only':True,'accepted_relative_gap':1e-4,'mip_rel_gap_target':1e-6,'records':scale,'all_pass':scale_pass})
 # Content-addressed cache-key demonstration; cache stores validation records only.
 key_payload={'scenario':'chain_region0_flat_fixture','rho':RHO['equal'],'oracle_config':{'time_limit_seconds':15.,'mip_rel_gap':1e-6,'accepted_relative_gap':1e-4},'oracle_code_sha256':sha(CORE/'decision_focused/certified_oracle.py')};key=hashlib.sha256(json.dumps(key_payload,sort_keys=True,separators=(',',':')).encode()).hexdigest();cache={'key':key,'key_payload':key_payload,'record':scale[0]};dump(out/'ORACLE_CACHE_VALIDATION.json',cache);cache_loaded=json.loads((out/'ORACLE_CACHE_VALIDATION.json').read_text());cache_pass=(cache_loaded['key']==key and cache_loaded['record']==scale[0])
 status='PASS' if tiny_pass and scale_pass and cache_pass else 'FAIL';dump(out/'ORACLE_VALIDATION_STATUS.json',{'status':status,'engineering_only':True,'H1_H5_generated':False,'campaign_executed':False,'tiny_pass':tiny_pass,'scalability_pass':scale_pass,'cache_roundtrip_pass':cache_pass})
 (out/'ORACLE_VALIDATION_REPORT.md').write_text('# Certified Oracle Engineering Validation\n\n**ENGINEERING TEST — NOT SCIENTIFIC RESULT**\n\nStatus: **'+status+'**\n\n- tiny equivalence: '+str(tiny_pass)+'\n- representative scalability/UB-LB/gap/schedule validation: '+str(scale_pass)+'\n- cache roundtrip: '+str(cache_pass)+'\n\nNo H1/H5 result was generated.\n',encoding='utf-8')
 lines=[]
 for p in sorted(out.iterdir()):
  if p.is_file(): lines.append(f'{sha(p)}  {p.name}')
 (out/'ORACLE_VALIDATION_SHA256SUMS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8');z=out/'RQ1_RQ2_ORACLE_VALIDATION_PACKAGE.zip'
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zz:
  for p in sorted(out.iterdir()):
   if p.is_file() and p.name!=z.name:zz.write(p,arcname=p.name)
 print('ORACLE VALIDATION STATUS:',status);print('PACKAGE:',z);print('SHA256:',sha(z))
 if status!='PASS':sys.exit(2)
if __name__=='__main__':main()
