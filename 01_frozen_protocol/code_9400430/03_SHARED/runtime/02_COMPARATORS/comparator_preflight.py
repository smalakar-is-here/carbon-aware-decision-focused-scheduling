#!/usr/bin/env python3
"""Comparator identity/fairness preflight only. No comparator training and no confirmatory campaign."""
from __future__ import annotations
import argparse,hashlib,json,random,sys
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;PKG=HERE.parent;CORE=PKG/'01_DFL/core';sys.path.insert(0,str(CORE));sys.path.insert(0,str(PKG/'01_DFL'))
from experiments.core_scheduler_pilot import build as build_pilot
from optimization.carbonlgmh_scheduler import HybridConfig
from decision_focused.production import execute_forecast_population_search
from forecasting.model import CarbonLSTM
from checkpointing import canonical_hash,save_checkpoint,load_checkpoint,CheckpointMismatch,file_sha256
from environment_utils import require_gpu,verify_expected_versions

def dump(p,o):Path(p).write_text(json.dumps(o,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def signature(r):return {'decoder_evaluations':r['decoder_evaluations'],'archive_size':r['forecast_archive_size'],'z':[e['z'] for e in r['truth_archive_all']]}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--method-id',required=True);ap.add_argument('--output-dir',default='/kaggle/working/TEAM2_COMPARATOR_PREFLIGHT');ap.add_argument('--allow-cpu-engineering',action='store_true');args=ap.parse_args();out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True);env=require_gpu(args.allow_cpu_engineering);version_gate=verify_expected_versions(PKG/'04_CONFIG/EXPECTED_ENVIRONMENT.json')
 registry=json.loads((PKG/'04_CONFIG/METHOD_IDENTITY_CONFIG.json').read_text());fixture=json.loads((PKG/'04_CONFIG/ENGINEERING_FIXTURE_CONFIG.json').read_text());mid=args.method_id
 allowed={'RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO','RMSE_PTO_IDENTICAL_DOWNSTREAM','RQ2_PARETO_DFL_FIXED_RHO'}
 if mid not in allowed:raise RuntimeError(f'Wrong method ID: {mid}')
 spec=registry['methods'][mid];rho=spec.get('rho_fixed');fixed_rho_ok=(rho==[.25,.25,.25,.25]) if 'FIXED_RHO' in mid else (rho is None)
 if not fixed_rho_ok:raise RuntimeError('Fixed-rho identity mismatch.')
 # Fairness scaffold: all comparator preflights fingerprint the same downstream scheduler and constraints modules.
 scheduler_hash=file_sha256(CORE/'optimization/carbonlgmh_scheduler.py');decoder_hash=file_sha256(CORE/'scheduler/frozen_decoder.py');norm_hash=file_sha256(CORE/'evaluation/normalization.py');objective_hash=file_sha256(CORE/'evaluation/objectives.py')
 fairness={'scheduler_sha256':scheduler_hash,'decoder_sha256':decoder_hash,'normalization_sha256':norm_hash,'objectives_sha256':objective_hash,'same_downstream_required_for_RMSE_PTO':mid=='RMSE_PTO_IDENTICAL_DOWNSTREAM','scenario_workload_identity_required':True,'heldout_preference_support_identity_required':True,'replication_discipline_identity_required':True}
 # Engineering-only scheduler identity check: identical forecast + seed -> same full downstream archive.
 seed=fixture['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);sc=build_pilot();cfg=HybridConfig(**fixture['search_fixture']);forecast=dict(sc.carbon.forecast);a=execute_forecast_population_search(forecast,sc.carbon.realised,sc,cfg,seed);b=execute_forecast_population_search(forecast,sc.carbon.realised,sc,cfg,seed);scheduler_repro=signature(a)==signature(b)
 if not scheduler_repro:raise RuntimeError('Downstream scheduler reproducibility/identity fixture failed.')
 # Checkpoint identity roundtrip for untrained fixture model; no optimizer step.
 m=fixture['model_fixture'];model=CarbonLSTM(m['input_dim'],m['hidden_dim'],m['horizon'],m['regions']);meta={'scope':'ENGINEERING TEST — NOT SCIENTIFIC RESULT','method_id':mid,'config_hash':canonical_hash({'method':spec,'fixture':fixture}),'seed':seed,'dataset_hash':hashlib.sha256(b'SYNTHETIC_ENGINEERING_FIXTURE_ONLY').hexdigest(),'scheduler_hash':scheduler_hash};ck=out/(mid+'.checkpoint.pt');cksha=save_checkpoint(ck,model,meta);clone=CarbonLSTM(m['input_dim'],m['hidden_dim'],m['horizon'],m['regions']);load_checkpoint(ck,clone,meta);ck_ok=all(torch.equal(a,b) for a,b in zip(model.parameters(),clone.parameters()));wrong=dict(meta);wrong['method_id']='WRONG';reject=False
 try:load_checkpoint(ck,clone,wrong)
 except CheckpointMismatch:reject=True
 if not (ck_ok and reject):raise RuntimeError('Checkpoint/method identity resume guard failed.')
 # Identity-specific assertions; scientific training remains deliberately absent.
 if mid=='RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO': identity={'downstream_representation':'single scalarization-selected decision','fixed_rho':rho,'must_not_equal_RQ2_fixed_weight':True,'campaign_trainer_status':'NOT_FROZEN'}
 elif mid=='RMSE_PTO_IDENTICAL_DOWNSTREAM': identity={'training_objective':'RMSE/prediction-only','downstream_scheduler_fingerprint':scheduler_hash,'must_match_RQ1_PARETO_downstream':True,'campaign_trainer_status':'NOT_FROZEN'}
 else: identity={'downstream_representation':'full Pareto archive','fixed_rho':rho,'must_not_equal_RQ1_single_objective':True,'campaign_trainer_status':'NOT_FROZEN'}
 result={'banner':'ENGINEERING TEST — NOT SCIENTIFIC RESULT','method_id':mid,'identity':identity,'fixed_rho_check':fixed_rho_ok,'fairness':fairness,'downstream_scheduler_reproducible':scheduler_repro,'checkpoint_roundtrip':ck_ok,'checkpoint_mismatch_rejected':reject,'checkpoint_sha256':cksha,'gpu_environment':env,'environment_version_gate':version_gate,'optimizer_step_performed':False,'LSTM_fitted':False,'confirmatory_campaign_executed':False,'H1_H5_generated':False,'output_schema_version':'team2-preflight-v1'}
 dump(out/(mid+'.preflight.json'),result);print('COMPARATOR PREFLIGHT PASS:',mid);print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
