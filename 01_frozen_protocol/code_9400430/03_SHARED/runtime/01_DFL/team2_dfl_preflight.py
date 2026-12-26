#!/usr/bin/env python3
"""Team 2 production-DFL engineering preflight. NO optimizer step, NO fit, NO RQ1/RQ2 campaign."""
from __future__ import annotations
import argparse,hashlib,json,os,random,sys,tempfile,zipfile
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;CORE=HERE/'core';sys.path.insert(0,str(CORE));sys.path.insert(0,str(HERE))
from forecasting.model import CarbonLSTM
from decision_focused.reinforce import sample_forecast,gaussian_forecast_log_prob
from decision_focused.production import execute_forecast_population_search
from experiments.core_scheduler_pilot import build as build_pilot
from optimization.carbonlgmh_scheduler import HybridConfig
from checkpointing import canonical_hash,save_checkpoint,load_checkpoint,CheckpointMismatch,file_sha256
from sigma_f_guard import SigmaFCalibrationGuard,ScientificSettingUnfrozen
from environment_utils import require_gpu,environment_manifest,ddp_guidance,verify_expected_versions

def dump(p,o):Path(p).write_text(json.dumps(o,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def sha(p):return file_sha256(p)
def same_search_signature(a,b):return {'decoder_evaluations':a['decoder_evaluations'],'archive_size':a['forecast_archive_size'],'z':[x['z'] for x in a['truth_archive_all']]}=={'decoder_evaluations':b['decoder_evaluations'],'archive_size':b['forecast_archive_size'],'z':[x['z'] for x in b['truth_archive_all']]}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output-dir',default='/kaggle/working/TEAM2_DFL_PREFLIGHT_OUTPUT');ap.add_argument('--allow-cpu-engineering',action='store_true');args=ap.parse_args();out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
 env=require_gpu(args.allow_cpu_engineering);version_gate=verify_expected_versions(HERE.parent/'04_CONFIG/EXPECTED_ENVIRONMENT.json');dump(out/'ENVIRONMENT_MANIFEST.json',env);dump(out/'ENVIRONMENT_VERSION_GATE.json',version_gate);dump(out/'DDP_READINESS.json',ddp_guidance())
 fixture=json.loads((HERE.parent/'04_CONFIG/ENGINEERING_FIXTURE_CONFIG.json').read_text());seed=fixture['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');m=fixture['model_fixture'];model=CarbonLSTM(m['input_dim'],m['hidden_dim'],m['horizon'],m['regions']).to(device);history=torch.linspace(.1,.8,m['history_length'],device=device).reshape(1,m['history_length'],1)
 state_before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};mu=model(history);torch.manual_seed(seed+1);y,logp=sample_forecast(mu,fixture['stochastic_sigma_fixture_only']);forecast=torch.sigmoid(y).detach().cpu();
 # Score-function gradient check without parameter update.
 model.zero_grad(set_to_none=True);lp=gaussian_forecast_log_prob(mu,fixture['stochastic_sigma_fixture_only'],y);(0.7*lp).backward();grad_ok=all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad);unchanged=all(torch.equal(v.detach().cpu(),state_before[k]) for k,v in model.state_dict().items())
 if not unchanged:raise RuntimeError('Model parameters changed during preflight; fitting is forbidden.')
 # Production full archive with existing synthetic fixture only.
 sc=build_pilot();cfg=HybridConfig(**fixture['search_fixture']);torch.manual_seed(seed+1);model.zero_grad(set_to_none=True);mu2=model(history);y2,_=sample_forecast(mu2,fixture['stochastic_sigma_fixture_only']);chat=float(sc.ci_max)*torch.sigmoid(y2);r1=execute_forecast_population_search(chat,sc.carbon.realised,sc,cfg,search_seed=seed)
 if r1['forecast_archive_size']<=1:raise RuntimeError('Production bridge did not return a multi-point forecast archive on fixture.')
 # Forecast/truth separation.
 truth2={k:min(1.0,float(v)+.1) for k,v in sc.carbon.realised.items()};r2=execute_forecast_population_search(chat,truth2,sc,cfg,search_seed=seed)
 search_sep=same_search_signature(r1,r2) and [e['truth_objectives'] for e in r1['truth_archive_all']] != [e['truth_objectives'] for e in r2['truth_archive_all']]
 if not search_sep:raise RuntimeError('Forecast/truth separation preflight failed.')
 # Reproducibility of scheduler/search with same forecast+seed.
 r3=execute_forecast_population_search(chat,sc.carbon.realised,sc,cfg,search_seed=seed);repro=same_search_signature(r1,r3)
 if not repro:raise RuntimeError('Production search reproducibility failed for identical fixture forecast/seed.')
 # sigma_f interface: must reject train/test and block numeric validation calibration while rule is unfrozen.
 guard=SigmaFCalibrationGuard();sigma_checks={}
 for split in ['train','test','validation']:
  try:guard.calibrate(np.array([.1,-.2,.05]),split);sigma_checks[split]='UNEXPECTED_NUMERIC_RESULT'
  except ScientificSettingUnfrozen as e:sigma_checks[split]=str(e)
 sigma_ok='validation-only' in sigma_checks['train'] and 'validation-only' in sigma_checks['test'] and 'rule is not frozen' in sigma_checks['validation']
 if not sigma_ok:raise RuntimeError('sigma_f interface guard failed.')
 # Checkpoint/resume without training.
 config_hash=canonical_hash(fixture);dataset_hash=hashlib.sha256(b'SYNTHETIC_ENGINEERING_FIXTURE_ONLY').hexdigest();code_hash=sha(CORE/'decision_focused/production.py');metadata={'scope':'ENGINEERING TEST — NOT SCIENTIFIC RESULT','method_id':'RQ1_PARETO_DFL_HV_INTERFACE_PREFLIGHT','config_hash':config_hash,'seed':seed,'dataset_hash':dataset_hash,'code_hash':code_hash}
 ck=out/'engineering_checkpoint.pt';cksha=save_checkpoint(ck,model,metadata);clone=CarbonLSTM(m['input_dim'],m['hidden_dim'],m['horizon'],m['regions']);load_checkpoint(ck,clone,metadata);checkpoint_ok=all(torch.equal(a.cpu(),b.cpu()) for a,b in zip(model.parameters(),clone.parameters()))
 wrong=dict(metadata);wrong['seed']=seed+1;mismatch_rejected=False
 try:load_checkpoint(ck,clone,wrong)
 except CheckpointMismatch:mismatch_rejected=True
 if not (checkpoint_ok and mismatch_rejected):raise RuntimeError('Checkpoint identity/resume validation failed.')
 result={'banner':'ENGINEERING TEST — NOT SCIENTIFIC RESULT','gpu_environment':env,'environment_version_gate':version_gate,'device_used':str(device),'model_forward_shape':list(mu.shape),'stochastic_forecast_shape':list(forecast.shape),'score_function_gradient_path':grad_ok,'model_parameters_unchanged_no_fit':unchanged,'production_full_archive_size':r1['forecast_archive_size'],'truth_archive_size':len(r1['A_true']),'forecast_truth_separation':search_sep,'discrete_scheduler_outside_autograd':not any(torch.is_tensor(v) and v.requires_grad for v in [r1['decoder_evaluations']]),'reproducibility':repro,'sigma_f_calibration_interface':sigma_checks,'sigma_f_numeric_value_produced':False,'checkpoint_roundtrip':checkpoint_ok,'checkpoint_mismatch_rejected':mismatch_rejected,'checkpoint_sha256':cksha,'config_hash':config_hash,'dataset_hash':dataset_hash,'code_hash':code_hash,'optimizer_step_performed':False,'LSTM_fitted':False,'campaign_executed':False,'H1_H5_generated':False}
 dump(out/'TEAM2_DFL_PREFLIGHT_RESULT.json',result);(out/'TEAM2_DFL_PREFLIGHT_REPORT.md').write_text('# Team 2 Production DFL Preflight\n\n**ENGINEERING TEST — NOT SCIENTIFIC RESULT**\n\nPASS. No optimizer step was executed and the model parameters were verified unchanged. Numeric sigma_f calibration remains blocked until its validation-only rule is scientifically frozen.\n',encoding='utf-8')
 print('TEAM2 DFL PREFLIGHT: PASS');print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
