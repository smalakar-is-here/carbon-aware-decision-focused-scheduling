from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
RUNTIME=HERE.parent/'runtime'/'01_DFL'; CORE=RUNTIME/'core'
for p in (RUNTIME,CORE):
    if str(p) not in sys.path: sys.path.insert(0,str(p))
from backend_contracts import validate_identity, run_id, select_fixed_rho_decision
from rng_mapping import substream_seed
from experiments.core_scheduler_pilot import build
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler, HybridConfig

def validate_prebinding(cfg):
    validate_identity(cfg)
    if cfg.get('campaign_authorized') is not False: raise ValueError('prebinding cannot authorize campaign')
    shared=cfg['shared_owner_approved']
    expected={'optimizer':'Adam','weight_decay':0.0,'learning_rate':0.001,'global_batch':32,'epochs':30,'early_stopping':False,'S':1,'hybrid_phases':[0.3,0.2,0.5]}
    for k,v in expected.items():
        if shared.get(k)!=v: raise ValueError(f'approved shared binding mismatch: {k}')
    return True

def engineering_fixture(method_id,cfg,seed=42):
    validate_prebinding(cfg)
    rq=cfg['rq']
    streams={k:substream_seed(rq,seed,k) for k in ('model_init','forecast_noise','scheduler_search','checkpoint_validation_scheduler')}
    sc=build(); candidate=cfg['search_budget']
    pop=int(candidate['candidate_population']); it=int(candidate['candidate_iterations'])
    from decision_focused.production import execute_forecast_population_search
    result=execute_forecast_population_search(sc.carbon.forecast,sc.carbon.realised,sc,HybridConfig(population_size=pop,iterations=it,max_initial_attempts=10000),seed)
    truth_front=result['truth_front']
    selected=None; engineering_pref=None
    if method_id=='RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO':
        selected=select_fixed_rho_decision(truth_front,cfg['rho_fixed'])
    elif method_id=='RMSE_PTO_IDENTICAL_DOWNSTREAM':
        if cfg['training_kind']!='PREDICTION_ONLY_RMSE': raise ValueError('PtO identity drift')
    elif method_id=='RQ2_PREFERENCE_AWARE_PARETO_DFL':
        engineering_pref=np.random.default_rng(1_000_000+seed).dirichlet(np.ones(4)).tolist()
    return {'banner':'ENGINEERING TEST — NOT SCIENTIFIC RESULT','method_id':method_id,'rq':rq,
      'run_id':run_id(method_id,'engineering_fixture',0,seed),'seed':seed,'substreams':streams,
      'scheduler_decoder_evaluations':int(result['decoder_evaluations']),'forecast_archive_size':int(result['forecast_archive_size']),
      'truth_archive_size':len(truth_front),'single_fixed_rho_decision_selected':selected is not None,
      'online_preference_engineering_draw':engineering_pref,'scientific_fit_executed':False,
      'optimizer_step_performed':False,'H1_H5_generated':False,'campaign_executed':False,
      'campaign_authorized':False,'status':'PASS_ENGINEERING_FIXTURE'}

def main(expected_method_id=None):
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--mode',choices=['validate-contract','engineering-fixture','scientific-run'],default='validate-contract')
    ap.add_argument('--authorization-receipt');a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text());mid=cfg['method_id']
    if expected_method_id and mid!=expected_method_id: raise SystemExit('FAIL-CLOSED: runner/config method mismatch')
    validate_prebinding(cfg)
    if a.mode=='validate-contract': out={'method_id':mid,'status':'PASS_CONTRACT','campaign_authorized':False}
    elif a.mode=='engineering-fixture': out=engineering_fixture(mid,cfg)
    else:
        if not a.authorization_receipt or not Path(a.authorization_receipt).is_file(): raise SystemExit('FAIL-CLOSED: final authorization receipt missing')
        receipt=json.loads(Path(a.authorization_receipt).read_text())
        if receipt.get('authorized') is not True: raise SystemExit('FAIL-CLOSED: campaign not authorized')
        if cfg.get('status')!='FROZEN': raise SystemExit('FAIL-CLOSED: method config not FROZEN')
        raise SystemExit('FAIL-CLOSED: final scientific backend is deliberately not executable from the prebinding team package')
    Path(a.output).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out,indent=2,sort_keys=True));return 0
if __name__=='__main__': raise SystemExit(main())
