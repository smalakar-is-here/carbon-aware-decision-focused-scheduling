import json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
MIDS=['RQ1_PARETO_DFL_HV','RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO','RMSE_PTO_IDENTICAL_DOWNSTREAM','RQ2_PREFERENCE_AWARE_PARETO_DFL','RQ2_PARETO_DFL_FIXED_RHO']
def test_all_five_engineering_fixture_runners(tmp_path):
    env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(ROOT/'campaign'),str(ROOT/'runtime/01_DFL'),str(ROOT/'runtime/01_DFL/core')])
    for mid in MIDS:
        out=tmp_path/(mid+'.json')
        p=subprocess.run([sys.executable,str(ROOT/'campaign/runners'/('run_'+mid+'.py')),'--config',str(ROOT/'campaign/method_configs'/(mid+'.json')),'--output',str(out),'--mode','engineering-fixture'],capture_output=True,text=True,env=env,timeout=60)
        assert p.returncode==0,p.stdout+'\n'+p.stderr
        x=json.loads(out.read_text());assert x['status']=='PASS_ENGINEERING_FIXTURE'
        assert x['method_id']==mid and x['campaign_authorized'] is False
        assert x['scientific_fit_executed'] is False and x['optimizer_step_performed'] is False and x['H1_H5_generated'] is False
        assert x['forecast_archive_size']>0 and x['truth_archive_size']>=0
