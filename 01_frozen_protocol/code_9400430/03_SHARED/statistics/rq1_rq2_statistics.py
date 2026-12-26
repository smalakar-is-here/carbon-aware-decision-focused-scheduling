#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata

WORKFLOWS=['chain','fork_join','diamond','wide','mixed']; REGIONS=[0,1,2]; SEEDS=list(range(42,72))
H1_T='RQ1_PARETO_DFL_HV'; H1_C='RQ1_SINGLE_OBJECTIVE_DFL_FIXED_RHO'; H1_SECONDARY='RMSE_PTO_IDENTICAL_DOWNSTREAM'
H5_T='RQ2_PREFERENCE_AWARE_PARETO_DFL'; H5_C='RQ2_PARETO_DFL_FIXED_RHO'
class InvalidCampaign(RuntimeError): pass

def holm(pvals):
    names=list(pvals); order=sorted(names,key=lambda k:pvals[k]); m=len(order); adj={}
    running=0.0
    for i,k in enumerate(order):
        val=min(1.0,(m-i)*float(pvals[k])); running=max(running,val); adj[k]=running
    return adj

def rank_biserial_signed(d):
    d=np.asarray(d,float); d=d[np.abs(d)>0]
    if d.size==0:return 0.0
    r=rankdata(np.abs(d),method='average'); pos=float(r[d>0].sum()); neg=float(r[d<0].sum()); den=pos+neg
    return (pos-neg)/den if den else 0.0

def cluster_boot_ci(run_diffs_by_block, reps=10000, seed=20261003):
    blocks=list(run_diffs_by_block); rng=np.random.default_rng(seed); vals=[]
    for _ in range(int(reps)):
        sample_idx=rng.integers(0,len(blocks),size=len(blocks))
        sample=[blocks[int(i)] for i in sample_idx]
        # Each block carries all 30 paired seeds. Duplicated sampled blocks are duplicated as clusters.
        cat=np.concatenate([np.asarray(run_diffs_by_block[b],float) for b in sample])
        vals.append(float(cat.mean()))
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]

def _pairs(df,t,c,endpoint):
    needed=[]; block_runs={}; all_d=[]
    for wf in WORKFLOWS:
      for reg in REGIONS:
        vals=[]
        for seed in SEEDS:
          rows={}
          for mid in [t,c]:
            q=df[(df.method_id==mid)&(df.workflow_family==wf)&(df.heldout_region_index==reg)&(df.seed==seed)]
            if len(q)!=1: raise InvalidCampaign(f'missing/duplicate run: {mid},{wf},region{reg},seed{seed}')
            row=q.iloc[0]
            if row['completion_status']!='COMPLETE': raise InvalidCampaign(f'non-complete run: {row.run_id}')
            v=row[endpoint]
            if pd.isna(v): raise InvalidCampaign(f'NA endpoint: {row.run_id}:{endpoint}')
            rows[mid]=float(v)
          d=rows[t]-rows[c];vals.append(d);all_d.append(d)
        block_runs[(wf,reg)]=vals
    block_means=np.asarray([np.mean(block_runs[k]) for k in block_runs],float)
    return np.asarray(all_d,float),block_means,block_runs

def comparison(df,t,c,endpoint,confirmatory=True):
    all_d,block_d,by_block=_pairs(df,t,c,endpoint)
    nonzero=block_d[np.abs(block_d)>0]
    p=None
    if confirmatory:
      if nonzero.size<10: raise InvalidCampaign('fewer than 10 non-zero scenario-block differences')
      p=float(wilcoxon(block_d,alternative='less',zero_method='wilcox',method='auto').pvalue)
    return {
      'treatment':t,'comparator':c,'endpoint':endpoint,'n_run_pairs':int(all_d.size),'n_blocks':int(block_d.size),
      'mean_paired_difference':float(all_d.mean()),'median_paired_difference':float(np.median(all_d)),
      'mean_block_difference':float(block_d.mean()),'median_block_difference':float(np.median(block_d)),
      'rank_biserial_block':float(rank_biserial_signed(block_d)),
      'cluster_bootstrap_95ci_mean_difference':cluster_boot_ci(by_block),
      'raw_p_one_sided_wilcoxon':p,
    }

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runs-csv',required=True);ap.add_argument('--authorization-receipt',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    receipt=json.loads(Path(args.authorization_receipt).read_text())
    if receipt.get('authorized') is not True: raise InvalidCampaign('authorization receipt is not AUTHORIZED')
    df=pd.read_csv(args.runs_csv)
    required={'run_id','method_id','workflow_family','heldout_region_index','seed','completion_status','h1_expected_regret','h5_worst_case_regret'}
    if not required.issubset(df.columns): raise InvalidCampaign('run table missing required columns: '+','.join(sorted(required-set(df.columns))))
    h1=comparison(df,H1_T,H1_C,'h1_expected_regret',True);h5=comparison(df,H5_T,H5_C,'h5_worst_case_regret',True)
    adj=holm({'H1':h1['raw_p_one_sided_wilcoxon'],'H5':h5['raw_p_one_sided_wilcoxon']})
    h1['holm_adjusted_p']=adj['H1'];h5['holm_adjusted_p']=adj['H5'];h1['supported']=bool(adj['H1']<.05 and h1['mean_paired_difference']<0);h5['supported']=bool(adj['H5']<.05 and h5['mean_paired_difference']<0)
    sec=comparison(df,H1_T,H1_SECONDARY,'h1_expected_regret',False);sec['confirmatory_decision']=False
    out={'status':'PASS_ANALYSIS_EXECUTED_ON_AUTHORIZED_CAMPAIGN','H1':h1,'H5':h5,'RQ1_secondary_RMSE_PTO':sec,'multiplicity':{'family':['H1','H5'],'method':'Holm','alpha':.05}}
    Path(args.output).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__': main()
