#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,math
from pathlib import Path

def count(N_train,epochs,batch_size,S,population,iterations,observed_decoder_evals_per_call,number_of_dfl_methods):
    vals=[N_train,epochs,batch_size,S,population,iterations,observed_decoder_evals_per_call,number_of_dfl_methods]
    if any(int(v)<=0 for v in vals): raise ValueError("positive counts required")
    updates_per_epoch=math.ceil(N_train/batch_size)
    optimizer_updates_per_method=updates_per_epoch*epochs
    scheduler_calls_per_method=N_train*epochs*S
    nominal=population*(iterations+1)
    actual=int(observed_decoder_evals_per_call)
    return {
      "optimizer_updates_per_epoch_per_method":updates_per_epoch,
      "optimizer_updates_per_method":optimizer_updates_per_method,
      "scheduler_calls_per_method":scheduler_calls_per_method,
      "nominal_population_x_iterations_plus_initialization":nominal,
      "observed_decoder_evaluations_per_scheduler_call":actual,
      "initialization_rejection_overhead_per_call":actual-nominal,
      "total_decoder_evaluations_per_method":scheduler_calls_per_method*actual,
      "total_decoder_evaluations_across_applicable_dfl_methods":scheduler_calls_per_method*actual*number_of_dfl_methods,
      "exact_1020_semantics_safe_to_freeze": bool(actual==1020),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rq",choices=["RQ1","RQ2"],required=True)
    ap.add_argument("--n-train",type=int,required=True)
    ap.add_argument("--observed-decoder-evals-per-call",type=int,required=True)
    ap.add_argument("--output",required=True)
    ap.add_argument("--epochs",type=int,default=30);ap.add_argument("--batch-size",type=int,default=32)
    ap.add_argument("--S",type=int,default=1);ap.add_argument("--population",type=int,default=30)
    ap.add_argument("--iterations",type=int,default=33);ap.add_argument("--number-of-dfl-methods",type=int,default=2)
    a=ap.parse_args()
    res=count(a.n_train,a.epochs,a.batch_size,a.S,a.population,a.iterations,a.observed_decoder_evals_per_call,a.number_of_dfl_methods)
    receipt={"rq":a.rq,"status":"CANDIDATE_NON_AUTHORIZING","candidate":{"population":a.population,"iterations":a.iterations,"nominal_decoder_evaluations":1020},
             "N_train":a.n_train,"result":res,"H1_H5_read":False,"scientific_performance_read":False,
             "scientific_decision_required":not res["exact_1020_semantics_safe_to_freeze"],
             "authorizes_campaign":False}
    Path(a.output).write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps(receipt,indent=2,sort_keys=True))
if __name__=="__main__": main()
