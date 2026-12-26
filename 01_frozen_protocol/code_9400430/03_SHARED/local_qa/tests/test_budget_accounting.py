from experiments.core_scheduler_pilot import build
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler,HybridConfig
import importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sp=importlib.util.spec_from_file_location("budget",ROOT/"search_budget/search_budget_feasibility.py")
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
def test_candidate_budget_rejection_overhead_is_detected():
    sc=build();cfg=HybridConfig(population_size=30,iterations=33,max_initial_attempts=10000)
    r=CarbonLGMHScheduler(sc,cfg,seed=42).run()
    assert r.decoder_evaluations>=1020
    x=m.count(64,30,32,1,30,33,r.decoder_evaluations,2)
    assert x["nominal_population_x_iterations_plus_initialization"]==1020
    assert x["observed_decoder_evaluations_per_scheduler_call"]==r.decoder_evaluations
    assert x["exact_1020_semantics_safe_to_freeze"]==(r.decoder_evaluations==1020)
