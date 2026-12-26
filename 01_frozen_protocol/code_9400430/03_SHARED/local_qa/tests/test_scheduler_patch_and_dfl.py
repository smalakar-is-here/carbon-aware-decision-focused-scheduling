from pathlib import Path
import inspect,torch
from experiments.core_scheduler_pilot import build
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler,HybridConfig
from decision_focused.production import execute_forecast_population_search
from forecasting.model import CarbonLSTM
from decision_focused.reinforce import sample_forecast,gaussian_forecast_log_prob
def test_uniform_initialization_source():
    src=inspect.getsource(CarbonLGMHScheduler.initialize)
    assert "rng.beta" not in src
    assert "rng.random(self.dim)" in src
def test_search_repro_truth_blind_archive_and_budget_count():
    sc=build();cfg=HybridConfig(population_size=10,iterations=5,max_initial_attempts=10000)
    f=dict(sc.carbon.forecast)
    a=execute_forecast_population_search(f,sc.carbon.realised,sc,cfg,42)
    truth2={k:min(1.0,float(v)+.1) for k,v in sc.carbon.realised.items()}
    b=execute_forecast_population_search(f,truth2,sc,cfg,42)
    sig=lambda r:(r["decoder_evaluations"],[x["z"] for x in r["truth_archive_all"]])
    assert sig(a)==sig(b)
    assert [e["truth_objectives"] for e in a["truth_archive_all"]] != [e["truth_objectives"] for e in b["truth_archive_all"]]
    assert a["forecast_archive_size"]>0 and len(a["A_true"])>=0
    c=execute_forecast_population_search(f,sc.carbon.realised,sc,cfg,42)
    assert sig(a)==sig(c)
def test_stochastic_score_path_and_no_parameter_update():
    m=CarbonLSTM(1,4,12,3)
    x=torch.linspace(.1,.8,8).reshape(1,8,1)
    state={k:v.detach().clone() for k,v in m.state_dict().items()}
    mu=m(x);torch.manual_seed(43);y,_=sample_forecast(mu,.5)
    lp=gaussian_forecast_log_prob(mu,.5,y);(0.7*lp).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    assert all(torch.equal(v,state[k]) for k,v in m.state_dict().items())
