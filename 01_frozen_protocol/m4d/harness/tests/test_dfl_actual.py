import random
import torch

from forecasting.model import CarbonLSTM
from decision_focused.hv_loss import truth_hv_loss
from decision_focused.interface import execute_forecast_decision, decision_quality
from evaluation.direct_recompute import direct_f1, direct_f2, direct_f3, direct_f4
from decision_focused.reinforce import sample_forecast, reinforce_loss
from experiments.dfl_smoke import build_tiny, z_for_tiny, run
from scheduler.frozen_decoder import decode


def test_M2B_T1_forecast_depends_on_model_parameters():
    torch.manual_seed(1)
    m = CarbonLSTM(1, 4, 3, 2)
    x = torch.rand(1, 5, 1)
    a = m(x)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01)
    b = m(x)
    assert not torch.allclose(a, b)


def test_M2B_T2_stochastic_sample_logprob_path():
    torch.manual_seed(2)
    mu = torch.zeros(1, 3, 2, requires_grad=True)
    y, logp = sample_forecast(mu, 0.5)
    assert y.shape == mu.shape
    assert logp.requires_grad


def test_M2B_T3_score_function_signal_has_gradient():
    torch.manual_seed(3)
    mu = torch.zeros(1, 3, 2, requires_grad=True)
    y, logp = sample_forecast(mu, 0.5)
    loss = reinforce_loss(0.7, logp, baseline=0.2)
    loss.backward()
    assert mu.grad is not None
    assert torch.isfinite(mu.grad).all()


def test_M2B_T4_parameters_update():
    torch.manual_seed(4)
    m = CarbonLSTM(1, 4, 3, 2)
    opt = torch.optim.SGD(m.parameters(), 0.1)
    x = torch.rand(1, 5, 1)
    before = [p.detach().clone() for p in m.parameters()]
    pred = m(x)
    pred.mean().backward()
    opt.step()
    assert any(not torch.allclose(a, b) for a, b in zip(before, m.parameters()))


def test_M2B_T5_forecast_changes_after_update():
    torch.manual_seed(5)
    m = CarbonLSTM(1, 4, 3, 2)
    opt = torch.optim.SGD(m.parameters(), 0.1)
    x = torch.rand(1, 5, 1)
    before = m(x).detach()
    opt.zero_grad(); m(x).mean().backward(); opt.step()
    after = m(x).detach()
    assert not torch.allclose(before, after)


def test_M2B_T6_rmse_optimizer_step():
    torch.manual_seed(6)
    m = CarbonLSTM(1, 4, 3, 2)
    opt = torch.optim.SGD(m.parameters(), 0.1)
    x = torch.rand(1, 5, 1); target = torch.ones(1, 3, 2) * 0.4
    before = [p.detach().clone() for p in m.parameters()]
    loss = torch.mean((m(x) - target) ** 2); loss.backward(); opt.step()
    assert any(not torch.allclose(a, b) for a, b in zip(before, m.parameters()))


def test_M2B_T7_dfl_optimizer_step():
    out = run(7)
    assert out['parameter_delta'] > 0


def test_M2B_T8_scheduler_uses_forecast_not_truth():
    sc = build_tiny(); sc.carbon_budget = 0.0002
    z = ([0.0], [[0.9, 0.1]], [0.0])
    # Fixed latent machine ranking; forecast carbon determines whether the
    # first-ranked machine remains feasible under the hard budget.
    forecast_a = torch.tensor([[[0.90, 0.10], [0.90, 0.10], [0.90, 0.10]]])
    forecast_b = torch.tensor([[[0.10, 0.90], [0.10, 0.90], [0.10, 0.90]]])
    a = execute_forecast_decision(forecast_a, sc.carbon.realised, sc, decode, z)
    b = execute_forecast_decision(forecast_b, sc.carbon.realised, sc, decode, z)
    assert (a['decision'].assignment, a['decision'].start) != (b['decision'].assignment, b['decision'].start)


def test_M2B_T9_independent_truth_recomputation():
    sc = build_tiny(); z = z_for_tiny()
    forecast = torch.tensor([[[0.05, 0.95], [0.05, 0.95], [0.05, 0.95]]])
    r = execute_forecast_decision(forecast, sc.carbon.realised, sc, decode, z)
    vals = r['truth_objectives']
    assert abs(vals[0] - direct_f1(r['decision'], sc, truth=True)) < 1e-12
    assert abs(vals[1] - direct_f2(r['decision'], sc)) < 1e-12
    assert abs(vals[2] - direct_f3(r['decision'], sc)) < 1e-12
    assert abs(vals[3] - direct_f4(r['decision'], sc)) < 1e-12
    assert abs(vals[0] - 0.0001) < 1e-12
    sc2 = build_tiny()
    sc2.carbon.realised = {(0, t): 0.1 for t in range(3)} | {(1, t): 0.9 for t in range(3)}
    r2 = execute_forecast_decision(forecast, sc2.carbon.realised, sc2, decode, z)
    assert r['decision'].assignment == r2['decision'].assignment
    assert r['truth_objectives'][0] != r2['truth_objectives'][0]


def test_M2B_T10_forecast_truth_separation():
    sc1 = build_tiny(); sc2 = build_tiny(); z = z_for_tiny()
    sc2.carbon.realised = {(0, t): 0.99 for t in range(3)} | {(1, t): 0.01 for t in range(3)}
    forecast = torch.tensor([[[0.05, 0.95], [0.05, 0.95], [0.05, 0.95]]])
    r1 = execute_forecast_decision(forecast, sc1.carbon.realised, sc1, decode, z)
    r2 = execute_forecast_decision(forecast, sc2.carbon.realised, sc2, decode, z)
    assert r1['decision'].assignment == r2['decision'].assignment
    assert r1['truth_objectives'][0] != r2['truth_objectives'][0]


def test_M2B_T11_deterministic_fixed_seed():
    a = run(11); b = run(11)
    assert a == b


def test_M2B_T12_end_to_end_smoke():
    out = run(12)
    assert out['parameter_delta'] > 0
    assert out['forecast_delta'] > 0
    assert len(out['truth_objectives_before']) == 4
    assert len(out['truth_objectives_after']) == 4


def test_M2B_T13_downstream_decision_dependence():
    sc = build_tiny(); sc.carbon_budget = 0.0002
    z = ([0.0], [[0.9, 0.1]], [0.0])
    forecast_a = torch.tensor([[[0.90, 0.10], [0.90, 0.10], [0.90, 0.10]]])
    forecast_b = torch.tensor([[[0.10, 0.90], [0.10, 0.90], [0.10, 0.90]]])
    a = execute_forecast_decision(forecast_a, sc.carbon.realised, sc, decode, z)
    b = execute_forecast_decision(forecast_b, sc.carbon.realised, sc, decode, z)
    qa = decision_quality(a)
    qb = decision_quality(b)
    assert (a['decision'].assignment, a['decision'].start) != (b['decision'].assignment, b['decision'].start)
    assert qa != qb
    mu = torch.zeros(1, 3, 2, requires_grad=True)
    _, logp = sample_forecast(mu, 0.5)
    la = reinforce_loss(qa, logp, baseline=0.0)
    lb = reinforce_loss(qb, logp, baseline=0.0)
    assert not torch.allclose(la.detach(), lb.detach())
