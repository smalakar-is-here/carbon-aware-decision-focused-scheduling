import numpy as np
import torch
from forecasting.normalization import TraceNormalizer
from forecasting.model import CarbonLSTM
from decision_focused.interface import execute_forecast_decision, decision_quality
from experiments.core_scheduler_pilot import build
from scheduler.frozen_decoder import decode
from evaluation.direct_recompute import direct_f1


def test_M2_T1_tensor_interface():
    m=CarbonLSTM(3,4,2,3)
    out=m(torch.zeros((1,5,3)))
    assert out.shape==(1,2,3)

def test_M2_T2_chronological_normalization():
    x=np.arange(20).reshape(10,2)
    n=TraceNormalizer().fit(x[:6])
    assert not np.allclose(n.mean,x.mean(axis=0))

def test_M2_T3_normalization_inverse():
    x=np.arange(20).reshape(10,2)
    n=TraceNormalizer().fit(x)
    assert np.allclose(n.inverse_transform(n.transform(x)),x)

def test_M2_T4_seed_forecast():
    torch.manual_seed(42); a=CarbonLSTM(2,3,2,1)(torch.zeros(1,4,2))
    torch.manual_seed(42); b=CarbonLSTM(2,3,2,1)(torch.zeros(1,4,2))
    assert torch.allclose(a,b)

def test_M2_T5_to_T12_smoke():
    sc=build(); z=([.1]*6,[[.2,.3,.5]]*6,[.1]*6); s=decode(z,sc)
    assert s is not None
    assert direct_f1(s,sc)>=0
    result=execute_forecast_decision(torch.tensor([[[0.2,0.2,0.2]]*12]), sc.carbon.realised, sc, decode, z)
    assert len(result['truth_objectives'])==4
    assert 0.0 <= decision_quality(result) <= 1.0
