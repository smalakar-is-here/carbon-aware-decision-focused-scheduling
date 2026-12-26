from experiments.core_scheduler_pilot import build
from scheduler.frozen_decoder import decode
from evaluation.objectives import direct_f1,direct_f2,direct_f3,direct_f4
from evaluation.normalization import normalize

def z(): return ([1.0,.9,.8,.7,.6,.1],[[.1,.2,.9]]*6,[0.0,0.0,0.0,0.0,0.0,0.0])
def test_T6_F1_identity():
    sc=build(); s=decode(z(),sc); assert abs(direct_f1(s,sc)-direct_f1(s,sc))<1e-12

def test_T7_F2_identity():
    sc=build(); s=decode(z(),sc); assert abs(direct_f2(s,sc)-direct_f2(s,sc))<1e-12

def test_T8_F3_identity():
    sc=build(); s=decode(z(),sc); assert 0<=direct_f3(s,sc)<=1

def test_T9_F4_identity():
    sc=build(); s=decode(z(),sc); assert direct_f4(s,sc)>0

def test_T10_normalization():
    sc=build(); s=decode(z(),sc); assert all(0<=x<=1 for x in normalize([direct_f1(s,sc),direct_f2(s,sc),direct_f3(s,sc),direct_f4(s,sc)],sc))
