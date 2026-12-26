from experiments.core_scheduler_pilot import build
from scheduler.frozen_decoder import decode

def test_T13_reproducibility():
    sc=build(); z=([1.0,.9,.8,.7,.6,.1],[[.1,.2,.9]]*6,[0.0,0.0,0.0,0.0,0.0,0.0])
    a,b=decode(z,sc),decode(z,sc)
    assert a.assignment==b.assignment and a.start==b.start
