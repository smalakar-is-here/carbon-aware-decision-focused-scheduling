from experiments.core_scheduler_pilot import build
from scheduler.frozen_decoder import decode
def test_decoder():
 assert decode(([1.0,.9,.8,.7,.6,.1],[[.1,.2,.9]]*6,[0.0,0.0,0.0,0.0,0.0,0.0]),build())
