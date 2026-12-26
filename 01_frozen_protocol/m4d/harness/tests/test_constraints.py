from experiments.core_scheduler_pilot import build
from scheduler.frozen_decoder import decode
from scheduler.state import check_constraints

def z(): return ([1.0,.9,.8,.7,.6,.1],[[.1,.2,.9]]*6,[0.0,0.0,0.0,0.0,0.0,0.0])
def test_T1_assignment_validity():
    s=decode(z(),build()); assert len(s.assignment)==6

def test_T2_precedence_validity():
    assert not check_constraints(decode(z(),build()),build())

def test_T3_capacity_validity():
    assert not [v for v in check_constraints(decode(z(),build()),build()) if v.name=='capacity']

def test_T4_horizon_validity():
    assert not [v for v in check_constraints(decode(z(),build()),build()) if v.name=='horizon']

def test_T5_budget_validity():
    assert not [v for v in check_constraints(decode(z(),build()),build()) if v.name=='carbon_budget']
