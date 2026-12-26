from experiments.core_scheduler_pilot import build
from scheduler.frozen_decoder import decode
from evaluation.objectives import direct_f1, direct_f2
from evaluation.normalization import bounds, normalize


def test_frozen_energy_and_carbon_use_kw_conversion_and_pue():
    sc = build()
    s = decode(([1.0,.9,.8,.7,.6,.1], [[.1,.2,.9]]*6, [0.0,0.0,0.0,0.0,0.0,0.0]), sc)
    assert s is not None
    # For every occupied slot, carbon must equal facility kWh times CI.
    expected = 0.0
    for i,j in s.assignment.items():
        m = sc.machines[j]
        for t in range(s.start[i], s.start[i] + sc.workflow.tasks[i].slots(sc.delta)[j]):
            expected += (m.power[i]/1000.0) * m.pue * sc.delta * sc.carbon.realised[(m.region,t)]
    assert abs(direct_f1(s, sc) - expected) < 1e-12


def test_frozen_normalization_scales_are_analytic():
    sc = build()
    u1,u2,u3,u4 = bounds(sc)
    expected_u2 = sum(
        max((m.power[i]/1000.0)*m.pue*sc.workflow.tasks[i].slots(sc.delta)[m.id]*sc.delta for m in sc.machines)
        for i in sc.workflow.tasks
    )
    assert abs(u2 - expected_u2) < 1e-12
    assert abs(u1 - sc.ci_max*u2) < 1e-12
    assert u3 == 1.0
    assert u4 == sc.horizon*sc.delta
