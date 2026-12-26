from backend_contracts import run_id
def test_no_cross_rq_run_id_collision():
    assert run_id('RQ1_PARETO_DFL_HV','chain',0,42)!=run_id('RQ2_PREFERENCE_AWARE_PARETO_DFL','chain',0,42)
