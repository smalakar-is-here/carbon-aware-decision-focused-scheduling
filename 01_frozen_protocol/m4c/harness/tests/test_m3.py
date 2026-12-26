from decision_focused.interface import combined_quality


def test_M3_T11_combined_Q_bounds():
    for l_hv, l_pref in [(0.0, 0.0), (1.0, 1.0), (0.2, 0.8), (0.75, 0.1)]:
        for w_hv, w_p in [(0.0, 1.0), (1.0, 0.0), (0.5, 0.5), (0.25, 0.75)]:
            q = combined_quality(l_hv, l_pref, w_HV=w_hv, w_P=w_p)
            assert 0.0 <= q <= 1.0


def test_M3_T12_truth_forecast_separation():
    """Same forecast produces the same scheduler decision under changed truth.

    Realized carbon may change only downstream truth-evaluated metrics; it is
    never presented to the decoder.
    """
    import torch
    from experiments.dfl_smoke import build_tiny, z_for_tiny
    from decision_focused.interface import execute_forecast_decision
    from scheduler.frozen_decoder import decode

    sc = build_tiny()
    z = z_for_tiny()
    forecast = torch.tensor(
        [[[0.10, 0.90], [0.10, 0.90], [0.10, 0.90]]], dtype=torch.float32
    )
    truth_a = {(0, t): 0.90 for t in range(3)} | {(1, t): 0.10 for t in range(3)}
    truth_b = {(0, t): 0.10 for t in range(3)} | {(1, t): 0.90 for t in range(3)}

    seen_forecasts = []

    def spy_decoder(z_arg, scenario_arg):
        seen_forecasts.append(dict(scenario_arg.carbon.forecast))
        return decode(z_arg, scenario_arg)

    ra = execute_forecast_decision(forecast, truth_a, sc, spy_decoder, z)
    rb = execute_forecast_decision(forecast, truth_b, sc, spy_decoder, z)

    assert seen_forecasts[0] == seen_forecasts[1]
    assert ra["forecast_scenario"].carbon.forecast == rb["forecast_scenario"].carbon.forecast
    assert ra["decision"].assignment == rb["decision"].assignment
    assert ra["decision"].start == rb["decision"].start
    assert ra["truth_carbon"] == truth_a
    assert rb["truth_carbon"] == truth_b
    assert ra["truth_objectives"] != rb["truth_objectives"]
    assert ra["evaluation_scenario"].carbon.forecast == rb["evaluation_scenario"].carbon.forecast


def test_M3_T13_preference_aware_end_to_end_smoke():
    from experiments.preference_smoke import run
    import math

    out = run(42)
    assert out["archive_size"] >= 0
    assert out["A_true_size"] >= 0
    assert len(out["rho_samples"]) == 8
    assert len(out["oracle_values"]) == 8
    for key in ["L_pref", "L_HV", "Q", "reinforce_gradient_norm", "total_loss"]:
        assert math.isfinite(out[key])
    assert 0.0 <= out["L_pref"] <= 1.0
    assert 0.0 <= out["L_HV"] <= 1.0
    assert 0.0 <= out["Q"] <= 1.0
    assert out["reinforce_gradient_norm"] > 0.0

    out2 = run(42)
    assert out == out2
