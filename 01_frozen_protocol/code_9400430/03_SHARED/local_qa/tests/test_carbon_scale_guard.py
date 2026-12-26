"""Engineering guard for the DFL production path (review findings A1-06 and B-03).
No model is trained: the guard is tested directly, and its use in
production_reinforce_step is checked statically and by a fail-closed call that
raises before any model, optimiser or scheduler code runs."""
import inspect

import pytest

from decision_focused import production
from decision_focused.production import assert_carbon_scale_consistent
from models.carbon_trace import CarbonTrace


class _Sc:
    def __init__(self, ci_max, values):
        self.ci_max = ci_max
        c = {(0, t): v for t, v in enumerate(values)}
        self.carbon = CarbonTrace(realised=dict(c), forecast=dict(c))


def test_consistent_scale_passes():
    assert assert_carbon_scale_consistent(_Sc(450.0, [100.0, 449.9, 450.0]), 450.0) == 450.0


@pytest.mark.parametrize("ci_arg, sc_ci", [(450.0, 1.0), (1.0, 450.0), (450.0, 451.0)])
def test_mismatched_ci_max_is_rejected(ci_arg, sc_ci):
    # The Scenario dataclass defaults ci_max to 1.0; a silent default must not pass.
    with pytest.raises(ValueError, match="disagrees"):
        assert_carbon_scale_consistent(_Sc(sc_ci, [10.0, 20.0]), ci_arg)


def test_realised_above_ci_max_is_rejected():
    with pytest.raises(ValueError, match="exceeds"):
        assert_carbon_scale_consistent(_Sc(450.0, [100.0, 1011.18]), 450.0)


@pytest.mark.parametrize("bad", [float("nan"), -1.0])
def test_invalid_realised_values_are_rejected(bad):
    with pytest.raises(ValueError):
        assert_carbon_scale_consistent(_Sc(450.0, [10.0, bad]), 450.0)


@pytest.mark.parametrize("ci", [0.0, -5.0, float("inf")])
def test_invalid_ci_max_is_rejected(ci):
    with pytest.raises(ValueError):
        assert_carbon_scale_consistent(_Sc(450.0, [10.0]), ci)


def test_production_step_calls_guard_before_any_model_work():
    src = inspect.getsource(production.production_reinforce_step)
    body = src.split('"""', 2)[2]
    first = [l.strip() for l in body.splitlines() if l.strip()][0]
    assert first == "assert_carbon_scale_consistent(scenario, ci_max)"

    class _Boom:
        def __getattr__(self, name):
            raise AssertionError("model/optimizer touched before the guard")

        def __call__(self, *a, **k):
            raise AssertionError("model called before the guard")

    with pytest.raises(ValueError, match="disagrees"):
        production.production_reinforce_step(
            _Boom(), _Boom(), None, None, _Sc(1.0, [10.0]), None, 0, 0.1,
            0.5, 0.5, 1.0, 450.0, 0.5, 0.5)
