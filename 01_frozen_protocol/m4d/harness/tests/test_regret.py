import numpy as np

from decision_focused.preference import sample_preferences
from decision_focused.regret import regret, expected_preference_regret


def test_M3_T7_empty_archive_regret_is_one():
    rho = np.array([0.25, 0.25, 0.25, 0.25])
    assert regret([], rho, 0.2) == 1.0


def test_M3_T8_regret_bounded():
    rho = np.array([0.7, 0.1, 0.1, 0.1])
    for archive in [
        [[0.8, 0.8, 0.8, 0.8]],
        [[0.1, 0.2, 0.3, 0.4]],
    ]:
        value = regret(archive, rho, 0.0)
        assert 0.0 <= value <= 1.0


def test_M3_T9_better_archive_does_not_worsen_regret():
    rho = np.array([0.6, 0.2, 0.1, 0.1])
    a1 = [[0.40, 0.40, 0.40, 0.40]]
    a2 = a1 + [[0.20, 0.20, 0.20, 0.20]]
    assert regret(a2, rho, 0.1) <= regret(a1, rho, 0.1) + 1e-12


def test_M3_T10_expected_regret_reproducibility():
    archive = [[0.2, 0.3, 0.4, 0.1]]

    def oracle_fn(rho):
        return 0.05 + 0.01 * float(rho[0])

    a = expected_preference_regret(archive, [1.0, 2.0, 3.0, 4.0], oracle_fn, n_samples=16, seed=42)
    b = expected_preference_regret(archive, [1.0, 2.0, 3.0, 4.0], oracle_fn, n_samples=16, seed=42)
    assert a == b
