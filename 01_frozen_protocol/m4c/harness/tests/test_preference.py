import numpy as np
import pytest

from decision_focused.preference import g_rho, sample_preferences


def test_M3_T1_dirichlet_simplex_validity():
    samples = sample_preferences([1.0, 2.0, 3.0, 4.0], 128, seed=42)
    assert samples.shape == (128, 4)
    assert np.all(samples >= 0.0)
    assert np.allclose(samples.sum(axis=1), 1.0)


def test_M3_T2_dirichlet_reproducibility():
    a = sample_preferences([1.0, 1.0, 1.0, 1.0], 16, seed=42)
    b = sample_preferences([1.0, 1.0, 1.0, 1.0], 16, seed=42)
    assert np.array_equal(a, b)


def test_M3_T3_normalized_scalarization_correctness():
    x = np.array([0.2, 0.4, 0.1, 0.5])
    rho = np.array([0.1, 0.2, 0.3, 0.4])
    assert g_rho(x, rho) == pytest.approx(float(np.dot(x, rho)))


def test_M3_T4_asymmetric_preference_behavior():
    # A is better on objective 1; B is better on objective 2.
    a = np.array([0.1, 0.8, 0.5, 0.5])
    b = np.array([0.7, 0.1, 0.5, 0.5])
    rho_f1 = np.array([0.9, 0.1, 0.0, 0.0])
    rho_f2 = np.array([0.1, 0.9, 0.0, 0.0])

    assert g_rho(a, rho_f1) < g_rho(b, rho_f1)
    assert g_rho(b, rho_f2) < g_rho(a, rho_f2)


def test_preference_rejects_invalid_simplex_or_objectives():
    with pytest.raises(ValueError):
        g_rho([0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.30])
    with pytest.raises(ValueError):
        g_rho([1.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25])
    with pytest.raises(ValueError):
        sample_preferences([1.0, 1.0, 0.0, 1.0], 4, seed=42)
