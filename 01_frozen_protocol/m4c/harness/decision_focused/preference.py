"""Preference uncertainty utilities for V4.1-FRZ M3."""
from __future__ import annotations

import numpy as np


def _validate_alpha(alpha):
    a = np.asarray(alpha, dtype=float)
    if a.shape != (4,):
        raise ValueError("alpha must contain exactly four positive values")
    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError("alpha must contain exactly four positive finite values")
    return a


def _validate_rho(rho):
    r = np.asarray(rho, dtype=float)
    if r.shape != (4,):
        raise ValueError("rho must contain exactly four values")
    if not np.all(np.isfinite(r)) or np.any(r < 0):
        raise ValueError("rho must be finite and non-negative")
    if not np.isclose(float(r.sum()), 1.0, atol=1e-10, rtol=0.0):
        raise ValueError("rho must lie on the probability simplex")
    return r


def sample_preferences(alpha, n, seed=42):
    a = _validate_alpha(alpha)
    n = int(n)
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    return rng.dirichlet(a, size=n)


def g_rho(normalized_objectives, rho):
    x = np.asarray(normalized_objectives, dtype=float)
    if x.shape != (4,):
        raise ValueError("normalized_objectives must contain exactly four values")
    if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x > 1):
        raise ValueError("normalized_objectives must be finite and lie in [0,1]")
    r = _validate_rho(rho)
    return float(np.dot(x, r))
