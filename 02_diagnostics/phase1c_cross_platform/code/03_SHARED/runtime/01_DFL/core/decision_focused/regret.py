"""Preference-conditioned regret for V4.1-FRZ M3."""
from __future__ import annotations

import numpy as np

from .preference import g_rho, sample_preferences


def regret(A_true, rho, z_star, eps_z=1e-8, **kwargs):
    """Compute normalized regret on a realized-truth-feasible archive."""
    if "eps" in kwargs:
        eps_z = kwargs.pop("eps")
    if kwargs:
        raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
    if not A_true:
        return 1.0
    z = float(z_star)
    values = [g_rho(x, rho) for x in A_true]
    best_archive = min(values)
    denom = max(1.0 - z, float(eps_z))
    return float(np.clip((best_archive - z) / denom, 0.0, 1.0))


def preference_regret_from_archive(A_true, rho_samples, oracle_values, eps_z=1e-8):
    if len(rho_samples) != len(oracle_values):
        raise ValueError("rho_samples and oracle_values must have the same length")
    values = [regret(A_true, rho, z, eps_z=eps_z) for rho, z in zip(rho_samples, oracle_values)]
    n = len(values)
    if n == 0:
        raise ValueError("at least one preference sample is required")
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "stderr": float(arr.std(ddof=0) / np.sqrt(n) if n > 1 else 0.0),
        "n": int(n),
        "values": values,
    }


def expected_preference_regret(
    A_true,
    alpha,
    oracle_fn,
    n_samples=8,
    seed=42,
    eps_z=1e-8,
):
    """Sample preferences and evaluate expected regret using a supplied oracle.

    ``oracle_fn`` receives one rho sample and must return either a scalar z*
    or a mapping containing ``z_tilde`` / ``oracle_value``.
    """
    rhos = sample_preferences(alpha, int(n_samples), seed=seed)
    oracle_values = []
    for rho in rhos:
        out = oracle_fn(rho)
        if isinstance(out, dict):
            if "z_tilde" in out:
                out = out["z_tilde"]
            elif "oracle_value" in out:
                out = out["oracle_value"]
            else:
                raise KeyError("oracle result requires z_tilde or oracle_value")
        oracle_values.append(float(out))
    diagnostics = preference_regret_from_archive(A_true, rhos, oracle_values, eps_z=eps_z)
    diagnostics["rho_samples"] = rhos.tolist()
    diagnostics["oracle_values"] = oracle_values
    return diagnostics


# Backwards-compatible aliases used by some early M3 drafts.
expected_regret = expected_preference_regret
