import numpy as np

from experiments.dfl_smoke import build_tiny
from optimization.carbonlgmh_scheduler import CarbonLGMHScheduler, HybridConfig
from scheduler.state import check_constraints


def _run(seed):
    sc = build_tiny()
    cfg = HybridConfig(population_size=4, iterations=5, max_initial_attempts=500)
    result = CarbonLGMHScheduler(sc, cfg, seed=seed).run()
    return sc, result


def test_m4_hybrid_has_all_three_phases_and_feasible_archive():
    sc, result = _run(42)
    phases = [h["phase"] for h in result.history]
    assert "GJO" in phases
    assert "LEVY" in phases
    assert "JAYA" in phases
    assert result.archive
    assert all(not check_constraints(e.schedule, sc, forecast=True) for e in result.archive)
    assert all(np.isfinite(e.objective).all() for e in result.archive)


def test_m4_hybrid_reproducible_for_same_seed():
    _, a = _run(42)
    _, b = _run(42)
    assert len(a.archive) == len(b.archive)
    assert a.decoder_evaluations == b.decoder_evaluations
    for x, y in zip(a.archive, b.archive):
        assert np.array_equal(x.z, y.z)
        assert np.allclose(x.objective, y.objective)
        assert np.allclose(x.normalized, y.normalized)
