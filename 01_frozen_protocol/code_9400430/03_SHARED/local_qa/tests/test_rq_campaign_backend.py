"""Tests for the RQ1/RQ2 campaign backend (no training; CPU-only checks)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

CORE = Path(__file__).resolve().parents[2] / "runtime" / "01_DFL" / "core"
sys.path.insert(0, str(CORE))

from rq_campaign import bindings as B, realdata, scenarios  # noqa: E402

DATA = Path(__file__).resolve().parents[5] / "05_DATA_AND_PREPROCESSING" / "BOUND_SPLITS_CO2MAP_V3"
need_data = pytest.mark.skipif(not (DATA / B.SPLITS["TRAIN"][0]).is_file(), reason="bound data not present")


def test_c_max_is_105_train_max():
    assert B.C_MAX == pytest.approx(1061.7353925221230, abs=1e-9)
    assert B.C_MAX == 1.05 * B.TRAIN_MAX_G_PER_KWH


def test_binding_hash_stable():
    assert B.binding_hash() == B.binding_hash() and len(B.binding_hash()) == 64


@need_data
def test_test_split_is_sealed():
    with pytest.raises(realdata.DataGateError, match="sealed"):
        realdata.load_split(DATA, "TEST")


@need_data
def test_sha_mismatch_fails_closed(tmp_path):
    src = (DATA / B.SPLITS["TRAIN"][0]).read_bytes()
    (tmp_path / B.SPLITS["TRAIN"][0]).write_bytes(src[:-2] + b"9\n")
    with pytest.raises(realdata.DataGateError, match="sha256"):
        realdata.load_split(tmp_path, "TRAIN")


@need_data
def test_windows_and_scale():
    _, tr = realdata.load_split(DATA, "TRAIN")
    _, va = realdata.load_split(DATA, "MODEL_SELECTION_VALIDATION")
    _, ca = realdata.load_split(DATA, "SIGMA_CALIBRATION")
    X, Y, s = realdata.windows(tr)
    assert X.shape == (21841, 24, 3) and Y.shape == (21841, 24, 3)
    np.testing.assert_array_equal(X[1], tr[1:25]); np.testing.assert_array_equal(Y[1], tr[25:49])
    m = realdata.check_pretest_scale(tr, va, ca)
    assert m["TRAIN"] < B.C_MAX and m["VAL"] < B.C_MAX and m["CAL"] < B.C_MAX
    assert realdata.sigma_r(tr) == pytest.approx(128.0004364610851, rel=1e-12)


@need_data
@pytest.mark.parametrize("r", [0, 1, 2])
def test_heldout_region_removes_its_machines(r):
    _, tr = realdata.load_split(DATA, "TRAIN")
    X, Y, _ = realdata.windows(tr)
    full = scenarios.build_scenario("diamond", X[0], Y[0])
    red = scenarios.build_scenario("diamond", X[0], Y[0], heldout_region=r)
    assert len(full.machines) == 6 and len(red.machines) == 4
    assert all(m.region != r for m in red.machines)
    assert [m.id for m in red.machines] == [0, 1, 2, 3]
    keep = [j for j, m in enumerate(full.machines) if m.region != r]
    for i, t in red.workflow.tasks.items():
        assert t.runtime == {nj: full.workflow.tasks[i].runtime[oj] for nj, oj in enumerate(keep)}
    from evaluation.normalization import bounds
    assert red.carbon_budget == pytest.approx(bounds(red)[0])
    assert full.ci_max == B.C_MAX


def test_pto_refuses_without_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    from rq_campaign import pto
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="CPU training is prohibited"):
        pto.require_cuda()


def test_preference_sets_and_test_layout():
    from rq_campaign import evaluate as ev
    h1, h5 = ev.h1_vectors(), ev.h5_vectors()
    assert len(h1) == 128 and len(set(h1)) == 128 and all(abs(sum(v) - 1) < 1e-12 for v in h1)
    assert len(h5) == 84 and all(abs(sum(v) - 1) < 1e-12 for v in h5) and (0.25, 0.25, 0.25, 0.25) not in h5
    assert ev.FIXED_RHO in ev.all_rhos() and len(ev.all_rhos()) == 128 + 84 + 1
    fake = np.ones((8784, 3))
    for H in (24, 72):
        X, Y, s = ev.test_windows(fake, H)
        assert X.shape == (52, 24, 3) and Y.shape == (52, H, 3) and s[1] == 167


def test_forecast_budget_row_cannot_bind():
    """Any c_hat <= C_MAX gives forecast f1 <= C_MAX*U2 = B (oracle independent of c_hat)."""
    from rq_campaign import scenarios
    from evaluation.objectives import direct_f1
    from rq_campaign import _paths
    rng = np.random.default_rng(0)
    for fam in B.WORKFLOWS:
        hi = np.full((24, 3), B.C_MAX)
        sc = scenarios.build_scenario(fam, hi, hi)
        from scheduler.frozen_decoder import decode
        n, m = len(sc.workflow.tasks), len(sc.machines)
        ok = 0
        for _ in range(50):
            z = (list(rng.random(n)), [list(rng.random(m)) for _ in range(n)], list(rng.random(n)))
            s = decode(z, sc)
            if s:
                ok += 1
                assert direct_f1(s, sc) <= sc.carbon_budget + 1e-9
        # wide: random U[0,1] latents rarely decode at H = 24 (decoder non-totality, see D-22)
        assert ok > 0 or fam == "wide", fam


def test_dfl_train_pool_fixed_and_family_balanced():
    from rq_campaign import dfl
    p = dfl.train_pool(21793)
    assert len(p) == dfl.POOL_SIZE and p[0] == 0 and p[-1] == 21792 and np.all(np.diff(p) > 0)
    fams = [B.WORKFLOWS[i % 5] for i in range(len(p))]
    assert min(fams.count(f) for f in B.WORKFLOWS) >= len(p) // 5


def test_dfl_oracle_cache_reuses_only_fixed_keys():
    from rq_campaign import dfl
    cache = {}
    keys = [("TRAIN", 1, "chain", 0, (0.25,) * 4), ("TRAIN", 2, "chain", 0, None)]
    jobs = [("m",) + (0,) * 10 + (None,), ("m",) + (0,) * 10 + (None, (0, 2))]       # 12-tuple frozen, 13-tuple E1
    outs, hits = dfl._with_cache(cache, jobs, keys, lambda js: [{"oracle_rec": {"z": 1}}, {"Q": 1.0}])
    assert hits == 0 and keys[0] in cache and keys[1] not in cache and "oracle_rec" not in outs[0]
    seen = []
    _, hits = dfl._with_cache(cache, jobs, keys, lambda js: seen.extend(js) or [{}, {}])
    assert hits == 1 and seen[0][11] == {"z": 1} and len(seen[0]) == 12
    assert seen[1][11] is None and seen[1][12] == (0, 2) and len(seen[1]) == 13      # variant survives the cache


def test_evaluate_aggregation_h1_mean_h5_max_and_na_fail_closed(tmp_path):
    import json as _j
    from rq_campaign import evaluate as E
    h1v, h5v = E.h1_vectors(), E.h5_vectors()
    # keys exactly as _run_unit writes them: oracle rho rounded to 12 dp (runs_main), joined by repr
    keys = {",".join(map(repr, rh)): rh for rh in (tuple(round(x, 12) for x in v) for v in E.all_rhos())}
    assert any(",".join(map(repr, v)) not in keys for v in h1v)               # unrounded keys would miss
    units = [{"na": 0, "search_failed": None, "f25": {k: v[0] for k, v in keys.items()},
              "rdep": {k: 1.0 for k in keys}} for _ in range(E.W)]
    e = E.aggregate_model(units, h1v, h5v)
    assert e["h1"] == pytest.approx(np.mean([v[0] for v in h1v])) and e["h5"] == pytest.approx(1.0)
    assert e["h1_rdep"] == 1.0
    units[3]["na"] = 1
    assert E.aggregate_model(units, h1v, h5v)["h1"] is None
    rec = {"method_id": "RMSE_PTO_IDENTICAL_DOWNSTREAM", "heldout_region_index": None, "seed": 42,
           "families": {"chain": {"endpoints": e}}}
    (tmp_path / "a.json").write_text(_j.dumps(rec))
    n = E.build_runs_csv(str(tmp_path), str(tmp_path / "runs.csv"))
    assert n == 3                                     # PtO replicated over the three r blocks


def test_dfl_diagnostic_substreams_separate_namespace():
    from rq_campaign import dfl
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "campaign"))
    from rng_mapping import substream_seed
    assert dfl.substreams("RQ1", 42, "model_init", False, substream_seed) == substream_seed("RQ1", 42, "model_init")
    d = dfl.substreams("RQ2", 1001, "model_init", True, substream_seed)
    assert d != dfl.substreams("RQ2", 1002, "model_init", True, substream_seed)
    frozen = {substream_seed(rq, s, l) for rq in ("RQ1", "RQ2") for s in range(42, 72)
              for l in ("model_init", "minibatch_order", "forecast_noise")}
    assert d not in frozen
    with pytest.raises(ValueError):
        dfl.substreams("RQ1", 50, "model_init", True, substream_seed)


def test_amendment_a1_resolve_warm(tmp_path):
    import hashlib, json, pytest
    from rq_campaign.dfl import resolve_warm
    (tmp_path / "seed42").mkdir()
    ck = tmp_path / "seed42" / "selected_checkpoint.pt"; ck.write_bytes(b"pto42")
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"sha256": {"seed42": hashlib.sha256(b"pto42").hexdigest()}}))
    assert resolve_warm({}, 42, False) == (None, None)                       # frozen path untouched
    a, w = resolve_warm({"amendment": "A1", "warm_dir": str(tmp_path)}, 42, False)
    assert a == "A1" and w.endswith("selected_checkpoint.pt")
    for cfg, seed, diag in [({"amendment": "A1", "warm_dir": str(tmp_path)}, 1001, False),
                            ({"amendment": "A1", "warm_dir": str(tmp_path)}, 42, True),
                            ({"amendment": "A2"}, 42, False),
                            ({"warm_start": str(ck)}, 42, False)]:
        with pytest.raises(SystemExit):
            resolve_warm(cfg, seed, diag)
    ck.write_bytes(b"tampered")
    with pytest.raises(SystemExit):
        resolve_warm({"amendment": "A1", "warm_dir": str(tmp_path)}, 42, False)



@need_data
def test_e1_region_variants_and_frozen_equivalence():
    _, tr = realdata.load_split(DATA, "TRAIN")
    X, Y, _ = realdata.windows(tr)
    for r in (None, 0, 1, 2):                                   # regions=(0,1,2) is exactly the frozen problem
        a = scenarios.build_scenario("wide", X[0], Y[0], heldout_region=r)
        b = scenarios.build_scenario("wide", X[0], Y[0], heldout_region=r, regions=(0, 1, 2))
        assert [m.region for m in a.machines] == [m.region for m in b.machines]
        assert all(a.workflow.tasks[i].runtime == b.workflow.tasks[i].runtime for i in a.workflow.tasks)
    v = scenarios.build_scenario("wide", X[0], Y[0], regions=(0, 2))
    assert {m.region for m in v.machines} == {0, 2} and [m.id for m in v.machines] == list(range(len(v.machines)))
    s1 = scenarios.build_scenario("wide", X[0], Y[0], regions=(0, 2), heldout_region=2)
    assert {m.region for m in s1.machines} == {0}
    with pytest.raises(ValueError):
        scenarios.build_scenario("wide", X[0], Y[0], regions=(0,), heldout_region=0)
    with pytest.raises(ValueError):
        scenarios.build_scenario("wide", X[0], Y[0], regions=(3,))


def test_amendment_a2_admission_rule():
    from rq_campaign import evaluate as E
    base = {"status": "OPTIMAL", "accepted_for_regret": False, "z_tilde": 0.3526055963,
            "UB": 0.3526055963, "LB": 0.3526051118, "relative_gap": 1.37e-6}
    prim, sens = E.a2_admit(base)
    assert prim["accepted_for_regret"] and prim["z_tilde"] == base["UB"] and prim["a2"] == "UB"
    assert sens["accepted_for_regret"] and sens["z_tilde"] == base["LB"] and sens["a2"] == "LB"
    assert not base["accepted_for_regret"]                                   # input record not mutated
    acc = dict(base, accepted_for_regret=True, relative_gap=0.0)
    assert E.a2_admit(acc) is None                                           # frozen-accepted: untouched
    assert E.a2_admit(dict(base, relative_gap=1.01e-5)) is None              # above A2_MAX_GAP -> NA
    assert E.a2_admit(dict(base, status="EXCEPTION")) is None
    assert E.a2_admit(dict(base, LB=0.4)) is None                            # LB > UB
    assert E.a2_admit(dict(base, UB=float("nan"))) is None
    assert E.a2_admit({}) is None
    ok = {(1.0, 0.0, 0.0, 0.0): acc, (0.0, 1.0, 0.0, 0.0): base, (0.0, 0.0, 1.0, 0.0): {}}
    m = E.apply_a2(ok)
    assert m[(1.0, 0.0, 0.0, 0.0)] is acc and m[(0.0, 0.0, 1.0, 0.0)] == {}
    assert m[(0.0, 1.0, 0.0, 0.0)]["_a2_lb"]["z_tilde"] == base["LB"]


def test_amendment_a2_aggregation_and_lb_table(tmp_path):
    import csv as _c
    import json as _j
    from rq_campaign import evaluate as E
    h1v, h5v = E.h1_vectors(), E.h5_vectors()
    # keys exactly as _run_unit writes them: oracle rho rounded to 12 dp (runs_main), joined by repr
    keys = {",".join(map(repr, rh)): rh for rh in (tuple(round(x, 12) for x in v) for v in E.all_rhos())}
    assert any(",".join(map(repr, v)) not in keys for v in h1v)               # unrounded keys would miss
    units = [{"na": 0, "search_failed": None, "f25": {k: 0.1 for k in keys},
              "rdep": {k: 0.2 for k in keys}} for _ in range(E.W)]
    frozen = E.aggregate_model(units, h1v, h5v)
    assert "a2_records" not in frozen and "h1_a2lb" not in frozen            # no A2 records: frozen output
    k0 = E.rho_key(h1v[0]); assert k0 in keys
    units[7]["a2"] = {k0: {"f25_lb": 0.1 + 128 * E.W * 1e-3, "rdep_lb": 0.2}}
    e = E.aggregate_model(units, h1v, h5v)
    assert e["h1"] == pytest.approx(0.1) and e["a2_records"] == 1
    assert e["h1_a2lb"] == pytest.approx(0.1 + 1e-3)                          # only that rho/window moves
    assert e["h5_a2lb"] == pytest.approx(e["h5"])                             # Dirichlet rho: H5 unaffected
    rec = {"method_id": "RQ1_PARETO_DFL_HV", "heldout_region_index": 0, "seed": 42, "amendment": "A2",
           "families": {"chain": {"endpoints": e}}}
    (tmp_path / "a.json").write_text(_j.dumps(rec))
    E.build_runs_csv(str(tmp_path), str(tmp_path / "ub.csv"))
    E.build_runs_csv(str(tmp_path), str(tmp_path / "lb.csv"), "LB")
    ub = next(_c.DictReader(open(tmp_path / "ub.csv"))); lb = next(_c.DictReader(open(tmp_path / "lb.csv")))
    assert float(ub["h1_expected_regret"]) == pytest.approx(0.1)
    assert float(lb["h1_expected_regret"]) == pytest.approx(0.1 + 1e-3)
    assert ub["amendment"] == "A2" and ub["a2_records"] == "1"
    with pytest.raises(ValueError):
        E.build_runs_csv(str(tmp_path), str(tmp_path / "x.csv"), "MID")


def test_pto_scheduler_seed_tag_is_valid():
    from rq_campaign import evaluate as E
    from rq_campaign.dfl import _sub
    assert E.PTO_RTAG not in (0, 1, 2)
    seeds = {_sub(123, 7_000_001, 0, t, 5) for t in (0, 1, 2, E.PTO_RTAG)}
    assert len(seeds) == 4
