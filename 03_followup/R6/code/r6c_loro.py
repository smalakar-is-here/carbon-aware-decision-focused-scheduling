#!/usr/bin/env python3
"""R6-C: bug-fixed leave-one-region-out (LORO) transfer.

R5-C.2 defect (diagnosed from the R5 code): the held-out instances tile all 6 VM columns from ONE region, but every
learned R5 model is multivariate with VM column j bound to region (j mod R) of its training tiling. Feeding six columns
of one region breaks that input alignment (learned forecasts under-predicted by 163-285 gCO2/kWh, 0% feasible), while
Persistence (column-wise) was unaffected.

Fix: a region-agnostic PER-SLOT forecaster. One shared univariate model maps a 24-h history of ONE VM column to its next
24 h; it is applied column by column, so learned models and Persistence see exactly the same region-to-VM alignment.
Training samples = every VM column (6 phase-shifted copies, roll 3*j as in the R1 tiling) of the TRAIN_FIT windows of
the training regions. Held-out instances: the R5 single-region tiling of the held-out region (VM j <- roll(series, 3j)).
Models: univariate LSTM (R1 architecture with num_vms = 1, R1 recipe), univariate ridge (alpha by VAL_CAL MSE),
both PtO, plus one-sided split-conformal margins (alpha = 0.05) fitted on training-region VAL_CAL residuals per VM column.
'indist' = the same univariate models trained on all three regions (includes the target region's TRAIN_FIT windows).
Sanity gate (before full scoring): every learned LORO arm must reach > 0% feasibility on the held-out region's VAL_CAL
windows (pooled over the 12 binding cells); a region that fails is recorded (r6c_sanity_FAILED.json) and its full
scoring is skipped (no tuning, no retry); the other regions continue. Scored on the EVAL windows of the held-out region, 12 binding cells, strict J_ceil, rel_tol_1e-09.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r6_common as R  # noqa: E402
import r6a_score as A  # noqa: E402

C = R.C


def per_slot(X):
    """(W, L, M) -> (W*M, L, 1) column samples."""
    return np.ascontiguousarray(np.transpose(X, (0, 2, 1)).reshape(-1, X.shape[1], 1))


def from_slots(Z, M):
    """(W*M, H, 1) -> (W, H, M)."""
    return np.transpose(Z.reshape(-1, M, Z.shape[1]), (0, 2, 1))


def ridge_uni(X_fit, Y_fit, X_val, Y_val, X_list):
    """Univariate copy of r5_common.ridge_fit_predict (same alpha grid, same VAL MSE selection), output (n, H, 1)."""
    xm, xs = float(np.mean(X_fit)), float(np.std(X_fit) + 1e-6)
    ys = float(np.mean(Y_fit) + 1e-6)
    f = lambda X: np.concatenate([((X - xm) / xs).reshape(len(X), -1), np.ones((len(X), 1))], axis=1)  # noqa: E731
    F, T = f(X_fit), (Y_fit / ys).reshape(len(Y_fit), -1)
    best = None
    for al in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        reg = al * np.eye(F.shape[1])
        reg[-1, -1] = 0.0
        W = np.linalg.solve(F.T @ F + reg, F.T @ T)
        mv = float(np.mean((f(X_val) @ W * ys - Y_val.reshape(len(Y_val), -1)) ** 2))
        if best is None or mv < best[0]:
            best = (mv, al, W)
    _, al, W = best
    return [np.clip((f(X) @ W * ys).reshape(len(X), C.HORIZON, 1), C.CLIP_LO, C.CLIP_HI) for X in X_list], al


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--workers", type=int, default=R.default_workers())
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    seeds, topos, regions, epochs = C.SEEDS, C.TOPOLOGIES, C.REGIONS, C.EPOCHS
    gam = R.GAMMAS_A
    if a.smoke_test:
        seeds, topos, regions, epochs, gam = [42], ["diamond"], ["BB"], 2, [0.10]
    S = len(seeds)
    M = C.NUM_VMS
    tiled = {r: C.load_region_subset(a.co2map_csv, [r]) for r in C.REGIONS}   # (X, Y) single-region tilings
    n = len(tiled[C.REGIONS[0]][0])
    n_fit, split_idx = C.split_indices(n)
    FIT, VAL, EV = slice(0, n_fit), slice(n_fit, split_idx), slice(split_idx, n)
    ne = n - split_idx if not a.smoke_test else 3
    EVn = slice(split_idx, split_idx + ne)

    def samples(regs, sl):
        X = np.concatenate([per_slot(tiled[r][0][sl]) for r in regs])
        Y = np.concatenate([per_slot(tiled[r][1][sl]) for r in regs])
        return X, Y

    def lstm_factory():
        return C.p2b.CarbonLSTMForecaster(num_vms=1, hidden_dim=C.HIDDEN, horizon=C.HORIZON)

    def fit_family(train_regs):
        """returns dict name -> function(region) -> predictions (S, n, H, M) for the region's full tiling, plus
        conformal q per seed (per VM column) from training-region VAL_CAL residuals"""
        Xf, Yf = samples(train_regs, FIT)
        Xv, Yv = samples(train_regs, VAL)
        models = [R.cuda_retry(R.train_model_n, lstm_factory, "mse", Xf, Yf, None, 0.0, s, epochs=epochs) for s in seeds]
        fam = {}

        def lstm_pred(reg):
            return np.stack([from_slots(C.predict(m, per_slot(tiled[reg][0])), M) for m in models])

        def ridge_pred(reg):
            (o,), al = ridge_uni(Xf, Yf, Xv, Yv, [per_slot(tiled[reg][0])])
            fam["ridge_alpha"] = al
            return np.repeat(from_slots(o, M)[None], S, axis=0)

        for name, fn in (("lstm", lstm_pred), ("ridge", ridge_pred)):
            full = {r: fn(r) for r in C.REGIONS}
            # conformal q per seed, per VM column, from residuals pooled over the TRAINING regions' VAL_CAL windows
            qs = []
            for s in range(S):
                pc = np.concatenate([full[r][s][VAL] for r in train_regs])
                yc = np.concatenate([tiled[r][1][VAL] for r in train_regs])
                qs.append(C.conformal_q(pc, yc, 0.05))
            fam[name] = (full, qs)
        fam["n_train_samples"] = int(len(Xf))
        return fam

    results, sanity, fm_all, failed = {}, {}, {}, {}
    indist = fit_family(list(C.REGIONS))
    for held in regions:
        train_regs = [r for r in C.REGIONS if r != held]
        loro = fit_family(train_regs)
        Yh = tiled[held][1]
        pers = np.repeat(C.persistence(tiled[held][0])[None], S, axis=0)

        def arms(sl):
            d = {"persistence": pers[:, sl]}
            for tag, fam in (("indist", indist), ("loro", loro)):
                for mdl in ("lstm", "ridge"):
                    full, qs = fam[mdl]
                    d[f"{tag}_{mdl}"] = full[held][:, sl]
                    d[f"{tag}_{mdl}_conf0.05"] = np.stack([C.apply_margin(full[held][s][sl], qs[s]) for s in range(S)])
            return d

        # ---- sanity gate on held-out VAL_CAL windows (all 12 binding cells, pooled)
        pv = arms(VAL)
        R.set_globals(preds={"val": {t: pv for t in topos}}, truth={"val": Yh[VAL]}, bases={t: C.base_instance(t) for t in topos})
        nv = split_idx - n_fit if not a.smoke_test else 3
        rv = R.run_pool(R.score_job, [("val", t, g, i) for t in topos for g in gam for i in range(nv)], a.workers)
        feas = {arm: float(np.mean([r["feasible"] for r in rv if r["arm"] == arm])) for arm in pv}
        sanity[held] = feas
        print(f"[R6-C] sanity held={held} VAL feasibility: {json.dumps({k: round(v, 3) for k, v in feas.items()})}", flush=True)
        bad = [k for k, v in feas.items() if k.startswith("loro_") and v <= 0.0]
        if bad:
            failed[held] = bad
            (out / "r6c_sanity_FAILED.json").write_text(json.dumps({"failed": failed, "val_feasibility": sanity}, indent=1), encoding="utf-8")
            print(f"[R6-C] sanity gate FAILED for held={held}: {bad} -> full scoring of this region SKIPPED", flush=True)
            if not a.smoke_test:
                continue

        # ---- full scoring on held-out EVAL windows
        pe = {t: arms(EVn) for t in topos}
        R.set_globals(preds={f"loro_{held}": pe}, truth={f"loro_{held}": Yh[EVn]}, bases={t: C.base_instance(t) for t in topos})
        rows = R.run_pool(R.score_job, [(f"loro_{held}", t, g, i) for t in topos for g in gam for i in range(ne)], a.workers)
        armlist = list(pe[topos[0]].keys())
        res = {"vs_persistence": R.experiment(rows, f"loro_{held}", topos, gam, armlist, "persistence", S, ne)}
        for mdl in ("lstm", "ridge", "lstm_conf0.05", "ridge_conf0.05"):   # transfer gap: LORO vs in-distribution
            res[f"transfer_{mdl}"] = R.experiment(rows, f"loro_{held}", topos, gam, [f"indist_{mdl}", f"loro_{mdl}"], f"indist_{mdl}", S, ne)
        fm = {arm: {"bias": float(np.mean([C.forecast_metrics(pe[topos[0]][arm][s], Yh[EVn])["bias"] for s in range(S)])),
                    "rmse": float(np.mean([C.forecast_metrics(pe[topos[0]][arm][s], Yh[EVn])["rmse"] for s in range(S)]))} for arm in armlist}
        fm_all[held] = fm
        results[held] = {"train_regions": train_regs, "n_train_samples": loro["n_train_samples"],
                         "ridge_alpha_loro": loro.get("ridge_alpha"), "results": res}
        A.write_rows(out / f"r6c_rows_{held}.csv.gz", rows)
        print(f"[R6-C] held={held} scored {len(rows)} rows ({time.perf_counter() - t0:.0f} s)", flush=True)
    payload = {"experiment": "R6-C", "smoke_test": a.smoke_test, "seeds": seeds, "topologies": topos, "gammas": gam,
               "regions": regions, "design": __doc__, "sanity_val_feasibility": sanity, "sanity_failed_regions_skipped": failed, "forecast_metrics_eval": fm_all,
               "ridge_alpha_indist": indist.get("ridge_alpha"), "results": results, "elapsed_s": round(time.perf_counter() - t0, 1)}
    (out / "r6c_results.json").write_text(json.dumps(payload, indent=1, default=list), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
