"""R6 shared library (Tier-2 vNext, H200_RUN_2026-12-18_R6_BESTPAPER_CLOSEOUT).

Builds on byte-identical copies of the R5 library (r5_common.py), the R1 modules, r2_common.py, the R2 strict
scorer (p2_2b_r2_nonrewarded.score_strict = non-rewarded J_ceil) and the R4 pairwise tie-break. Nothing in those
files is edited; new behaviour lives only here.

Deterministic evaluation conventions (all R6 modules):
  * forecasts: CPU FP64 single-thread inference (R1 predict_deterministic_cpu_fp64_1t);
  * tie rule: rel_tol_1e-09 (R4 lex_pairwise installed in every scoring worker; verified per row);
  * scoring: strict non-rewarded J_ceil (R2 score_strict), except the explicit R6-G soft-penalty sweep;
  * statistics: two-sided paired Wilcoxon signed-rank + Holm at 0.05 across the cells of one family.
"""
from __future__ import annotations

import math
import os
import pathlib
import statistics
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r5_common as C  # noqa: E402

rc, p21, p22, p2b, r2 = C.rc, C.p21, C.p22, C.p2b, C.r2
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

TIE_RULE = "rel_tol_1e-09"
GAMMAS_A = [0.05, 0.10, 0.15]
GAMMAS_C = [0.02, 0.05, 0.10, 0.15, 0.25, 0.40]
PREF = p2b.PREFERENCE_GRID


def install_tie_rule():
    import p2_2_r4_pairwise as r4p
    r4p.install("tiebreak")
    return p22.lexicographic_compare.__name__


def default_workers() -> int:
    return max(1, (os.cpu_count() or 1) - 4)


# ----------------------------------------------------------------------------- rich strict scoring
def rich_score(cand, true_inst, budget, bank, t_ub) -> Dict[str, object]:
    """R2 score_strict plus the per-preference raw objective J(pi; c, w) and oracle J_o(w) needed for the R6-G
    soft-penalty sweep (computed with the same j_norm and the same bank normalisation)."""
    sc = r2.score_strict(cand, true_inst, budget, bank, t_ub)
    oracle_by_w, tmin, tmax, emin, emax = bank
    t_span, e_span = max(tmax - tmin, 1e-9), max(emax - emin, 1e-9)
    out = dict(sc)
    for k, (wt, we) in enumerate(PREF):
        o = oracle_by_w[(wt, we)]
        out[f"j_o{k}"] = r2.j_norm(o.makespan, o.carbon_gco2e, wt, we, tmin, t_span, emin, e_span)
        out[f"j_raw{k}"] = r2.j_norm(sc["realised_makespan_s"], sc["realised_carbon_gco2e"], wt, we, tmin, t_span, emin, e_span)
    out["viol_rel"] = max(0.0, sc["realised_carbon_gco2e"] - budget) / budget if budget > 0 else 0.0
    return out


def soft_r_bar(row: Dict[str, object], beta: float) -> float:
    """R6-G: J_soft(beta) = J(pi; c, w) + beta * max(0, E - B)/B ; beta = inf -> strict J_ceil (R2 score_strict).
    Regret = mean_w max(0, J_soft - J_o(w)). Feasible schedules: identical to the strict score for every beta."""
    if math.isinf(beta):
        return float(row["r_bar"])
    pen = beta * float(row["viol_rel"])
    return statistics.mean(max(0.0, float(row[f"j_raw{k}"]) + pen - float(row[f"j_o{k}"])) for k in range(len(PREF)))


# ----------------------------------------------------------------------------- scoring pool
_G: Dict[str, object] = {}


def set_globals(**kw):
    _G.clear()
    _G.update(kw)


def _instance(key, topo, gamma, i):
    y = _G["truth"][key][i]
    base = _G["bases"][topo]
    true_inst = p2b.replace_instance_carbon(base, y)
    c_low, c_high = p21.compute_carbon_bounds(true_inst)[:2]
    budget = c_low + gamma * max(0.0, c_high - c_low)
    return base, true_inst, budget


def score_job(job):
    """job = (dataset_key, topo, gamma, window). Same decision rule as R5 (CA-HEFT(0.5) on the forecast instance,
    budget from the TRUE instance), rel_tol_1e-09 tie rule, rich strict score."""
    rule = install_tie_rule()
    key, topo, gamma, i = job
    base, true_inst, budget = _instance(key, topo, gamma, i)
    bank = p2b.build_oracle_bank(true_inst, budget)
    t_ub = rc.makespan_upper_bound(true_inst)
    rows = []
    only = _G.get("arms_for_gamma", {}).get((key, gamma))
    for arm, arr in _G["preds"][key][topo].items():
        if only is not None and arm not in only:
            continue
        for s in range(arr.shape[0]):
            hat = p2b.replace_instance_carbon(base, arr[s, i])
            sched = p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat, budget)
            sc = rich_score(sched, true_inst, budget, bank, t_ub)
            rows.append({"set": key, "topology": topo, "gamma": gamma, "window": i, "seed_idx": s, "arm": arm,
                         "budget": budget, "t_ub": t_ub, "tie_rule": rule,
                         "assignment": "".join(str(v) for v in sched.assignment), **sc})
    return rows


def run_pool(fn, jobs, workers: int, chunks: int = 2):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as pool:
        out = pool.map(fn, jobs, chunksize=chunks)
    return [r for chunk in out for r in chunk]


# ----------------------------------------------------------------------------- statistics
def seedavg_cell(rows_idx, set_key, topo, gamma, arms, ref, n_seeds, n_windows):
    """Seed-averaged independent-window test: per EVAL window average R_bar over seeds, then paired Wilcoxon over
    the n_windows independent windows (n = 29 per cell on TRAIN EVAL)."""
    out = {"set": set_key, "topology": topo, "gamma": gamma, "n_windows": n_windows}

    def wavg(arm, w):
        return statistics.mean(rows_idx[(set_key, topo, gamma, w, s, arm)]["r_bar"] for s in range(n_seeds))

    ref_w = [wavg(ref, w) for w in range(n_windows)]
    for arm in arms:
        a_w = [wavg(arm, w) for w in range(n_windows)]
        out[f"{arm}__r_bar_seedavg"] = statistics.mean(a_w)
        if arm == ref:
            continue
        d = [a - b for a, b in zip(a_w, ref_w)]
        out[f"{arm}__d_r_bar"] = statistics.mean(d)
        out[f"{arm}__wlt"] = list(rc.wlt(d))
        out[f"{arm}__p_raw"] = rc.wilcoxon_p(d)
    return out


def holm_family(cells, arms, ref, key="p"):
    for arm in arms:
        if arm == ref:
            continue
        adj = rc.holm([c[f"{arm}__{key}_raw"] for c in cells])
        for c, p in zip(cells, adj):
            c[f"{arm}__{key}_holm"] = p


def count_sig(cells, arm, key="p"):
    better = sum(c[f"{arm}__d_r_bar"] < 0 and c[f"{arm}__{key}_holm"] < 0.05 for c in cells)
    worse = sum(c[f"{arm}__d_r_bar"] > 0 and c[f"{arm}__{key}_holm"] < 0.05 for c in cells)
    return better, worse


def index_rows(rows):
    return {(r["set"], r["topology"], r["gamma"], r["window"], r["seed_idx"], r["arm"]): r for r in rows}


def experiment(rows, set_key, topos, gammas, arms, ref, n_seeds, n_windows):
    """Pooled (n = n_seeds * n_windows pairs per cell; R5 convention) AND seed-averaged (n = n_windows) families,
    each Holm-corrected across its cells."""
    cells = [C.cell_stats(rows, set_key, t, g, arms, ref, n_seeds, n_windows) for t in topos for g in gammas]
    C.holm_cells(cells, arms, ref)
    pooled = C.pooled_summary(cells, rows, set_key, arms, ref, n_seeds)
    idx = index_rows([r for r in rows if r["set"] == set_key])
    sa = [seedavg_cell(idx, set_key, t, g, arms, ref, n_seeds, n_windows) for t in topos for g in gammas]
    holm_family(sa, arms, ref)
    sa_summary = {}
    for arm in arms:
        if arm == ref:
            continue
        b, w = count_sig(sa, arm)
        sa_summary[arm] = {"cells_sig_better_holm05": b, "cells_sig_worse_holm05": w, "n_cells": len(sa),
                           "wlt_windows": [sum(c[f"{arm}__wlt"][j] for c in sa) for j in range(3)],
                           "mean_d_r_bar": statistics.mean(c[f"{arm}__d_r_bar"] for c in sa)}
    return {"cells_pooled": cells, "pooled": pooled, "cells_seedavg": sa, "seedavg_summary": sa_summary,
            "ref": ref, "arms": arms, "n_seeds": n_seeds, "n_windows": n_windows,
            "n_pairs_per_cell_pooled": n_seeds * n_windows, "n_per_cell_seedavg": n_windows}


# ----------------------------------------------------------------------------- generic trainer with num_vms
def train_model_n(factory, loss: str, X_train, Y_train, energy_mat, lam, seed, epochs=C.EPOCHS, lr=C.LR,
                  device_str="cuda", fy_sigma=0.05, fy_samples=16):
    """Exact mirror of r5_common.train_model (itself a mirror of the R1 trainer) for a model built by `factory()` (any
    number of VM columns). The model is constructed AFTER set_seeds, at the same point as in r5_common.train_model, so
    initial weights are identical. FP32 on the GPU with allow_tf32=False; returns a float64 CPU model."""
    use_cuda = device_str == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    C.set_seeds(seed, device, "fp32")
    x_mean = float(np.mean(X_train))
    x_std = float(np.std(X_train) + 1e-6)
    y_scale = float(np.mean(Y_train) + 1e-6)
    X_t = torch.tensor((X_train - x_mean) / x_std, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y_train / y_scale, dtype=torch.float32, device=device)
    model = factory().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    warm = epochs // 3 if loss in ("spo", "fy") else epochs
    rng = np.random.default_rng(10_000 + seed)
    nv = Y_train.shape[2]
    denom = (y_scale * float(np.sum(energy_mat) / nv) + 1e-6) if energy_mat is not None else 1.0
    t0 = time.perf_counter()
    final = 0.0
    for ep in range(epochs):
        opt.zero_grad()
        pred = model(X_t)
        l_mse = mse(pred, Y_t)
        if loss == "mse" or ep < warm:
            l = l_mse
        else:
            c_hat = torch.clamp(pred, min=0.05).mean(dim=1) * y_scale
            c_true = Y_t.mean(dim=1) * y_scale
            if loss == "spo":
                l_dfl = p2b._SPOPlusAutogradFn.apply(c_hat, c_true, energy_mat)
            else:
                l_dfl = C._FYPerturbedFn.apply(c_hat, c_true, energy_mat, fy_sigma * y_scale, fy_samples, rng)
            l = l_dfl / denom + lam * l_mse
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        final = float(l.detach().cpu().item())
    if use_cuda:
        torch.cuda.synchronize()
    return {"model": model.to(device="cpu", dtype=torch.float64).eval(), "x_mean": x_mean, "x_std": x_std,
            "y_scale": y_scale, "train_sec": time.perf_counter() - t0, "final_loss": final, "device_used": str(device),
            "loss": loss, "lam": lam, "seed": seed}


def cuda_retry(fn, *args, tries=6, wait=60, **kw):
    """The GPU slice is shared: on a CUDA OOM wait and retry on the GPU (never silently fall back to the CPU)."""
    for k in range(tries):
        try:
            return fn(*args, **kw)
        except torch.cuda.OutOfMemoryError:  # pragma: no cover - depends on other tenants
            torch.cuda.empty_cache()
            print(f"[R6] CUDA OOM (attempt {k + 1}/{tries}); waiting {wait} s", flush=True)
            time.sleep(wait)
    raise SystemExit("CUDA OOM persisted; aborting rather than changing device")


# ----------------------------------------------------------------------------- R6-F exact CP-SAT decision rule
def cpsat_schedule(hat, budget, det_time=10.0, wall_cap=120.0, q_t=0.01, u_c=1e-8, hint=None, objective_w=(0.5, 0.5)):
    """Exact (up to 0.01 s time and 1e-8 g carbon quantisation) CP-SAT model of the R1 evaluate_assignment semantics on
    the FORECAST instance `hat`:
      * decision: task -> VM assignment x;
      * timing: non-delay list schedule in the R1 topological order: start_k = max(0, finish of every earlier task on the
        same VM, finish_p + comm_pk * [VM(p) != VM(k)] for every predecessor p) -> AddMaxEquality (exact semantics);
      * carbon: power_m * sum over the 24 forecast slots of overlap([start, finish], slot) * c_hat[slot, m]; times past
        the last slot use the last slot (R1 clamp);
      * constraint: forecast carbon <= B (B from the TRUE instance, as for CA-HEFT);
      * objective: J(w = 0.5/0.5) normalised with the oracle bank of the FORECAST instance (no truth information).
    Deterministic: one search worker, fixed seed, max_deterministic_time. Returns (assignment, info)."""
    from ortools.sat.python import cp_model

    topo = p21.topological_order(hat)
    pos = {t: n for n, t in enumerate(topo)}
    N, M = hat.num_tasks, hat.num_vms
    slot = hat.slot_sec
    n_slots = len(hat.vms[0].carbon_trace)
    t_ub = rc.makespan_upper_bound(hat)
    H = int(math.ceil(t_ub / q_t)) + 10
    d = [[max(1, int(round(p21.task_execution_time(hat.tasks[k], hat.vms[m]) / q_t))) for m in range(M)] for k in range(N)]
    bw = min(vm.bandwidth_mbps for vm in hat.vms)
    comm = {(p, k): int(round(hat.tasks[k].data_in.get(p, 0.0) * 8.0 / bw / q_t)) for k in range(N) for p in hat.tasks[k].predecessors}
    bank_hat = p2b.build_oracle_bank(hat, budget)
    _, tmin, tmax, emin, emax = bank_hat
    t_span, e_span = max(tmax - tmin, 1e-9), max(emax - emin, 1e-9)

    m_ = cp_model.CpModel()
    x = [[m_.NewBoolVar(f"x{k}_{m}") for m in range(M)] for k in range(N)]
    for k in range(N):
        m_.AddExactlyOne(x[k])
    s = [m_.NewIntVar(0, H, f"s{k}") for k in range(N)]
    f = [m_.NewIntVar(0, H, f"f{k}") for k in range(N)]
    for k in range(N):
        m_.Add(f[k] == s[k] + sum(d[k][m] * x[k][m] for m in range(M)))
    same = {}
    for a in range(N):
        for b in range(a + 1, N):
            j, k = topo[a], topo[b]
            sm = m_.NewBoolVar(f"sm{j}_{k}")
            zs = []
            for m in range(M):
                z = m_.NewBoolVar("")
                m_.AddBoolAnd([x[j][m], x[k][m]]).OnlyEnforceIf(z)
                m_.AddBoolOr([x[j][m].Not(), x[k][m].Not(), z])
                zs.append(z)
            m_.Add(sm == sum(zs))
            same[(j, k)] = same[(k, j)] = sm
    zero = m_.NewConstant(0)
    for b in range(N):
        k = topo[b]
        terms = [zero]
        for a in range(b):
            j = topo[a]
            v = m_.NewIntVar(0, H, "")
            m_.Add(v == f[j]).OnlyEnforceIf(same[(j, k)])
            m_.Add(v == 0).OnlyEnforceIf(same[(j, k)].Not())
            terms.append(v)
        for p in hat.tasks[k].predecessors:
            c = comm[(p, k)]
            v = m_.NewIntVar(0, H + c, "")
            m_.Add(v == f[p] + c - c * same[(p, k)])
            terms.append(v)
        m_.AddMaxEquality(s[k], terms)
    # carbon (integer units of u_c grams)
    E_terms = []
    coef = [[int(round(hat.vms[m].power_kw * hat.vms[m].carbon_trace[sg] * q_t / 3600.0 / u_c)) for sg in range(n_slots)] for m in range(M)]
    for k in range(N):
        for sg in range(n_slots):
            b0 = int(round(sg * slot / q_t))
            e0 = int(round((sg + 1) * slot / q_t)) if sg < n_slots - 1 else H + 1
            mn = m_.NewIntVar(0, H + 1, "")
            m_.AddMinEquality(mn, [f[k], m_.NewConstant(e0)])
            mx = m_.NewIntVar(0, H + 1, "")
            m_.AddMaxEquality(mx, [s[k], m_.NewConstant(b0)])
            df = m_.NewIntVar(-(H + 1), H + 1, "")
            m_.Add(df == mn - mx)
            ov = m_.NewIntVar(0, H + 1, "")
            m_.AddMaxEquality(ov, [df, zero])
            for m in range(M):
                if coef[m][sg] == 0:
                    continue
                y = m_.NewIntVar(0, H + 1, "")
                m_.Add(y == ov).OnlyEnforceIf(x[k][m])
                m_.Add(y == 0).OnlyEnforceIf(x[k][m].Not())
                E_terms.append(coef[m][sg] * y)
    E = sum(E_terms)
    cap = int(math.floor(budget / u_c))
    T = m_.NewIntVar(0, H, "T")
    m_.AddMaxEquality(T, f)
    wt, we = objective_w
    aT = wt * q_t / t_span
    aE = we * u_c / e_span
    K = 1e4 / min(aT, aE)
    m_.Minimize(int(round(aT * K)) * T + int(round(aE * K)) * E)
    if hint is not None:
        for k in range(N):
            for m in range(M):
                m_.AddHint(x[k][m], 1 if hint[k] == m else 0)

    def solve(model):
        sv = cp_model.CpSolver()
        sv.parameters.num_search_workers = 1
        sv.parameters.random_seed = 0
        sv.parameters.max_deterministic_time = float(det_time)
        sv.parameters.max_time_in_seconds = float(wall_cap)
        st = sv.Solve(model)
        return sv, st

    use_budget = m_.NewBoolVar("use_budget")
    m_.Add(E <= cap).OnlyEnforceIf(use_budget)
    m_.AddAssumption(use_budget)   # phase 1: forecast budget enforced; released (ClearAssumptions) only if infeasible
    t0 = time.perf_counter()
    sv, st = solve(m_)
    status = sv.StatusName(st)
    info = {"status": status, "wall_s": time.perf_counter() - t0, "det_time": det_time,
            "objective": sv.ObjectiveValue() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
            "bound": sv.BestObjectiveBound() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None}
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        assign = [next(m for m in range(M) if sv.Value(x[k][m])) for k in range(N)]
        info["decision"] = "cpsat"
        info["model_carbon_g"] = sv.Value(E) * u_c
        info["model_makespan_s"] = sv.Value(T) * q_t
    elif st == cp_model.INFEASIBLE:
        # no assignment meets the forecast budget: minimise forecast carbon (feasibility-first, like CA-HEFT's guard)
        m_.ClearAssumptions()
        m_.ClearHints()
        m_.Minimize(E)
        sv, st2 = solve(m_)
        info["second_stage_status"] = sv.StatusName(st2)
        if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            assign = [next(m for m in range(M) if sv.Value(x[k][m])) for k in range(N)]
            info["decision"] = "cpsat_min_forecast_carbon"
        else:
            assign = list(hint) if hint is not None else [0] * N
            info["decision"] = "heft_fallback_no_solution"
    else:
        assign = list(hint) if hint is not None else [0] * N
        info["decision"] = "heft_fallback_unknown"
    ev = p21.evaluate_assignment(hat, assign, budget)
    info["exact_forecast_carbon_g"] = ev.carbon_gco2e
    info["exact_forecast_makespan_s"] = ev.makespan
    info["exact_forecast_feasible"] = bool(ev.feasible)
    info["exact_forecast_J05"] = wt * (ev.makespan - tmin) / t_span + we * (ev.carbon_gco2e - emin) / e_span
    return assign, info


# ----------------------------------------------------------------------------- R6-F provably optimal tier (exhaustive)
def base_instance_n(topo: str, n_tasks: int):
    """Same generator and seed rule as the R5 instances (seed 700 + topology index), different task count."""
    return p21.generate_synthetic_dag(topology=topo, num_tasks=n_tasks, num_vms=C.NUM_VMS, rng_seed=700 + C.TOPOLOGIES.index(topo))


def _cum_integral(trace, slot):
    tr = np.asarray(trace, dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(tr * slot)])          # integral up to each slot boundary
    return tr, cum


def _F(t, tr, cum, slot):
    """Integral of the (clamped) piecewise-constant trace from 0 to t (same clamp as R1 task_carbon_emissions)."""
    n = len(tr)
    sg = np.minimum(np.floor(t / slot).astype(np.int64), n - 1)
    return cum[sg] + (t - sg * slot) * tr[sg]


def enumerate_all(inst, budget, chunk=1 << 20):
    """Vectorised exact evaluation of EVERY assignment (M^N) under the R1 evaluate_assignment semantics (non-delay list
    schedule in topological order; slot-integrated carbon). Returns (makespan, carbon) arrays in assignment-index order
    (base-M digits, task 0 most significant)."""
    topo = p21.topological_order(inst)
    N, M = inst.num_tasks, inst.num_vms
    total = M ** N
    speed = np.array([vm.speed for vm in inst.vms])
    power = np.array([vm.power_kw for vm in inst.vms])
    traces = [_cum_integral(vm.carbon_trace, inst.slot_sec) for vm in inst.vms]
    bw = min(vm.bandwidth_mbps for vm in inst.vms)
    ms_all = np.empty(total)
    e_all = np.empty(total)
    for c0 in range(0, total, chunk):
        idx = np.arange(c0, min(total, c0 + chunk), dtype=np.int64)
        A = np.empty((len(idx), N), dtype=np.int64)
        rem = idx.copy()
        for k in range(N - 1, -1, -1):
            A[:, k] = rem % M
            rem //= M
        vm_ready = np.zeros((len(idx), M))
        fin = np.zeros((len(idx), N))
        carbon = np.zeros(len(idx))
        rows = np.arange(len(idx))
        for tid in topo:
            task = inst.tasks[tid]
            v = A[:, tid]
            dep = np.zeros(len(idx))
            for p in task.predecessors:
                c = task.data_in.get(p, 0.0) * 8.0 / bw if task.data_in.get(p, 0.0) > 0.0 else 0.0
                arr = fin[:, p] + np.where(A[:, p] == v, 0.0, c)
                dep = np.maximum(dep, arr)
            st = np.maximum(vm_ready[rows, v], dep)
            dur = task.work / speed[v]
            ft = st + dur
            fin[:, tid] = ft
            vm_ready[rows, v] = ft
            for m in range(M):
                sel = v == m
                if sel.any():
                    tr, cum = traces[m]
                    carbon[sel] += power[m] / 3600.0 * (_F(ft[sel], tr, cum, inst.slot_sec) - _F(st[sel], tr, cum, inst.slot_sec))
        ms_all[c0:c0 + len(idx)] = fin.max(axis=1)
        e_all[c0:c0 + len(idx)] = carbon
    return ms_all, e_all


def exhaustive_schedule(hat, budget, objective_w=(0.5, 0.5)):
    """Provably optimal decision on the FORECAST instance: argmin J(0.5, 0.5) (forecast-bank normalisation, as CP-SAT)
    over all M^N assignments subject to forecast carbon <= B (+1e-9, R1 feasibility test); if no assignment meets the
    forecast budget: argmin forecast carbon. Ties -> smallest assignment index. Verified with R1 evaluate_assignment."""
    N, M = hat.num_tasks, hat.num_vms
    t0 = time.perf_counter()
    ms, e = enumerate_all(hat, budget)
    _, tmin, tmax, emin, emax = p2b.build_oracle_bank(hat, budget)
    t_span, e_span = max(tmax - tmin, 1e-9), max(emax - emin, 1e-9)
    wt, we = objective_w
    J = wt * (ms - tmin) / t_span + we * (e - emin) / e_span
    feas = e <= budget + 1e-9
    if feas.any():
        Jm = np.where(feas, J, np.inf)
        best = int(np.argmin(Jm))
        decision = "exact_optimal"
    else:
        best = int(np.argmin(e))
        decision = "exact_min_forecast_carbon_no_feasible"
    assign = [(best // M ** (N - 1 - k)) % M for k in range(N)]
    ev = p21.evaluate_assignment(hat, assign, budget)
    info = {"decision": decision, "n_assignments": int(M ** N), "n_forecast_feasible": int(feas.sum()),
            "wall_s": time.perf_counter() - t0, "vector_vs_r1_carbon_absdiff": abs(ev.carbon_gco2e - e[best]),
            "vector_vs_r1_makespan_absdiff": abs(ev.makespan - ms[best]), "exact_forecast_feasible": bool(ev.feasible),
            "objective_J05": float(J[best])}
    return assign, info
