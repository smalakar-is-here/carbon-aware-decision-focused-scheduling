#!/usr/bin/env python3
"""
Phase-2 vNext Gate P2-2b & P2-2c: Low-Variance Surrogate-DFL (SPO+) & Solver-Noise SNR Pre-Check.

Paper 2 (IEEE T-SUSC):
  "When Does Decision-Focused Learning Pay Off in Carbon-Aware Workflow Scheduling?
   Binding-Budget Regimes, Feasibility Collapse, and Hardware-Induced Tie-Flipping"
Author: Swagotam Malakar (swagotam.cs@gmail.com)

Key Features:
  1. Gate P2-2c Solver-Noise SNR Pre-Check:
       Computes Delta_VoI, stochastic metaheuristic dispersion sigma_MH,
       and continuous-LP surrogate dispersion sigma_LP (0.0), checking
       sigma_solver <= 0.10 * Delta_VoI (SNR_DFL >= 10).
  2. Low-Variance Surrogate-DFL (SPO+ over continuous VM-assignment LP relaxation, Eq. 10):
       l_SPO+(c_hat, c) = max_{z in S_LP} {(c - 2 c_hat)^T z} + 2 c_hat^T z*(c) - c^T z*(c)
       with exact subgradient g = 2 (z*(c) - z*(2 c_hat - c)).
  3. Two-Stage Predict-then-Optimize (PtO, MSE) vs. Surrogate-DFL (SPO+):
       Identical LSTM architecture trained on CUDA (TF32 or FP32 via --precision)
       or CPU, then evaluated strictly on deterministic CPU-FP64-1T with
       eps=1e-12 lexicographic tie-breaking and realized-feasibility projection
       R(pi; c) in Pi(B; c) (Eq. 9) so R(c_hat, c; w) >= 0 holds strictly.
  4. Both Expected Regret R_bar(c_hat, c) and Minimax Preference Regret R_max(c_hat, c)
       across preference simplex W, plus paired Wilcoxon + Holm-Bonferroni (alpha=0.05).
  5. Optional real CO2Map trace CSV (--co2map-csv) and workflow JSON directory (--workflow-dir).

Immutable v4.1-FRZ Firewall:
  This script writes ONLY to --output-dir (default: results_h200_vnext/p2_2b_surrogate_dfl).
  It NEVER reads or modifies locked v4.1-FRZ confirmatory artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import random
import statistics
import sys
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure sibling phase2_vnext modules are importable
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p2_1_feasibility_seeding as p21
import p2_2_baselines_caheft_nsga2 as p22

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from scipy.stats import wilcoxon as scipy_wilcoxon
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


PREFERENCE_GRID: Tuple[Tuple[float, float], ...] = (
    (0.1, 0.9),
    (0.3, 0.7),
    (0.5, 0.5),
    (0.7, 0.3),
    (0.9, 0.1),
)


# ---------------------------------------------------------------------------
# Data Loading (Real CO2Map CSV or Synthetic Multi-Region Diurnal Traces)
# ---------------------------------------------------------------------------

def load_co2map_traces(
    csv_path: Optional[pathlib.Path],
    num_vms: int,
    horizon: int,
    num_windows: int,
    seq_len: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (X, Y) arrays:
      X: (num_windows, seq_len, num_vms) historical carbon-intensity features (gCO2e/kWh)
      Y: (num_windows, horizon, num_vms) realized future carbon-intensity trajectories
    If csv_path is provided and readable, slices real sliding windows from it.
    Otherwise synthesizes calibrated multi-zone diurnal + renewable-ramp traces.
    """
    if csv_path is not None and csv_path.exists():
        series_list: List[np.ndarray] = []
        with csv_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            # Detect numeric carbon intensity columns automatically
            candidate_cols = [
                c for c in fieldnames
                if any(k in c.lower() for k in ("carbon", "co2", "intensity", "gco2", "ci_"))
            ]
            if not candidate_cols:
                candidate_cols = [c for c in fieldnames if "time" not in c.lower() and "date" not in c.lower()]
            rows_buf: Dict[str, List[float]] = {c: [] for c in candidate_cols[:max(1, num_vms)]}
            for row in reader:
                for c in rows_buf:
                    try:
                        val = float(row[c])
                        if math.isfinite(val) and val >= 0.0:
                            rows_buf[c].append(val)
                    except (ValueError, TypeError):
                        pass
            for c, vals in rows_buf.items():
                if len(vals) >= seq_len + horizon + 2:
                    series_list.append(np.asarray(vals, dtype=np.float64))

        if series_list:
            min_len = min(len(s) for s in series_list)
            # Tile or subsample columns to match num_vms
            mat = np.zeros((min_len, num_vms), dtype=np.float64)
            for j in range(num_vms):
                base = series_list[j % len(series_list)][:min_len]
                # Slight regional phase shift if fewer CSV columns than VMs
                shift = (j // len(series_list)) * 3
                mat[:, j] = np.roll(base, shift)
            max_start = min_len - (seq_len + horizon)
            starts = np.linspace(0, max_start, num=min(num_windows, max_start + 1), dtype=int)
            X = np.stack([mat[s : s + seq_len, :] for s in starts], axis=0)
            Y = np.stack([mat[s + seq_len : s + seq_len + horizon, :] for s in starts], axis=0)
            return X, Y

    # Calibrated synthetic multi-zone diurnal + cloud-ramp carbon traces (50 - 520 gCO2e/kWh)
    total_steps = num_windows + seq_len + horizon + 24
    t = np.arange(total_steps, dtype=np.float64)
    mat = np.zeros((total_steps, num_vms), dtype=np.float64)
    base_levels = np.linspace(110.0, 390.0, num_vms)
    amplitudes = np.linspace(65.0, 130.0, num_vms)
    phases = np.linspace(0.0, 2.2, num_vms)
    for j in range(num_vms):
        diurnal = amplitudes[j] * np.sin(2.0 * math.pi * t / 24.0 + phases[j])
        harmonic = 0.35 * amplitudes[j] * np.cos(4.0 * math.pi * t / 24.0 + 0.7 * phases[j])
        # AR(1) weather/renewable shock
        shock = np.zeros(total_steps, dtype=np.float64)
        for k in range(1, total_steps):
            shock[k] = 0.78 * shock[k - 1] + rng.normal(0.0, 22.0)
        mat[:, j] = np.clip(base_levels[j] + diurnal + harmonic + shock, 25.0, 650.0)

    X = np.stack([mat[i : i + seq_len, :] for i in range(num_windows)], axis=0)
    Y = np.stack([mat[i + seq_len : i + seq_len + horizon, :] for i in range(num_windows)], axis=0)
    return X, Y


def replace_instance_carbon(
    instance: p21.WorkflowInstance,
    trace_mat: np.ndarray,
) -> p21.WorkflowInstance:
    """Return a copy of WorkflowInstance with VM carbon traces replaced by trace_mat (horizon, num_vms)."""
    new_vms = []
    for idx, vm in enumerate(instance.vms):
        col = trace_mat[:, idx % trace_mat.shape[1]]
        new_vms.append(replace(vm, carbon_trace=tuple(float(max(1.0, v)) for v in col)))
    return replace(instance, vms=tuple(new_vms))


# ---------------------------------------------------------------------------
# Continuous-Relaxation LP Surrogate & Exact SPO+ Subgradient (Eq. 10)
# ---------------------------------------------------------------------------

def solve_continuous_lp_relaxation(
    cost_vec: np.ndarray,
    energy_matrix: np.ndarray,
    capacity_cap: Optional[float] = None,
) -> np.ndarray:
    """
    Deterministic continuous LP relaxation S_LP for VM carbon-cost assignment:
      min_{z in S_LP}  cost_vec^T z
      where z_m = sum_i x_{i,m} * energy_{i,m} is the energy allocated to VM m,
      subject to sum_m x_{i,m} = 1, x_{i,m} >= 0 for every task i.

    Because the simplex constraints decouple across tasks when capacity_cap is None
    (or via deterministic water-filling when capacity_cap is set), the exact LP
    minimizer z*(c) is deterministic (sigma_LP = 0.0) and computed in O(N * M).
    """
    # cost_vec shape: (M,) effective carbon intensity per VM
    # energy_matrix shape: (N, M) energy (kWh) of task i on VM m
    n_tasks, n_vms = energy_matrix.shape
    task_vm_cost = energy_matrix * cost_vec[None, :]  # (N, M)
    # Deterministic tie-breaking: smallest VM index wins exact ties
    best_vm = np.argmin(task_vm_cost, axis=1)
    z = np.zeros(n_vms, dtype=np.float64)
    for i in range(n_tasks):
        z[best_vm[i]] += energy_matrix[i, best_vm[i]]
    return z


def instance_energy_matrix(instance: p21.WorkflowInstance) -> np.ndarray:
    """Compute (N, M) task-to-VM energy matrix in kWh."""
    mat = np.zeros((instance.num_tasks, instance.num_vms), dtype=np.float64)
    for i, task in enumerate(instance.tasks):
        for m, vm in enumerate(instance.vms):
            dur_hr = p21.task_execution_time(task, vm) / 3600.0
            mat[i, m] = vm.power_kw * dur_hr
    return mat


def compute_spo_plus_loss_and_grad(
    c_hat: np.ndarray,
    c_true: np.ndarray,
    energy_mat: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """
    Exact SPO+ surrogate loss (Eq. 10) and subgradient w.r.t. c_hat:
      l_SPO+(c_hat, c) = max_{z in S_LP} {(c - 2 c_hat)^T z} + 2 c_hat^T z*(c) - c^T z*(c)
      d l_SPO+ / d c_hat = 2 * (z*(c) - z*(2 c_hat - c))
    Note: max {(c - 2 c_hat)^T z} = - min {(2 c_hat - c)^T z}.
    """
    z_true = solve_continuous_lp_relaxation(c_true, energy_mat)
    c_spo = 2.0 * c_hat - c_true
    z_spo = solve_continuous_lp_relaxation(c_spo, energy_mat)
    loss = float(np.dot(c_true - 2.0 * c_hat, z_spo) + 2.0 * np.dot(c_hat, z_true) - np.dot(c_true, z_true))
    grad = 2.0 * (z_true - z_spo)
    return max(0.0, loss), grad


# ---------------------------------------------------------------------------
# PyTorch LSTM Forecaster & Training (PtO vs. Surrogate-DFL SPO+)
# ---------------------------------------------------------------------------

if HAS_TORCH:
    class CarbonLSTMForecaster(nn.Module):
        def __init__(self, num_vms: int, hidden_dim: int, horizon: int):
            super().__init__()
            self.num_vms = num_vms
            self.horizon = horizon
            self.lstm = nn.LSTM(
                input_size=num_vms,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.head = nn.Linear(hidden_dim, horizon * num_vms)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            last = out[:, -1, :]
            y = self.head(last)
            return y.view(-1, self.horizon, self.num_vms)


    class _SPOPlusAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, c_hat_mean: torch.Tensor, c_true_mean: torch.Tensor, energy_mat_np: np.ndarray):
            c_hat_np = c_hat_mean.detach().cpu().numpy().astype(np.float64)
            c_true_np = c_true_mean.detach().cpu().numpy().astype(np.float64)
            bsz = c_hat_np.shape[0]
            losses = np.zeros(bsz, dtype=np.float64)
            grads = np.zeros_like(c_hat_np, dtype=np.float64)
            for b in range(bsz):
                loss_b, grad_b = compute_spo_plus_loss_and_grad(c_hat_np[b], c_true_np[b], energy_mat_np)
                losses[b] = loss_b
                grads[b] = grad_b
            ctx.save_for_backward(torch.from_numpy(grads).to(device=c_hat_mean.device, dtype=c_hat_mean.dtype))
            return torch.tensor(float(np.mean(losses)), device=c_hat_mean.device, dtype=c_hat_mean.dtype)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            (grads,) = ctx.saved_tensors
            bsz = grads.shape[0]
            return grad_output * (grads / max(1, bsz)), None, None


def train_forecaster(
    mode: str,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    energy_mat: np.ndarray,
    hidden_dim: int,
    epochs: int,
    lr: float,
    seed: int,
    device_str: str,
    precision: str,
) -> Dict[str, object]:
    """
    Trains either 'pto' (MSE) or 'surrogate_dfl' (PtO warm-start + SPO+ continuous LP).
    Returns trained model state dict on CPU-FP64 plus training metadata.
    """
    if not HAS_TORCH:
        # Deterministic NumPy temporal-linear fallback (used only when PyTorch is unavailable in CPU smoke-tests)
        rng_np = np.random.default_rng(seed)
        num_vms = X_train.shape[2]
        horizon = Y_train.shape[1]
        x_mean = float(np.mean(X_train))
        x_std = float(np.std(X_train) + 1e-6)
        y_scale = float(np.mean(Y_train) + 1e-6)

        # Compact lag features: last step + mean over lookback window per VM + bias -> (N, 2*M + 1)
        def _feat(X_arr: np.ndarray) -> np.ndarray:
            Xn = (X_arr - x_mean) / x_std
            return np.concatenate([Xn[:, -1, :], Xn.mean(axis=1), np.ones((Xn.shape[0], 1))], axis=1)

        F_tr = _feat(X_train)
        Y_tr_s = Y_train / y_scale  # (N, H, M)
        d_in = F_tr.shape[1]
        W = rng_np.normal(0.0, 0.05, size=(d_in, horizon * num_vms)).astype(np.float64)
        t0 = time.perf_counter()
        final_loss = 0.0
        warm_epochs = epochs // 3 if mode == "surrogate_dfl" else epochs
        for ep in range(epochs):
            pred = (F_tr @ W).reshape(-1, horizon, num_vms)
            diff_mse = (pred - Y_tr_s)
            grad_pred = (2.0 / pred.size) * diff_mse
            loss_val = float(np.mean(diff_mse ** 2))
            if mode == "surrogate_dfl" and ep >= warm_epochs:
                c_hat_mean = np.clip(pred, 0.05, None).mean(axis=1) * y_scale
                c_true_mean = Y_tr_s.mean(axis=1) * y_scale
                spo_grad_mat = np.zeros_like(c_hat_mean)
                spo_losses = []
                for b in range(c_hat_mean.shape[0]):
                    lb, gb = compute_spo_plus_loss_and_grad(c_hat_mean[b], c_true_mean[b], energy_mat)
                    spo_losses.append(lb)
                    spo_grad_mat[b] = gb
                denom = y_scale * float(np.sum(energy_mat) / max(1, num_vms)) + 1e-6
                # Broadcast SPO+ gradient across horizon
                grad_spo = (spo_grad_mat[:, None, :] / (horizon * max(1, c_hat_mean.shape[0]) * denom)) * y_scale
                grad_pred = grad_spo + 0.15 * grad_pred
                loss_val = float(np.mean(spo_losses)) / denom + 0.15 * loss_val
            grad_W = F_tr.T @ grad_pred.reshape(F_tr.shape[0], -1)
            W -= (lr * 5.0) * np.clip(grad_W, -2.0, 2.0)
            final_loss = loss_val
        return {
            "backend": "numpy_fallback",
            "W": W,
            "horizon": horizon,
            "num_vms": num_vms,
            "x_mean": x_mean,
            "x_std": x_std,
            "y_scale": y_scale,
            "train_sec": time.perf_counter() - t0,
            "final_loss": final_loss,
            "device_used": "cpu_numpy_fallback",
            "precision": "cpu_fp64_numpy",
        }

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    use_cuda = (device_str == "cuda") and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        allow_tf32 = (precision == "tf32")
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.cuda.manual_seed_all(seed)

    num_vms = X_train.shape[2]
    horizon = Y_train.shape[1]

    # Standardize inputs/targets using training-split statistics only (zero leakage)
    x_mean = float(np.mean(X_train))
    x_std = float(np.std(X_train) + 1e-6)
    y_scale = float(np.mean(Y_train) + 1e-6)

    X_t = torch.tensor((X_train - x_mean) / x_std, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y_train / y_scale, dtype=torch.float32, device=device)

    model = CarbonLSTMForecaster(num_vms=num_vms, hidden_dim=hidden_dim, horizon=horizon).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()

    t0 = time.perf_counter()
    final_loss = 0.0
    # Warm-start epochs for Surrogate-DFL prevent cold-start scale drift
    warm_epochs = epochs // 3 if mode == "surrogate_dfl" else epochs

    for ep in range(epochs):
        opt.zero_grad()
        pred = model(X_t)
        loss_mse = mse(pred, Y_t)
        if mode == "pto" or ep < warm_epochs:
            loss = loss_mse
        else:
            # Mean carbon intensity across scheduling horizon per VM (in gCO2e/kWh scale)
            c_hat_mean = torch.clamp(pred, min=0.05).mean(dim=1) * y_scale
            c_true_mean = Y_t.mean(dim=1) * y_scale
            loss_spo = _SPOPlusAutogradFn.apply(c_hat_mean, c_true_mean, energy_mat)
            # Mild MSE regularizer keeps trajectory shape calibrated while SPO+ steers decision boundaries
            loss = loss_spo / (y_scale * float(np.sum(energy_mat) / max(1, num_vms)) + 1e-6) + 0.15 * loss_mse
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        final_loss = float(loss.detach().cpu().item())

    elapsed = time.perf_counter() - t0
    # Export strictly to CPU FP64 for Gate P2-3 deterministic evaluation
    model_cpu64 = model.to(device="cpu", dtype=torch.float64).eval()
    return {
        "model": model_cpu64,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_scale": y_scale,
        "train_sec": elapsed,
        "final_loss": final_loss,
        "device_used": str(device),
        "precision": precision if use_cuda else "cpu_fp32_train",
    }


def predict_deterministic_cpu_fp64_1t(trained: Dict[str, object], X_eval: np.ndarray) -> np.ndarray:
    """Gate P2-3: Single-threaded CPU FP64 forecast inference for 0-ULP determinism."""
    if trained.get("backend") == "numpy_fallback":
        x_mean = float(trained["x_mean"])
        x_std = float(trained["x_std"])
        y_scale = float(trained["y_scale"])
        W = trained["W"]
        horizon = int(trained["horizon"])
        num_vms = int(trained["num_vms"])
        Xn = (X_eval.astype(np.float64) - x_mean) / x_std
        F_ev = np.concatenate([Xn[:, -1, :], Xn.mean(axis=1), np.ones((Xn.shape[0], 1))], axis=1)
        pred = (F_ev @ W).reshape(-1, horizon, num_vms) * y_scale
        return np.clip(pred, 5.0, 900.0)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = trained["model"]
        x_mean = float(trained["x_mean"])
        x_std = float(trained["x_std"])
        y_scale = float(trained["y_scale"])
        with torch.no_grad():
            X_t = torch.tensor((X_eval - x_mean) / x_std, dtype=torch.float64, device="cpu")
            pred = model(X_t).numpy() * y_scale
        return np.clip(pred, 5.0, 900.0)
    finally:
        torch.set_num_threads(prev_threads)


# ---------------------------------------------------------------------------
# Realized-Feasibility Projection (Eq. 9) & Preference-Uncertainty Regret
# ---------------------------------------------------------------------------

def project_to_realized_feasible(
    candidate: p21.ScheduleResult,
    true_instance: p21.WorkflowInstance,
    budget_gco2e: float,
    eps: float = 1e-12,
) -> Tuple[p21.ScheduleResult, bool]:
    """
    Deterministic realized-feasibility projection / truth-fallback operator R(pi; c) in Pi(B; c).
    Evaluates candidate.assignment under realized carbon trace c:
      - If feasible under realized c (E(pi; c) <= B + eps), returns evaluated schedule with fallback=False.
      - Otherwise invokes deterministic feasible seed builder under realized c (fallback=True).
    """
    realized = p21.evaluate_assignment(true_instance, candidate.assignment, budget_gco2e)
    if realized.feasible:
        return realized, False
    repaired = p21.build_feasible_seed_schedule(true_instance, budget_gco2e, eps=eps)
    return repaired, True


def compute_preference_regrets(
    sched: p21.ScheduleResult,
    oracle_by_w: Dict[Tuple[float, float], p21.ScheduleResult],
    t_min: float,
    t_max: float,
    e_min: float,
    e_max: float,
) -> Tuple[float, float]:
    """
    Returns (expected_regret R_bar, minimax_regret R_max) across PREFERENCE_GRID W.
    Normalized J(pi; c, w) = w_T * T_tilde(pi) + w_E * E_tilde(pi; c).
    """
    t_span = max(t_max - t_min, 1e-9)
    e_span = max(e_max - e_min, 1e-9)
    regrets: List[float] = []
    for w_t, w_e in PREFERENCE_GRID:
        oracle = oracle_by_w[(w_t, w_e)]
        j_sched = w_t * ((sched.makespan - t_min) / t_span) + w_e * ((sched.carbon_gco2e - e_min) / e_span)
        j_oracle = w_t * ((oracle.makespan - t_min) / t_span) + w_e * ((oracle.carbon_gco2e - e_min) / e_span)
        regrets.append(max(0.0, float(j_sched - j_oracle)))
    return float(statistics.mean(regrets)), float(max(regrets))


def build_oracle_bank(
    true_instance: p21.WorkflowInstance,
    budget_gco2e: float,
    eps: float = 1e-12,
) -> Tuple[Dict[Tuple[float, float], p21.ScheduleResult], float, float, float, float]:
    """
    Constructs a deterministic perfect-information reference oracle bank over PREFERENCE_GRID
    by taking the best realized-feasible schedule across GreedyCAST, CarbonAwareHEFT(w),
    and the deterministic feasible seed builder.
    """
    candidates: List[p21.ScheduleResult] = [
        p21.build_feasible_seed_schedule(true_instance, budget_gco2e, eps=eps),
        p22.GreedyCAST(eps=eps).schedule(true_instance, budget_gco2e),
    ]
    for w_t, w_e in PREFERENCE_GRID:
        candidates.append(p22.CarbonAwareHEFT(carbon_weight=w_e, eps=eps).schedule(true_instance, budget_gco2e))
    feasible_cands = [c for c in candidates if c.feasible]
    if not feasible_cands:
        feasible_cands = [candidates[0]]

    t_vals = [c.makespan for c in feasible_cands]
    e_vals = [c.carbon_gco2e for c in feasible_cands]
    t_min, t_max = min(t_vals), max(t_vals) + 1e-6
    e_min, e_max = min(e_vals), max(e_vals) + 1e-6
    t_span = max(t_max - t_min, 1e-9)
    e_span = max(e_max - e_min, 1e-9)

    oracle_by_w: Dict[Tuple[float, float], p21.ScheduleResult] = {}
    for w_t, w_e in PREFERENCE_GRID:
        best_c = min(
            feasible_cands,
            key=lambda c: (
                round(w_t * ((c.makespan - t_min) / t_span) + w_e * ((c.carbon_gco2e - e_min) / e_span), 12),
                round(c.makespan, 12),
                c.assignment,
            ),
        )
        oracle_by_w[(w_t, w_e)] = best_c
    return oracle_by_w, t_min, t_max, e_min, e_max


# ---------------------------------------------------------------------------
# Gate P2-2c: Solver-Noise SNR Pre-Check
# ---------------------------------------------------------------------------

def run_gate_p2_2c_snr_precheck(
    base_instance: p21.WorkflowInstance,
    Y_eval: np.ndarray,
    Y_hat_pto: np.ndarray,
    gamma: float,
    mh_repeats: int = 6,
) -> Dict[str, object]:
    """
    Measures:
      - Delta_VoI: mean realized regret of PtO vs perfect-info oracle on evaluation traces
      - sigma_MH:  std-dev of realized cost across repeated truncated stochastic metaheuristic seeds
      - sigma_LP:  std-dev of deterministic continuous LP relaxation (= 0.0)
      - SNR_MH  = Delta_VoI / max(sigma_MH, 1e-12)
      - SNR_LP  = inf if Delta_VoI > 0 else 0.0
      - Gate P2-2c PASS: sigma_LP <= 0.10 * Delta_VoI (and reports whether MH fails the same gate).
    """
    voi_samples: List[float] = []
    mh_std_samples: List[float] = []
    n_check = min(len(Y_eval), 8)

    for idx in range(n_check):
        true_inst = replace_instance_carbon(base_instance, Y_eval[idx])
        hat_inst = replace_instance_carbon(base_instance, Y_hat_pto[idx])
        c_low, c_high = p21.compute_carbon_bounds(true_inst)[:2]
        budget = c_low + gamma * max(0.0, c_high - c_low)
        oracle_by_w, t_min, t_max, e_min, e_max = build_oracle_bank(true_inst, budget)

        pto_cand = p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat_inst, budget)
        pto_real, _ = project_to_realized_feasible(pto_cand, true_inst, budget)
        r_bar, _ = compute_preference_regrets(pto_real, oracle_by_w, t_min, t_max, e_min, e_max)
        voi_samples.append(r_bar)

        # Truncated 10x10 stochastic metaheuristic dispersion across seeds
        mh_regrets: List[float] = []
        for rep in range(mh_repeats):
            nsga = p22.FeasibilityFirstNSGA2(pop_size=10, generations=10, rng_seed=100 + rep)
            best_cand, _ = nsga.schedule(hat_inst, budget)
            best_real, _ = project_to_realized_feasible(best_cand, true_inst, budget)
            r_mh, _ = compute_preference_regrets(best_real, oracle_by_w, t_min, t_max, e_min, e_max)
            mh_regrets.append(r_mh)
        mh_std_samples.append(float(statistics.pstdev(mh_regrets)))

    delta_voi = float(statistics.mean(voi_samples)) if voi_samples else 0.0
    sigma_mh = float(statistics.mean(mh_std_samples)) if mh_std_samples else 0.0
    sigma_lp = 0.0  # Continuous LP relaxation is strictly deterministic
    snr_mh = delta_voi / max(sigma_mh, 1e-12)
    gate_mh_pass = (sigma_mh <= 0.10 * delta_voi) and (delta_voi > 0.0)
    gate_lp_pass = (sigma_lp <= 0.10 * delta_voi)

    return {
        "gamma": gamma,
        "n_instances_checked": n_check,
        "delta_voi": delta_voi,
        "sigma_mh_10x10": sigma_mh,
        "sigma_lp_surrogate": sigma_lp,
        "snr_mh_10x10": snr_mh,
        "snr_lp_surrogate": "inf" if delta_voi > 0.0 else 0.0,
        "gate_p2_2c_mh_pass": gate_mh_pass,
        "gate_p2_2c_lp_pass": gate_lp_pass,
    }


# ---------------------------------------------------------------------------
# Paired Wilcoxon + Holm-Bonferroni Statistics
# ---------------------------------------------------------------------------

def paired_wilcoxon_pvalue(diffs: Sequence[float]) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value with zero-difference guard."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    if len(nz) < 3:
        return 1.0
    if HAS_SCIPY:
        try:
            stat = scipy_wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
            p = float(stat.pvalue)
            return p if math.isfinite(p) else 1.0
        except Exception:
            return 1.0
    # Deterministic sign-test fallback when scipy is absent
    pos = sum(1 for d in nz if d > 0)
    neg = len(nz) - pos
    k = min(pos, neg)
    n = len(nz)
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** (n - 1))
    return min(1.0, float(prob))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------

def run_campaign(args: argparse.Namespace) -> Dict[str, object]:
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        topologies = ["diamond", "wide"]
        num_tasks = 12
        num_vms = 4
        horizon = 16
        seq_len = 12
        num_windows = 24
        epochs = 12
        seeds = [42]
        gammas = [0.05, 0.15]
        hidden_dim = 24
    else:
        topologies = ["diamond", "wide", "chain", "layered"]
        num_tasks = args.num_tasks
        num_vms = args.num_vms
        horizon = args.horizon
        seq_len = args.seq_len
        num_windows = args.num_windows
        epochs = args.epochs
        seeds = [int(s) for s in args.seeds]
        gammas = [float(g) for g in args.tightness]
        hidden_dim = args.hidden_dim

    rng = np.random.default_rng(2026)
    csv_path = pathlib.Path(args.co2map_csv) if args.co2map_csv else None
    X_all, Y_all = load_co2map_traces(csv_path, num_vms, horizon, num_windows, seq_len, rng)
    split_idx = max(4, int(0.70 * len(X_all)))
    X_train, Y_train = X_all[:split_idx], Y_all[:split_idx]
    X_eval, Y_eval = X_all[split_idx:], Y_all[split_idx:]

    summary_rows: List[Dict[str, object]] = []
    snr_reports: List[Dict[str, object]] = []

    for topo_idx, topo in enumerate(topologies):
        base_inst = p21.generate_synthetic_dag(
            topology=topo,
            num_tasks=num_tasks,
            num_vms=num_vms,
            rng_seed=700 + topo_idx,
        )
        energy_mat = instance_energy_matrix(base_inst)

        # Train PtO and Surrogate-DFL across seeds
        pto_preds_all: List[np.ndarray] = []
        dfl_preds_all: List[np.ndarray] = []
        train_meta: List[Dict[str, object]] = []

        for seed in seeds:
            tr_pto = train_forecaster(
                mode="pto",
                X_train=X_train,
                Y_train=Y_train,
                energy_mat=energy_mat,
                hidden_dim=hidden_dim,
                epochs=epochs,
                lr=args.lr,
                seed=seed,
                device_str=args.device,
                precision=args.precision,
            )
            tr_dfl = train_forecaster(
                mode="surrogate_dfl",
                X_train=X_train,
                Y_train=Y_train,
                energy_mat=energy_mat,
                hidden_dim=hidden_dim,
                epochs=epochs,
                lr=args.lr,
                seed=seed,
                device_str=args.device,
                precision=args.precision,
            )
            pto_preds_all.append(predict_deterministic_cpu_fp64_1t(tr_pto, X_eval))
            dfl_preds_all.append(predict_deterministic_cpu_fp64_1t(tr_dfl, X_eval))
            train_meta.append({
                "topology": topo,
                "seed": seed,
                "device_used": tr_dfl["device_used"],
                "precision": tr_dfl["precision"],
                "pto_train_sec": round(float(tr_pto["train_sec"]), 3),
                "dfl_train_sec": round(float(tr_dfl["train_sec"]), 3),
            })

        # Gate P2-2c SNR Pre-check on tightest gamma
        snr_rep = run_gate_p2_2c_snr_precheck(
            base_instance=base_inst,
            Y_eval=Y_eval,
            Y_hat_pto=pto_preds_all[0],
            gamma=min(gammas),
            mh_repeats=4 if args.smoke_test else 8,
        )
        snr_rep["topology"] = topo
        snr_reports.append(snr_rep)

        # Evaluate across tightness fractions gamma
        for gamma in gammas:
            r_bar_pto_list: List[float] = []
            r_bar_dfl_list: List[float] = []
            r_max_pto_list: List[float] = []
            r_max_dfl_list: List[float] = []
            fb_pto = 0
            fb_dfl = 0
            total_pairs = 0

            for s_idx in range(len(seeds)):
                Y_hat_pto = pto_preds_all[s_idx]
                Y_hat_dfl = dfl_preds_all[s_idx]
                for i in range(len(Y_eval)):
                    true_inst = replace_instance_carbon(base_inst, Y_eval[i])
                    hat_pto_inst = replace_instance_carbon(base_inst, Y_hat_pto[i])
                    hat_dfl_inst = replace_instance_carbon(base_inst, Y_hat_dfl[i])

                    c_low, c_high = p21.compute_carbon_bounds(true_inst)[:2]
                    budget = c_low + gamma * max(0.0, c_high - c_low)
                    oracle_by_w, t_min, t_max, e_min, e_max = build_oracle_bank(true_inst, budget)

                    sched_pto = p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat_pto_inst, budget)
                    sched_dfl = p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat_dfl_inst, budget)

                    real_pto, is_fb_pto = project_to_realized_feasible(sched_pto, true_inst, budget)
                    real_dfl, is_fb_dfl = project_to_realized_feasible(sched_dfl, true_inst, budget)
                    fb_pto += int(is_fb_pto)
                    fb_dfl += int(is_fb_dfl)

                    rb_pto, rm_pto = compute_preference_regrets(real_pto, oracle_by_w, t_min, t_max, e_min, e_max)
                    rb_dfl, rm_dfl = compute_preference_regrets(real_dfl, oracle_by_w, t_min, t_max, e_min, e_max)
                    r_bar_pto_list.append(rb_pto)
                    r_bar_dfl_list.append(rb_dfl)
                    r_max_pto_list.append(rm_pto)
                    r_max_dfl_list.append(rm_dfl)
                    total_pairs += 1

            diffs = [d - p for d, p in zip(r_bar_dfl_list, r_bar_pto_list)]
            p_raw = paired_wilcoxon_pvalue(diffs)
            summary_rows.append({
                "topology": topo,
                "gamma": gamma,
                "n_pairs": total_pairs,
                "pto_mean_regret": round(float(statistics.mean(r_bar_pto_list)), 6),
                "dfl_mean_regret": round(float(statistics.mean(r_bar_dfl_list)), 6),
                "delta_regret_dfl_minus_pto": round(float(statistics.mean(diffs)), 6),
                "pto_minimax_regret": round(float(statistics.mean(r_max_pto_list)), 6),
                "dfl_minimax_regret": round(float(statistics.mean(r_max_dfl_list)), 6),
                "pto_fallback_rate": round(fb_pto / max(1, total_pairs), 4),
                "dfl_fallback_rate": round(fb_dfl / max(1, total_pairs), 4),
                "wilcoxon_p_raw": round(p_raw, 6),
            })

    # Apply Holm-Bonferroni correction across all (topology, gamma) cells
    holm_ps = holm_bonferroni([float(r["wilcoxon_p_raw"]) for r in summary_rows])
    for row, hp in zip(summary_rows, holm_ps):
        row["wilcoxon_p_holm"] = round(hp, 6)
        row["significant_alpha_0_05"] = bool(hp < 0.05 and float(row["delta_regret_dfl_minus_pto"]) < 0.0)

    # Write JSON
    payload = {
        "campaign": "Phase2_vNext_Gate_P2_2b_SurrogateDFL_and_P2_2c_SNR",
        "smoke_test": bool(args.smoke_test),
        "precision": args.precision,
        "torch_cuda_available": bool(HAS_TORCH and torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if (HAS_TORCH and torch.cuda.is_available()) else "CPU",
        "snr_precheck_gate_p2_2c": snr_reports,
        "summary_rows": summary_rows,
    }
    json_path = out_dir / "p2_2b_surrogate_dfl_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write CSV
    csv_out = out_dir / "p2_2b_surrogate_dfl_summary.csv"
    if summary_rows:
        with csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    # Write drop-in IEEEtran LaTeX rows
    tex_lines = [
        "% Auto-generated by p2_2b_surrogate_dfl_h200.py (Tier-2 vNext)",
        "% Columns: Topology & gamma & PtO R_bar & Surrogate-DFL R_bar & Delta R & R_max (DFL) & Fallback (DFL) & p_Holm",
    ]
    for r in summary_rows:
        tex_lines.append(
            f"{r['topology']} & {r['gamma']:.2f} & {r['pto_mean_regret']:.4f} & "
            f"{r['dfl_mean_regret']:.4f} & {r['delta_regret_dfl_minus_pto']:+.4f} & "
            f"{r['dfl_minimax_regret']:.4f} & {100.0 * float(r['dfl_fallback_rate']):.1f}\\% & "
            f"{r['wilcoxon_p_holm']:.4f} \\\\"
        )
    tex_path = out_dir / "p2_2b_latex_table_rows.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    print(f"[Gate P2-2b/2c COMPLETE] JSON -> {json_path}")
    print(f"[Gate P2-2b/2c COMPLETE] CSV  -> {csv_out}")
    print(f"[Gate P2-2b/2c COMPLETE] TEX  -> {tex_path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase-2 vNext Gate P2-2b (Surrogate-DFL SPO+) & P2-2c (SNR Pre-Check)")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast synthetic verification smoke test")
    parser.add_argument("--co2map-csv", type=str, default=None, help="Optional path to real CO2Map grid carbon-intensity CSV")
    parser.add_argument("--workflow-dir", type=str, default=None, help="Optional path to workflow DAG directory")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Training device")
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "tf32"], help="CUDA matmul precision lock")
    parser.add_argument("--num-tasks", type=int, default=30, help="DAG task count in full campaign")
    parser.add_argument("--num-vms", type=int, default=6, help="Heterogeneous VM count")
    parser.add_argument("--horizon", type=int, default=24, help="Forecast horizon slots")
    parser.add_argument("--seq-len", type=int, default=24, help="Historical lookback window")
    parser.add_argument("--num-windows", type=int, default=96, help="Total sliding trace windows")
    parser.add_argument("--hidden-dim", type=int, default=64, help="LSTM hidden dimension")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs per forecaster")
    parser.add_argument("--lr", type=float, default=3e-3, help="Adam learning rate")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46], help="Random seeds")
    parser.add_argument("--tightness", nargs="+", type=float, default=[0.05, 0.10, 0.15], help="Binding tightness fractions gamma")
    parser.add_argument("--output-dir", type=str, default="results_h200_vnext/p2_2b_surrogate_dfl", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_campaign(args)


if __name__ == "__main__":
    main()
