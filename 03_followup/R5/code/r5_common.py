"""R5 shared library (Tier-2 vNext, H200_RUN_2026-12-18_R5_SOTA_SUITE).

TRAIN split only. Reuses byte-identical copies of the R1 modules, r2_common.py, the R2 scoring
script (p2_2b_r2_nonrewarded.py: score_strict = non-rewarded J_ceil) and the R4 pairwise tie-break
(p2_2_r4_pairwise.py). Nothing in those files is edited; new behaviour lives only in this file.

Split: identical to R3 (96 chronological windows of the TRAIN CSV via the R1 loader;
TRAIN_FIT = windows 0..49, VAL_CAL = 50..66, EVAL = 67..95).
"""
from __future__ import annotations

import math
import os
import pathlib
import random
import statistics
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2_common as rc  # noqa: E402  (puts r1_modules on sys.path)
import p2_1_feasibility_seeding as p21  # noqa: E402
import p2_2_baselines_caheft_nsga2 as p22  # noqa: E402
import p2_2b_surrogate_dfl_h200 as p2b  # noqa: E402
import p2_2b_r2_nonrewarded as r2  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

TOPOLOGIES = ["diamond", "wide", "chain", "layered"]          # R2/R3 order (instance seed 700 + index)
REGIONS = ["NW", "BY", "BB"]
NUM_TASKS, NUM_VMS, HORIZON, SEQ_LEN, NUM_WINDOWS = 30, 6, 24, 24, 96
HIDDEN, EPOCHS, LR = 64, 40, 3e-3
SEEDS = [42, 43, 44, 45, 46]
LAMBDAS = [0.0, 0.01, 0.1, 1.0, 10.0]
ALPHAS = [0.05, 0.10, 0.20, 0.30]
CLIP_LO, CLIP_HI = 5.0, 900.0


def guard_csv(path: str) -> str:
    p = str(path)
    if "TEST" in p.upper() or "data_test" in p:
        raise SystemExit(f"refusing to read a TEST-split path: {p}")
    if not p.endswith("TRAIN_NW_BY_BB_gCO2_per_kWh.csv"):
        raise SystemExit(f"R5 reads only TRAIN_NW_BY_BB_gCO2_per_kWh.csv, got {p}")
    return p


# ----------------------------------------------------------------------------- data
def load_all(csv_path: str, num_windows: int = NUM_WINDOWS):
    """Exact R3 arrays (R1 loader, rng 2026)."""
    X, Y = p2b.load_co2map_traces(pathlib.Path(guard_csv(csv_path)), NUM_VMS, HORIZON, num_windows, SEQ_LEN,
                                  np.random.default_rng(2026))
    return X, Y


def split_indices(n: int):
    split_idx = max(4, int(0.70 * n))
    n_fit = int(round(0.75 * split_idx))
    return n_fit, split_idx


def load_region_subset(csv_path: str, regions: Sequence[str], num_windows: int = NUM_WINDOWS):
    """Same tiling rule as the R1 loader, restricted to `regions` (VM j <- region j % R, rolled by 3*(j // R))."""
    import csv
    with open(guard_csv(csv_path), newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        cols = {r: [] for r in regions}
        for row in rd:
            for r in regions:
                v = float(row[r])
                if math.isfinite(v) and v >= 0.0:
                    cols[r].append(v)
    series = [np.asarray(cols[r], dtype=np.float64) for r in regions]
    min_len = min(len(s) for s in series)
    mat = np.zeros((min_len, NUM_VMS))
    for j in range(NUM_VMS):
        mat[:, j] = np.roll(series[j % len(series)][:min_len], (j // len(series)) * 3)
    max_start = min_len - (SEQ_LEN + HORIZON)
    starts = np.linspace(0, max_start, num=min(num_windows, max_start + 1), dtype=int)
    X = np.stack([mat[s:s + SEQ_LEN] for s in starts])
    Y = np.stack([mat[s + SEQ_LEN:s + SEQ_LEN + HORIZON] for s in starts])
    return X, Y


def base_instance(topo: str):
    return p21.generate_synthetic_dag(topology=topo, num_tasks=NUM_TASKS, num_vms=NUM_VMS,
                                      rng_seed=700 + TOPOLOGIES.index(topo))


# ----------------------------------------------------------------------------- models
class GRUForecaster(nn.Module):
    def __init__(self, num_vms, hidden, horizon):
        super().__init__()
        self.num_vms, self.horizon = num_vms, horizon
        self.rnn = nn.GRU(num_vms, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, horizon * num_vms)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).view(-1, self.horizon, self.num_vms)


class TCNForecaster(nn.Module):
    """Dilated causal 1D ConvNet: 4 residual blocks, kernel 3, dilations 1/2/4/8 (receptive field 31 >= 24)."""

    def __init__(self, num_vms, hidden, horizon, kernel=3, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.num_vms, self.horizon, self.kernel = num_vms, horizon, kernel
        self.inp = nn.Conv1d(num_vms, hidden, 1)
        self.convs = nn.ModuleList([nn.Conv1d(hidden, hidden, kernel, dilation=d) for d in dilations])
        self.dil = dilations
        self.head = nn.Linear(hidden, horizon * num_vms)

    def forward(self, x):
        h = self.inp(x.transpose(1, 2))
        for conv, d in zip(self.convs, self.dil):
            pad = (self.kernel - 1) * d
            h = h + torch.relu(conv(nn.functional.pad(h, (pad, 0))))
        return self.head(h[:, :, -1]).view(-1, self.horizon, self.num_vms)


class PatchTransformerForecaster(nn.Module):
    """Patch length 4 -> 6 tokens, d_model 64, 4 heads, 2 encoder layers, FF 128, no dropout."""

    def __init__(self, num_vms, hidden, horizon, seq_len=SEQ_LEN, patch=4, layers=2, heads=4):
        super().__init__()
        self.num_vms, self.horizon, self.patch = num_vms, horizon, patch
        self.n_tok = seq_len // patch
        self.embed = nn.Linear(patch * num_vms, hidden)
        self.pos = nn.Parameter(torch.zeros(1, self.n_tok, hidden))
        layer = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=2 * hidden, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Linear(self.n_tok * hidden, horizon * num_vms)

    def forward(self, x):
        b = x.shape[0]
        tok = x.reshape(b, self.n_tok, self.patch * self.num_vms)
        h = self.enc(self.embed(tok) + self.pos)
        return self.head(h.reshape(b, -1)).view(-1, self.horizon, self.num_vms)


class LinearForecaster(nn.Module):
    def __init__(self, num_vms, hidden, horizon, seq_len=SEQ_LEN):
        super().__init__()
        self.num_vms, self.horizon = num_vms, horizon
        self.lin = nn.Linear(seq_len * num_vms, horizon * num_vms)

    def forward(self, x):
        return self.lin(x.reshape(x.shape[0], -1)).view(-1, self.horizon, self.num_vms)


def make_model(arch: str):
    if arch == "lstm":
        return p2b.CarbonLSTMForecaster(num_vms=NUM_VMS, hidden_dim=HIDDEN, horizon=HORIZON)
    return {"gru": GRUForecaster, "tcn": TCNForecaster, "patchtf": PatchTransformerForecaster,
            "linear": LinearForecaster}[arch](NUM_VMS, HIDDEN, HORIZON)


# ----------------------------------------------------------------------------- decision-focused losses
def _lp_z(c, energy_mat):
    return p2b.solve_continuous_lp_relaxation(c, energy_mat)


class _FYPerturbedFn(torch.autograd.Function):
    """Perturbed-optimizer Fenchel-Young loss over the R1 continuous LP S_LP (minimisation form).
    grad wrt c_hat = z*(c) - E_eps[z*(c_hat + sigma_abs * eps)], eps ~ N(0, I), M Monte-Carlo samples."""

    @staticmethod
    def forward(ctx, c_hat, c_true, energy_mat, sigma_abs, n_samples, rng):
        ch = c_hat.detach().cpu().numpy().astype(np.float64)
        ct = c_true.detach().cpu().numpy().astype(np.float64)
        grads = np.zeros_like(ch)
        losses = np.zeros(ch.shape[0])
        for b in range(ch.shape[0]):
            zt = _lp_z(ct[b], energy_mat)
            eps = rng.standard_normal((n_samples, ch.shape[1]))
            zp = np.mean([_lp_z(ch[b] + sigma_abs * e, energy_mat) for e in eps], axis=0)
            grads[b] = zt - zp
            # FY surrogate value up to the c_hat-independent entropy term: c_hat . (z*(c) - zbar(c_hat)) >= 0 in expectation
            losses[b] = float(np.dot(ch[b], zt - zp))
        ctx.save_for_backward(torch.from_numpy(grads).to(device=c_hat.device, dtype=c_hat.dtype))
        return torch.tensor(float(np.mean(losses)), device=c_hat.device, dtype=c_hat.dtype)

    @staticmethod
    def backward(ctx, g):
        (grads,) = ctx.saved_tensors
        return g * grads / max(1, grads.shape[0]), None, None, None, None, None


def set_seeds(seed: int, device: torch.device, precision: str = "fp32"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        tf = precision == "tf32"
        torch.backends.cuda.matmul.allow_tf32 = tf
        torch.backends.cudnn.allow_tf32 = tf
        torch.cuda.manual_seed_all(seed)


def train_model(arch: str, loss: str, X_train: np.ndarray, Y_train: np.ndarray, energy_mat: Optional[np.ndarray],
                lam: float, seed: int, device_str: str = "cuda", epochs: int = EPOCHS, lr: float = LR,
                fy_sigma: float = 0.05, fy_samples: int = 16) -> Dict[str, object]:
    """Mirror of the R1 train_forecaster (full batch, Adam, clip 2.0, warm start epochs//3 with MSE for
    decision-focused losses, same normalisation of the SPO+ term), with:
      loss = 'mse'  -> PtO
      loss = 'spo'  -> SPO+/denom + lam * MSE after warm start (R1 recipe is lam = 0.15)
      loss = 'fy'   -> perturbed Fenchel-Young/denom + lam * MSE after warm start
    fy_sigma is relative to y_scale (sigma_abs = fy_sigma * y_scale gCO2/kWh)."""
    use_cuda = device_str == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    set_seeds(seed, device, "fp32")
    x_mean = float(np.mean(X_train))
    x_std = float(np.std(X_train) + 1e-6)
    y_scale = float(np.mean(Y_train) + 1e-6)
    X_t = torch.tensor((X_train - x_mean) / x_std, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y_train / y_scale, dtype=torch.float32, device=device)
    model = make_model(arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    warm = epochs // 3 if loss in ("spo", "fy") else epochs
    rng = np.random.default_rng(10_000 + seed)
    denom = (y_scale * float(np.sum(energy_mat) / NUM_VMS) + 1e-6) if energy_mat is not None else 1.0
    if use_cuda:
        torch.cuda.synchronize()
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
                l_dfl = _FYPerturbedFn.apply(c_hat, c_true, energy_mat, fy_sigma * y_scale, fy_samples, rng)
            l = l_dfl / denom + lam * l_mse
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        final = float(l.detach().cpu().item())
    if use_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {"model": model.to(device="cpu", dtype=torch.float64).eval(), "x_mean": x_mean, "x_std": x_std,
            "y_scale": y_scale, "train_sec": elapsed, "final_loss": final, "device_used": str(device),
            "arch": arch, "loss": loss, "lam": lam, "seed": seed}


def predict(tr: Dict[str, object], X: np.ndarray) -> np.ndarray:
    """CPU FP64 single-thread inference (identical to R1 predict_deterministic_cpu_fp64_1t for torch models)."""
    return p2b.predict_deterministic_cpu_fp64_1t(tr, X)


# ----------------------------------------------------------------------------- classical forecasters
def persistence(X: np.ndarray) -> np.ndarray:
    return np.clip(np.repeat(X[:, -1:, :], HORIZON, axis=1), CLIP_LO, CLIP_HI)


def ridge_fit_predict(X_fit, Y_fit, X_val, Y_val, X_list, alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)):
    """Closed-form multi-output ridge on standardised flattened lags; alpha chosen by VAL_CAL MSE."""
    xm, xs = float(np.mean(X_fit)), float(np.std(X_fit) + 1e-6)
    ys = float(np.mean(Y_fit) + 1e-6)
    f = lambda X: np.concatenate([((X - xm) / xs).reshape(len(X), -1), np.ones((len(X), 1))], axis=1)  # noqa: E731
    F, T = f(X_fit), (Y_fit / ys).reshape(len(Y_fit), -1)
    best = None
    for a in alphas:
        reg = a * np.eye(F.shape[1])
        reg[-1, -1] = 0.0
        W = np.linalg.solve(F.T @ F + reg, F.T @ T)
        mse_v = float(np.mean((f(X_val) @ W * ys - Y_val.reshape(len(Y_val), -1)) ** 2))
        if best is None or mse_v < best[0]:
            best = (mse_v, a, W)
    _, a, W = best
    outs = [np.clip((f(X) @ W * ys).reshape(len(X), HORIZON, NUM_VMS), CLIP_LO, CLIP_HI) for X in X_list]
    return outs, a


# ----------------------------------------------------------------------------- conformal
def conformal_q(pred_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> np.ndarray:
    """Per-VM split-conformal (1-alpha) quantile of residuals c_true - c_hat (finite-sample rank ceil((n+1)(1-alpha)))."""
    q = np.zeros(pred_cal.shape[2])
    for m in range(pred_cal.shape[2]):
        r = np.sort((y_cal[:, :, m] - pred_cal[:, :, m]).ravel())
        n = len(r)
        k = min(n, int(math.ceil((n + 1) * (1.0 - alpha))))
        q[m] = r[k - 1]
    return q


def apply_margin(pred: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.clip(pred + q[None, None, :], CLIP_LO, CLIP_HI)


# ----------------------------------------------------------------------------- forecast metrics
def forecast_metrics(pred: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    e = pred - y
    return {"bias": float(np.mean(e)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e)))}


# ----------------------------------------------------------------------------- scoring (worker side)
_G: Dict[str, object] = {}


def set_scoring_globals(**kw):
    _G.clear()
    _G.update(kw)


def score_job(job):
    """job = (dataset_key, topo, gamma, window). _G['preds'][dataset_key][arm] -> array (S, W, H, M);
    _G['truth'][dataset_key] -> (W, H, M). Returns one row per (seed, arm)."""
    if _G.get("tie_rule") == "rel_tol_1e-09":
        import p2_2_r4_pairwise as r4p
        r4p.install("tiebreak")
    key, topo, gamma, i = job
    y = _G["truth"][key][i]
    base = _G["bases"][topo]
    true_inst = p2b.replace_instance_carbon(base, y)
    c_low, c_high = p21.compute_carbon_bounds(true_inst)[:2]
    budget = c_low + gamma * max(0.0, c_high - c_low)
    bank = p2b.build_oracle_bank(true_inst, budget)
    t_ub = rc.makespan_upper_bound(true_inst)
    rows = []
    arms = _G["preds"][key][topo]
    only = _G.get("arms_for_gamma", {}).get((key, gamma))
    for arm, arr in arms.items():
        if only is not None and arm not in only:
            continue
        for s in range(arr.shape[0]):
            hat = p2b.replace_instance_carbon(base, arr[s, i])
            sched = p22.CarbonAwareHEFT(carbon_weight=0.5).schedule(hat, budget)
            sc = r2.score_strict(sched, true_inst, budget, bank, t_ub)
            rows.append({"set": key, "topology": topo, "gamma": gamma, "window": i, "seed_idx": s, "arm": arm,
                         "budget": budget, **sc})
    return rows


def run_pool(jobs, workers: int, chunks: int = 2):
    """Fork-based Pool: workers inherit _G without pickling the prediction arrays."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        out = pool.map(score_job, jobs, chunksize=chunks)
    return [r for chunk in out for r in chunk]


def default_workers() -> int:
    return max(1, (os.cpu_count() or 1) - 4)


# ----------------------------------------------------------------------------- statistics
def index_rows(rows):
    idx = {}
    for r in rows:
        idx[(r["set"], r["topology"], r["gamma"], r["window"], r["seed_idx"], r["arm"])] = r
    return idx


def cell_stats(rows, set_key, topo, gamma, arms, ref_arm, n_seeds, n_windows):
    """Per-cell metrics for each arm: mean +- SD over seeds of seed-level means, plus paired comparisons vs ref
    over all (window, seed) pairs (Wilcoxon raw p; Holm applied later across cells)."""
    idx = {(r["window"], r["seed_idx"], r["arm"]): r for r in rows
           if r["set"] == set_key and r["topology"] == topo and r["gamma"] == gamma}
    out = {"set": set_key, "topology": topo, "gamma": gamma, "n_pairs": n_seeds * n_windows}
    for arm in arms:
        per_seed = {"r_bar": [], "r_max": [], "feas": [], "carbon": [], "viol": []}
        for s in range(n_seeds):
            rs = [idx[(w, s, arm)] for w in range(n_windows)]
            per_seed["r_bar"].append(statistics.mean(r["r_bar"] for r in rs))
            per_seed["r_max"].append(statistics.mean(r["r_max"] for r in rs))
            per_seed["feas"].append(sum(r["feasible"] for r in rs) / len(rs))
            per_seed["carbon"].append(statistics.mean(r["realised_carbon_gco2e"] for r in rs))
            per_seed["viol"].append(statistics.mean(r["violation_gco2e"] for r in rs))
        for k, v in per_seed.items():
            out[f"{arm}__{k}_mean"] = float(np.mean(v))
            out[f"{arm}__{k}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        if arm != ref_arm:
            pairs = [(idx[(w, s, arm)], idx[(w, s, ref_arm)]) for s in range(n_seeds) for w in range(n_windows)]
            d = [a["r_bar"] - b["r_bar"] for a, b in pairs]
            out[f"{arm}__d_r_bar"] = statistics.mean(d)
            out[f"{arm}__d_r_max"] = statistics.mean(a["r_max"] - b["r_max"] for a, b in pairs)
            out[f"{arm}__wlt"] = list(rc.wlt(d))
            out[f"{arm}__p_raw"] = rc.wilcoxon_p(d)
            both = [(a, b) for a, b in pairs if a["feasible"] and b["feasible"]]
            out[f"{arm}__n_both_feasible"] = len(both)
            if both:
                df = [a["r_bar"] - b["r_bar"] for a, b in both]
                out[f"{arm}__feasonly_d_r_bar"] = statistics.mean(df)
                out[f"{arm}__feasonly_wlt"] = list(rc.wlt(df))
                out[f"{arm}__feasonly_p_raw"] = rc.wilcoxon_p(df)
            else:
                out[f"{arm}__feasonly_d_r_bar"] = None
                out[f"{arm}__feasonly_wlt"] = [0, 0, 0]
                out[f"{arm}__feasonly_p_raw"] = 1.0
    return out


def holm_cells(cells, arms, ref_arm):
    for arm in arms:
        if arm == ref_arm:
            continue
        for k in ("p", "feasonly_p"):
            adj = rc.holm([c[f"{arm}__{k}_raw"] for c in cells])
            for c, p in zip(cells, adj):
                c[f"{arm}__{k}_holm"] = p


def pooled_summary(cells, rows, set_key, arms, ref_arm, n_seeds):
    """Pooled over the cells: mean +- SD across seeds of the seed-level pooled metric; summed W/L/T; Holm counts."""
    keys = {(c["topology"], c["gamma"]) for c in cells}
    rs = [r for r in rows if r["set"] == set_key and (r["topology"], r["gamma"]) in keys]
    out = {}
    for arm in arms:
        a = [r for r in rs if r["arm"] == arm]
        per = {"r_bar": [], "r_max": [], "feas": []}
        for s in range(n_seeds):
            x = [r for r in a if r["seed_idx"] == s]
            per["r_bar"].append(statistics.mean(r["r_bar"] for r in x))
            per["r_max"].append(statistics.mean(r["r_max"] for r in x))
            per["feas"].append(sum(r["feasible"] for r in x) / len(x))
        o = {f"{k}_mean": float(np.mean(v)) for k, v in per.items()}
        o.update({f"{k}_sd": (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) for k, v in per.items()})
        if arm != ref_arm:
            o["wlt"] = [sum(c[f"{arm}__wlt"][j] for c in cells) for j in range(3)]
            o["cells_lower_r_bar"] = sum(c[f"{arm}__d_r_bar"] < 0 for c in cells)
            o["cells_sig_better_holm05"] = sum(c[f"{arm}__d_r_bar"] < 0 and c[f"{arm}__p_holm"] < 0.05 for c in cells)
            o["cells_sig_worse_holm05"] = sum(c[f"{arm}__d_r_bar"] > 0 and c[f"{arm}__p_holm"] < 0.05 for c in cells)
            o["feasonly_cells_sig_better_holm05"] = sum((c[f"{arm}__feasonly_d_r_bar"] or 0) < 0 and c[f"{arm}__feasonly_p_holm"] < 0.05 for c in cells)
            o["feasonly_cells_sig_worse_holm05"] = sum((c[f"{arm}__feasonly_d_r_bar"] or 0) > 0 and c[f"{arm}__feasonly_p_holm"] < 0.05 for c in cells)
            o["n_cells"] = len(cells)
        out[arm] = o
    return out
