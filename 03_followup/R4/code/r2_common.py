"""Shared helpers for the R2 (no-fallback-leak) Tier-2 vNext run.

Imports the R1 turnkey modules UNMODIFIED from ./r1_modules (byte-identical copies).
Writes nothing itself.
"""
from __future__ import annotations

import csv
import math
import pathlib
import sys
from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "r1_modules"))

import p2_1_feasibility_seeding as p21  # noqa: E402

TIE_TOL = 1e-12


def read_co2map_matrix(csv_path: str) -> Tuple[np.ndarray, List[str]]:
    """Read the zone columns (everything except timestamp) of a CO2Map split CSV."""
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        cols = [i for i, h in enumerate(header) if "time" not in h.lower() and "date" not in h.lower()]
        rows = [[float(r[i]) for i in cols] for r in reader]
    return np.asarray(rows, dtype=np.float64), [header[i] for i in cols]


def apply_co2map_window(inst: "p21.WorkflowInstance", mat: np.ndarray, start: int) -> "p21.WorkflowInstance":
    """Replace each VM's carbon trace by a CO2Map window (same tiling rule as the R1 P2-2b loader:
    VM j uses zone column j % Z, rolled by 3 slots per wrap)."""
    n_slots = len(inst.vms[0].carbon_trace)
    z = mat.shape[1]
    new_vms = []
    for j, vm in enumerate(inst.vms):
        col = mat[:, j % z]
        shift = (j // z) * 3
        seg = col[start + shift : start + shift + n_slots]
        new_vms.append(replace(vm, carbon_trace=tuple(float(max(1.0, v)) for v in seg)))
    return replace(inst, vms=tuple(new_vms))


def makespan_upper_bound(inst: "p21.WorkflowInstance") -> float:
    """Upper bound on the makespan of ANY assignment under p21.evaluate_assignment semantics.

    By induction over the topological order, finish(k) <= sum_{j<=k} (max_m dur_jm + max_p comm_jp),
    because start(k) = max(vm_ready, max_p(finish(p) + comm)) and both terms are bounded by the
    finish time of an earlier task plus the largest incoming transfer of k.
    """
    min_bw = min(vm.bandwidth_mbps for vm in inst.vms)
    total = 0.0
    for t in inst.tasks:
        dmax = max(p21.task_execution_time(t, vm) for vm in inst.vms)
        cmax = 0.0
        for pid in t.predecessors:
            mb = t.data_in.get(pid, 0.0)
            if mb > 0.0:
                cmax = max(cmax, mb * 8.0 / min_bw)
        total += dmax + cmax
    return total


def wlt(diffs: Sequence[float], tol: float = TIE_TOL) -> Tuple[int, int, int]:
    """Win/Loss/Tie of arm A vs arm B given diffs = A - B (lower is better for A)."""
    w = sum(1 for d in diffs if d < -tol)
    l = sum(1 for d in diffs if d > tol)
    return w, l, len(diffs) - w - l


def holm(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adj[i] = running
    return adj


def wilcoxon_p(diffs: Sequence[float], tol: float = TIE_TOL) -> float:
    """Two-sided Wilcoxon signed-rank on non-zero diffs; 1.0 if fewer than 3 non-zero (same rule as R1)."""
    from scipy.stats import wilcoxon

    nz = [d for d in diffs if abs(d) > tol]
    if len(nz) < 3:
        return 1.0
    p = float(wilcoxon(nz, alternative="two-sided", zero_method="wilcox").pvalue)
    return p if math.isfinite(p) else 1.0


def fmt_p(p: float) -> str:
    return "$<10^{-4}$" if p < 1e-4 else f"{p:.4f}"


def fmt_pct(x: float) -> str:
    return f"{100.0 * x:.1f}\\%"
