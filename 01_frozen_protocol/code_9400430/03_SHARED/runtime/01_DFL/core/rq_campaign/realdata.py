"""Fail-closed loading and windowing of the bound CO2Map v3 splits.

No interpolation, filling, clipping, winsorisation, dropping or unit change.
TEST can only be loaded with `allow_test=True` (sealed until the evaluation wave).
"""
from __future__ import annotations

import csv
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import bindings as B


class DataGateError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_split(data_dir, name: str, allow_test: bool = False):
    if name not in B.SPLITS:
        raise DataGateError(f"unknown split {name}")
    if name == "TEST" and not allow_test:
        raise DataGateError("TEST is sealed: allow_test=True is required (evaluation wave only)")
    fname, sha, rows = B.SPLITS[name]
    path = Path(data_dir) / fname
    if not path.is_file():
        raise DataGateError(f"missing split file {path}")
    got = _sha(path)
    if got != sha:
        raise DataGateError(f"{name} sha256 mismatch: {got} != {sha}")
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        if header != ["timestamp_utc", *B.REGION_ORDER]:
            raise DataGateError(f"{name} header {header} != timestamp_utc + {B.REGION_ORDER}")
        ts, vals = [], []
        for row in r:
            ts.append(row[0])
            vals.append([float(x) for x in row[1:]])
    a = np.asarray(vals, dtype=np.float64)
    if a.shape != (rows, 3):
        raise DataGateError(f"{name} shape {a.shape} != ({rows}, 3)")
    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise DataGateError(f"{name} contains non-finite or non-positive values")
    t = [datetime.fromisoformat(x.replace("Z", "+00:00")).astimezone(timezone.utc) for x in ts]
    step = timedelta(hours=B.SLOT_HOURS)
    if any(b - a_ != step for a_, b in zip(t, t[1:])):
        raise DataGateError(f"{name} is not continuous hourly")
    return ts, a


def windows(arr: np.ndarray, history: int = B.HISTORY, horizon: int = B.HORIZON, stride: int = 1,
            start: int = 0):
    """X[n] = arr[s:s+history], Y[n] = arr[s+history:s+history+horizon], s = start + n*stride."""
    T = arr.shape[0]
    starts = np.arange(start, T - history - horizon + 1, stride)
    X = np.stack([arr[s:s + history] for s in starts])
    Y = np.stack([arr[s + history:s + history + horizon] for s in starts])
    return X, Y, starts


def sigma_r(train_arr: np.ndarray, horizon: int = B.HORIZON) -> float:
    """D-17: pooled TRAIN RMSE of seasonal-naive(24): the 24-h history repeated over the horizon."""
    if B.HISTORY != 24:
        raise DataGateError("sigma_R rule is bound for HISTORY == 24")
    X, Y, _ = windows(train_arr, horizon=horizon)
    reps = int(np.ceil(horizon / B.HISTORY))
    F = np.tile(X, (1, reps, 1))[:, :horizon]
    v = float(np.sqrt(np.mean((Y - F) ** 2)))
    if not np.isfinite(v) or v <= 0:
        raise DataGateError("sigma_R not positive finite")
    return v


def check_pretest_scale(train, val, cal) -> dict:
    """RULE_A premise: every pre-test value strictly below C_MAX; TRAIN max equals the bound value."""
    m = {"TRAIN": float(train.max()), "VAL": float(val.max()), "CAL": float(cal.max())}
    if abs(m["TRAIN"] - B.TRAIN_MAX_G_PER_KWH) > 1e-9:
        raise DataGateError(f"TRAIN max {m['TRAIN']} != bound {B.TRAIN_MAX_G_PER_KWH}")
    if max(m.values()) >= B.C_MAX:
        raise DataGateError("a pre-test value reaches C_MAX")
    return m
