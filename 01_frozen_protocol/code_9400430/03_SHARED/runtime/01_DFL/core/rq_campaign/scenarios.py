"""Real-data scheduling scenarios for RQ1/RQ2 (H = 24, three CO2Map regions).

Workflow families, machines and runtimes come unchanged from the frozen scenario
suite (oracle core).  Real carbon replaces the synthetic profiles.

D-21 (held-out region semantics): for training-time scenarios with held-out region r,
the machines located in region r are removed (machine indices are renumbered and task
runtimes re-keyed positionally, because the frozen decoder, constraints and objectives
index machines by position).  Evaluation scenarios use all six machines.
"""
from __future__ import annotations

import copy
from typing import Optional

import numpy as np

from . import _paths
from . import bindings as B
from models.carbon_trace import CarbonTrace
from models.scenario import Scenario
from models.workflow import Task, Workflow
from evaluation.normalization import bounds


def _trace(hk: np.ndarray, horizon: int) -> dict:
    hk = np.asarray(hk, dtype=float)
    if hk.shape != (horizon, 3):
        raise ValueError(f"carbon window must be ({horizon}, 3), got {hk.shape}")
    return {(int(k), int(t)): float(hk[t, k]) for t in range(horizon) for k in range(3)}


def build_scenario(family: str, forecast_hk, truth_hk, heldout_region: Optional[int] = None,
                   horizon: int = B.HORIZON, slack: int = B.SLACK_SLOTS,
                   regions: Optional[tuple] = None) -> Scenario:
    """regions (EXTENSION E1 only; None = frozen): machine regions available in the problem variant.
    The held-out region, if given, is removed from that set; at least one region must remain."""
    if family not in B.WORKFLOWS:
        raise ValueError(f"unknown family {family}")
    suite = _paths.scenario_suite()
    wf = suite.build_workflow(family, seed=B.WORKFLOW_SEED)
    machines = suite._make_machines()
    avail = set((0, 1, 2) if regions is None else regions)
    if not avail or not avail <= {0, 1, 2}:
        raise ValueError(f"bad regions {regions!r}")
    if heldout_region is not None:
        if heldout_region not in (0, 1, 2):
            raise ValueError("heldout_region must be 0, 1, 2 or None")
        avail.discard(heldout_region)
        if not avail:
            raise ValueError("no region left after holding out")
    if avail != {0, 1, 2}:
        keep = [j for j, m in enumerate(machines) if m.region in avail]
        new_m = []
        for new_j, old_j in enumerate(keep):
            m = copy.deepcopy(machines[old_j])
            m.id = new_j
            new_m.append(m)
        tasks = {i: Task(id=t.id, runtime={new_j: t.runtime[old_j] for new_j, old_j in enumerate(keep)},
                         demand=t.demand, deadline=t.deadline) for i, t in wf.tasks.items()}
        wf = Workflow(tasks=tasks, edges=list(wf.edges))
        machines = new_m
    cp = suite._critical_path_slots(wf, 1)
    deadline = min(horizon, cp + slack)
    for t in wf.tasks.values():
        t.deadline = deadline
    sc = Scenario(workflow=wf, machines=machines,
                  carbon=CarbonTrace(realised=_trace(truth_hk, horizon), forecast=_trace(forecast_hk, horizon)),
                  delta=1, horizon=horizon, carbon_budget=1e12, ci_max=B.C_MAX)
    sc.carbon_budget = float(bounds(sc)[0])        # D-04: U1 = C_MAX * U2
    return sc
