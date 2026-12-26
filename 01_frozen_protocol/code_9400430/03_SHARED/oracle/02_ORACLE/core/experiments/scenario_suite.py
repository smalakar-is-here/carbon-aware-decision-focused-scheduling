"""Controlled synthetic scenario suite for CarbonLGMH paper experiments.

Defines 5 workflow families x 3 carbon-region profiles = 15 scenario blocks.
All scenarios are deterministic for a supplied seed and keep the frozen V4.1-FRZ
objective/constraint semantics (time-indexed capacity, DAG precedence, horizon,
and hard forecast-carbon budget).
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import math
from typing import Dict, Iterable, List, Tuple

import numpy as np

from models.workflow import Task, Workflow
from models.machine import Machine
from models.carbon_trace import CarbonTrace
from models.scenario import Scenario
from baselines.greedy_ca_st import greedy_ca_st
from evaluation.normalization import bounds

HORIZON = 72
DELTA = 1
REGIONS = (0, 1, 2)


def _edges_for_family(family: str, n: int) -> List[Tuple[int, int]]:
    if family == "chain":
        return [(i, i + 1) for i in range(n - 1)]
    if family == "fork_join":
        edges = [(0, i) for i in range(1, n - 1)]
        edges.extend((i, n - 1) for i in range(1, n - 1))
        return edges
    if family == "diamond":
        # 0 -> 1,2,3 -> 4,5,6 -> 7 (for n=8)
        if n != 8:
            raise ValueError("diamond family is fixed at n=8")
        return [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 5),
                (3, 6), (4, 7), (5, 7), (6, 7)]
    if family == "wide":
        # One root, two middle layers, one sink; sparse cross-links.
        root = 0
        sink = n - 1
        mids = list(range(1, n - 1))
        edges = [(root, i) for i in mids]
        for i, task in enumerate(mids):
            if i > 0:
                edges.append((mids[i - 1], task))
        edges.extend((i, sink) for i in mids)
        return edges
    if family == "mixed":
        # Two short chains merge, then a final sink task.
        return [(0, 1), (1, 2), (2, 6), (3, 4), (4, 5), (5, 6), (6, 7)]
    raise ValueError(f"unknown workflow family: {family}")


def _family_sizes() -> Dict[str, int]:
    return {"chain": 6, "fork_join": 7, "diamond": 8, "wide": 9, "mixed": 8}


def _make_machines() -> List[Machine]:
    # Two machines per synthetic region. Power varies by task and machine so
    # energy/carbon are not identical across placements.
    machines: List[Machine] = []
    for j in range(6):
        region = j % 3
        pue = 1.15 + 0.05 * region + 0.01 * (j // 3)
        machines.append(Machine(
            id=j,
            region=region,
            capacity=6.0,
            pue=pue,
            power={i: 55.0 + 4.0 * ((i + j) % 5) + 3.0 * (j // 2) for i in range(20)},
        ))
    return machines


def _base_runtime(task_id: int, machine_id: int, family_idx: int) -> float:
    return 1.0 + 0.10 * ((task_id + 2 * machine_id + family_idx) % 5)


def build_workflow(family: str, seed: int = 42) -> Workflow:
    sizes = _family_sizes()
    n = sizes[family]
    fam_idx = list(sizes).index(family)
    rng = np.random.default_rng(seed + 101 * fam_idx)
    tasks = {}
    for i in range(n):
        runtime = {j: max(1.0, _base_runtime(i, j, fam_idx) + float(rng.choice([0.0, 0.0, 0.25]))) for j in range(6)}
        demand = float(1 + ((i + fam_idx) % 2))
        # Tight/medium deadline is set later in scenario construction because
        # it depends on the desired deadline regime.
        tasks[i] = Task(id=i, runtime=runtime, demand=demand, deadline=HORIZON)
    return Workflow(tasks=tasks, edges=_edges_for_family(family, n))


def _critical_path_slots(workflow: Workflow, delta: int) -> int:
    order = []
    indeg = {i: 0 for i in workflow.tasks}
    succ = {i: [] for i in workflow.tasks}
    for a, b in workflow.edges:
        indeg[b] += 1
        succ[a].append(b)
    queue = [i for i, d in indeg.items() if d == 0]
    while queue:
        i = queue.pop(0)
        order.append(i)
        for j in succ[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                queue.append(j)
    if len(order) != len(workflow.tasks):
        raise ValueError("workflow is not a DAG")
    longest = {i: 0 for i in workflow.tasks}
    for i in order:
        dur = min(workflow.tasks[i].slots(delta).values())
        pred_finish = max((longest[p] for p in workflow.predecessors(i)), default=0)
        longest[i] = pred_finish + dur
    return max(longest.values(), default=0)


def _carbon_profile(region: int, kind: str, horizon: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(horizon, dtype=float)
    if kind == "flat":
        values = np.full(horizon, 190.0 + 8.0 * region)
    elif kind == "diurnal":
        # Controlled rising trace for the initial campaign: variability is
        # present, but the lowest-carbon opportunities occur early enough that
        # the myopic baseline does not repeatedly create temporal dead-ends.
        values = 100.0 + 3.2 * t + 8.0 * region
    elif kind == "highvar":
        block = (t.astype(int) // 6) % 2
        values = np.where(block == 0, 70.0 + 8.0 * region, 390.0 - 12.0 * region)
    else:
        raise ValueError(f"unknown carbon profile {kind}")
    return np.clip(values, 20.0, 450.0)


def build_scenario(
    workflow_family: str,
    carbon_region: int,
    seed: int = 42,
    deadline_regime: str = "medium",
    carbon_profile: str | None = None,
    perfect_forecast: bool = True,
) -> Scenario:
    if carbon_region not in REGIONS:
        raise ValueError("carbon_region must be 0, 1, or 2")
    profile = carbon_profile or ("flat", "diurnal", "highvar")[carbon_region]
    rng = np.random.default_rng(seed + 997 * carbon_region + 17 * list(_family_sizes()).index(workflow_family))
    workflow = build_workflow(workflow_family, seed=seed)
    machines = _make_machines()
    cp = _critical_path_slots(workflow, DELTA)

    if deadline_regime == "tight":
        slack = 12
    elif deadline_regime == "medium":
        slack = 24
    elif deadline_regime == "loose":
        slack = 30
    else:
        raise ValueError("deadline_regime must be tight, medium, or loose")
    deadline = min(HORIZON, cp + slack)
    for task in workflow.tasks.values():
        task.deadline = deadline

    traces: Dict[Tuple[int, int], float] = {}
    for region in REGIONS:
        vals = _carbon_profile(region, profile, HORIZON, rng)
        for t, value in enumerate(vals):
            traces[(region, t)] = float(value)

    # Use the frozen structural carbon upper bound as the initial controlled
    # budget. This keeps scenario construction independent of any baseline
    # behaviour and makes the first RQ3 isolation a non-binding-budget search.
    preliminary = Scenario(
        workflow=workflow,
        machines=machines,
        carbon=CarbonTrace(realised=dict(traces), forecast=dict(traces)),
        delta=DELTA,
        horizon=HORIZON,
        carbon_budget=1e12,
        ci_max=450.0,
    )
    budget = float(bounds(preliminary)[0])

    forecast = dict(traces) if perfect_forecast else dict(traces)
    # M4B currently focuses on the perfect-information RQ3 isolation. The
    # general forecast path stays explicit for later DFL experiments.
    return Scenario(
        workflow=workflow,
        machines=machines,
        carbon=CarbonTrace(realised=dict(traces), forecast=forecast),
        delta=DELTA,
        horizon=HORIZON,
        carbon_budget=budget,
        ci_max=450.0,
    )


def scenario_blocks(seed: int = 42, deadline_regime: str = "medium", perfect_forecast: bool = True):
    out = []
    for family in _family_sizes():
        for region in REGIONS:
            sc = build_scenario(family, region, seed=seed, deadline_regime=deadline_regime, perfect_forecast=perfect_forecast)
            out.append({"workflow": family, "region": region, "scenario": sc})
    return out


def describe_block(block: dict) -> dict:
    sc = block["scenario"]
    values = list(sc.carbon.realised.values())
    return {
        "workflow": block["workflow"],
        "region": int(block["region"]),
        "tasks": len(sc.workflow.tasks),
        "machines": len(sc.machines),
        "horizon": sc.horizon,
        "deadline": next(iter(sc.workflow.tasks.values())).deadline if sc.workflow.tasks else None,
        "carbon_budget": sc.carbon_budget,
        "ci_min": min(values),
        "ci_mean": float(np.mean(values)),
        "ci_max": max(values),
        "ci_variance": float(np.var(values)),
    }


def write_manifest(path: str | Path, seed: int = 42) -> Path:
    path = Path(path)
    records = [describe_block(b) for b in scenario_blocks(seed=seed)]
    path.write_text(json.dumps({"seed": seed, "n_blocks": len(records), "blocks": records}, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=str, default="m4b_scenario_manifest.json")
    args = ap.parse_args()
    out = write_manifest(args.output, seed=args.seed)
    print(out)
