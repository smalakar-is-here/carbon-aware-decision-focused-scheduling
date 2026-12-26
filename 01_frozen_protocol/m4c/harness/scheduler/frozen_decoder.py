"""Feasibility-preserving decoder for V4.1-FRZ.

Implements the frozen S1-S10 semantics directly while avoiding repeated
whole-schedule constraint scans during candidate generation.
"""
from __future__ import annotations

import math

from .state import Schedule, check_constraints


def project(z):
    pi, A, tau = z
    pi = [min(1.0, max(0.0, float(x))) for x in pi]
    tau = [min(1.0, max(0.0, float(x))) for x in tau]
    A = [[min(1.0, max(0.0, float(x))) for x in row] for row in A]
    return pi, A, tau


def decode(z, sc):
    """Decode latent ``(pi,A,tau)`` into a forecast-feasible schedule.

    S1-S10:
    - precedence-eligible task selection by descending ``pi``;
    - machine ranking by descending ``A``;
    - earliest/latest boundaries;
    - temporal target from ``tau`` using floor discretisation;
    - candidate starts filtered by residual capacity and cumulative forecast
      carbon budget;
    - first ranked feasible machine wins, with lexicographic start selection;
    - final full hard-constraint validation.
    """
    pi, A, tau = project(z)
    s = Schedule()
    done = set()
    wf = sc.workflow
    residual = {
        (j, t): float(machine.capacity)
        for j, machine in enumerate(sc.machines)
        for t in range(sc.horizon)
    }
    cumulative_forecast_carbon = 0.0

    while len(done) < len(wf.tasks):
        eligible = [
            i for i in wf.tasks
            if i not in done and all(p in done for p in wf.predecessors(i))
        ]
        if not eligible:
            return None
        # Frozen S2: argmax pi; deterministic task-id tie break.
        i = min(eligible, key=lambda x: (-pi[x], x))
        task = wf.tasks[i]

        # Frozen S3: rank machines by A_ij descending.
        machine_order = sorted(range(len(sc.machines)), key=lambda j: (-A[i][j], j))
        release = max(
            (
                s.start[p]
                + wf.tasks[p].slots(sc.delta)[s.assignment[p]]
                for p in wf.predecessors(i)
            ),
            default=0,
        )

        committed = False
        for j in machine_order:
            q = task.slots(sc.delta)[j]
            latest = sc.horizon - q
            if release > latest:
                continue
            target = int(math.floor(tau[i] * max(0, latest - release))) + int(release)
            machine = sc.machines[j]
            chosen = None

            for st in range(int(release), int(latest) + 1):
                if any(
                    residual[(j, t)] < task.demand - 1e-12
                    for t in range(st, st + q)
                ):
                    continue

                inc = sum(
                    (machine.power[i] / 1000.0)
                    * machine.pue
                    * sc.delta
                    * sc.carbon.forecast[(machine.region, t)]
                    for t in range(st, st + q)
                )
                if cumulative_forecast_carbon + inc > sc.carbon_budget + 1e-12:
                    continue

                key = (abs(st - target), float(inc), st)
                if chosen is None or key < chosen[0]:
                    chosen = (key, st, float(inc))

            if chosen is None:
                continue

            _, st, inc = chosen
            s.assignment[i] = j
            s.start[i] = st
            for t in range(st, st + q):
                residual[(j, t)] -= task.demand
            cumulative_forecast_carbon += inc
            done.add(i)
            committed = True
            break

        if not committed:
            return None

    return None if check_constraints(s, sc, forecast=True) else s
