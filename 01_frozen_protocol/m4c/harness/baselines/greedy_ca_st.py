"""Constraint-aligned Carbon-Aware Spatiotemporal Greedy baseline."""
from __future__ import annotations

from scheduler.state import Schedule, check_constraints
from evaluation.objectives import direct_f1, direct_f2, direct_f3, direct_f4
from evaluation.normalization import normalize


def greedy_ca_st(scenario):
    """Build a feasible schedule using myopic forecast-carbon minimisation.

    For each precedence-eligible task, enumerate machine/start pairs satisfying
    the same frozen hard constraints. If any candidate meets that task's
    deadline, restrict the pool to those candidates. Select by incremental
    forecast carbon, earliest completion, facility energy, start, machine id.
    """
    wf = scenario.workflow
    s = Schedule()
    residual = {
        (j, t): float(machine.capacity)
        for j, machine in enumerate(scenario.machines)
        for t in range(scenario.horizon)
    }
    current_carbon = 0.0
    scheduled = set()

    while len(scheduled) < len(wf.tasks):
        eligible = [
            i for i in wf.tasks
            if i not in scheduled and all(p in scheduled for p in wf.predecessors(i))
        ]
        if not eligible:
            raise RuntimeError("workflow is not a DAG or no eligible task exists")
        i = min(eligible, key=lambda x: (wf.tasks[x].deadline, x))
        task = wf.tasks[i]
        pred_release = max(
            (
                s.start[p]
                + wf.tasks[p].slots(scenario.delta)[s.assignment[p]]
                for p in wf.predecessors(i)
            ),
            default=0,
        )

        candidates = []
        for j, machine in enumerate(scenario.machines):
            q = task.slots(scenario.delta)[j]
            latest = scenario.horizon - q
            if pred_release > latest:
                continue
            inc_energy = (machine.power[i] / 1000.0) * machine.pue * q * scenario.delta
            for st in range(int(pred_release), int(latest) + 1):
                if any(
                    residual[(j, t)] < task.demand - 1e-12
                    for t in range(st, st + q)
                ):
                    continue
                inc_carbon = sum(
                    (machine.power[i] / 1000.0)
                    * machine.pue
                    * scenario.delta
                    * scenario.carbon.forecast[(machine.region, t)]
                    for t in range(st, st + q)
                )
                if current_carbon + inc_carbon > scenario.carbon_budget + 1e-12:
                    continue
                candidates.append({
                    "j": j,
                    "st": st,
                    "completion": st + q,
                    "carbon": float(inc_carbon),
                    "energy": float(inc_energy),
                    "sla_ok": st + q <= task.deadline,
                })

        if not candidates:
            raise RuntimeError(f"Greedy-CA-ST found no feasible placement for task {i}")

        deadline_feasible = [c for c in candidates if c["sla_ok"]]
        pool = deadline_feasible or candidates
        chosen = min(
            pool,
            key=lambda c: (
                c["carbon"],
                c["completion"],
                c["energy"],
                c["st"],
                c["j"],
            ),
        )
        j, st = chosen["j"], chosen["st"]
        q = task.slots(scenario.delta)[j]
        s.assignment[i] = j
        s.start[i] = st
        for t in range(st, st + q):
            residual[(j, t)] -= task.demand
        current_carbon += chosen["carbon"]
        scheduled.add(i)

    violations = check_constraints(s, scenario, forecast=True)
    if violations:
        raise RuntimeError("Greedy-CA-ST returned an infeasible schedule: " + str(violations))

    vals = [
        direct_f1(s, scenario, truth=True),
        direct_f2(s, scenario),
        direct_f3(s, scenario),
        direct_f4(s, scenario),
    ]
    return {
        "schedule": s,
        "truth_objectives": vals,
        "normalized_truth": normalize(vals, scenario),
        "forecast_carbon": direct_f1(s, scenario, truth=False),
    }
