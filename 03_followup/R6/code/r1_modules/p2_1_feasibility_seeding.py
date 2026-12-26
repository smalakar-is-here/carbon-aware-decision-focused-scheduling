#!/usr/bin/env python3
"""
CarbonLGMH Phase-2 vNext — Gate P2-1:
Feasibility-Preserving Seeding & Deterministic Lexicographic Tie-Breaking.

Addresses Phase-1 A/B/C diagnostics:
  - Phase-1 A: Binding carbon caps (f in {0.05, 0.10, 0.15}) trigger 30-100%
    truth fallbacks under random initialization even on feasible instances.
  - Phase-1 B: Scaling population to pop=120 breaks initialization on `wide` DAGs.
  - Phase-1 C: Median 4.4e-16 near-tie margins cause 24-28% unit flips under
    floating-point drift without an explicit epsilon-quantized tie-breaker.

Strictly isolated from immutable v4.1-FRZ (commit 9400430).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_EPS: float = 1e-12
BINDING_FRACTIONS: Tuple[float, ...] = (0.05, 0.10, 0.15)


@dataclass(frozen=True)
class DAGTask:
    """Single task node in a workflow DAG."""
    task_id: int
    work: float  # Compute units (e.g., MI / GFLOPs)
    predecessors: Tuple[int, ...] = ()
    successors: Tuple[int, ...] = ()
    data_in: Dict[int, float] = field(default_factory=dict)  # pred_id -> MB


@dataclass(frozen=True)
class VMNode:
    """Heterogeneous cloud VM with speed, power, and time-varying carbon trace."""
    vm_id: int
    speed: float  # Compute units per second
    power_kw: float  # Active power draw in kW
    carbon_trace: Tuple[float, ...]  # gCO2e / kWh per time slot (1 slot = slot_sec)
    bandwidth_mbps: float = 100.0


@dataclass(frozen=True)
class WorkflowInstance:
    """Deterministic carbon-capped DAG workflow scheduling instance."""
    name: str
    topology: str
    tasks: Tuple[DAGTask, ...]
    vms: Tuple[VMNode, ...]
    slot_sec: float = 60.0

    @property
    def num_tasks(self) -> int:
        return len(self.tasks)

    @property
    def num_vms(self) -> int:
        return len(self.vms)

    def task_by_id(self, task_id: int) -> DAGTask:
        return self.tasks[task_id]


@dataclass(frozen=True)
class ScheduleResult:
    """Evaluated schedule with exact carbon, makespan, and feasibility status."""
    assignment: Tuple[int, ...]  # vm_id per task_id
    start_times: Tuple[float, ...]
    finish_times: Tuple[float, ...]
    makespan: float
    carbon_gco2e: float
    budget_gco2e: float
    feasible: bool
    violation: float


def lexicographic_compare(
    cost: float,
    makespan: float,
    task_id_tuple: Sequence[int],
    eps: float = DEFAULT_EPS,
) -> Tuple[int, int, Tuple[int, ...]]:
    """
    Deterministic epsilon-quantized lexicographic key for schedule comparison.

    Quantizes `cost` (e.g., carbon emissions or scalarized objective) and
    `makespan` to integer multiples of `eps` (default 1e-12), breaking exact
    epsilon-ties deterministically by `task_id_tuple`. This eliminates
    4.4e-16 IEEE-754 floating-point tie-flips across CPU/GPU platforms.

    Returns a canonical tuple that can be compared directly with `<`, `==`,
    `min()`, or `sorted()`.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps}")
    if not (math.isfinite(cost) and math.isfinite(makespan)):
        raise ValueError(f"Non-finite objective values: cost={cost}, makespan={makespan}")

    q_cost = int(round(cost / eps))
    q_makespan = int(round(makespan / eps))
    return (q_cost, q_makespan, tuple(int(x) for x in task_id_tuple))


def lexicographic_is_better(
    cand_a: Tuple[float, float, Sequence[int]],
    cand_b: Tuple[float, float, Sequence[int]],
    eps: float = DEFAULT_EPS,
) -> bool:
    """Return True iff candidate A strictly beats candidate B under eps-lexicographic order."""
    return lexicographic_compare(*cand_a, eps=eps) < lexicographic_compare(*cand_b, eps=eps)


def topological_order(instance: WorkflowInstance) -> Tuple[int, ...]:
    """Deterministic Kahn's topological sort breaking ties by smallest task_id."""
    in_deg = [len(t.predecessors) for t in instance.tasks]
    heap = [t.task_id for t in instance.tasks if in_deg[t.task_id] == 0]
    heapq.heapify(heap)
    order: List[int] = []
    while heap:
        tid = heapq.heappop(heap)
        order.append(tid)
        for succ in instance.tasks[tid].successors:
            in_deg[succ] -= 1
            if in_deg[succ] == 0:
                heapq.heappush(heap, succ)
    if len(order) != instance.num_tasks:
        raise ValueError(f"Workflow {instance.name} contains a cycle.")
    return tuple(order)


def task_execution_time(task: DAGTask, vm: VMNode) -> float:
    """Execution duration in seconds for `task` on `vm`."""
    return task.work / vm.speed


def task_carbon_emissions(
    task: DAGTask,
    vm: VMNode,
    start_time: float,
    slot_sec: float,
) -> float:
    """
    Integrate time-varying operational carbon (gCO2e) over [start_time, finish_time].
    """
    dur = task_execution_time(task, vm)
    if dur <= 0.0:
        return 0.0
    end_time = start_time + dur
    trace = vm.carbon_trace
    n_slots = len(trace)
    total_gco2e = 0.0
    t = start_time
    while t < end_time - 1e-15:
        slot_idx = int(t // slot_sec)
        clamped_idx = min(slot_idx, n_slots - 1)
        slot_end = (slot_idx + 1) * slot_sec
        dt = min(end_time, slot_end) - t
        energy_kwh = vm.power_kw * (dt / 3600.0)
        total_gco2e += energy_kwh * trace[clamped_idx]
        t += dt
    return total_gco2e


def comm_time(
    pred_task: DAGTask,
    task: DAGTask,
    pred_vm: VMNode,
    vm: VMNode,
) -> float:
    """Inter-task data transfer delay in seconds (0 if co-located on same VM)."""
    if pred_vm.vm_id == vm.vm_id:
        return 0.0
    data_mb = task.data_in.get(pred_task.task_id, 0.0)
    if data_mb <= 0.0:
        return 0.0
    bw = min(pred_vm.bandwidth_mbps, vm.bandwidth_mbps)
    return (data_mb * 8.0) / bw


def evaluate_assignment(
    instance: WorkflowInstance,
    assignment: Sequence[int],
    budget_gco2e: float,
    order: Optional[Sequence[int]] = None,
) -> ScheduleResult:
    """
    Deterministically simulate a task-to-VM assignment under precedence and
    VM availability constraints, returning exact carbon, makespan, and feasibility.
    """
    if len(assignment) != instance.num_tasks:
        raise ValueError("Assignment length must match number of tasks.")
    topo = tuple(order) if order is not None else topological_order(instance)

    vm_ready = [0.0] * instance.num_vms
    start_times = [0.0] * instance.num_tasks
    finish_times = [0.0] * instance.num_tasks
    total_carbon = 0.0

    for tid in topo:
        task = instance.tasks[tid]
        vm_id = int(assignment[tid])
        vm = instance.vms[vm_id]

        dep_ready = 0.0
        for pid in task.predecessors:
            p_vm = instance.vms[int(assignment[pid])]
            arr = finish_times[pid] + comm_time(instance.tasks[pid], task, p_vm, vm)
            if arr > dep_ready:
                dep_ready = arr

        st = max(vm_ready[vm_id], dep_ready)
        dur = task_execution_time(task, vm)
        ft = st + dur

        start_times[tid] = st
        finish_times[tid] = ft
        vm_ready[vm_id] = ft
        total_carbon += task_carbon_emissions(task, vm, st, instance.slot_sec)

    makespan = max(finish_times) if finish_times else 0.0
    violation = max(0.0, total_carbon - budget_gco2e)
    feasible = total_carbon <= budget_gco2e + 1e-9
    return ScheduleResult(
        assignment=tuple(int(v) for v in assignment),
        start_times=tuple(start_times),
        finish_times=tuple(finish_times),
        makespan=makespan,
        carbon_gco2e=total_carbon,
        budget_gco2e=budget_gco2e,
        feasible=feasible,
        violation=0.0 if feasible else violation,
    )


def compute_carbon_bounds(
    instance: WorkflowInstance,
    eps: float = DEFAULT_EPS,
) -> Tuple[float, float, Tuple[int, ...]]:
    """
    Compute a precedence-respecting minimum-carbon lower-bound schedule (L)
    and an unconstrained fastest-VM upper-bound carbon schedule (U).

    Returns (L_gco2e, U_gco2e, min_carbon_assignment).
    """
    topo = topological_order(instance)

    # Minimum-carbon greedy schedule (sequential exact incremental carbon)
    vm_ready_min = [0.0] * instance.num_vms
    finish_min = [0.0] * instance.num_tasks
    assign_min = [0] * instance.num_tasks
    total_min = 0.0

    for tid in topo:
        task = instance.tasks[tid]
        best_key: Optional[Tuple[int, int, Tuple[int, ...]]] = None
        best_choice: Tuple[int, float, float, float] = (0, 0.0, 0.0, 0.0)
        for vm in instance.vms:
            dep_ready = 0.0
            for pid in task.predecessors:
                arr = finish_min[pid] + comm_time(
                    instance.tasks[pid], task, instance.vms[assign_min[pid]], vm
                )
                if arr > dep_ready:
                    dep_ready = arr
            st = max(vm_ready_min[vm.vm_id], dep_ready)
            ft = st + task_execution_time(task, vm)
            c_inc = task_carbon_emissions(task, vm, st, instance.slot_sec)
            key = lexicographic_compare(c_inc, ft, (tid, vm.vm_id), eps=eps)
            if best_key is None or key < best_key:
                best_key = key
                best_choice = (vm.vm_id, st, ft, c_inc)

        vm_id, _, ft, c_inc = best_choice
        assign_min[tid] = vm_id
        finish_min[tid] = ft
        vm_ready_min[vm_id] = ft
        total_min += c_inc

    # Unconstrained fastest-finish (EFT) upper bound schedule
    vm_ready_fast = [0.0] * instance.num_vms
    finish_fast = [0.0] * instance.num_tasks
    assign_fast = [0] * instance.num_tasks
    total_fast = 0.0

    for tid in topo:
        task = instance.tasks[tid]
        best_key = None
        best_choice = (0, 0.0, 0.0, 0.0)
        for vm in instance.vms:
            dep_ready = 0.0
            for pid in task.predecessors:
                arr = finish_fast[pid] + comm_time(
                    instance.tasks[pid], task, instance.vms[assign_fast[pid]], vm
                )
                if arr > dep_ready:
                    dep_ready = arr
            st = max(vm_ready_fast[vm.vm_id], dep_ready)
            ft = st + task_execution_time(task, vm)
            c_inc = task_carbon_emissions(task, vm, st, instance.slot_sec)
            # Minimize finish time first, break ties by lower carbon
            key = lexicographic_compare(ft, c_inc, (tid, vm.vm_id), eps=eps)
            if best_key is None or key < best_key:
                best_key = key
                best_choice = (vm.vm_id, st, ft, c_inc)

        vm_id, _, ft, c_inc = best_choice
        assign_fast[tid] = vm_id
        finish_fast[tid] = ft
        vm_ready_fast[vm_id] = ft
        total_fast += c_inc

    u_bound = max(total_fast, total_min * 1.05 + 1e-6)
    return total_min, u_bound, tuple(assign_min)


def build_feasible_seed_schedule(
    instance: WorkflowInstance,
    budget_gco2e: float,
    eps: float = DEFAULT_EPS,
    max_improve_passes: int = 2,
) -> ScheduleResult:
    """
    Construct a deterministic, budget-feasible seed schedule for carbon-capped
    DAG workflows (f in {0.05, 0.10, 0.15}).

    Stage 1: Build the precedence-respecting minimum-carbon schedule.
    Stage 2: Perform deterministic budget-preserving makespan improvement moves
             (greedily shifting critical tasks to faster VMs while strictly
             maintaining carbon <= budget_gco2e and breaking ties via
             `lexicographic_compare`).
    """
    topo = topological_order(instance)
    _, _, min_carbon_assign = compute_carbon_bounds(instance, eps=eps)
    best_res = evaluate_assignment(instance, min_carbon_assign, budget_gco2e, order=topo)

    if not best_res.feasible:
        return best_res

    current = list(best_res.assignment)
    for _ in range(max_improve_passes):
        improved = False
        # Order tasks by descending finish time to target makespan bottlenecks
        task_priority = sorted(
            range(instance.num_tasks),
            key=lambda tid: (-best_res.finish_times[tid], tid),
        )
        for tid in task_priority:
            orig_vm = current[tid]
            best_local_vm = orig_vm
            best_local_res = best_res
            best_local_key = lexicographic_compare(
                best_res.makespan, best_res.carbon_gco2e, current, eps=eps
            )
            for vm in instance.vms:
                if vm.vm_id == orig_vm:
                    continue
                current[tid] = vm.vm_id
                cand_res = evaluate_assignment(instance, current, budget_gco2e, order=topo)
                if cand_res.feasible:
                    cand_key = lexicographic_compare(
                        cand_res.makespan, cand_res.carbon_gco2e, current, eps=eps
                    )
                    if cand_key < best_local_key:
                        best_local_key = cand_key
                        best_local_vm = vm.vm_id
                        best_local_res = cand_res
            current[tid] = best_local_vm
            if best_local_vm != orig_vm:
                best_res = best_local_res
                improved = True
        if not improved:
            break

    return best_res


def seed_feasible_population(
    instance: WorkflowInstance,
    budget_gco2e: float,
    pop_size: int = 120,
    rng_seed: int = 42,
    eps: float = DEFAULT_EPS,
) -> List[ScheduleResult]:
    """
    Generate a diverse, 100% budget-feasible initial population of size `pop_size`
    (tested up to pop=120 on `wide` DAG topologies).

    Index 0: minimum-carbon anchor schedule.
    Index 1: makespan-improved feasible seed from `build_feasible_seed_schedule`.
    Index 2..pop_size-1: budget-guarded stochastic perturbations anchored on
    feasible elites (rejecting any move that breaches budget_gco2e, falling back
    to smaller single-task feasible mutations so 0% truth-fallback is guaranteed).
    """
    topo = topological_order(instance)
    _, _, min_assign = compute_carbon_bounds(instance, eps=eps)
    min_res = evaluate_assignment(instance, min_assign, budget_gco2e, order=topo)
    seed_res = build_feasible_seed_schedule(instance, budget_gco2e, eps=eps)

    population: List[ScheduleResult] = [min_res]
    if pop_size > 1:
        population.append(seed_res)

    rng = np.random.default_rng(rng_seed)
    base_candidates = [min_res, seed_res]

    while len(population) < pop_size:
        parent = base_candidates[int(rng.integers(0, len(base_candidates)))]
        cand_assign = list(parent.assignment)
        # Try 1 to 3 targeted task VM reassignments; accept only if feasible
        n_mut = int(rng.integers(1, min(4, instance.num_tasks) + 1))
        mut_tasks = rng.choice(instance.num_tasks, size=n_mut, replace=False)
        accepted_res = parent
        for tid in mut_tasks:
            old_vm = cand_assign[int(tid)]
            new_vm = int(rng.integers(0, instance.num_vms))
            if new_vm == old_vm:
                continue
            cand_assign[int(tid)] = new_vm
            trial = evaluate_assignment(instance, cand_assign, budget_gco2e, order=topo)
            if trial.feasible:
                accepted_res = trial
            else:
                cand_assign[int(tid)] = old_vm
        population.append(accepted_res)
        if accepted_res.feasible and len(base_candidates) < 16:
            base_candidates.append(accepted_res)

    return population


def generate_synthetic_dag(
    topology: str,
    num_tasks: int = 24,
    num_vms: int = 6,
    rng_seed: int = 2026,
) -> WorkflowInstance:
    """
    Generate deterministic synthetic carbon-aware DAG workflows covering
    `wide` (high fan-out/fan-in), `layered`, `diamond`, and `chain` topologies.
    """
    rng = np.random.default_rng(rng_seed)
    preds: List[List[int]] = [[] for _ in range(num_tasks)]
    succs: List[List[int]] = [[] for _ in range(num_tasks)]

    if topology == "wide":
        # Entry node 0 -> (num_tasks - 2) parallel wide tasks -> Exit node (num_tasks - 1)
        # Mirrors the wide-DAG fan-out regime where frozen pop=120 collapsed.
        exit_id = num_tasks - 1
        for tid in range(1, exit_id):
            preds[tid].append(0)
            succs[0].append(tid)
            preds[exit_id].append(tid)
            succs[tid].append(exit_id)
    elif topology == "layered":
        n_layers = 4
        layer_size = max(1, num_tasks // n_layers)
        layers: List[List[int]] = []
        for idx in range(num_tasks):
            l_idx = min(n_layers - 1, idx // layer_size)
            while len(layers) <= l_idx:
                layers.append([])
            layers[l_idx].append(idx)
        for l_idx in range(len(layers) - 1):
            for u in layers[l_idx]:
                targets = layers[l_idx + 1]
                k = min(len(targets), 2)
                chosen = rng.choice(targets, size=k, replace=False)
                for v in chosen:
                    v_int = int(v)
                    if u not in preds[v_int]:
                        preds[v_int].append(u)
                        succs[u].append(v_int)
    elif topology == "chain":
        for tid in range(num_tasks - 1):
            preds[tid + 1].append(tid)
            succs[tid].append(tid + 1)
    elif topology == "diamond":
        mid = num_tasks // 2
        for tid in range(1, mid):
            preds[tid].append(0)
            succs[0].append(tid)
        for tid in range(mid, num_tasks - 1):
            p = 1 + ((tid - mid) % max(1, mid - 1))
            preds[tid].append(p)
            succs[p].append(tid)
            preds[num_tasks - 1].append(tid)
            succs[tid].append(num_tasks - 1)
    else:
        raise ValueError(f"Unsupported topology: {topology}")

    tasks: List[DAGTask] = []
    for tid in range(num_tasks):
        work = float(rng.uniform(400.0, 2400.0))
        data_in = {pid: float(rng.uniform(5.0, 40.0)) for pid in preds[tid]}
        tasks.append(
            DAGTask(
                task_id=tid,
                work=work,
                predecessors=tuple(sorted(preds[tid])),
                successors=tuple(sorted(succs[tid])),
                data_in=data_in,
            )
        )

    # Heterogeneous VMs with clear speed vs. carbon-intensity trade-off:
    # Fast VMs draw higher power & higher carbon intensity; green VMs are slower.
    vms: List[VMNode] = []
    horizon_slots = 120
    t_grid = np.linspace(0.0, 4.0 * math.pi, horizon_slots)
    for vid in range(num_vms):
        speed = 10.0 + 14.0 * (vid / max(1, num_vms - 1))
        power_kw = 0.08 + 0.35 * (vid / max(1, num_vms - 1)) ** 1.4
        base_ci = 120.0 + 380.0 * (vid / max(1, num_vms - 1))
        wave = 45.0 * np.sin(t_grid + 0.5 * vid)
        trace = tuple(float(max(40.0, base_ci + w)) for w in wave)
        vms.append(
            VMNode(
                vm_id=vid,
                speed=speed,
                power_kw=power_kw,
                carbon_trace=trace,
                bandwidth_mbps=100.0,
            )
        )

    return WorkflowInstance(
        name=f"synth_{topology}_n{num_tasks}_s{rng_seed}",
        topology=topology,
        tasks=tuple(tasks),
        vms=tuple(vms),
        slot_sec=60.0,
    )


def run_smoke_test(pop_size: int = 120) -> Dict[str, object]:
    """
    Verify Gate P2-1 requirements:
      1. Lexicographic tie-breaker eliminates 4.4e-16 floating-point tie-flips.
      2. 0% fallback rate on feasible binding-budget DAGs (f in {0.05, 0.10, 0.15}),
         including `wide` DAG topologies at pop=120, contrasted with naive random init.
    """
    # 1. Verify 4.4e-16 tie-flip immunity
    base_cost = 12.345678901234
    base_ms = 450.123456789012
    tie_flips = 0
    for delta in (-4.4e-16, -1.1e-16, 0.0, 1.1e-16, 4.4e-16):
        k_a = lexicographic_compare(base_cost, base_ms, (0, 1, 2), eps=DEFAULT_EPS)
        k_b = lexicographic_compare(base_cost + delta, base_ms - delta, (0, 1, 3), eps=DEFAULT_EPS)
        if not (k_a < k_b):
            tie_flips += 1

    # 2. Binding-budget seeding audit across topologies & f in {0.05, 0.10, 0.15}
    topologies = ("wide", "layered", "diamond", "chain")
    records = []
    total_seeded = 0
    total_seeded_fallbacks = 0
    total_random = 0
    total_random_fallbacks = 0

    for idx, topo in enumerate(topologies):
        inst = generate_synthetic_dag(topo, num_tasks=24, num_vms=6, rng_seed=2026 + idx)
        l_bound, u_bound, _ = compute_carbon_bounds(inst)
        rng_naive = np.random.default_rng(9000 + idx)

        for f in BINDING_FRACTIONS:
            budget = l_bound + f * (u_bound - l_bound)
            pop = seed_feasible_population(
                inst, budget_gco2e=budget, pop_size=pop_size, rng_seed=100 + idx
            )
            seeded_feasible = sum(1 for ind in pop if ind.feasible)
            seeded_fallbacks = pop_size - seeded_feasible
            total_seeded += pop_size
            total_seeded_fallbacks += seeded_fallbacks

            # Contrast with naive random initialization
            rand_feasible = 0
            for _ in range(pop_size):
                rand_assign = rng_naive.integers(0, inst.num_vms, size=inst.num_tasks)
                if evaluate_assignment(inst, rand_assign, budget).feasible:
                    rand_feasible += 1
            rand_fallbacks = pop_size - rand_feasible
            total_random += pop_size
            total_random_fallbacks += rand_fallbacks

            best_seed = min(
                pop,
                key=lambda r: lexicographic_compare(r.makespan, r.carbon_gco2e, r.assignment),
            )
            records.append(
                {
                    "topology": topo,
                    "f": f,
                    "pop_size": pop_size,
                    "L_gco2e": round(l_bound, 4),
                    "U_gco2e": round(u_bound, 4),
                    "budget_gco2e": round(budget, 4),
                    "seeded_fallback_rate": round(seeded_fallbacks / pop_size, 6),
                    "naive_random_fallback_rate": round(rand_fallbacks / pop_size, 6),
                    "best_seed_carbon_gco2e": round(best_seed.carbon_gco2e, 4),
                    "best_seed_makespan_s": round(best_seed.makespan, 2),
                }
            )

    passed = (tie_flips == 0) and (total_seeded_fallbacks == 0)
    return {
        "gate": "P2-1",
        "passed": passed,
        "lexicographic_tie_flips_at_4.4e-16": tie_flips,
        "total_seeded_individuals": total_seeded,
        "seeded_fallback_count": total_seeded_fallbacks,
        "seeded_fallback_rate": round(total_seeded_fallbacks / max(1, total_seeded), 6),
        "naive_random_fallback_rate": round(total_random_fallbacks / max(1, total_random), 6),
        "details": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CarbonLGMH Phase-2 vNext Gate P2-1: Feasibility-Preserving Seeding"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run Gate P2-1 smoke test (0% fallback rate on binding-budget DAGs including wide@pop=120).",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=120,
        help="Population size for seeding verification (default: 120).",
    )
    args = parser.parse_args()

    if args.smoke_test:
        summary = run_smoke_test(pop_size=args.pop_size)
        print(json.dumps(summary, indent=2))
        return 0 if summary["passed"] else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
