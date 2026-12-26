#!/usr/bin/env python3
"""
CarbonLGMH Phase-2 vNext — Gate P2-2:
Modern Carbon-Aware Workflow Scheduling Baselines under Binding Budgets.

Implements three clean, deterministic baselines:
  1. `GreedyCAST`: Carbon-aware shortest-time greedy baseline.
  2. `CarbonAwareHEFT`: Upward-rank + carbon-aware EFT list scheduler
     (inspired by Schweisgut et al., 2026) with hard budget-feasibility guard.
  3. `FeasibilityFirstNSGA2`: Fast non-dominated sorting with Deb's
     constraint-domination principle + P2-1 feasible seed injection.

Strictly isolated from immutable v4.1-FRZ (commit 9400430).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from p2_1_feasibility_seeding import (
    BINDING_FRACTIONS,
    DEFAULT_EPS,
    ScheduleResult,
    WorkflowInstance,
    comm_time,
    compute_carbon_bounds,
    evaluate_assignment,
    generate_synthetic_dag,
    lexicographic_compare,
    seed_feasible_population,
    task_carbon_emissions,
    task_execution_time,
    topological_order,
)


def _conservative_remaining_carbon_suffix(
    instance: WorkflowInstance,
    order: Sequence[int],
) -> List[float]:
    """
    Conservative per-task carbon reserve for each suffix order[i+1:] using the
    worst-case time-slot intensity on each task's cleanest VM, so greedy list
    schedulers can spend genuine budget slack on faster VMs without breaching
    `budget_gco2e`.
    """
    n = len(order)
    reserve_task_c = [0.0] * instance.num_tasks
    for t in instance.tasks:
        best_c = float("inf")
        for vm in instance.vms:
            dur = task_execution_time(t, vm)
            c_cons = vm.power_kw * (dur / 3600.0) * max(vm.carbon_trace)
            if c_cons < best_c:
                best_c = c_cons
        reserve_task_c[t.task_id] = best_c

    suffix = [0.0] * n
    acc = 0.0
    for idx in range(n - 1, -1, -1):
        suffix[idx] = acc
        acc += reserve_task_c[order[idx]]
    return suffix


class GreedyCAST:
    """
    Carbon-Aware Shortest-Time (`Greedy-CA-ST`) baseline.

    Traverses tasks in deterministic topological order and selects the VM
    minimizing finish time among choices that keep projected total carbon
    within `budget_gco2e` (falling back to minimum incremental carbon if
    slack is exhausted). Uses `lexicographic_compare` for tie-breaking.
    """

    def __init__(self, eps: float = DEFAULT_EPS) -> None:
        self.eps = eps

    def schedule(self, instance: WorkflowInstance, budget_gco2e: float) -> ScheduleResult:
        topo = topological_order(instance)
        suffix_res = _conservative_remaining_carbon_suffix(instance, topo)

        vm_ready = [0.0] * instance.num_vms
        finish = [0.0] * instance.num_tasks
        assign = [0] * instance.num_tasks
        used_carbon = 0.0

        for idx, tid in enumerate(topo):
            task = instance.tasks[tid]
            rem_budget = budget_gco2e - used_carbon - suffix_res[idx]

            feasible_candidates: List[Tuple[Tuple[int, int, Tuple[int, ...]], int, float, float]] = []
            all_candidates: List[Tuple[Tuple[int, int, Tuple[int, ...]], int, float, float]] = []

            for vm in instance.vms:
                dep_ready = 0.0
                for pid in task.predecessors:
                    arr = finish[pid] + comm_time(
                        instance.tasks[pid], task, instance.vms[assign[pid]], vm
                    )
                    if arr > dep_ready:
                        dep_ready = arr
                st = max(vm_ready[vm.vm_id], dep_ready)
                ft = st + task_execution_time(task, vm)
                c_inc = task_carbon_emissions(task, vm, st, instance.slot_sec)

                # Primary: shortest finish time; tie-break: lower carbon, then IDs
                key_st = lexicographic_compare(ft, c_inc, (tid, vm.vm_id), eps=self.eps)
                key_min_c = lexicographic_compare(c_inc, ft, (tid, vm.vm_id), eps=self.eps)
                all_candidates.append((key_min_c, vm.vm_id, ft, c_inc))
                if c_inc <= rem_budget + 1e-9:
                    feasible_candidates.append((key_st, vm.vm_id, ft, c_inc))

            if feasible_candidates:
                _, chosen_vm, chosen_ft, chosen_c = min(feasible_candidates, key=lambda x: x[0])
            else:
                _, chosen_vm, chosen_ft, chosen_c = min(all_candidates, key=lambda x: x[0])

            assign[tid] = chosen_vm
            finish[tid] = chosen_ft
            vm_ready[chosen_vm] = chosen_ft
            used_carbon += chosen_c

        res = evaluate_assignment(instance, assign, budget_gco2e, order=topo)
        if not res.feasible:
            _, _, min_assign = compute_carbon_bounds(instance, eps=self.eps)
            min_res = evaluate_assignment(instance, min_assign, budget_gco2e, order=topo)
            if min_res.feasible:
                return min_res
        return res


class CarbonAwareHEFT:
    """
    Carbon-Aware Heterogeneous Earliest Finish Time (CA-HEFT) list scheduler
    inspired by Schweisgut et al. (2026).

    Phase 1: Compute upward rank rank_u(t_i) = avg_w(i) + max_{j in succ(i)} (avg_c(i,j) + rank_u(j)).
    Phase 2: Process tasks in descending rank_u order (deterministic ID tie-break),
             assigning each task to the VM minimizing a normalized carbon-EFT
             trade-off score subject to a hard remaining-budget feasibility guard.
    """

    def __init__(self, carbon_weight: float = 0.5, eps: float = DEFAULT_EPS) -> None:
        if not (0.0 <= carbon_weight <= 1.0):
            raise ValueError("carbon_weight must be in [0.0, 1.0]")
        self.carbon_weight = carbon_weight
        self.eps = eps

    def _compute_upward_ranks(self, instance: WorkflowInstance) -> Dict[int, float]:
        topo = topological_order(instance)
        avg_bw = float(np.mean([vm.bandwidth_mbps for vm in instance.vms]))
        avg_exec = {
            t.task_id: float(np.mean([task_execution_time(t, vm) for vm in instance.vms]))
            for t in instance.tasks
        }
        ranks: Dict[int, float] = {}
        for tid in reversed(topo):
            task = instance.tasks[tid]
            if not task.successors:
                ranks[tid] = avg_exec[tid]
            else:
                max_succ = 0.0
                for sid in task.successors:
                    succ_task = instance.tasks[sid]
                    avg_comm = (succ_task.data_in.get(tid, 0.0) * 8.0) / max(1e-6, avg_bw)
                    val = avg_comm + ranks[sid]
                    if val > max_succ:
                        max_succ = val
                ranks[tid] = avg_exec[tid] + max_succ
        return ranks

    def schedule(self, instance: WorkflowInstance, budget_gco2e: float) -> ScheduleResult:
        ranks = self._compute_upward_ranks(instance)
        # Descending upward rank is guaranteed to be a valid topological order
        order = tuple(
            sorted(range(instance.num_tasks), key=lambda tid: (-ranks[tid], tid))
        )
        suffix_res = _conservative_remaining_carbon_suffix(instance, order)

        vm_ready = [0.0] * instance.num_vms
        finish = [0.0] * instance.num_tasks
        assign = [0] * instance.num_tasks
        used_carbon = 0.0

        for idx, tid in enumerate(order):
            task = instance.tasks[tid]
            rem_budget = budget_gco2e - used_carbon - suffix_res[idx]

            evals = []
            for vm in instance.vms:
                dep_ready = 0.0
                for pid in task.predecessors:
                    arr = finish[pid] + comm_time(
                        instance.tasks[pid], task, instance.vms[assign[pid]], vm
                    )
                    if arr > dep_ready:
                        dep_ready = arr
                st = max(vm_ready[vm.vm_id], dep_ready)
                ft = st + task_execution_time(task, vm)
                c_inc = task_carbon_emissions(task, vm, st, instance.slot_sec)
                evals.append((vm.vm_id, ft, c_inc))

            feas_evals = [e for e in evals if e[2] <= rem_budget + 1e-9]
            pool = feas_evals if feas_evals else evals

            if not feas_evals:
                best = min(
                    pool,
                    key=lambda e: lexicographic_compare(e[2], e[1], (tid, e[0]), eps=self.eps),
                )
            else:
                ft_min = min(e[1] for e in pool)
                ft_max = max(e[1] for e in pool)
                c_min = min(e[2] for e in pool)
                c_max = max(e[2] for e in pool)
                ft_span = max(1e-9, ft_max - ft_min)
                c_span = max(1e-9, c_max - c_min)

                def _score_key(e: Tuple[int, float, float]) -> Tuple[int, int, Tuple[int, ...]]:
                    vm_id, ft, c_inc = e
                    norm_ft = (ft - ft_min) / ft_span
                    norm_c = (c_inc - c_min) / c_span
                    composite = (1.0 - self.carbon_weight) * norm_ft + self.carbon_weight * norm_c
                    return lexicographic_compare(composite, ft, (tid, vm_id), eps=self.eps)

                best = min(pool, key=_score_key)

            chosen_vm, chosen_ft, chosen_c = best
            assign[tid] = chosen_vm
            finish[tid] = chosen_ft
            vm_ready[chosen_vm] = chosen_ft
            used_carbon += chosen_c

        res = evaluate_assignment(instance, assign, budget_gco2e, order=order)
        if not res.feasible:
            _, _, min_assign = compute_carbon_bounds(instance, eps=self.eps)
            min_res = evaluate_assignment(instance, min_assign, budget_gco2e, order=order)
            if min_res.feasible:
                return min_res
        return res


class FeasibilityFirstNSGA2:
    """
    Feasibility-First NSGA-II with Deb's constraint-domination principle
    and P2-1 feasible seed injection.

    Objectives (both minimized): (carbon_gco2e, makespan).
    Constraint: carbon_gco2e <= budget_gco2e (violation = max(0, carbon - budget)).
    """

    def __init__(
        self,
        pop_size: int = 40,
        generations: int = 25,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.10,
        rng_seed: int = 42,
        eps: float = DEFAULT_EPS,
    ) -> None:
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.rng_seed = rng_seed
        self.eps = eps

    def _dominates(self, a: ScheduleResult, b: ScheduleResult) -> bool:
        """Deb's constraint-domination with eps-quantized objective tolerance."""
        if a.feasible and not b.feasible:
            return True
        if not a.feasible and b.feasible:
            return False
        if not a.feasible and not b.feasible:
            return a.violation < b.violation - self.eps

        a_c, a_m = a.carbon_gco2e, a.makespan
        b_c, b_m = b.carbon_gco2e, b.makespan
        not_worse = (a_c <= b_c + self.eps) and (a_m <= b_m + self.eps)
        strictly_better = (a_c < b_c - self.eps) or (a_m < b_m - self.eps)
        return not_worse and strictly_better

    def _fast_non_dominated_sort(self, pop: Sequence[ScheduleResult]) -> List[List[int]]:
        n = len(pop)
        dom_sets: List[List[int]] = [[] for _ in range(n)]
        dom_counts = [0] * n
        fronts: List[List[int]] = [[]]

        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                if self._dominates(pop[p], pop[q]):
                    dom_sets[p].append(q)
                elif self._dominates(pop[q], pop[p]):
                    dom_counts[p] += 1
            if dom_counts[p] == 0:
                fronts[0].append(p)

        i = 0
        while i < len(fronts) and fronts[i]:
            next_front: List[int] = []
            for p in fronts[i]:
                for q in dom_sets[p]:
                    dom_counts[q] -= 1
                    if dom_counts[q] == 0:
                        next_front.append(q)
            i += 1
            if next_front:
                fronts.append(next_front)
        return fronts

    @staticmethod
    def _crowding_distance(pop: Sequence[ScheduleResult], front: Sequence[int]) -> Dict[int, float]:
        dist = {idx: 0.0 for idx in front}
        if len(front) <= 2:
            for idx in front:
                dist[idx] = float("inf")
            return dist

        for getter in (lambda r: r.carbon_gco2e, lambda r: r.makespan):
            sorted_f = sorted(front, key=lambda idx: (getter(pop[idx]), idx))
            dist[sorted_f[0]] = float("inf")
            dist[sorted_f[-1]] = float("inf")
            f_min = getter(pop[sorted_f[0]])
            f_max = getter(pop[sorted_f[-1]])
            span = f_max - f_min
            if span <= 1e-12:
                continue
            for k in range(1, len(sorted_f) - 1):
                if dist[sorted_f[k]] != float("inf"):
                    dist[sorted_f[k]] += (
                        getter(pop[sorted_f[k + 1]]) - getter(pop[sorted_f[k - 1]])
                    ) / span
        return dist

    def schedule(
        self,
        instance: WorkflowInstance,
        budget_gco2e: float,
    ) -> Tuple[ScheduleResult, List[ScheduleResult]]:
        """
        Run Feasibility-First NSGA-II and return (best_knee_schedule, pareto_front).
        """
        topo = topological_order(instance)
        rng = np.random.default_rng(self.rng_seed)

        # Inject P2-1 feasible seeded population
        pop = seed_feasible_population(
            instance,
            budget_gco2e=budget_gco2e,
            pop_size=self.pop_size,
            rng_seed=self.rng_seed,
            eps=self.eps,
        )

        for _ in range(self.generations):
            fronts = self._fast_non_dominated_sort(pop)
            rank_map: Dict[int, int] = {}
            crowd_map: Dict[int, float] = {}
            for r_idx, front in enumerate(fronts):
                cd = self._crowding_distance(pop, front)
                for idx in front:
                    rank_map[idx] = r_idx
                    crowd_map[idx] = cd[idx]

            offspring: List[ScheduleResult] = []
            while len(offspring) < self.pop_size:
                p1_idx = self._tournament(rng, len(pop), rank_map, crowd_map)
                p2_idx = self._tournament(rng, len(pop), rank_map, crowd_map)
                a1 = list(pop[p1_idx].assignment)
                a2 = list(pop[p2_idx].assignment)

                if float(rng.random()) < self.crossover_rate:
                    for j in range(instance.num_tasks):
                        if float(rng.random()) < 0.5:
                            a1[j], a2[j] = a2[j], a1[j]

                for child in (a1, a2):
                    for j in range(instance.num_tasks):
                        if float(rng.random()) < self.mutation_rate:
                            child[j] = int(rng.integers(0, instance.num_vms))
                    offspring.append(
                        evaluate_assignment(instance, child, budget_gco2e, order=topo)
                    )
                    if len(offspring) >= self.pop_size:
                        break

            combined = pop + offspring
            comb_fronts = self._fast_non_dominated_sort(combined)
            next_pop: List[ScheduleResult] = []
            for front in comb_fronts:
                if len(next_pop) + len(front) <= self.pop_size:
                    next_pop.extend(combined[idx] for idx in front)
                else:
                    cd = self._crowding_distance(combined, front)
                    needed = self.pop_size - len(next_pop)
                    ordered = sorted(front, key=lambda idx: (-cd[idx], idx))
                    next_pop.extend(combined[idx] for idx in ordered[:needed])
                    break
            pop = next_pop

        final_fronts = self._fast_non_dominated_sort(pop)
        pareto = [pop[idx] for idx in final_fronts[0]]
        feasible_pareto = [r for r in pareto if r.feasible]
        selection_pool = feasible_pareto if feasible_pareto else pareto

        best = min(
            selection_pool,
            key=lambda r: lexicographic_compare(r.makespan, r.carbon_gco2e, r.assignment, eps=self.eps),
        )
        return best, selection_pool

    @staticmethod
    def _tournament(
        rng: np.random.Generator,
        n: int,
        rank_map: Dict[int, int],
        crowd_map: Dict[int, float],
    ) -> int:
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        if rank_map[i] < rank_map[j]:
            return i
        if rank_map[j] < rank_map[i]:
            return j
        return i if crowd_map[i] >= crowd_map[j] else j


def run_smoke_test() -> Dict[str, object]:
    """Run all three baselines on deterministic binding-budget DAGs and compare."""
    topologies = ("wide", "layered")
    rows: List[Dict[str, object]] = []
    all_feasible = True

    greedy = GreedyCAST()
    ca_heft = CarbonAwareHEFT(carbon_weight=0.5)
    nsga2 = FeasibilityFirstNSGA2(pop_size=36, generations=20, rng_seed=42)

    for idx, topo in enumerate(topologies):
        inst = generate_synthetic_dag(topo, num_tasks=20, num_vms=6, rng_seed=3000 + idx)
        l_bound, u_bound, _ = compute_carbon_bounds(inst)

        for f in BINDING_FRACTIONS:
            budget = l_bound + f * (u_bound - l_bound)

            t0 = time.perf_counter()
            r_greedy = greedy.schedule(inst, budget)
            t_greedy_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            r_heft = ca_heft.schedule(inst, budget)
            t_heft_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            r_nsga, pareto = nsga2.schedule(inst, budget)
            t_nsga_ms = (time.perf_counter() - t0) * 1000.0

            for algo_name, res, rt_ms, pf_size in (
                ("GreedyCAST", r_greedy, t_greedy_ms, 1),
                ("CarbonAwareHEFT", r_heft, t_heft_ms, 1),
                ("FeasibilityFirstNSGA2", r_nsga, t_nsga_ms, len(pareto)),
            ):
                if not res.feasible:
                    all_feasible = False
                rows.append(
                    {
                        "topology": topo,
                        "f": f,
                        "budget_gco2e": round(budget, 4),
                        "algorithm": algo_name,
                        "feasible": res.feasible,
                        "carbon_gco2e": round(res.carbon_gco2e, 4),
                        "makespan_s": round(res.makespan, 2),
                        "violation_gco2e": round(res.violation, 6),
                        "pareto_front_size": pf_size,
                        "runtime_ms": round(rt_ms, 2),
                    }
                )

    return {
        "gate": "P2-2",
        "passed": all_feasible,
        "all_baselines_feasible": all_feasible,
        "num_evaluations": len(rows),
        "results": rows,
    }


def format_csv(rows: Sequence[Dict[str, object]]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CarbonLGMH Phase-2 vNext Gate P2-2: Modern Carbon-Aware Baselines"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run GreedyCAST, CarbonAwareHEFT, and FeasibilityFirstNSGA2 on benchmark DAGs.",
    )
    parser.add_argument(
        "--format",
        choices=("both", "json", "csv"),
        default="both",
        help="Output format for smoke test summary (default: both).",
    )
    args = parser.parse_args()

    if args.smoke_test:
        summary = run_smoke_test()
        if args.format in ("both", "json"):
            print("=== JSON SUMMARY ===")
            print(json.dumps(summary, indent=2))
        if args.format in ("both", "csv"):
            print("=== CSV SUMMARY ===")
            print(format_csv(summary["results"]))  # type: ignore[arg-type]
        return 0 if summary["passed"] else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
