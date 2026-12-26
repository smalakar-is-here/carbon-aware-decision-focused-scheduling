"""Frozen V4.1-FRZ CarbonLGMH search engine (M4 production-search milestone).

This module implements the search architecture around the already-frozen
feasibility-preserving decoder. It is intentionally separate from the M3
DFL/REINFORCE code so the scheduler can be benchmarked with perfect forecasts
and against simple baselines.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional

import numpy as np

from archive.epsilon_box import box, preferred, f44_insert
from evaluation.normalization import normalize
from evaluation.objectives import direct_f1, direct_f2, direct_f3, direct_f4
from scheduler.frozen_decoder import decode


@dataclass(frozen=True)
class HybridConfig:
    population_size: int = 30
    iterations: int = 50
    rho_G: float = 0.30
    rho_L: float = 0.20
    rho_J: float = 0.50
    beta_L: float = 1.5
    gamma_L: float = 0.20
    kappa_G: float = 0.50
    rho_T: float = 0.05
    epsilon: float = 0.05
    max_initial_attempts: int = 10000
    max_candidates_archive: Optional[int] = None
    # DR-11: "F44_BOX" applies v4.1-FRZ rules (i)-(iv)
    # with box dominance; "LEGACY_POINT_DOMINANCE" reproduces M4B/M4C/M4D.
    archive_rule: str = "F44_BOX"

    def validate(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be >= 2")
        if self.iterations < 1:
            raise ValueError("iterations must be >= 1")
        phases = self.rho_G + self.rho_L + self.rho_J
        if abs(phases - 1.0) > 1e-12:
            raise ValueError("rho_G + rho_L + rho_J must equal 1")
        if min(self.rho_G, self.rho_L, self.rho_J) < 0:
            raise ValueError("phase proportions must be non-negative")
        if not (1.0 < self.beta_L < 2.0):
            raise ValueError("beta_L must lie in (1,2)")
        if self.gamma_L <= 0 or self.kappa_G <= 0 or self.rho_T <= 0:
            raise ValueError("gamma_L, kappa_G, rho_T must be positive")
        if not (0 < self.epsilon <= 1):
            raise ValueError("epsilon must satisfy 0 < epsilon <= 1 (eq. 89)")
        if self.archive_rule not in ("F44_BOX", "LEGACY_POINT_DOMINANCE"):
            raise ValueError("archive_rule must be F44_BOX or LEGACY_POINT_DOMINANCE")
        if self.max_initial_attempts < self.population_size:
            raise ValueError("max_initial_attempts too small")


@dataclass
class SearchEntry:
    z: np.ndarray
    schedule: object
    objective: np.ndarray
    normalized: np.ndarray


@dataclass
class HybridRunResult:
    archive: List[SearchEntry]
    population: List[SearchEntry]
    history: List[dict]
    decoder_evaluations: int
    seed: int
    config: HybridConfig


class CarbonLGMHScheduler:
    """Lévy–modified-GJO–JAYA scheduler over the frozen (pi,A,tau) space."""

    def __init__(self, scenario, config: HybridConfig = HybridConfig(), seed: int = 42, reference_directions=None):
        config.validate()
        self.scenario = scenario
        self.config = config
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.dim = len(scenario.workflow.tasks) * (len(scenario.machines) + 2)
        self.reference_directions = self._prepare_reference_directions(reference_directions)
        self.population: List[SearchEntry] = []
        self.archive: List[SearchEntry] = []
        self.history: List[dict] = []
        self.decoder_evaluations = 0

    def _prepare_reference_directions(self, directions):
        if directions is None:
            base = np.array([0.7, 0.1, 0.1, 0.1], dtype=float)
            directions = [np.roll(base, shift) for shift in range(4)]
        arr = np.asarray(directions, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError("reference_directions must have shape [R,4]")
        if np.any(arr <= 0):
            raise ValueError("reference directions must be strictly positive")
        sums = arr.sum(axis=1)
        if np.any(~np.isfinite(arr)) or np.any(np.abs(sums - 1.0) > 1e-10):
            raise ValueError("reference directions must sum to 1")
        return arr

    @staticmethod
    def pack(z):
        pi, A, tau = z
        return np.concatenate([
            np.asarray(pi, dtype=float).reshape(-1),
            np.asarray(A, dtype=float).reshape(-1),
            np.asarray(tau, dtype=float).reshape(-1),
        ])

    def unpack(self, v):
        n = len(self.scenario.workflow.tasks)
        m = len(self.scenario.machines)
        x = np.asarray(v, dtype=float).reshape(-1)
        if x.size != n * (m + 2):
            raise ValueError("latent vector has incorrect dimension")
        a = 0
        pi = x[a:a+n]; a += n
        A = x[a:a+n*m].reshape(n, m); a += n*m
        tau = x[a:a+n]
        return pi.tolist(), A.tolist(), tau.tolist()

    def project(self, v):
        return np.clip(np.asarray(v, dtype=float), 0.0, 1.0)

    def _evaluate(self, zvec):
        self.decoder_evaluations += 1
        z = self.unpack(self.project(zvec))
        schedule = decode(z, self.scenario)
        if schedule is None:
            return None
        raw = np.array([
            direct_f1(schedule, self.scenario, truth=False),
            direct_f2(schedule, self.scenario),
            direct_f3(schedule, self.scenario),
            direct_f4(schedule, self.scenario),
        ], dtype=float)
        norm = np.asarray(normalize(raw.tolist(), self.scenario), dtype=float)
        return SearchEntry(z=self.pack(z), schedule=schedule, objective=raw, normalized=norm)

    @staticmethod
    def _dominates(a, b):
        return bool(np.all(a <= b) and np.any(a < b))

    def _archive_insert(self, entry: SearchEntry):
        if self.config.archive_rule == "F44_BOX":
            self.archive, inserted = f44_insert(
                self.archive, entry, tuple([self.config.epsilon] * 4),
                normalized=lambda e: tuple(float(x) for x in e.normalized.tolist()),
                raw=lambda e: tuple(float(x) for x in e.objective.tolist()),
            )
            return inserted
        if any(self._dominates(x.normalized, entry.normalized) for x in self.archive):
            return False
        self.archive = [x for x in self.archive if not self._dominates(entry.normalized, x.normalized)]
        b = box(tuple(entry.normalized.tolist()), tuple([self.config.epsilon] * 4))
        for idx, existing in enumerate(self.archive):
            if box(tuple(existing.normalized.tolist()), tuple([self.config.epsilon] * 4)) == b:
                if preferred(tuple(entry.normalized.tolist()), tuple(existing.normalized.tolist()), tuple([self.config.epsilon] * 4)):
                    self.archive[idx] = entry
                    return True
                return False
        self.archive.append(entry)
        return True

    def _ideal_point(self, entries=None):
        entries = self.population if entries is None else entries
        vectors = [e.normalized for e in entries]
        if self.archive:
            vectors.extend(e.normalized for e in self.archive)
        if not vectors:
            raise RuntimeError("cannot compute ideal point from empty search state")
        return np.min(np.asarray(vectors, dtype=float), axis=0)

    def _scores(self, entries, lam, ideal=None):
        if not entries:
            return np.asarray([])
        vectors = np.asarray([e.normalized for e in entries], dtype=float)
        ideal = self._ideal_point() if ideal is None else np.asarray(ideal, dtype=float)
        delta = np.maximum(vectors - ideal, 0.0)
        return np.max(lam.reshape(1, -1) * delta, axis=1) + self.config.rho_T * np.sum(lam.reshape(1, -1) * delta, axis=1)

    def _leaders(self, lam, ideal=None):
        scores = self._scores(self.population, lam, ideal=ideal)
        if scores.size == 0:
            raise RuntimeError("population is empty")
        order = sorted(range(len(self.population)), key=lambda i: (float(scores[i]), tuple(self.population[i].normalized.tolist()), i))
        male = self.population[order[0]]
        female = self.population[order[1]] if len(order) > 1 else male
        worst_order = sorted(range(len(self.population)), key=lambda i: (-float(scores[i]), tuple(self.population[i].normalized.tolist()), i))
        worst = self.population[worst_order[0]]
        return male, female, worst, scores

    def _mantegna(self):
        beta = self.config.beta_L
        sigma_u = (
            math.gamma(1.0 + beta) * math.sin(math.pi * beta / 2.0)
            / (math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0)))
        ) ** (1.0 / beta)
        u = self.rng.normal(0.0, sigma_u, size=self.dim)
        v = self.rng.normal(0.0, 1.0, size=self.dim)
        v = np.where(np.abs(v) < 1e-12, np.copysign(1e-12, v + 1e-12), v)
        return u / (np.abs(v) ** (1.0 / beta))

    def _modified_gjo(self, zi, zM, zF, iteration):
        progress = iteration / self.config.iterations
        E0 = 2.0 * self.rng.random() - 1.0
        E1 = 1.5 * (1.0 - progress)
        E = E0 * E1
        rl = self.config.kappa_G * self._mantegna()
        if abs(E) >= 1.0:
            z1 = zM - E * np.abs(zM - rl * zi)
            z2 = zF - E * np.abs(zF - rl * zi)
        else:
            z1 = zM - E * np.abs(rl * zM - zi)
            z2 = zF - E * np.abs(rl * zF - zi)
        return self.project((z1 + z2) / 2.0)

    def _levy(self, zi, zM):
        L = self._mantegna()
        return self.project(zi + self.config.gamma_L * L * (zi - zM))

    def _jaya(self, zi, zbest, zworst):
        r1 = self.rng.random(self.dim)
        r2 = self.rng.random(self.dim)
        return self.project(zi + r1 * (zbest - np.abs(zi)) - r2 * (zworst - np.abs(zi)))

    def _phase(self, iteration):
        progress = iteration / self.config.iterations
        if progress <= self.config.rho_G:
            return "GJO"
        if progress <= self.config.rho_G + self.config.rho_L:
            return "LEVY"
        return "JAYA"

    def initialize(self):
        attempts = 0
        while len(self.population) < self.config.population_size:
            if attempts >= self.config.max_initial_attempts:
                raise RuntimeError("feasible population not found within initialization attempt limit")
            attempts += 1
            # Frozen v4.1-FRZ initialization: sample the complete latent
            # vector uniformly on [0,1]^d, then admit only non-bottom decoded
            # schedules. No feasibility-biased marginal is permitted.
            z = self.rng.random(self.dim)
            entry = self._evaluate(z)
            if entry is None:
                continue
            # Avoid exact duplicate latent points in the initial population.
            if any(np.array_equal(entry.z, p.z) for p in self.population):
                continue
            self.population.append(entry)
            self._archive_insert(entry)
        return self.population

    def run(self):
        self.initialize()
        for iteration in range(1, self.config.iterations + 1):
            lam = self.reference_directions[(iteration - 1) % len(self.reference_directions)]
            ideal = self._ideal_point()
            male, female, worst, scores = self._leaders(lam, ideal=ideal)
            # Best is the current leader under the active direction.
            best = male
            phase = self._phase(iteration)
            accepted = 0
            feasible_offspring = 0
            for idx, parent in enumerate(list(self.population)):
                zi = parent.z.copy()
                if phase == "GJO":
                    candidate = self._modified_gjo(zi, male.z, female.z, iteration)
                elif phase == "LEVY":
                    candidate = self._levy(zi, male.z)
                else:
                    candidate = self._jaya(zi, best.z, worst.z)

                child = self._evaluate(candidate)
                if child is None:
                    continue
                feasible_offspring += 1
                self._archive_insert(child)
                parent_score = self._scores([parent], lam, ideal=ideal)[0]
                child_score = self._scores([child], lam, ideal=ideal)[0]
                if child_score < parent_score:
                    self.population[idx] = child
                    accepted += 1

            self.history.append({
                "iteration": iteration,
                "phase": phase,
                "lambda": lam.tolist(),
                "archive_size": len(self.archive),
                "feasible_offspring": feasible_offspring,
                "accepted": accepted,
                "decoder_evaluations": self.decoder_evaluations,
            })

        return HybridRunResult(
            archive=list(self.archive),
            population=list(self.population),
            history=list(self.history),
            decoder_evaluations=self.decoder_evaluations,
            seed=self.seed,
            config=self.config,
        )
