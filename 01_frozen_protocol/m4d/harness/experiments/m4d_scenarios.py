"""Controlled M4D moderator scenarios for frozen CarbonLGMH H3/H4.

This module changes only the two declared moderators:
  * deadline tightness via the existing slack-slot regimes; and
  * temporal carbon-intensity variance via mean-matched amplitude scaling.

It reuses the M4C workflow, machine, constraint, horizon, carbon-budget and
truth/forecast semantics.  It does not contain scheduling logic.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from experiments.scenario_suite import (
    HORIZON,
    REGIONS,
    _critical_path_slots,
    build_scenario,
)
from models.carbon_trace import CarbonTrace


LEGACY_PROFILE_BY_REGION = {0: "flat", 1: "diurnal", 2: "highvar"}


@dataclass(frozen=True)
class ModeratorMetadata:
    scenario_id: str
    base_scenario_block_id: str
    workflow_family: str
    carbon_region: int
    carbon_profile: str
    deadline_regime: str
    deadline_tightness: float
    slack_ratio: float
    critical_path_slots: int
    slack_slots: int
    common_deadline_slots: int
    deadlines: Tuple[int, ...]
    variability_regime: str
    V_c: float
    mean_CI: float
    per_region_mean_CI: Tuple[float, ...]
    per_region_temporal_variance: Tuple[float, ...]


def scenario_id(workflow: str, region: int, deadline: str, variability: str) -> str:
    return f"{workflow}__region_{int(region)}__deadline_{deadline}__var_{variability}"


def _unit_variance_fallback(horizon: int, physical_region: int) -> np.ndarray:
    """Deterministic fallback for the legacy flat profile.

    The legacy flat trace has zero temporal variance, so it cannot be scaled to
    non-zero variance by a centered multiplicative transform.  A 24-hour sine
    wave, phase shifted by physical region, supplies a deterministic zero-mean,
    unit-variance template without introducing any stochastic source.
    """
    t = np.arange(horizon, dtype=float)
    phase = 8.0 * int(physical_region)
    z = np.sin(2.0 * np.pi * (t + phase) / 24.0)
    z = z - float(np.mean(z))
    sd = float(np.std(z, ddof=0))
    if sd <= 0:
        raise RuntimeError("flat-profile fallback unexpectedly has zero variance")
    z = z / sd
    z = z - float(np.mean(z))
    z = z / float(np.std(z, ddof=0))
    return z


def _standardized_template(values: np.ndarray, physical_region: int) -> np.ndarray:
    centered = np.asarray(values, dtype=float) - float(np.mean(values))
    sd = float(np.std(centered, ddof=0))
    if sd <= 1e-12:
        return _unit_variance_fallback(len(values), physical_region)
    z = centered / sd
    # Re-normalise once to make the mean/variance contract numerically explicit.
    z = z - float(np.mean(z))
    z = z / float(np.std(z, ddof=0))
    return z


def _controlled_carbon_trace(base_scenario, config: dict, variability_regime: str):
    cv = config["carbon_variability"]
    if variability_regime not in cv["levels"]:
        raise ValueError(
            f"variability_regime must be one of {list(cv['levels'])}; got {variability_regime}"
        )
    sigma = float(cv["levels"][variability_regime]["sigma_g_per_kwh"])
    ci_max = float(cv["ci_max"])
    target_global_mean = float(cv["mean_CI_target"])

    # Preserve the legacy spatial mean offsets for the selected M4C profile,
    # but recenter their global mean to the common M4D mean target. This makes
    # mean CI identical across variability strata and across profile blocks.
    legacy_means = []
    legacy_series: Dict[int, np.ndarray] = {}
    for k in REGIONS:
        arr = np.asarray(
            [base_scenario.carbon.realised[(k, t)] for t in range(base_scenario.horizon)],
            dtype=float,
        )
        legacy_series[k] = arr
        legacy_means.append(float(np.mean(arr)))
    legacy_global_mean = float(np.mean(legacy_means))
    spatial_offsets = {
        k: legacy_means[idx] - legacy_global_mean
        for idx, k in enumerate(REGIONS)
    }

    realised: Dict[Tuple[int, int], float] = {}
    per_region_means: List[float] = []
    per_region_vars: List[float] = []
    for k in REGIONS:
        z = _standardized_template(legacy_series[k], k)
        mu_k = target_global_mean + spatial_offsets[k]
        vals = mu_k + sigma * z
        if np.any(vals < 20.0 - 1e-10) or np.any(vals > ci_max + 1e-10):
            raise RuntimeError(
                "controlled CI generation exceeded the predeclared physical bounds; "
                "clipping is forbidden because it would distort mean/variance"
            )
        for t, value in enumerate(vals):
            realised[(int(k), int(t))] = float(value)
        per_region_means.append(float(np.mean(vals)))
        per_region_vars.append(0.0 if sigma == 0.0 else float(np.var(vals / ci_max, ddof=0)))

    all_values = np.asarray(list(realised.values()), dtype=float)
    mean_ci = float(np.mean(all_values))
    V_c = 0.0 if sigma == 0.0 else float(np.mean(per_region_vars))
    if abs(mean_ci - target_global_mean) > float(cv["mean_tolerance"]):
        raise RuntimeError(
            f"mean-CI matching failed: expected {target_global_mean}, observed {mean_ci}"
        )

    expected = float(cv["expected_V_c"][variability_regime])
    if abs(V_c - expected) > 1e-12:
        raise RuntimeError(
            f"V_c contract failed for {variability_regime}: expected {expected}, observed {V_c}"
        )

    return CarbonTrace(realised=dict(realised), forecast=dict(realised)), {
        "V_c": V_c,
        "mean_CI": mean_ci,
        "per_region_mean_CI": tuple(per_region_means),
        "per_region_temporal_variance": tuple(per_region_vars),
    }


def build_m4d_scenario(
    config: dict,
    workflow_family: str,
    carbon_region: int,
    deadline_regime: str,
    variability_regime: str,
):
    """Build one deterministic M4D moderator cell.

    The scenario itself is fixed by ``scenario_generation_seed``. The CLI
    replication seed is intentionally *not* used here; it controls only the
    stochastic CarbonLGMH search, as in M4C.
    """
    design = config["scientific_design"]
    if workflow_family not in design["workflow_families"]:
        raise ValueError(f"unknown workflow family: {workflow_family}")
    if int(carbon_region) not in design["carbon_regions"]:
        raise ValueError(f"unknown carbon region: {carbon_region}")
    if deadline_regime not in config["deadline_tightness"]["levels"]:
        raise ValueError(f"unknown deadline regime: {deadline_regime}")
    if variability_regime not in config["carbon_variability"]["levels"]:
        raise ValueError(f"unknown variability regime: {variability_regime}")

    scenario_seed = int(design["scenario_generation_seed"])
    # Build through the existing M4C scenario API so workflow, machines,
    # horizon, budget interpretation, and frozen constraints stay identical.
    base = build_scenario(
        workflow_family,
        int(carbon_region),
        seed=scenario_seed,
        deadline_regime="medium",
        carbon_profile=LEGACY_PROFILE_BY_REGION[int(carbon_region)],
        perfect_forecast=True,
    )
    sc = copy.deepcopy(base)

    # H3 manipulation: only deadlines change.
    cp = int(_critical_path_slots(sc.workflow, sc.delta))
    slack_slots = int(
        config["deadline_tightness"]["levels"][deadline_regime]["slack_slots"]
    )
    deadline = int(min(sc.horizon, cp + slack_slots))
    if deadline <= 0 or deadline < cp:
        raise RuntimeError("deadline rule produced an invalid common deadline")
    for task in sc.workflow.tasks.values():
        task.deadline = deadline
    T_tight = float(cp / deadline) if deadline > 0 else 1.0
    slack_ratio = float((deadline - cp) / cp) if cp > 0 else 0.0

    # H4 manipulation: only the carbon trace changes, under exact mean matching.
    sc.carbon, carbon_meta = _controlled_carbon_trace(base, config, variability_regime)
    # Keep ci_max and the structural/non-binding carbon budget inherited from M4C.

    deadlines = tuple(int(sc.workflow.tasks[i].deadline) for i in sorted(sc.workflow.tasks))
    sid = scenario_id(workflow_family, carbon_region, deadline_regime, variability_regime)
    meta = ModeratorMetadata(
        scenario_id=sid,
        base_scenario_block_id=f"{workflow_family}__region_{int(carbon_region)}",
        workflow_family=workflow_family,
        carbon_region=int(carbon_region),
        carbon_profile=LEGACY_PROFILE_BY_REGION[int(carbon_region)],
        deadline_regime=deadline_regime,
        deadline_tightness=T_tight,
        slack_ratio=slack_ratio,
        critical_path_slots=cp,
        slack_slots=slack_slots,
        common_deadline_slots=deadline,
        deadlines=deadlines,
        variability_regime=variability_regime,
        V_c=float(carbon_meta["V_c"]),
        mean_CI=float(carbon_meta["mean_CI"]),
        per_region_mean_CI=tuple(carbon_meta["per_region_mean_CI"]),
        per_region_temporal_variance=tuple(carbon_meta["per_region_temporal_variance"]),
    )
    return sc, meta


def moderator_grid(config: dict) -> List[dict]:
    design = config["scientific_design"]
    cells = []
    for wf in design["workflow_families"]:
        for region in design["carbon_regions"]:
            for deadline in design["moderator_grid"]["deadline_levels"]:
                for variability in design["moderator_grid"]["variability_levels"]:
                    cells.append({
                        "scenario_id": scenario_id(wf, region, deadline, variability),
                        "workflow_family": wf,
                        "carbon_region": int(region),
                        "carbon_profile": LEGACY_PROFILE_BY_REGION[int(region)],
                        "deadline_regime": deadline,
                        "variability_regime": variability,
                    })
    expected = int(design["moderator_grid"]["total_cells"])
    if len(cells) != expected:
        raise RuntimeError(f"M4D grid size mismatch: expected {expected}, observed {len(cells)}")
    ids = [c["scenario_id"] for c in cells]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate M4D scenario IDs detected")
    return cells
