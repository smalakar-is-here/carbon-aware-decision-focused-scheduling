#!/usr/bin/env python3
"""R4 Gate P2-2 (Tier-2 vNext, H200_RUN_2026-12-18_R4_BASELINES_PAIRWISE_TIEBREAK).

Re-runs the full-scale R2 P2-2 grid (GreedyCAST, CarbonAwareHEFT(0.5), FeasibilityFirstNSGA2 pop 120 /
gen 40 / seeds 42,43; 2 sources x 4 topologies x sizes {24,48} x 10 instances x 3 f) with the R3-verified
pairwise relative tie-break rule:
    fields a, b tie  iff  |a - b| <= 1e-9 * max(1, |a|, |b|); ties fall through to the next field, then task ids.

No file is edited. The R2 driver p2_2_full.py and the R1 modules are byte-identical copies; the rule is
installed at RUNTIME in this process and in every Pool worker by replacing the name
`lexicographic_compare` in p2_1_feasibility_seeding and p2_2_baselines_caheft_nsga2 (the only two
namespaces that bind it). Variants (--variant):
  abs_repro                R1 absolute key eps=1e-12, nothing patched (must reproduce R2 exactly)
  tiebreak                 pairwise relative tie-break (PRIMARY)
  tiebreak_and_domination  tiebreak + NSGA-II constraint-domination tolerance made relative with the same rule
                           (R1 _dominates uses absolute self.eps = 1e-12 on carbon, makespan, violation)
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2_common as rc  # noqa: E402,F401  (puts r1_modules on sys.path)
import p2_1_feasibility_seeding as p21  # noqa: E402
import p2_2_baselines_caheft_nsga2 as p22  # noqa: E402
import p2_2_full as base  # noqa: E402  (R2 driver, byte-identical copy)

K_REL = 1e-9
_ORIG_INIT = base._init
_ORIG_DOMINATES = p22.FeasibilityFirstNSGA2._dominates


def rel_tol(a: float, b: float) -> float:
    return K_REL * max(1.0, abs(a), abs(b))


class RelTolKey:
    """Pairwise relative-tolerance ordering object (identical rule to R3 rel_tol_1e-09)."""
    __slots__ = ("v", "tid")

    def __init__(self, c, m, tid):
        self.v = (float(c), float(m))
        self.tid = tuple(int(x) for x in tid)

    def _cmp(self, o):
        for a, b in zip(self.v, o.v):
            if abs(a - b) <= rel_tol(a, b):
                continue
            return -1 if a < b else 1
        return (self.tid > o.tid) - (self.tid < o.tid)

    def __lt__(self, o):
        return self._cmp(o) < 0

    def __gt__(self, o):
        return self._cmp(o) > 0

    def __le__(self, o):
        return self._cmp(o) <= 0

    def __ge__(self, o):
        return self._cmp(o) >= 0

    def __eq__(self, o):
        return self._cmp(o) == 0

    __hash__ = None


def lex_pairwise(cost, makespan, task_id_tuple, eps=None):  # eps ignored by design
    return RelTolKey(cost, makespan, task_id_tuple)


def dominates_rel(self, a, b):
    """R1 _dominates with every absolute self.eps replaced by the pairwise relative tolerance."""
    if a.feasible and not b.feasible:
        return True
    if not a.feasible and b.feasible:
        return False
    if not a.feasible and not b.feasible:
        return a.violation < b.violation - rel_tol(a.violation, b.violation)
    a_c, a_m = a.carbon_gco2e, a.makespan
    b_c, b_m = b.carbon_gco2e, b.makespan
    tc, tm = rel_tol(a_c, b_c), rel_tol(a_m, b_m)
    not_worse = (a_c <= b_c + tc) and (a_m <= b_m + tm)
    strictly_better = (a_c < b_c - tc) or (a_m < b_m - tm)
    return not_worse and strictly_better


def install(variant: str) -> None:
    if variant in ("tiebreak", "tiebreak_and_domination"):
        p21.lexicographic_compare = lex_pairwise
        p22.lexicographic_compare = lex_pairwise
    if variant == "tiebreak_and_domination":
        p22.FeasibilityFirstNSGA2._dominates = dominates_rel


def _init_patched(csv_path):
    install(os.environ["R4_VARIANT"])
    _ORIG_INIT(csv_path)


_ORIG_JOB = base._job


def _job_checked(job):
    recs = _ORIG_JOB(job)
    for r in recs:
        r["worker_lexicographic_compare"] = p22.lexicographic_compare.__name__
        r["worker_seeding_lexicographic_compare"] = p21.lexicographic_compare.__name__
        r["worker_nsga_dominates"] = p22.FeasibilityFirstNSGA2._dominates.__name__
        r["worker_pid"] = os.getpid()
    return recs


def main():
    variant = os.environ.get("R4_VARIANT", "")
    if variant not in ("abs_repro", "tiebreak", "tiebreak_and_domination"):
        raise SystemExit("set R4_VARIANT to abs_repro | tiebreak | tiebreak_and_domination")
    install(variant)                 # parent process
    base._init = _init_patched       # every Pool worker (looked up as a module global by base.main)
    base._job = _job_checked         # records which comparator each worker actually used
    out = pathlib.Path(sys.argv[sys.argv.index("--output-dir") + 1])
    rc_ = base.main()
    # relabel the reused driver's output so it cannot be mistaken for R2
    j = out / "p2_2_full_results.json"
    d = json.loads(j.read_text())
    d["run"] = f"R4_{variant}"
    d["tie_rule"] = ("R1 absolute eps=1e-12 key (unpatched)" if variant == "abs_repro" else
                     "pairwise |a-b| <= 1e-9*max(1,|a|,|b|), then next field, then task ids")
    d["nsga_domination_tolerance"] = "relative 1e-9*max(1,|a|,|b|)" if variant == "tiebreak_and_domination" else "R1 absolute 1e-12"
    d["patched_check"] = {"p21.lexicographic_compare": p21.lexicographic_compare.__name__,
                          "p22.lexicographic_compare": p22.lexicographic_compare.__name__,
                          "NSGA2._dominates": p22.FeasibilityFirstNSGA2._dominates.__name__}
    j.write_text(json.dumps(d, indent=2), encoding="utf-8")
    t = out / "p2_2_full_latex_rows.tex"
    t.write_text(t.read_text().replace("% R2 P2-2 full", f"% R4 ({variant}) P2-2 full", 1), encoding="utf-8")
    print(json.dumps({"variant": variant, **d["patched_check"]}))
    return rc_


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
