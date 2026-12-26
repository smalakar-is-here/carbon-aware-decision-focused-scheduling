"""Truth-evaluated hypervolume loss for the V4.1-FRZ M2 base path.

M2 deliberately uses the frozen truth-evaluated HV component only (w_HV=1,
w_P=0). The input vectors are minimization objectives normalized to [0, 1].
For a small archive, the exact dominated hypervolume is computed by
inclusion-exclusion over the axis-aligned boxes ending at a fixed reference
point. The smoke tests use tiny archives; later production-scale work can
replace this exact small-N routine with a scalable HV implementation without
changing the mathematical definition.
"""
from itertools import combinations
from math import prod


def nondominated(points):
    pts = [tuple(float(x) for x in p) for p in points]
    out = []
    for i, p in enumerate(pts):
        dominated = False
        for j, q in enumerate(pts):
            if i == j:
                continue
            if all(a <= b for a, b in zip(q, p)) and any(a < b for a, b in zip(q, p)):
                dominated = True
                break
        if not dominated and p not in out:
            out.append(p)
    return out


def hypervolume(points, reference=None):
    pts = nondominated(points)
    if not pts:
        return 0.0
    dim = len(pts[0])
    ref = tuple((1.01,) * dim) if reference is None else tuple(float(x) for x in reference)
    if len(ref) != dim:
        raise ValueError("reference dimension mismatch")
    if any(any(p[q] >= ref[q] for q in range(dim)) for p in pts):
        # Points at/above the reference contribute zero volume.
        pts = [p for p in pts if all(p[q] < ref[q] for q in range(dim))]
        if not pts:
            return 0.0
    total = 0.0
    # Inclusion-exclusion: intersection of upper orthants uses the coordinatewise max.
    for r in range(1, len(pts) + 1):
        for subset in combinations(pts, r):
            lower = [max(p[q] for p in subset) for q in range(dim)]
            volume = prod(max(0.0, ref[q] - lower[q]) for q in range(dim))
            total += volume if r % 2 else -volume
    return max(0.0, total)


def truth_hv_loss(normalized_points, eta=0.01):
    """F20-F21 for the M2 base case (single HV component).

    Returns 1 - HV/Vref. Empty truth-feasible archive has loss 1.
    """
    pts = [tuple(float(x) for x in p) for p in normalized_points]
    ref = (1.0 + float(eta),) * 4
    vref = (1.0 + float(eta)) ** 4
    if not pts:
        return 1.0
    hv = hypervolume(pts, ref)
    return max(0.0, min(1.0, 1.0 - hv / vref))
