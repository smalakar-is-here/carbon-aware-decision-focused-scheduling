from .pareto import dominates

def box(v,eps):
    out=[]
    for x,e in zip(v,eps):
        if x>=1: out.append(int(1/e))
        else: out.append(int(x/e))
    return tuple(out)

def lower_corner(v,eps):
    return tuple(i*e for i,e in zip(box(v,eps),eps))

def distance_corner(v,eps):
    c=lower_corner(v,eps)
    return sum((a-b)**2 for a,b in zip(v,c))

def preferred(a,b,eps):
    if dominates(a,b): return True
    if dominates(b,a): return False
    da,db=distance_corner(a,eps),distance_corner(b,eps)
    return da<db

def insert(A,item,eps):
    b=box(item,eps)
    for idx,x in enumerate(A):
        if box(x,eps)==b:
            if preferred(item,x,eps):
                A[idx]=item
            return A
    A.append(item)
    return A


# ---------------------------------------------------------------------------
# v4.1-FRZ eqs. (89)-(92) / audit F44-F46: faithful box archive (DR-11).
# The legacy functions above are kept unchanged so
# M4B/M4C/M4D behaviour stays reproducible.
# ---------------------------------------------------------------------------
import math as _math


def terminal_index(e):
    """M_q = floor(1/eps_q), made consistent with float cell arithmetic."""
    e = float(e)
    if not (0.0 < e <= 1.0):
        raise ValueError("box width must satisfy 0 < eps <= 1")
    m = int(_math.floor(1.0 / e))
    while (m + 1) * e <= 1.0:
        m += 1
    while m > 0 and m * e > 1.0:
        m -= 1
    return m


def box_index_f44(x, e):
    """Left-closed index of eq. (89)-(90): j with j*e <= x < (j+1)*e, terminal j = M_q.

    ``x/e`` alone can round across an integer boundary by one ulp; the index is
    corrected so it always agrees with the cell bounds evaluated in the same
    floating arithmetic, which is what the F46 coverage proof uses.
    """
    x = float(x)
    if not _math.isfinite(x) or x < 0.0 or x > 1.0:
        raise ValueError("normalized objective must lie in [0,1]")
    m = terminal_index(e)
    if x >= m * e:
        return m
    j = int(_math.floor(x / e))
    if (j + 1) * e <= x:
        j += 1
    elif j * e > x:
        j -= 1
    return max(0, min(j, m))


def box_f44(v, eps):
    return tuple(box_index_f44(x, e) for x, e in zip(v, eps))


def box_dominates(a, b):
    """Eq. (91): a <=_B b componentwise with at least one strict coordinate."""
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def d_box(v, eps):
    """Eq. (92): Euclidean distance to the lower corner of the box of ``v``."""
    b = box_f44(v, eps)
    return _math.sqrt(sum((x - j * e) ** 2 for x, j, e in zip(v, b, eps)))


def f44_insert(archive, candidate, eps, normalized, raw):
    """Apply update rules (i)-(iv) to ``archive`` (a list) for ``candidate``.

    ``normalized(item)`` and ``raw(item)`` return the normalized and raw
    objective vectors.  Returns (new_archive, inserted: bool).
    Rule (iv) prefers an exact raw-Pareto dominator, otherwise the smaller d_box;
    an exact d_box tie keeps the incumbent (deterministic).
    """
    b = box_f44(normalized(candidate), eps)
    boxes = [box_f44(normalized(x), eps) for x in archive]
    if any(box_dominates(bx, b) for bx in boxes):                 # (i)
        return archive, False
    kept = [x for x, bx in zip(archive, boxes) if not box_dominates(b, bx)]   # (ii)
    for idx, x in enumerate(kept):
        if box_f44(normalized(x), eps) == b:                       # (iv)
            if dominates(tuple(raw(candidate)), tuple(raw(x))):
                kept[idx] = candidate
                return kept, True
            if dominates(tuple(raw(x)), tuple(raw(candidate))):
                return kept, False
            if d_box(normalized(candidate), eps) < d_box(normalized(x), eps):
                kept[idx] = candidate
                return kept, True
            return kept, False
    kept.append(candidate)                                         # (iii)
    return kept, True
