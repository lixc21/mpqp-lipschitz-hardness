"""Exact analysis of scalar-input ReLU networks on an interval (breakpoint enumeration).

`trace(net, lo, hi)` returns points lo = t_0 < ... < t_K = hi such that every hidden
neuron, and the output, is affine on every cell [t_i, t_{i+1}], together with the exact
values of all hidden layers and of the output at these points.  It is built layer by
layer: a neuron of layer l is affine on a cell of the refinement for layer l-1, so its
pre-activation has at most one zero inside the cell, computed exactly; the zeros are
inserted and the values of the previous layers at the new points are obtained by
(exact) linear interpolation.  Since the function is continuous and affine on each
cell, its Lipschitz constant on [lo, hi] is the largest slope (norm) over the cells.
"""
from dataclasses import dataclass, field
from fractions import Fraction

from .rational import frac

Fr = Fraction


@dataclass
class Trace:
    pts: list                       # increasing Fractions
    hidden: list                    # hidden[l][i] = h_{first+l+1}(pts[i])  (vectors)
    out: list                       # out[i] = F(pts[i])
    first: int = 0                  # hidden layers 1..first were not traced (see start=)
    pre: list = field(default_factory=list)   # pre[l][i] = pre-activation of layer first+l+1


def _insert(pts, arrays, plan):
    """plan: {cell index i: sorted list of t in (0,1)}.  Insert pts[i] + t (pts[i+1]-pts[i])
    and linearly interpolated vectors into every array of `arrays` (list of per-point lists)."""
    if not plan:
        return pts, arrays
    new_pts = []
    new_arrays = [[] for _ in arrays]
    for i in range(len(pts)):
        new_pts.append(pts[i])
        for a, na in zip(arrays, new_arrays):
            na.append(a[i])
        if i in plan:
            p0, p1 = pts[i], pts[i + 1]
            for t in plan[i]:
                new_pts.append(p0 + t * (p1 - p0))
                for a, na in zip(arrays, new_arrays):
                    v0, v1 = a[i], a[i + 1]
                    na.append([x0 + t * (x1 - x0) for x0, x1 in zip(v0, v1)])
    return new_pts, new_arrays


def _crossings(vals):
    """{cell i: sorted t in (0,1)} where some coordinate changes sign strictly inside the cell."""
    plan = {}
    for i in range(len(vals) - 1):
        ts = set()
        for a0, a1 in zip(vals[i], vals[i + 1]):
            if (a0 < 0 < a1) or (a1 < 0 < a0):
                ts.add(a0 / (a0 - a1))
        if ts:
            plan[i] = sorted(ts)
    return plan


def trace(net, lo=Fr(0), hi=Fr(1), extra=(), start=None, refine_output=False):
    """Exact breakpoint refinement of a scalar-input network on [lo, hi].

    extra: additional points to include.  start = (first, pts, h_first) resumes from the values
    h_first of hidden layer `first` at the points `pts` (they must be affine between consecutive
    points), e.g. to reuse the trace of a common prefix of several networks.
    refine_output: also insert the zeros of the output coordinates (needed by the cellwise
    KKT certificate of Lemma 2).
    """
    if start is None:
        lo, hi = frac(lo), frac(hi)
        assert net.d_in == 1 and lo < hi
        pts = sorted({lo, hi} | {frac(t) for t in extra if lo <= t <= hi})
        cur = [[t] for t in pts]
        first = 0
    else:
        first, pts, cur = start
        pts, cur = list(pts), list(cur)
    hidden, pres = [], []
    for l in range(first, net.D):
        pre = [net.affine(l, v) for v in cur]
        plan = _crossings(pre)
        pts, arrs = _insert(pts, hidden + pres + [pre], plan)
        k = len(hidden)
        hidden, pres, pre = arrs[:k], arrs[k:2 * k], arrs[2 * k]
        cur = [[t if t > 0 else Fr(0) for t in v] for v in pre]
        hidden.append(cur)
        pres.append(pre)
    out = [net.affine(net.D, v) for v in cur]
    if refine_output:
        plan = _crossings(out)
        k = len(hidden)
        pts, arrs = _insert(pts, hidden + pres + [out], plan)
        hidden, pres, out = arrs[:k], arrs[k:2 * k], arrs[2 * k]
    return Trace(pts=pts, hidden=hidden, out=out, first=first, pre=pres)


def slopes(pts, vals):
    """Per-cell slope vectors of the piecewise-linear interpolant of vals at pts."""
    return [[(b - a) / (pts[i + 1] - pts[i]) for a, b in zip(vals[i], vals[i + 1])]
            for i in range(len(pts) - 1)]


def lip_sq(pts, vals):
    """Exact squared Lipschitz constant (Euclidean norm) of the continuous PWL map that is
    affine between consecutive points."""
    return max(sum((s * s for s in sl), Fr(0)) for sl in slopes(pts, vals))


def lip_scalar(pts, vals):
    """Exact Lipschitz constant of a scalar continuous PWL map (vals: list of 1-vectors)."""
    return max(abs(sl[0]) for sl in slopes(pts, vals))


def lipschitz(net, lo=Fr(0), hi=Fr(1)):
    """Exact Lip_[lo,hi](F) for p = 1, and Lip^2 for p > 1."""
    tr = trace(net, lo, hi)
    return lip_scalar(tr.pts, tr.out) if net.p == 1 else lip_sq(tr.pts, tr.out)
