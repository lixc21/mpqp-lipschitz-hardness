"""Exact breakpoint tracing for continuous piecewise affine scalar-input ReLU networks.

`trace(net, lo, hi)` partitions [lo, hi] at rational points lo = t_0 < ... < t_K = hi so that
every hidden neuron (and the output) is affine on each subinterval [t_i, t_{i+1}]. Because the
map is continuous and piecewise affine, its Euclidean Lipschitz constant on [lo, hi] equals the
largest Euclidean norm of the slope vector over all subintervals.
"""
from dataclasses import dataclass, field
from fractions import Fraction

from .rational import frac

Fr = Fraction


@dataclass
class Trace:
    """Exact piecewise affine trace of a scalar-input network on [pts[0], pts[-1]]."""

    pts: list                                   # sorted exact rational breakpoints
    hidden: list                                # hidden[l][i] = h_{first+l+1}(pts[i])
    out: list                                   # out[i] = F(pts[i])
    first: int = 0                              # number of skipped prefix hidden layers
    pre: list = field(default_factory=list)     # pre[l][i] = pre-activation of layer first+l+1


def _insert(pts, arrays, plan):
    """Insert interior points pts[i] + t * (pts[i+1] - pts[i]) via exact linear interpolation."""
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
    """Find sorted relative positions t in (0, 1) where any coordinate strictly changes sign."""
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
    """Compute an exact piecewise affine breakpoint partition of `net` on [lo, hi].

    Parameters
    ----------
    extra : iterable of rationals
        Optional extra grid points to include in the partition.
    start : tuple (first, pts, h_first), optional
        Resume tracing from layer `first` given exact hidden values on an affine partition.
    refine_output : bool
        If True, also insert zeros of the output entries (used by `certify_interval`).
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
    """Slope vectors on each subinterval [pts[i], pts[i+1]]."""
    return [
        [(b - a) / (pts[i + 1] - pts[i]) for a, b in zip(vals[i], vals[i + 1])]
        for i in range(len(pts) - 1)
    ]


def lip_sq(pts, vals):
    """Exact squared Euclidean Lipschitz constant of a continuous piecewise affine map."""
    return max(sum((s * s for s in sl), Fr(0)) for sl in slopes(pts, vals))


def lip_scalar(pts, vals):
    """Exact Lipschitz constant of a scalar-output continuous piecewise affine map."""
    return max(abs(sl[0]) for sl in slopes(pts, vals))


def lipschitz(net, lo=Fr(0), hi=Fr(1)):
    """Exact Lipschitz constant on [lo, hi] for p = 1, or squared Lipschitz constant for p > 1."""
    tr = trace(net, lo, hi)
    return lip_scalar(tr.pts, tr.out) if net.p == 1 else lip_sq(tr.pts, tr.out)
