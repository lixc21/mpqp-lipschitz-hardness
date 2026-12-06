"""Theorem 1 (Section III-B): strong NP-completeness reduction from MAX-CUT via mpQP (3).

The Lipschitz constant L is computed independently from the mpQP data via Proposition 1(c)
(enumerating all linearly independent index sets with exact full-dimensionality certificates
and rational intervals of width <= 2^(-100) for ||K_I||_2^2).
"""
import functools
import itertools
from fractions import Fraction as Fr

import pytest

from conftest import rng
from lipqp import thm1
from lipqp.maxcut import Graph, all_simple_graphs, random_simple_graph
from lipqp.mpqp import MPQP
from lipqp.rational import (
    eye,
    matmul,
    norm2_sq_interval,
    ones,
    primitive_row,
    scale,
    sqrt_bounds,
    sub,
    transpose,
)


def _graphs():
    out = [G for n in (2, 3, 4) for G in all_simple_graphs(n)]
    R = rng(31)
    out += [random_simple_graph(R, 5, p=0.45) for _ in range(4)]
    out += [
        Graph(5, [(1, 2), (3, 4)]),                          # two components + isolated vertex 5
        Graph(5, [(2, 3), (3, 4), (4, 2), (4, 5)]),          # isolated vertex 1 + paw component
    ]
    return out


GRAPHS = _graphs()


@functools.lru_cache(maxsize=None)
def analyzed(idx, q):
    G = GRAPHS[idx]
    qp, d = thm1.instance(G, q)
    regions = qp.regions()
    lo, hi = qp.lipschitz_sq_prop1(regions=regions)
    return G, qp, d, regions, lo, hi


def test_simple_graph_rejects_loops_and_parallel_edges():
    with pytest.raises(AssertionError):
        Graph(3, [(1, 1)])
    with pytest.raises(AssertionError):
        Graph(3, [(1, 2), (2, 1)])


def test_integer_data_and_sherman_morrison():
    for G in GRAPHS[:30] + GRAPHS[-6:]:
        q = 16 * G.m
        d = thm1.matrices(G, q)
        n, om = G.n, d["omega"]
        assert matmul(d["M"], d["Mhat"]) == scale(Fr(om, q), eye(n))
        expected_sq = sub(scale(om * om, eye(n)), scale(q * (q * n + 2), ones(n, n)))
        assert matmul(d["Mhat"], d["Mhat"]) == expected_sq
        qp, _ = thm1.instance(G, q, integer=True)
        for Mx in (qp.Q, qp.A, qp.S):
            assert all(v.denominator == 1 and abs(v) <= om * om for row in Mx for v in row)
        assert all(v == 0 for v in qp.f + qp.b)
        assert all(v == 0 for row in qp.H for v in row)


def test_solution_map_exact():
    """Verify z*(x) = M max{0, C^T x} by exact KKT checks for rational and integer forms of (3)."""
    R = rng(32)
    for G in GRAPHS[::3]:
        q = 16 * G.m
        for integer in (False, True):
            qp, d = thm1.instance(G, q, integer=integer)
            for _ in range(5):
                x = [Fr(R.randint(-8, 8), 8) for _ in range(G.m)]
                assert qp.check_kkt(x, thm1.z_star(d, x), thm1.multiplier(d, x, integer))["ok"]


@pytest.mark.parametrize("idx", range(0, len(GRAPHS), 4))
def test_kkt_gains_and_full_dimensional_regions(idx):
    """Every index set is linearly independent with gain K_s = M diag(s) C^T; P_s is
    full-dimensional if and only if s is nonconstant on every component with an edge."""
    G, qp, d, regions, _, _ = analyzed(idx, 16 * GRAPHS[idx].m)
    assert len(regions) == 1 << G.n
    comps = [c for c in G.components() if len(c) > 1]
    for Rg in regions:
        s = [int(i in Rg["active"]) for i in range(G.n)]
        assert Rg["K"] == thm1.gain(d, s) and all(v == 0 for v in Rg["c"])
        expected_fd = all(len({s[v - 1] for v in c}) == 2 for c in comps)
        assert Rg["fulldim"] == expected_fd
        if G.cut(s) == G.maxcut():
            assert Rg["fulldim"]


@pytest.mark.parametrize("idx", range(len(GRAPHS)))
def test_perturbation_bound_and_threshold_separation(idx):
    """Verify |L - sqrt(n * MAXCUT(G))| <= delta * sqrt(2 m) and exact separation across tau."""
    G = GRAPHS[idx]
    n, m, mu = G.n, G.m, G.maxcut()
    G, qp, d, regions, lo, hi = analyzed(idx, 16 * m)
    delta = d["delta"]
    L_lo, L_hi = sqrt_bounds(lo)[0], sqrt_bounds(hi)[1]
    e_hi = sqrt_bounds(2 * m)[1]
    r_lo, r_hi = sqrt_bounds(n * mu)
    assert L_lo >= r_lo - delta * e_hi and L_hi <= r_hi + delta * e_hi

    for Rg in regions:
        s = [int(i in Rg["active"]) for i in range(n)]
        a, b = norm2_sq_interval(Rg["K"])
        c_lo, c_hi = sqrt_bounds(n * G.cut(s))
        assert sqrt_bounds(a)[0] >= c_lo - delta * e_hi
        assert sqrt_bounds(b)[1] <= c_hi + delta * e_hi

    for k in range(1, m + 1):
        tau = thm1.threshold(m, n, k)
        target_sq = n * (k - Fr(1, 2))
        assert tau ** 2 <= target_sq < (tau + Fr(1, 8 * m)) ** 2
        assert tau.numerator <= 8 * m * m * n and tau.denominator <= 8 * m
        if mu >= k:
            assert lo > tau ** 2
        else:
            assert hi < tau ** 2


def test_critical_region_inequalities():
    """Verify P_s = {x in X : (2 s_i - 1)(C^T x)_i >= 0 for all i} from the proof of Theorem 1."""
    for idx in range(0, len(GRAPHS), 7):
        G = GRAPHS[idx]
        qp, d = thm1.instance(G, 16 * G.m)
        Ct = transpose(d["C"])
        for s in itertools.product((0, 1), repeat=G.n):
            active = tuple(i for i in range(G.n) if s[i])
            Gm, h = qp.critical_region(active, qp.kkt_affine(active))
            got = {(tuple(r), hh) for r, hh in (primitive_row(g, hh) for g, hh in zip(Gm, h)) if any(r)}
            want = {
                (tuple(r), hh)
                for r, hh in (
                    primitive_row([-(2 * s[i] - 1) * v for v in Ct[i]], 0)
                    for i in range(G.n)
                    if any(Ct[i])
                )
            }
            box = {
                (tuple(Fr(int(t == j)) * sg for t in range(G.m)), Fr(1))
                for j in range(G.m)
                for sg in (1, -1)
            }
            assert got == want | box


def test_domain_scale_invariance():
    """Positive homogeneity of z*: L is identical on any box containing 0 in its interior."""
    for idx in range(0, len(GRAPHS), 9):
        G, qp, _, _, lo, hi = analyzed(idx, 16 * GRAPHS[idx].m)
        qp2 = MPQP(qp.Q, qp.H, qp.f, qp.A, qp.b, qp.S, lo=[Fr(-2)] * G.m, hi=[Fr(1, 3)] * G.m)
        assert qp2.lipschitz_sq_prop1() == (lo, hi)
