"""Theorem 1 (Sec. III-A: the mpQP (3) and the bound (4)), Proposition 1 and Example 1.

L is obtained from Proposition 1(c) applied to the mpQP data (all linearly independent index sets,
full-dimensionality decided with exact certificates, ||K||_2^2 enclosed in an exact rational interval of
width <= 2^-100), i.e. independently of the formulas of the proof of Theorem 1."""
import functools
import itertools
from fractions import Fraction as Fr

import pytest

from conftest import rng
from lipqp import thm1
from lipqp.maxcut import Graph, all_simple_graphs, random_multigraph
from lipqp.mpqp import MPQP, interior_certificate
from lipqp.rational import matmul, transpose, eye, ones, scale, sub, sqrt_bounds, norm2_sq_interval

RHO, R_ = Fr(101, 100), Fr(51, 50)          # rho < r < sqrt(17/16)


def graphs():
    out = [G for n in (2, 3, 4) for G in all_simple_graphs(n)]
    R = rng(31)
    out += [random_multigraph(R, 5, max_mult=2, p_zero=0.55) for _ in range(4)]
    out += [Graph(5, [(1, 2), (2, 1), (3, 4)]),                         # two components + isolated vertex
            Graph(5, [(2, 3), (3, 4), (4, 2), (4, 5), (5, 4)])]           # isolated vertex 1, parallel edges
    return out


GRAPHS = graphs()


@functools.lru_cache(maxsize=None)
def analysed(idx, q):
    G = GRAPHS[idx]
    qp, d = thm1.instance(G, q)
    regions = qp.regions()
    lo, hi = qp.lipschitz_sq_prop1(regions=regions)
    return G, qp, d, regions, lo, hi


def sqrt_lo(v):
    return sqrt_bounds(v)[0]


def sqrt_hi(v):
    return sqrt_bounds(v)[1]


def test_integer_data():
    for G in GRAPHS[:30] + GRAPHS[-6:]:
        for q in (16 * G.m, thm1.q_approx(G.m, RHO, R_)):
            d = thm1.matrices(G, q)
            n, om = G.n, d["omega"]
            assert matmul(d["M"], d["Mhat"]) == scale(Fr(om, q), eye(n))          # M^{-1} = (q/omega) Mhat
            assert matmul(d["Mhat"], d["Mhat"]) == sub(scale(om * om, eye(n)), scale(q * (q * n + 2), ones(n, n)))
            qp, _ = thm1.instance(G, q, integer=True)
            for Mx in (qp.Q, qp.A, qp.S):
                assert all(v.denominator == 1 and abs(v) <= om * om for row in Mx for v in row)
            assert all(v == 0 for v in qp.f + qp.b) and all(v == 0 for row in qp.H for v in row)


def test_solution_map_exact():
    """z*(x) = M max(0, C^T x): exact KKT certificate for the rational and for the integer data."""
    R = rng(32)
    for G in GRAPHS[::3]:
        q = 16 * G.m
        for integer in (False, True):
            qp, d = thm1.instance(G, q, integer=integer)
            for _ in range(5):
                x = [Fr(R.randint(-8, 8), 8) for _ in range(G.m)]
                assert qp.check_kkt(x, thm1.z_star(d, x), thm1.multiplier(d, x, integer))["ok"]


@pytest.mark.parametrize("idx", range(0, len(GRAPHS), 4))
def test_kkt_gains_and_regions(idx):
    """Every index set is linearly independent and has gain K_s = M diag(s) C^T; P_s is full-dimensional
    iff s is nonconstant on every component with an edge (proof of Theorem 1); max-cut patterns are."""
    G, qp, d, regions, lo, hi = analysed(idx, 16 * GRAPHS[idx].m)
    assert len(regions) == 2 ** G.n
    comps = [c for c in G.components() if len(c) > 1]
    for Rg in regions:
        s = [int(i in Rg["active"]) for i in range(G.n)]
        assert Rg["K"] == thm1.gain(d, s) and all(v == 0 for v in Rg["c"])
        expect = all(len({s[v - 1] for v in c}) == 2 for c in comps)
        assert Rg["fulldim"] == expect
        if G.cut(s) == G.maxcut():
            assert Rg["fulldim"]


@pytest.mark.parametrize("idx", range(len(GRAPHS)))
def test_sandwich_and_gap(idx):
    """|L - sqrt(n mu)| <= delta sqrt(2m) <= zeta (bound (4), certified); approximation gap and muhat
    transfer of the proof of Theorem 1."""
    G = GRAPHS[idx]
    n, m, mu = G.n, G.m, G.maxcut()
    q = thm1.q_approx(m, RHO, R_)
    G, qp, d, regions, lo, hi = analysed(idx, q)
    delta = d["delta"]
    Lm, Lp = sqrt_lo(lo), sqrt_hi(hi)                     # Lm <= L <= Lp
    e_lo, e_hi = sqrt_bounds(2 * m)                       # sqrt(2m)
    r_lo, r_hi = sqrt_bounds(n * mu)                      # sqrt(n mu)
    assert Lm >= r_lo - delta * e_hi and Lp <= r_hi + delta * e_hi
    z = thm1.zeta(m, q)
    assert delta * e_hi <= z and z <= (R_ - RHO) / (R_ * (1 + RHO))
    # all patterns obey | ||K_s|| - sqrt(n CUT(s)) | <= delta sqrt(2m)
    for Rg in regions:
        s = [int(i in Rg["active"]) for i in range(n)]
        a, b = norm2_sq_interval(Rg["K"])
        c_lo, c_hi = sqrt_bounds(n * G.cut(s))
        assert sqrt_lo(a) >= c_lo - delta * e_hi and sqrt_hi(b) <= c_hi + delta * e_hi
    # gap: mu >= k => L >= sqrt(nk) - zeta;  mu < k/r^2 => L < sqrt(nk)/r + zeta <= (sqrt(nk) - zeta)/rho
    for k in range(1, m + 2):
        k_lo, k_hi = sqrt_bounds(n * k)
        if mu >= k:
            assert Lm >= k_hi - z
        if mu < k / R_ ** 2:
            assert Lp < k_lo / R_ + z and k_hi / R_ + z <= (k_lo - z) / RHO
    # every valid Lhat in [L/rho, L] gives mu/r^2 <= muhat <= mu (muhat is monotone in Lhat)
    assert thm1.mu_hat(Lm / RHO, z, n) >= mu / R_ ** 2
    assert thm1.mu_hat(Lp, z, n) <= mu


@pytest.mark.parametrize("idx", range(len(GRAPHS)))
def test_lip_dec(idx):
    """q = 16m, tau = floor(sqrt(32 m^2 n (2k-1)))/(8m): L > tau if mu >= k and L < tau otherwise."""
    G = GRAPHS[idx]
    n, m, mu = G.n, G.m, G.maxcut()
    G, qp, d, regions, lo, hi = analysed(idx, 16 * m)
    for k in range(1, m + 1):
        tau = thm1.tau_dec(m, n, k)
        t2 = n * (k - Fr(1, 2))
        assert tau ** 2 <= t2 < (tau + Fr(1, 8 * m)) ** 2            # 0 <= sqrt(n(k-1/2)) - tau < 1/(8m)
        assert tau.numerator <= 8 * m * m * n
        if mu >= k:
            assert lo > tau ** 2
        else:
            assert hi < tau ** 2


def test_domain_invariance():
    """L is the same for any full-dimensional box containing 0 in its interior (positive homogeneity
    of z*; the paper uses X = [-1,1]^m)."""
    for idx in range(0, len(GRAPHS), 9):
        G, qp, d, regions, lo, hi = analysed(idx, 16 * GRAPHS[idx].m)
        qp2 = MPQP(qp.Q, qp.H, qp.f, qp.A, qp.b, qp.S, lo=[Fr(-2)] * G.m, hi=[Fr(1, 3)] * G.m)
        assert qp2.lipschitz_sq_prop1() == (lo, hi)


def test_example1():
    """Example 1: X = [-1,1], min 1/2||z||^2 s.t. z1 >= x, z1 >= -x, z2 >= x - 2 z1;
    z*(x) = (|x|, 0), L = 1, but A = {1,3} gives P_A = {0} and ||K_A|| = sqrt(2) > L."""
    F = Fr
    qp = MPQP(Q=[[F(1), F(0)], [F(0), F(1)]], H=[[F(0), F(0)]], f=[F(0), F(0)],
              A=[[F(-1), F(0)], [F(-1), F(0)], [F(-2), F(-1)]], b=[F(0)] * 3,
              S=[[F(-1)], [F(1)], [F(-1)]], lo=[F(-1)], hi=[F(1)])
    regs = {R["active"]: R for R in qp.regions()}
    A13 = regs[(0, 2)]
    assert A13["K"] == [[F(1)], [F(-1)]] and not A13["fulldim"]
    assert norm2_sq_interval(A13["K"]) == (2, 2)
    assert qp.lipschitz_sq_prop1() == (1, 1)
    aff = qp.kkt_affine((0, 2))
    assert aff[2] == [[F(3)], [F(-1)]]                                   # lambda_A(x) = (3x, -x)
    G, h = qp.kkt_polyhedron((0, 2), aff)
    ok, cert = interior_certificate(G, h)
    assert not ok and cert[1] == cert[2] == 0                            # P_A = {0}
    for x in (F(-1), F(-1, 3), F(0), F(1, 2), F(1)):                    # z*(x) = (|x|, 0)
        assert qp.check_kkt([x], [abs(x), F(0)], [max(x, F(0)), max(-x, F(0)), F(0)])["ok"]


def test_large_ratio_q():
    """Theorem 1 (approximation) parameters: q = 2m ceil(r(1+rho)/(r-rho)) >= 6 and zeta bound."""
    for m in range(1, 20):
        q = thm1.q_approx(m, RHO, R_)
        assert q >= 6 and thm1.zeta(m, q) <= (R_ - RHO) / (R_ * (1 + RHO))


def test_kkt_polyhedron_rows():
    """The critical region of {i : s_i = 1} is P_s = {x in X : (2 s_i - 1)(C^T x)_i >= 0 for all i} (proof of Thm 1)."""
    from lipqp.rational import primitive_row
    for idx in range(0, len(GRAPHS), 7):
        G = GRAPHS[idx]
        qp, d = thm1.instance(G, 16 * G.m)
        Ct = transpose(d["C"])
        for s in itertools.product((0, 1), repeat=G.n):
            active = tuple(i for i in range(G.n) if s[i])
            Gm, h = qp.kkt_polyhedron(active, qp.kkt_affine(active))
            got = {(tuple(r), hh) for r, hh in (primitive_row(g, hh) for g, hh in zip(Gm, h)) if any(r)}
            want = [primitive_row([-(2 * s[i] - 1) * v for v in Ct[i]], 0) for i in range(G.n) if any(Ct[i])]
            want = {(tuple(r), hh) for r, hh in want}
            box = {(tuple(Fr(int(t == j)) * sg for t in range(G.m)), Fr(1)) for j in range(G.m) for sg in (1, -1)}
            assert got == want | box


def test_projection_many_regions():
    """min 1/2||z - x||^2 s.t. z >= 0 on [-1,1]^{n_x} has 2^{n_x} full-dimensional critical regions
    with distinct gains, yet L = 1: many regions do not imply a large L."""
    for nx in (1, 2, 3):
        I = eye(nx)
        qp = MPQP(Q=I, H=scale(-1, I), f=[Fr(0)] * nx, A=scale(-1, I), b=[Fr(0)] * nx,
                  S=[[Fr(0)] * nx for _ in range(nx)], lo=[Fr(-1)] * nx, hi=[Fr(1)] * nx)
        regs = [R for R in qp.regions() if R["fulldim"]]
        assert len(regs) == 2 ** nx and len({str(R["K"]) for R in regs}) == 2 ** nx
        assert qp.lipschitz_sq_prop1(regions=qp.regions()) == (1, 1)
