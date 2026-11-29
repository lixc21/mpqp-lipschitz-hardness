"""Sec. III-B: the MPC problem (5) built from the mpQP (3) of Theorem 1, and its first input.

lipqp.mpc uses the DARE solution P as terminal weight instead of the identity of (5); since x_N = 0
and the w-block of P is I_n, both give the same condensed problem (see the docstring of lipqp.mpc)."""
from fractions import Fraction as Fr

import pytest

from conftest import rng
from lipqp import mpc, thm1
from lipqp.maxcut import Graph, complete_graph, cycle_graph, random_multigraph
from lipqp.mpqp import gurobi_available
from lipqp.rational import (matmul, is_zero, rank, is_positive_definite, is_symmetric, transpose, scale,
                            block, zeros, sub)


def cases():
    R = rng(41)
    gs = [complete_graph(3), cycle_graph(4), Graph(4, [(1, 2), (2, 3), (3, 1), (1, 4)]),
          Graph(5, [(1, 2), (1, 2), (3, 4)]),                     # disconnected, parallel edges, isolated vertex
          random_multigraph(R, 5, max_mult=2)]
    out = []
    for G in gs:
        out.append((G, 16 * G.m))                                 # Lip-DEC choice of q
        out.append((G, thm1.q_approx(G.m, Fr(101, 100), Fr(51, 50))))   # approximation choice
    return out


CASES = cases()
IDS = [f"n{G.n}m{G.m}q{q}" for G, q in CASES]


@pytest.mark.parametrize("G,q", CASES, ids=IDS)
def test_data_and_dare(G, q):
    """System and weights of (5): A^2 = AB = 0, R = q Mhat^2 - I > 0; P solves the DARE exactly."""
    d = mpc.data(G, q)
    n, m, om, delta = G.n, G.m, d["omega"], d["delta"]
    A, B, R, P = d["A"], d["B"], d["R"], d["P"]
    assert is_zero(matmul(A, A)) and is_zero(matmul(A, B))               # A^2 = AB = 0
    assert rank(B) == n
    assert is_symmetric(R) and is_positive_definite(R)                    # R > 0
    Mh = d["Mhat"]
    RI = [[R[i][j] + (i == j) for j in range(n)] for i in range(n)]
    assert RI == scale(q, matmul(Mh, Mh))                                 # R + I = q Mhat^2
    assert all(sum(row) == 1 for row in Mh)                               # Mhat 1 = 1  (eigenvalue q of R+I)
    v = [Fr(1), Fr(-1)] + [Fr(0)] * (n - 2)
    assert [sum(a * b for a, b in zip(row, v)) for row in Mh] == [om * t for t in v]   # Mhat = omega I on 1-perp
    res, K = mpc.dare_residual(d)
    assert is_zero(res)                                                   # DARE residual exactly 0
    assert K == block([[scale(delta, transpose(d["C"])), zeros(n, n)]])   # K = delta [C^T 0]
    Acl = sub(A, matmul(B, K))
    assert is_zero(matmul(Acl, Acl))                                      # (A - BK)^2 = 0: stabilizing
    assert is_symmetric(P) and is_positive_definite(P)


@pytest.mark.parametrize("G,q", CASES[:4], ids=IDS[:4])
def test_dare_scipy(G, q):
    """Floating-point cross-check: scipy's DARE solver returns P (relative error <= 1e-6)."""
    import numpy as np
    from scipy.linalg import solve_discrete_are
    d = mpc.data(G, q)
    f = lambda M: np.array(M, dtype=float)
    Pn = solve_discrete_are(f(d["A"]), f(d["B"]), f(d["Qs"]), f(d["R"]))
    assert np.abs(Pn - f(d["P"])).max() <= 1e-6 * np.abs(f(d["P"])).max()


@pytest.mark.parametrize("G,q", CASES, ids=IDS)
def test_magnitudes(G, q):
    """Integer data of polynomial size: data, condensed and sparse forms are ratios of integers of
    magnitude <= 2 q omega^4 + q."""
    d = mpc.data(G, q)
    bound = 2 * q * d["omega"] ** 4 + q
    mats = [d["A"], d["B"], d["Qs"], d["R"], d["P"], d["Uin"]]
    for N in (1, 2, 3):
        c = mpc.condensed(d, N)
        mats += [c.Q, c.H, c.A]
    for M in mats:
        assert all(abs(v.numerator) <= bound and v.denominator <= bound for row in M for v in row)


@pytest.mark.parametrize("G,q", CASES, ids=IDS)
def test_condensed_exact(G, q):
    """First-input formula of Sec. III-B: for N_h in {1,2,3,5} and random rational xi_0 in [-1,1]^{m+n}
    the inputs (M max(0, -C^T x0), 0, ..., 0) satisfy the KKT conditions of the condensed MPC exactly
    (hence are the unique optimum); u_0* = z*(-x_0)."""
    R = rng(42)
    d = mpc.data(G, q)
    for N in (1, 2, 3, 5):
        c = mpc.condensed(d, N)
        assert c.n_x == G.m + G.n and c.n_z == G.n * N and c.n_c == G.n * N
        for _ in range(6):
            xi = [Fr(R.randint(-32, 32), 32) for _ in range(G.m + G.n)]
            res, U = mpc.certify_condensed(d, c, xi)
            assert res["ok"], res
            assert U[:G.n] == thm1.z_star(d, [-v for v in xi[:G.m]])


SOLVER = "gurobi" if gurobi_available() else "clarabel"
# absolute tolerance relative to max(1, ||u_0*||_inf); see README (Gurobi dual simplex reaches ~1e-10)
TOL = {"gurobi": 1e-8, "clarabel": 1e-3}[SOLVER]


@pytest.mark.parametrize("G,q", CASES, ids=IDS)
def test_numeric_solver(G, q):
    """Independent floating-point solves of the condensed and the sparse MPC (Gurobi if available)."""
    R = rng(43)
    d = mpc.data(G, q)
    worst = 0.0
    for N in (1, 2, 3, 5):
        c = mpc.condensed(d, N)
        for _ in range(4):
            xi = [Fr(R.randint(-64, 64), 64) for _ in range(G.m + G.n)]
            u0 = [float(v) for v in mpc.u0_formula(d, xi[:G.m])]
            scale_ = max(1.0, max(map(abs, u0)))
            st, z = mpc.condensed_qp_numeric(c, xi, SOLVER)
            assert z is not None, st
            err = max(max(abs(a - b) for a, b in zip(z[:G.n], u0)), max(map(abs, z[G.n:]), default=0.0))
            st, Us = mpc.sparse_qp_numeric(d, N, xi, SOLVER)
            if SOLVER == "gurobi":                     # Clarabel is not accurate on the sparse form (P ~ omega^4)
                assert Us is not None, st
                err = max(err, float(abs(Us[0] - u0).max()), float(abs(Us[1:]).max()) if N > 1 else 0.0)
            worst = max(worst, err / scale_)
    assert worst <= TOL, worst
