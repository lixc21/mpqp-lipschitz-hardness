"""Remark 1 (Section III-B): linear MPC embedding (4) with terminal weight I_{m+n}."""
from fractions import Fraction as Fr

import pytest

from conftest import rng
from lipqp import mpc, thm1
from lipqp.maxcut import Graph, complete_graph, cycle_graph, random_simple_graph
from lipqp.mpqp import gurobi_available
from lipqp.rational import is_positive_definite, is_symmetric, is_zero, matmul, rank, scale


def _cases():
    R = rng(41)
    gs = [
        complete_graph(3),
        cycle_graph(4),
        Graph(4, [(1, 2), (2, 3), (3, 1), (1, 4)], name="paw"),
        Graph(5, [(1, 2), (3, 4)], name="disconnected"),
        random_simple_graph(R, 5, p=0.5, name="rand5"),
    ]
    return [(G, 16 * G.m) for G in gs]


CASES = _cases()
IDS = [f"{G.name}_n{G.n}m{G.m}" for G, _ in CASES]


@pytest.mark.parametrize("G,q", CASES, ids=IDS)
def test_mpc_matrices(G, q):
    """Verify A^2 = A B = 0, R = q M_hat^2 - I_n > 0, and integer polynomial entry bounds."""
    d = mpc.data(G, q)
    n, om = G.n, d["omega"]
    A, B, R, Mh = d["A"], d["B"], d["R"], d["Mhat"]
    assert is_zero(matmul(A, A)) and is_zero(matmul(A, B))
    assert rank(B) == n
    assert is_symmetric(R) and is_positive_definite(R)
    RI = [[R[i][j] + (i == j) for j in range(n)] for i in range(n)]
    assert RI == scale(q, matmul(Mh, Mh))

    bound = q * om * om
    for M in (A, B, d["Qs"], R, d["P"], Mh):
        assert all(v.denominator == 1 and abs(v) <= bound for row in M for v in row)


@pytest.mark.parametrize("G,q", CASES, ids=IDS)
def test_condensed_exact_kkt(G, q):
    """Exact KKT verification: u_0*(xi_0) = z*(-x_0) and u_t*(xi_0) = 0 for all N_h in {1, 2, 3, 5}."""
    R = rng(42)
    d = mpc.data(G, q)
    for horizon in (1, 2, 3, 5):
        cqp = mpc.condensed(d, horizon)
        assert cqp.n_x == G.m + G.n
        assert cqp.n_z == G.n * horizon
        assert cqp.n_c == G.n * horizon
        for _ in range(6):
            xi0 = [Fr(R.randint(-32, 32), 32) for _ in range(G.m + G.n)]
            res, U = mpc.certify_condensed(d, cqp, xi0)
            assert res["ok"], res
            assert U[:G.n] == thm1.z_star(d, [-v for v in xi0[:G.m]])
            assert all(v == 0 for v in U[G.n:])


def test_first_input_lipschitz_matches_thm1():
    """Lipschitz constant of u_0* on [-1, 1]^(m+n) equals that of mpQP (3) on [-1, 1]^m."""
    G = complete_graph(3)
    qp, _ = thm1.instance(G)
    ref_lo, ref_hi = qp.lipschitz_sq_prop1()
    cqp = mpc.condensed(mpc.data(G), horizon=2)
    lo0, hi0 = cqp.lipschitz_sq_prop1(rows=list(range(G.n)))
    assert abs(lo0 - ref_lo) <= Fr(1, 1 << 99)
    assert abs(hi0 - ref_hi) <= Fr(1, 1 << 99)


SOLVER = "gurobi" if gurobi_available() else "clarabel"
TOL = {"gurobi": 1e-8, "clarabel": 1e-3}[SOLVER]
# In the uncondensed problem (4), the constant term 1/2 ||A xi_0||_2^2 scales as omega^4 (~10^8),
# so Clarabel's relative duality-gap termination allows residuals of order 10^-2 on the sparse form.
SPARSE_TOL = {"gurobi": 1e-8, "clarabel": 5e-2}[SOLVER]


@pytest.mark.parametrize("G,q", CASES, ids=IDS)
def test_numeric_solver_cross_check(G, q):
    """Independent floating-point solve of condensed and sparse MPC (4)."""
    R = rng(43)
    d = mpc.data(G, q)
    worst = 0.0
    worst_sparse = 0.0
    for horizon in (1, 2, 3):
        cqp = mpc.condensed(d, horizon)
        for _ in range(3):
            xi0 = [Fr(R.randint(-64, 64), 64) for _ in range(G.m + G.n)]
            u0 = [float(v) for v in mpc.u0_formula(d, xi0[:G.m])]
            denom = max(1.0, max(map(abs, u0)))
            st, z = mpc.condensed_qp_numeric(cqp, xi0, SOLVER)
            assert z is not None, st
            err = max(
                max(abs(a - b) for a, b in zip(z[:G.n], u0)),
                max(map(abs, z[G.n:]), default=0.0),
            )
            worst = max(worst, err / denom)
            st_s, Us = mpc.sparse_qp_numeric(d, horizon, xi0, SOLVER)
            if Us is not None:
                s_err = max(
                    float(abs(Us[0] - u0).max()),
                    float(abs(Us[1:]).max()) if horizon > 1 else 0.0,
                )
                worst_sparse = max(worst_sparse, s_err / denom)
            elif SOLVER == "gurobi":
                pytest.fail(f"sparse solve failed: {st_s}")
    assert worst <= TOL, worst
    assert worst_sparse <= SPARSE_TOL, worst_sparse
