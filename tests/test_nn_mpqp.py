"""Theorem 2 and Remark 2 (Section IV-A): exact mpQP representation (5) with penalties (6)."""
from fractions import Fraction as Fr
from math import gcd

import pytest

from conftest import random_net, rng
from lipqp.mpqp import gurobi_available, solve_mpqp_numeric
from lipqp.network import ReLUNet
from lipqp.nn_mpqp import certify_interval, check_point, relu_mpqp, sandwich, theta
from lipqp.pwa import trace


def _nets(seed, count, ds=(1, 2, 3)):
    R = rng(seed)
    for _ in range(count):
        d = R.choice(ds)
        widths = [R.randint(1, 4) for _ in range(R.randint(1, 4))]
        yield R, random_net(R, d, widths, R.choice([1, 2]))


def test_structure_and_remark2_bounds():
    """Verify dimensions (d, N+p, 2N+2p), (4*theta)^(2D+1) bound, and common-denominator divisibility."""
    for _, net in _nets(1, 60):
        inst = relu_mpqp(net)  # defaults to X = [0, 1]^d, B0 = 1
        qp, c = inst.qp, inst.consts
        D, N, p, d = net.D, net.N, net.p, net.d_in
        assert qp.lo == [Fr(0)] * d and qp.hi == [Fr(1)] * d
        assert qp.n_x == d and qp.n_z == N + p and qp.n_c == 2 * N + 2 * p
        size_F = net.encoding_size()
        assert d <= size_F and N + p <= size_F and 2 * N + 2 * p <= size_F
        assert all(qp.Q[i][j] == (i == j) for i in range(qp.n_z) for j in range(qp.n_z))
        assert all(v == 0 for row in qp.H for v in row)
        assert qp.f == [Fr(c.gamma[l]) for l in range(D) for _ in range(net.widths[l])] + [Fr(0)] * p

        beta1 = inst.rows["beta"][0]
        for i in range(qp.n_c):
            if i in beta1:
                j = i - beta1.start
                assert qp.S[i] == [-w for w in net.W[0][j]] and qp.b[i] == -net.b[0][j]
            else:
                assert all(v == 0 for v in qp.S[i])

        th = theta(net, B0=1)
        upper = (4 * th) ** (2 * D + 1)
        assert all(isinstance(g, int) and 1 <= g <= upper for g in c.gamma)
        for vec in c.U + c.c + c.betabar:
            assert all(0 <= v <= upper for v in vec)
        for l, g in enumerate(c.gamma, start=1):
            assert g - 1 < 1 + max(c.c[l - 1]) <= g

        # Each layer's common denominator enters the forward and backward passes at most once each
        prod_q = 1
        for Wl, bl in zip(net.W, net.b):
            lcm_i = 1
            for v in [w for row in Wl for w in row] + bl:
                lcm_i = lcm_i * v.denominator // gcd(lcm_i, v.denominator)
            prod_q *= lcm_i
        for vec in c.U + c.betabar + c.c:
            assert all((prod_q ** 2) % v.denominator == 0 for v in vec)


def test_kkt_certificate_on_unit_cube():
    """Exact KKT check at random points, corners, and exact pre-activation zero points in [0, 1]^d."""
    total = ties = 0
    for R, net in _nets(2, 50):
        inst = relu_mpqp(net)
        d = net.d_in
        pts = [[Fr(R.randint(0, 64), 64) for _ in range(d)] for _ in range(8)]
        pts += [[Fr(R.choice((0, 1))) for _ in range(d)] for _ in range(2)]
        if d == 1:
            pts += [[t] for t in trace(net, 0, 1).pts]
        else:
            for _ in range(10):
                x = [Fr(R.randint(0, 64), 64) for _ in range(d)]
                j = R.randrange(net.widths[0])
                row, bias = net.W[0][j], net.b[0][j]
                k = max(range(d), key=lambda i: abs(row[i]))
                if row[k]:
                    x[k] = -(sum(row[i] * x[i] for i in range(d) if i != k) + bias) / row[k]
                    if 0 <= x[k] <= 1:
                        pts.append(x)
        for x in pts:
            res = check_point(inst, x)
            assert res["ok"], (res, x)
            total += 1
            ties += res["ties"] > 0
    assert ties > 20 and total > 500


def test_certify_whole_interval():
    """Scalar input (d = 1): exact KKT optimality for every x in [0, 1]."""
    for _, net in _nets(4, 40, ds=(1,)):
        ok, info = certify_interval(relu_mpqp(net))
        assert ok, info


def test_domain_bound_matters():
    """Penalties computed for |x| <= 1 can fail outside the box (e.g., at x = 3)."""
    net = ReLUNet([[[1], [-1]], [[1, -1]]], [[0, 0], [0]])
    inst = relu_mpqp(net, B0=1)
    assert inst.consts.gamma == [3]
    assert check_point(inst, [Fr(1)])["ok"]
    assert not check_point(inst, [Fr(3)])["ok"]


def test_prop1_matches_breakpoint_lipschitz():
    """Proposition 1(c) on mpQP (5) agrees exactly with breakpoint tracing on [0, 1]."""
    R = rng(6)
    for _ in range(6):
        net = random_net(R, 1, [2], 1)
        inst = relu_mpqp(net)
        lo, hi = inst.qp.lipschitz_sq_prop1()
        s = sandwich(net, 1, 0, 1)
        assert lo == hi == s["L2"]
        out_row = inst.qp.n_z - 1
        lo_f, hi_f = inst.qp.lipschitz_sq_prop1(rows=[out_row])
        assert lo_f == hi_f == s["LF2"]


@pytest.mark.skipif(not gurobi_available(), reason="gurobipy not available")
def test_numeric_solver_agrees():
    """Optional floating-point QP cross-check against Gurobi."""
    checked = 0
    for R, net in _nets(5, 40):
        inst = relu_mpqp(net)
        if max(abs(v) for v in inst.qp.f) > 10 ** 6:
            continue
        for _ in range(3):
            x = [Fr(R.randint(0, 64), 64) for _ in range(net.d_in)]
            st, z = solve_mpqp_numeric(inst.qp, x, solver="gurobi")
            ref = [float(v) for h in net.forward(x)[1] for v in h] + [float(v) for v in net(x)]
            tol = 1e-6 * max(1.0, max(map(abs, ref)))
            assert st == "Solved" and max(abs(a - b) for a, b in zip(z, ref)) <= tol
            checked += 1
    assert checked >= 30
