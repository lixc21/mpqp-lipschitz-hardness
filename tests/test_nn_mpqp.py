"""Lemma 2 (mpQP representation (7) of ReLU networks, inequality-only form; lipqp.nn_mpqp)."""
from fractions import Fraction as Fr
from math import gcd

import pytest

from conftest import random_net, rng
from lipqp.mpqp import solve_mpqp_numeric, gurobi_available
from lipqp.network import ReLUNet
from lipqp.nn_mpqp import relu_mpqp, check_point, certify_interval, theta, sandwich
from lipqp.pwl import trace


def nets(seed, count, ds=(1, 2, 3)):
    R = rng(seed)
    for _ in range(count):
        d = R.choice(ds)
        yield R, random_net(R, d, [R.randint(1, 4) for _ in range(R.randint(1, 4))], R.choice([1, 2]))


def test_data_structure():
    """Q = I, H = 0, f = (gamma_l 1; 0), n_z = N+p, n_c = 2N+2p; the parameter enters only through
    -z_1 <= -b_1 - W_1 x (S block -W_1, b block -b_1); gamma_l integers; bounds of Lemma 2."""
    for R, net in nets(1, 60):
        B0 = Fr(R.randint(2, 6), R.choice([1, 2]))
        inst = relu_mpqp(net, B0)
        qp, c, off = inst.qp, inst.consts, inst.offsets
        D, N, p, d = net.D, net.N, net.p, net.d_in
        assert qp.n_z == N + p and qp.n_c == 2 * N + 2 * p and qp.n_x == d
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
        assert all(isinstance(g, int) and g >= 1 for g in c.gamma)
        th = theta(net, B0)
        for l, g in enumerate(c.gamma, start=1):
            assert g <= (4 * th) ** (2 * D + 2)                        # Lemma 2
            assert g <= (4 * th) ** (2 * D + 3 - l)                    # sharper, from the proof
            assert g - 1 < 1 + max(c.c[l - 1]) <= g                   # gamma_l = ceil(1 + ||c_l||_inf)
        for l in range(D + 1):                                          # ||U_l|| <= (2 theta)^{l+1}
            assert max(c.U[l]) <= (2 * th) ** (l + 1)
        for l in range(1, D + 2):                                       # ||betabar_l|| <= (4 theta)^{2D+3-l}
            assert max(c.betabar[l - 1]) <= (4 * th) ** (2 * D + 3 - l)
        # denominators divide Delta^2, Delta = den(B0) prod_i lcm(denominators of (W_i, b_i))
        Delta = B0.denominator
        for Wl, bl in zip(net.W, net.b):
            lcm = 1
            for v in [w for row in Wl for w in row] + bl:
                lcm = lcm * v.denominator // gcd(lcm, v.denominator)
            Delta *= lcm
        for vec in c.U + c.betabar + c.c:
            assert all((Delta ** 2) % v.denominator == 0 for v in vec)


def test_kkt_certificate_random_points():
    """Exact KKT certificate of the proof (multipliers alpha, beta, mu^+-) at random rational points
    of the box ||x||_inf <= B0, at points with ties (a pre-activation exactly 0), and at the corners."""
    total = ties = 0
    for R, net in nets(2, 50):
        B0 = Fr(R.randint(1, 4))
        inst = relu_mpqp(net, B0)
        d = net.d_in
        pts = [[Fr(R.randint(-64, 64), 64) * B0 for _ in range(d)] for _ in range(8)]
        pts += [[B0 * R.choice((-1, 1)) for _ in range(d)] for _ in range(2)]
        if d == 1:                                                     # breakpoints = ties
            pts += [[t] for t in trace(net, -B0, B0).pts]
        else:                                                          # make a first-layer pre-activation 0
            for _ in range(10):
                x = [Fr(R.randint(-64, 64), 64) * B0 for _ in range(d)]
                j = R.randrange(net.widths[0])
                row, bias = net.W[0][j], net.b[0][j]
                k = max(range(d), key=lambda i: abs(row[i]))
                if row[k]:
                    x[k] = -(sum(row[i] * x[i] for i in range(d) if i != k) + bias) / row[k]
                    if abs(x[k]) <= B0:
                        pts.append(x)
        for x in pts:
            res = check_point(inst, x)
            assert res["ok"], (res, x)
            z = [v for h in net.forward(x)[1] for v in h] + net(x)
            assert inst.qp.check_kkt(x, z, [0] * inst.qp.n_c)["primal"]   # z feasible
            total += 1
            ties += res["ties"] > 0
    assert ties > 50 and total > 500


def test_feasible_everywhere():
    """The candidate (h_1..h_D, F)(x) is feasible for every x, also outside the box."""
    for R, net in nets(3, 20):
        inst = relu_mpqp(net, 1)
        for _ in range(5):
            x = [Fr(R.randint(-10 ** 4, 10 ** 4), 7) for _ in range(net.d_in)]
            z = [v for h in net.forward(x)[1] for v in h] + net(x)
            assert all(s >= 0 for s in inst.qp.slack(x, z))


def test_certify_whole_interval():
    """d = 1: z*(x) = (h(x), F(x)) for EVERY x in [-B0, B0] (cellwise exact certificate)."""
    for R, net in nets(4, 40, ds=(1,)):
        B0 = Fr(R.randint(1, 3))
        ok, info = certify_interval(relu_mpqp(net, B0))
        assert ok, info


def test_box_matters():
    """Outside the box the representation may fail: F(x) = x with W_1 = (1; -1), W_2 = (1, -1), B0 = 1
    has gamma_1 = 3, and at x = 3 the multiplier of the inactive neuron would be 3 - 9 < 0."""
    net = ReLUNet([[[Fr(1)], [Fr(-1)]], [[Fr(1), Fr(-1)]]], [[Fr(0), Fr(0)], [Fr(0)]])
    inst = relu_mpqp(net, 1)
    assert inst.consts.gamma == [3]
    assert check_point(inst, [Fr(1)])["ok"] and not check_point(inst, [Fr(3)])["ok"]


@pytest.mark.skipif(not gurobi_available(), reason="gurobipy not available")
def test_numeric_solver_agrees():
    """Independent floating-point check: Gurobi's solution of (7) equals (h, F) (abs. tol 1e-6)
    on instances with moderate data (|entries| <= 1e6)."""
    checked = 0
    for R, net in nets(5, 40):
        inst = relu_mpqp(net, 1)
        if max(abs(v) for v in inst.qp.f) > 10 ** 6:
            continue
        for _ in range(3):
            x = [Fr(R.randint(-64, 64), 64) for _ in range(net.d_in)]
            st, z = solve_mpqp_numeric(inst.qp, x, solver="gurobi")
            ref = [float(v) for h in net.forward(x)[1] for v in h] + [float(v) for v in net(x)]
            assert st == "Solved" and max(abs(a - b) for a, b in zip(z, ref)) <= 1e-6 * max(1, max(map(abs, ref)))
            checked += 1
    assert checked >= 30


def test_prop1_cross_check():
    """Proposition 1 applied to the mpQP data of Lemma 2 (independent of the network) gives the same
    exact Lipschitz constant as the network-based breakpoint computation (n_x = 1: ||K||_2^2 = sum K^2)."""
    R = rng(6)
    for _ in range(6):
        net = random_net(R, 1, [2], 1)
        inst = relu_mpqp(net, 1)
        lo, hi = inst.qp.lipschitz_sq_prop1()
        assert lo == hi == sandwich(net, 1, -1, 1)["L2"]
        out = inst.qp.n_z - 1
        lo, hi = inst.qp.lipschitz_sq_prop1(select=[out])
        assert lo == hi == sandwich(net, 1, -1, 1)["LF2"]
