"""Exact breakpoint enumeration and Lipschitz constants of scalar-input networks."""
from fractions import Fraction as Fr

from conftest import random_net, rng
from lipqp.network import ReLUNet
from lipqp.pwl import trace, lip_scalar, lipschitz


def tent_net(k):
    """T_k = g^k with g(t) = ReLU(2t) - 2 ReLU(2t-1)"""
    W, b = [[[Fr(2)], [Fr(2)]]], [[Fr(0), Fr(-1)]]
    for _ in range(k - 1):
        W.append([[Fr(2), Fr(-4)], [Fr(2), Fr(-4)]])
        b.append([Fr(0), Fr(-1)])
    W.append([[Fr(1), Fr(-2)]])
    b.append([Fr(0)])
    return ReLUNet(W, b)


def test_tent_map():
    for k in range(1, 9):
        net = tent_net(k)
        tr = trace(net, 0, 1)
        assert tr.pts == [Fr(i, 2 ** k) for i in range(2 ** k + 1)]
        assert lip_scalar(tr.pts, tr.out) == 2 ** k
        assert lipschitz(net, -1, 2) == 2 ** k


def test_abs_value():
    net = ReLUNet([[[Fr(1)], [Fr(-1)]], [[Fr(1), Fr(1)]]], [[Fr(0), Fr(0)], [Fr(0)]])
    assert lipschitz(net, -1, 1) == 1
    assert lipschitz(net, Fr(1, 3), 1) == 1


def test_random_networks_affine_on_cells():
    """Values at the trace points are the exact forward values, and the network is affine on
    every cell (checked at random interior rationals); every finite difference slope is <= Lip."""
    R = rng(7)
    for _ in range(40):
        net = random_net(R, 1, [R.randint(1, 4) for _ in range(R.randint(1, 4))], R.choice([1, 2]))
        tr = trace(net, -1, 1)
        for x, v in zip(tr.pts, tr.out):
            assert net([x]) == v
        for i in range(len(tr.pts) - 1):
            p0, p1 = tr.pts[i], tr.pts[i + 1]
            t = Fr(R.randint(1, 99), 100)
            x = p0 + t * (p1 - p0)
            assert net([x]) == [a + t * (b - a) for a, b in zip(tr.out[i], tr.out[i + 1])]
            for l in range(net.D):
                assert net.forward([x])[1][l] == [a + t * (b - a) for a, b in
                                                   zip(tr.hidden[l][i], tr.hidden[l][i + 1])]
        L = lipschitz(net, -1, 1)
        for _ in range(20):
            x, y = Fr(R.randint(-100, 100), 100), Fr(R.randint(-100, 100), 100)
            if x != y:
                fx, fy = net([x]), net([y])
                d2 = sum(((a - b) ** 2 for a, b in zip(fx, fy)), Fr(0)) / (x - y) ** 2
                assert d2 <= (L * L if net.p == 1 else L)
