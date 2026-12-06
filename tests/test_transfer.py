"""Lemma 2 (Section IV-B): output scaling bounds (7) and (8)."""
from fractions import Fraction as Fr

from conftest import random_net, rng
from lipqp.network import ReLUNet
from lipqp.nn_mpqp import pbar, relu_mpqp, sandwich, size_bits


def test_sandwich_and_size_growth():
    """Check (7), (8) (with domain X included in size), and penalty scaling gamma_l(kappa) <= kappa^2 gamma_l(1)."""
    R = rng(21)
    for _ in range(40):
        widths = [R.randint(1, 4) for _ in range(R.randint(1, 4))]
        net = random_net(R, 1, widths, R.choice([1, 2]))
        inst1 = relu_mpqp(net)
        g1 = inst1.consts.gamma
        size1 = size_bits(inst1.qp, include_domain=True)
        Pb = pbar(net)
        for kappa in (1, 2, 3, 7, 1 << 10, (1 << 20) - 1):
            s = sandwich(net, kappa, 0, 1)
            assert s["scaled_LF2"] <= s["L2"] <= Pb * Pb + s["scaled_LF2"]
            assert s["Lh2"] <= Pb * Pb
            scaled = net.scaled(kappa)
            assert pbar(scaled) == Pb
            inst_k = relu_mpqp(scaled)
            gk = inst_k.consts.gamma
            assert all(a <= b <= (kappa ** 2) * a for a, b in zip(g1, gk))
            # Eq. (8): size(M_kappa) <= size(M_1) * (1 + ceil(log2(kappa + 1)))
            assert size_bits(inst_k.qp, include_domain=True) <= size1 * (1 + kappa.bit_length())


def test_kappa_squared_scaling_is_tight():
    """On F(x) = x with W_1 = [1; -1], W_2 = [1, -1], gamma_1(kappa) = 1 + 2 kappa^2."""
    net = ReLUNet([[[1], [-1]], [[1, -1]]], [[0, 0], [0]])
    for kappa in (1, 2, 5, 17):
        assert relu_mpqp(net.scaled(kappa)).consts.gamma == [1 + 2 * kappa ** 2]


def test_zero_network_boundary():
    """Minimal all-zero network satisfies (7) and (8) identically."""
    net = ReLUNet([[[0]], [[0]]], [[0], [0]])
    inst1 = relu_mpqp(net)
    assert pbar(net) == 0
    for kappa in (1, 5, 1 << 15):
        s = sandwich(net, kappa, 0, 1)
        assert s["L2"] == 0 and s["scaled_LF2"] == 0
        inst_k = relu_mpqp(net.scaled(kappa))
        assert size_bits(inst_k.qp) == size_bits(inst1.qp)
