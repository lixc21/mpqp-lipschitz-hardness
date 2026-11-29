"""Theorem 2 (transfer with output scaling kappa and the exact bound Pbar, sandwich (8)) and the
threshold argument of Corollary 4(a), here applied to the MAX-CUT networks H_{G,k} of lipqp.maxcut
(the paper applies it to the MAX-2SAT networks H_{C,k} of Lemma 4; see tests/test_max2sat.py and
experiments/exp_reduction_check.py)."""
from fractions import Fraction as Fr

import pytest

from conftest import random_net, rng
from lipqp.maxcut import complete_graph, cycle_graph, Graph, build_FG, build_HGk
from lipqp.network import ReLUNet
from lipqp.nn_mpqp import relu_mpqp, certify_interval, sandwich, pbar, size_bits
from lipqp.rational import ceil_frac


def check_transfer(net, kappa, lo=Fr(0), hi=Fr(1)):
    s = sandwich(net, kappa, lo, hi)
    P, k2 = s["Pbar"], Fr(kappa) ** 2
    assert s["LPi2"] == k2 * s["LF2"]                                   # L_Pi = kappa Lip(F)
    assert s["LPi2"] <= s["L2"] <= P * P + k2 * s["LF2"]                # the sandwich
    assert s["Lh2"] <= P * P                                            # Lip(h_{1:D}) <= Pbar
    return s


def test_random_networks():
    R = rng(21)
    for _ in range(40):
        net = random_net(R, 1, [R.randint(1, 4) for _ in range(R.randint(1, 4))], R.choice([1, 2]))
        g1 = relu_mpqp(net, 1, lo=[0], hi=[1]).consts.gamma
        size1 = size_bits(relu_mpqp(net, 1, lo=[0], hi=[1]).qp)
        nnzW = net.nnz(net.D + 1)
        nnzb = sum(1 for v in net.b[-1] if v)
        Cc = 2 * net.N + 2 * nnzW + 2 * nnzb
        for kappa in (1, 3, 2 ** 10):
            check_transfer(net, kappa)
            inst = relu_mpqp(net.scaled(kappa), 1, lo=[0], hi=[1])
            gk = inst.consts.gamma
            assert all(a <= b <= kappa ** 2 * a for a, b in zip(g1, gk))     # gamma_l(1) <= gamma_l(kappa) <= kappa^2 gamma_l(1)
            assert size_bits(inst.qp) <= size1 + Cc * kappa.bit_length()    # size(M_kappa) <= size(M_1) + C bitlen(kappa)
            assert pbar(net.scaled(kappa)) == pbar(net)                     # Pbar independent of kappa


def test_kappa_squared_attained():
    """The factor kappa^2 in gamma_l(1) <= gamma_l(kappa) <= kappa^2 gamma_l(1) (proof of Theorem 2) is
    needed: d = D = 1, W_1 = (1; -1), W_2 = (1, -1), F(x) = x gives gamma_1(kappa) = 1 + 2 kappa^2."""
    net = ReLUNet([[[Fr(1)], [Fr(-1)]], [[Fr(1), Fr(-1)]]], [[Fr(0), Fr(0)], [Fr(0)]])
    for kappa in (1, 2, 5, 17):
        assert relu_mpqp(net.scaled(kappa), 1).consts.gamma == [1 + 2 * kappa ** 2]


@pytest.mark.parametrize("G", [complete_graph(3), cycle_graph(4), Graph(4, [(1, 2), (2, 3), (3, 1), (3, 4), (3, 4)])],
                         ids=lambda G: G.name or "multi")
def test_FG(G):
    F = build_FG(G)
    for kappa in (1, ceil_frac(pbar(F)) + 1):
        inst = relu_mpqp(F.scaled(kappa), 1, lo=[0], hi=[1])
        ok, info = certify_interval(inst)
        assert ok, info
        s = check_transfer(F, kappa)
        assert s["LF2"] == (2 ** (G.n + 1) * G.maxcut()) ** 2


@pytest.mark.parametrize("G,k", [(complete_graph(3), 2), (complete_graph(3), 3),
                                 (cycle_graph(4), 4), (Graph(4, [(1, 2), (2, 3), (3, 1), (1, 4)]), 3),
                                 (Graph(4, [(1, 2), (2, 3), (3, 1), (1, 4)]), 4)],
                         ids=["K3-k2", "K3-k3", "C4-k4", "paw-k3", "paw-k4"])
def test_corollary4a_lipdec(G, k):
    """Cor. 4(a) argument: kappa = ceil(Pbar) + 1, tau = kappa 2^{n+1}:  L >= tau iff MAXCUT >= k
    (n_x = 1, X = [0,1]); on NO instances L <= Pbar < tau and L_Pi = 0."""
    H = build_HGk(G, k)
    P = pbar(H)
    kappa = ceil_frac(P) + 1
    tau = kappa * 2 ** (G.n + 1)
    inst = relu_mpqp(H.scaled(kappa), 1, lo=[0], hi=[1])
    ok, info = certify_interval(inst)
    assert ok, info
    s = check_transfer(H, kappa)
    yes = G.maxcut() >= k
    assert (s["L2"] >= tau ** 2) == yes
    if not yes:
        assert s["LPi2"] == 0 and s["L2"] <= P * P < tau ** 2
