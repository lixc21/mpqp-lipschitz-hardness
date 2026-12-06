"""Theorem 3 (Section V-B): scalar-parameter (n_x = 1) reductions from MAX-2SAT.

Given a MAX-2SAT instance (C, k) with 1 <= k <= m:
  (a) Lip-DEC: build F_{C,k} (Lemma 4), compute Pbar, set kappa = ceil(Pbar) + 1 and
      tau = kappa * 2^(n + 1), and construct M_kappa on X = [0, 1]. Then L >= tau if and only
      if MAX2SAT(C) >= k (otherwise L <= Pbar < kappa < tau).
  (b) Lip-APX_rho with rho = 2^(size^(1 - eps)) for any fixed eps in (0, 1):
      set r = max{2, 2 * ceil(log2(Pbar + 1)), (4 * size_1)^ceil(1 / eps)} and kappa = 2^r,
      where size_1 = size(M_1). Any valid estimate L_hat obeys L_hat > Pbar if and only if
      MAX2SAT(C) >= k.
"""
from fractions import Fraction

from .max2sat import build_max2sat_net
from .nn_mpqp import pbar, relu_mpqp, size_bits
from .rational import ceil_frac, ceil_log2, frac

Fr = Fraction


def decision_instance(n, clauses, k):
    """Construct the scalar-parameter Lip-DEC instance (M_kappa, tau) of Theorem 3(a)."""
    net = build_max2sat_net(n, clauses, k)
    Pb = pbar(net)
    kappa = ceil_frac(Pb) + 1
    tau = Fr(kappa * (1 << (n + 1)))
    inst = relu_mpqp(net.scaled(kappa), lo=[0], hi=[1])
    return dict(net=net, inst=inst, Pbar=Pb, kappa=kappa, tau=tau)


def approx_exponent(size1, Pbar, eps):
    """Compute the exact integer exponent r = log2(kappa) in the proof of Theorem 3(b):
        r = max{2, 2 * ceil(log2(Pbar + 1)), (4 * size1)^ceil(1 / eps)}.
    """
    size1 = int(size1)
    assert size1 >= 1
    Pb = frac(Pbar)
    assert Pb >= 0
    eps_q = frac(eps)
    assert 0 < eps_q < 1, "eps must lie in (0, 1)"
    q_eps = ceil_frac(Fr(1) / eps_q)
    term_p = 2 * ceil_log2(Pb + 1)
    term_s = (4 * size1) ** q_eps
    return max(2, term_p, term_s)


def approx_parameters(n, clauses, k, eps):
    """Return (net, inst_1, size_1, Pbar, r) for Theorem 3(b) without expanding 2^r into M_kappa."""
    net = build_max2sat_net(n, clauses, k)
    inst1 = relu_mpqp(net, lo=[0], hi=[1])
    size1 = size_bits(inst1.qp, include_domain=True)
    Pb = pbar(net)
    r = approx_exponent(size1, Pb, eps)
    return dict(net=net, inst1=inst1, size1=size1, Pbar=Pb, r=r)
