"""Theorem 1 (Section III-B): reduction from MAX-CUT to Lip-DEC via mpQP (3).

Given a simple graph G (n vertices, m >= 1 edges) and integer q >= 2 (proof uses q = 16 m),
set delta = 1/q and M = 1 1^T + delta I_n. The mpQP (3) is
    min_{z in R^n}  1/2 z^T M^(-2) z   s.t.  M^(-1) z >= C^T x,   x in X = [-1, 1]^m,
with solution map z*(x) = M max{0, C^T x}. Each vertex subset s in {0, 1}^n determines a
critical region P_s with gain K_s = M diag(s) C^T = 1 (C s)^T + delta diag(s) C^T, and
    |L - sqrt(n * MAXCUT(G))| <= delta * sqrt(2 m).

Clearing fractions with omega = q n + 1 and M_hat = omega I_n - q 1 1^T (so M^(-1) = (q/omega) M_hat)
yields equivalent integer data Q = M_hat^2, A = -q M_hat, S = -omega C^T (entries <= omega^2).
With q = 16 m and tau = floor(sqrt(32 m^2 n (2 k - 1))) / (8 m), L > tau when MAXCUT(G) >= k
and L < tau when MAXCUT(G) <= k - 1.
"""
from fractions import Fraction
from math import isqrt

from .mpqp import MPQP
from .rational import add, eye, frac, inv, matmul, matvec, ones, scale, sub, transpose

Fr = Fraction


def matrices(graph, q=None):
    """Build exact reduction matrices for `graph` (defaults to q = 16 * m as in Theorem 1)."""
    n, m = graph.n, graph.m
    assert m >= 1, "graph must have at least one edge"
    q = 16 * m if q is None else int(q)
    assert q >= 2
    delta = Fr(1, q)
    omega = q * n + 1
    M = add(ones(n, n), scale(delta, eye(n)))
    Mhat = sub(scale(omega, eye(n)), scale(q, ones(n, n)))
    C = [[Fr(v) for v in row] for row in graph.incidence()]
    return dict(n=n, m=m, q=q, delta=delta, omega=omega, M=M, Mhat=Mhat, C=C)


def instance(graph, q=None, integer=True):
    """Construct the mpQP (3) on X = [-1, 1]^m in standard form (1).

    When `integer=True` (default), clears denominators to obtain the integer data
    Q = M_hat^2, A = -q M_hat, S = -omega C^T used to prove strong NP-hardness.
    """
    d = matrices(graph, q)
    n, m = d["n"], d["m"]
    Ct = transpose(d["C"])
    if integer:
        Q = matmul(d["Mhat"], d["Mhat"])
        A = scale(-d["q"], d["Mhat"])
        S = scale(-d["omega"], Ct)
    else:
        Minv = inv(d["M"])
        Q = matmul(Minv, Minv)
        A = scale(-1, Minv)
        S = scale(-1, Ct)
    qp = MPQP(
        Q=Q,
        H=[[Fr(0)] * n for _ in range(m)],
        f=[Fr(0)] * n,
        A=A,
        b=[Fr(0)] * n,
        S=S,
        lo=[Fr(-1)] * m,
        hi=[Fr(1)] * m,
    )
    return qp, d


def z_star(d, x):
    """Exact solution z*(x) = M max{0, C^T x} of mpQP (3)."""
    y = matvec(transpose(d["C"]), [frac(v) for v in x])
    return matvec(d["M"], [v if v > 0 else Fr(0) for v in y])


def multiplier(d, x, integer=True):
    """Exact KKT multiplier at z*(x) for the rational or integer-scaled version of (3)."""
    y = matvec(transpose(d["C"]), [frac(v) for v in x])
    u = [v if v > 0 else Fr(0) for v in y]
    return [Fr(d["omega"], d["q"] ** 2) * v for v in u] if integer else u


def gain(d, s):
    """Region gain K_s = M diag(s) C^T for s in {0, 1}^n."""
    Ct = transpose(d["C"])
    return matmul(d["M"], [[Fr(s[i]) * v for v in Ct[i]] for i in range(d["n"])])


def threshold(m, n, k):
    """Rational threshold tau = floor(sqrt(32 m^2 n (2 k - 1))) / (8 m) from Theorem 1."""
    assert 1 <= k <= m
    return Fr(isqrt(32 * m * m * n * (2 * k - 1)), 8 * m)
