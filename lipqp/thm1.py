"""Theorem 1 (Sec. III-A): the mpQP (3) (eq:thm1qp) and the parameter choices of its proof.

Given G (Definition 1) and q in N:  delta = 1/q,  M = 1 1^T + delta I,
    min_z 1/2 z^T M^{-2} z   s.t.  M^{-1} z >= C^T x,   x in [-1,1]^m,
i.e. form (1) with Q = M^{-2}, A = -M^{-1}, S = -C^T, H = 0, f = 0, b = 0 (n_x = m, n_z = n_c = n),
and z*(x) = M max(0, C^T x).  With omega = q n + 1 and Mhat = omega I - q 1 1^T one has
M^{-1} = (q/omega) Mhat; scaling the objective by omega^2/q^2 and the constraints by omega gives the
integer data Q = Mhat^2, A = -q Mhat, S = -omega C^T (entries of absolute value <= omega^2).
For s in {0,1}^n the critical region P_s of {i : s_i = 1} has gain K_s = M diag(s) C^T, and
|L - sqrt(n MAXCUT(G))| <= delta sqrt(2m) <= zeta (bound (4), eq:Lmu).

Parameter choices in the proof:
  approximation:  r in (rho, sqrt(17/16)),  q = 2m ceil(r(1+rho)/(r-rho)),  zeta = 2 m delta,
                  muhat = max(Lhat - zeta, 0)^2 / n;
  Lip-DEC:        q = 16 m,  tau = floor(sqrt(32 m^2 n (2k-1))) / (8m).
"""
from fractions import Fraction
from math import isqrt

from .mpqp import MPQP
from .rational import eye, ones, scale, sub, add, matmul, matvec, transpose, inv, ceil_frac, frac

Fr = Fraction


def matrices(graph, q):
    n = graph.n
    q = int(q)
    delta = Fr(1, q)
    omega = q * n + 1
    M = add(ones(n, n), scale(delta, eye(n)))
    Mhat = sub(scale(omega, eye(n)), scale(q, ones(n, n)))
    C = [[Fr(v) for v in row] for row in graph.incidence()]
    return dict(n=n, m=graph.m, q=q, delta=delta, omega=omega, M=M, Mhat=Mhat, C=C)


def instance(graph, q, integer=True):
    """Form-(1) data of the mpQP (3) on X = [-1,1]^m (integer=True: the scaled integer data)."""
    d = matrices(graph, q)
    n, m = d["n"], d["m"]
    Ct = transpose(d["C"])                               # n x m
    if integer:
        Q = matmul(d["Mhat"], d["Mhat"])
        A = scale(-d["q"], d["Mhat"])
        S = scale(-d["omega"], Ct)
    else:
        Minv = inv(d["M"])
        Q = matmul(Minv, Minv)
        A = scale(-1, Minv)
        S = scale(-1, Ct)
    qp = MPQP(Q=Q, H=[[Fr(0)] * n for _ in range(m)], f=[Fr(0)] * n, A=A, b=[Fr(0)] * n, S=S,
              lo=[Fr(-1)] * m, hi=[Fr(1)] * m)
    return qp, d


def z_star(d, x):
    """z*(x) = M max(0, C^T x)"""
    y = matvec(transpose(d["C"]), [frac(v) for v in x])
    return matvec(d["M"], [v if v > 0 else Fr(0) for v in y])


def multiplier(d, x, integer=True):
    """KKT multiplier at z*(x): lambda = u = max(0, C^T x) for the rational data,
    lambda' = Mhat z / q = (omega/q^2) u for the integer data."""
    y = matvec(transpose(d["C"]), [frac(v) for v in x])
    u = [v if v > 0 else Fr(0) for v in y]
    return [Fr(d["omega"], d["q"] ** 2) * v for v in u] if integer else u


def gain(d, s):
    """K_s = M diag(s) C^T"""
    Ct = transpose(d["C"])
    return matmul(d["M"], [[Fr(s[i]) * v for v in Ct[i]] for i in range(d["n"])])


def q_approx(m, rho, r):
    rho, r = frac(rho), frac(r)
    assert 1 < rho < r and r * r < Fr(17, 16)
    return 2 * m * ceil_frac(r * (1 + rho) / (r - rho))


def zeta(m, q):
    return Fr(2 * m, q)


def tau_dec(m, n, k):
    """tau = floor(sqrt(32 m^2 n (2k-1))) / (8m)"""
    return Fr(isqrt(32 * m * m * n * (2 * k - 1)), 8 * m)


def mu_hat(Lhat, zeta_, n):
    v = max(frac(Lhat) - zeta_, Fr(0))
    return v * v / n
