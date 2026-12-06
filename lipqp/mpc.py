"""Remark 1 (Section III-B): embedding mpQP (3) into standard linear MPC problem (4).

With C from Section III-B and q, omega, M_hat from the proof of Theorem 1, consider:
  - state xi_t = (x_t, w_t) in R^m x R^n, input u_t in R^n,
  - dynamics x_{t+1} = 0, w_{t+1} = omega^2 C^T x_t + u_t,
  - horizon N_h >= 1 and linear MPC problem (4):
        min_{M_hat u_t >= 0}  sum_{t=0}^{N_h - 1} 1/2 (||xi_t||_2^2 + u_t^T (q M_hat^2 - I_n) u_t)
                              + 1/2 ||xi_{N_h}||_2^2.

Its first optimal input satisfies u_0*(xi_0) = z*(-x_0) = M max{0, -C^T x_0} (and subsequent
inputs vanish), so the Lipschitz constant of u_0* on [-1, 1]^(m+n) equals that of (3).
"""
from fractions import Fraction

from .mpqp import MPQP, solve_mpqp_numeric, solve_qp
from .rational import (
    add,
    block,
    blockdiag,
    eye,
    frac,
    inv,
    matmul,
    matvec,
    scale,
    sub,
    transpose,
    zeros,
)
from .thm1 import matrices

Fr = Fraction


def data(graph, q=None):
    """System matrices (A, B), stage/terminal weights (Q = P = I_{m+n}, R = q M_hat^2 - I_n),
    and input constraint matrix M_hat for the linear MPC problem (4)."""
    d = matrices(graph, q)
    n, m, om = d["n"], d["m"], d["omega"]
    Ct = transpose(d["C"])
    A = block([[zeros(m, m), zeros(m, n)], [scale(om * om, Ct), zeros(n, n)]])
    B = block([[zeros(m, n)], [eye(n)]])
    Q = eye(m + n)
    R = sub(scale(d["q"], matmul(d["Mhat"], d["Mhat"])), eye(n))
    P = eye(m + n)
    d.update(A=A, B=B, Qs=Q, R=R, P=P, Uin=d["Mhat"])
    return d


def u0_formula(d, x0):
    """Exact first optimal input u_0*(xi_0) = z*(-x_0) = M max{0, -C^T x_0}."""
    y = matvec(transpose(d["C"]), [frac(v) for v in x0])
    return matvec(d["M"], [-v if v < 0 else Fr(0) for v in y])


def _matpow(A, k):
    out = eye(len(A))
    for _ in range(k):
        out = matmul(out, A)
    return out


def condensed(d, horizon):
    """Eliminate states xi_1, ..., xi_{N_h} to obtain problem (4) in standard mpQP form (1)
    over U = (u_0, ..., u_{N_h - 1}) with initial state xi_0 in [-1, 1]^(m+n)."""
    assert horizon >= 1
    A, B, Q, R, P = d["A"], d["B"], d["Qs"], d["R"], d["P"]
    nxi, nu = len(A), len(B[0])
    pw = [_matpow(A, k) for k in range(horizon + 1)]
    Hs = blockdiag([R] * horizon)
    Hlin = zeros(nxi, nu * horizon)
    for k in range(1, horizon + 1):
        Wk = P if k == horizon else Q
        Gk = block(
            [[matmul(pw[k - 1 - j], B) if j < k else zeros(nxi, nu) for j in range(horizon)]]
        )
        GtW = matmul(transpose(Gk), Wk)
        Hs = add(Hs, matmul(GtW, Gk))
        Hlin = add(Hlin, matmul(transpose(pw[k]), matmul(Wk, Gk)))
    Ain = blockdiag([scale(-1, d["Uin"])] * horizon)
    return MPQP(
        Q=Hs,
        H=Hlin,
        f=[Fr(0)] * (nu * horizon),
        A=Ain,
        b=[Fr(0)] * (nu * horizon),
        S=zeros(nu * horizon, nxi),
        lo=[Fr(-1)] * nxi,
        hi=[Fr(1)] * nxi,
    )


def certify_condensed(d, cqp, xi0):
    """Exact KKT verification of U* = (z*(-x_0), 0, ..., 0) for the condensed MPC problem (4)."""
    n, m = d["n"], d["m"]
    horizon = cqp.n_z // n
    xi0 = [frac(v) for v in xi0]
    U = u0_formula(d, xi0[:m]) + [Fr(0)] * (n * (horizon - 1))
    g = cqp.gradient(xi0, U)
    Minv = inv(d["Mhat"])
    lam = []
    for k in range(horizon):
        lam += matvec(Minv, g[k * n:(k + 1) * n])
    return cqp.check_kkt(xi0, U, lam), U


def sparse_qp_numeric(d, horizon, xi0, solver="clarabel"):
    """Floating-point solve of the uncondensed MPC problem (4) in variables (u, xi_1..xi_{N_h})."""
    import numpy as np

    A = np.array(d["A"], dtype=float)
    B = np.array(d["B"], dtype=float)
    Q = np.array(d["Qs"], dtype=float)
    R = np.array(d["R"], dtype=float)
    P = np.array(d["P"], dtype=float)
    Mh = np.array(d["Uin"], dtype=float)
    nxi, nu = B.shape
    nv = (nu + nxi) * horizon
    Hm = np.zeros((nv, nv))
    for k in range(horizon):
        Hm[k * nu:(k + 1) * nu, k * nu:(k + 1) * nu] = R
    for k in range(1, horizon + 1):
        s = nu * horizon + (k - 1) * nxi
        Hm[s:s + nxi, s:s + nxi] = P if k == horizon else Q
    Aeq = np.zeros((nxi * horizon, nv))
    beq = np.zeros(nxi * horizon)
    xi0 = np.array([float(v) for v in xi0])
    for k in range(horizon):
        r = k * nxi
        Aeq[r:r + nxi, nu * horizon + k * nxi:nu * horizon + (k + 1) * nxi] = np.eye(nxi)
        Aeq[r:r + nxi, k * nu:(k + 1) * nu] = -B
        if k == 0:
            beq[r:r + nxi] = A @ xi0
        else:
            Aeq[r:r + nxi, nu * horizon + (k - 1) * nxi:nu * horizon + k * nxi] = -A
    Ain = np.zeros((nu * horizon, nv))
    for k in range(horizon):
        Ain[k * nu:(k + 1) * nu, k * nu:(k + 1) * nu] = -Mh
    st, z = solve_qp(
        Hm, np.zeros(nv), A_in=Ain, b_in=np.zeros(nu * horizon), A_eq=Aeq, b_eq=beq, solver=solver
    )
    return st, (None if z is None else z[:nu * horizon].reshape(horizon, nu))


def condensed_qp_numeric(cqp, xi0, solver="clarabel"):
    """Floating-point solve of the condensed MPC problem (4)."""
    return solve_mpqp_numeric(cqp, xi0, solver)
