"""Section III-B: the linear MPC problem (5) (eq:mpc), built from the mpQP (3) of Theorem 1.

State xi = (x, w) in R^m x R^n, input u in R^n, horizon N_h >= 1:
    A = [[0, 0], [omega^2 C^T, 0]],  B = [[0], [I_n]],  Q = I_{m+n},  R = q Mhat^2 - I_n,
    P = diag(I_m + omega^2 (omega^2 - delta) C C^T, I_n),  U = {u : Mhat u >= 0},
    min_{u_k in U} sum_{k<N_h} 1/2 (xi_k^T Q xi_k + u_k^T R u_k) + 1/2 xi_N^T P xi_N.
Claims: A^2 = AB = 0; R > 0; P solves the DARE (gain K = delta [C^T 0], (A - BK)^2 = 0);
u_0* = z*(-x_0) = M max(0, -C^T x_0) and u_k* = 0 (k >= 1), for every N_h, condensed or sparse
(the first-input formula of Sec. III-B), so the Lipschitz constant of u_0* on [-1,1]^{m+n} is
the L of (3).

Terminal weight: problem (5) in the paper has the terminal cost 1/2 ||xi_N||^2, whereas this
module uses the DARE solution P above.  Both give the same condensed problem for every N_h >= 1:
x_N = 0 (the x-rows of A and B vanish), and the w-block of P is I_n, so xi_N^T P xi_N = ||xi_N||^2
on every trajectory.
"""
from fractions import Fraction

from .mpqp import MPQP, solve_qp
from .rational import (eye, zeros, block, blockdiag, matmul, matvec, transpose, add, sub, scale, inv,
                       frac)
from .thm1 import matrices

Fr = Fraction


def data(graph, q):
    d = matrices(graph, q)
    n, m, om, delta = d["n"], d["m"], d["omega"], d["delta"]
    C, Mhat = d["C"], d["Mhat"]
    Ct = transpose(C)
    A = block([[zeros(m, m), zeros(m, n)], [scale(om * om, Ct), zeros(n, n)]])
    B = block([[zeros(m, n)], [eye(n)]])
    Q = eye(m + n)
    R = sub(scale(d["q"], matmul(Mhat, Mhat)), eye(n))
    P = blockdiag([add(eye(m), scale(om * om * (om * om - delta), matmul(C, Ct))), eye(n)])
    d.update(A=A, B=B, Qs=Q, R=R, P=P, Uin=Mhat)
    return d


def dare_residual(d):
    """A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q - P   (exact) and the gain K."""
    A, B, Q, R, P = d["A"], d["B"], d["Qs"], d["R"], d["P"]
    At, Bt = transpose(A), transpose(B)
    W = add(R, matmul(Bt, matmul(P, B)))
    K = matmul(inv(W), matmul(Bt, matmul(P, A)))
    res = add(sub(matmul(At, matmul(P, A)), matmul(At, matmul(P, matmul(B, K)))), sub(Q, P))
    return res, K


def u0_formula(d, x0):
    """M max(0, -C^T x0)"""
    y = matvec(transpose(d["C"]), [frac(v) for v in x0])
    return matvec(d["M"], [-v if v < 0 else Fr(0) for v in y])


def _matpow(A, k):
    out = eye(len(A))
    for _ in range(k):
        out = matmul(out, A)
    return out


def condensed(d, N):
    """Condensed MPC as an mpQP of form (1) in U = (u_0..u_{N-1}) with parameter xi_0 in [-1,1]^{m+n}:
    Hessian = Gamma^T Qbar Gamma + diag(R), H = Phi^T Qbar Gamma, f = 0, A = diag(-Mhat), b = 0, S = 0
    (the constant 1/2 xi_0^T (Q + Phi^T Qbar Phi) xi_0 is dropped)."""
    A, B, Q, R, P = d["A"], d["B"], d["Qs"], d["R"], d["P"]
    nxi, nu = len(A), len(B[0])
    pw = [_matpow(A, k) for k in range(N + 1)]
    Hs = blockdiag([R] * N)
    Hlin = zeros(nxi, nu * N)
    for k in range(1, N + 1):
        Wk = P if k == N else Q
        Gk = block([[matmul(pw[k - 1 - j], B) if j < k else zeros(nxi, nu) for j in range(N)]])
        GtW = matmul(transpose(Gk), Wk)
        Hs = add(Hs, matmul(GtW, Gk))
        Hlin = add(Hlin, matmul(transpose(pw[k]), matmul(Wk, Gk)))
    Ain = blockdiag([scale(-1, d["Uin"])] * N)
    return MPQP(Q=Hs, H=Hlin, f=[Fr(0)] * (nu * N), A=Ain, b=[Fr(0)] * (nu * N),
                S=zeros(nu * N, nxi), lo=[Fr(-1)] * nxi, hi=[Fr(1)] * nxi)


def certify_condensed(d, cqp, xi0):
    """Exact KKT certificate of U* = (M max(0, -C^T x0), 0, ..., 0) for the condensed problem.
    As A = diag(-Mhat) is invertible, the multiplier is determined by stationarity."""
    n, m = d["n"], d["m"]
    N = cqp.n_z // n
    xi0 = [frac(v) for v in xi0]
    U = u0_formula(d, xi0[:m]) + [Fr(0)] * (n * (N - 1))
    g = cqp.gradient(xi0, U)                        # Q U + H^T xi0
    Minv = inv(d["Mhat"])
    lam = []
    for k in range(N):
        lam += matvec(Minv, g[k * n:(k + 1) * n])     # -Mhat lam_k + g_k = 0
    return cqp.check_kkt(xi0, U, lam), U


def sparse_qp_numeric(d, N, xi0, solver="clarabel"):
    """Numerical solve of the sparse form (variables u_0..u_{N-1}, xi_1..xi_N)."""
    import numpy as np
    A = np.array(d["A"], dtype=float); B = np.array(d["B"], dtype=float)
    Q = np.array(d["Qs"], dtype=float); R = np.array(d["R"], dtype=float)
    P = np.array(d["P"], dtype=float); Mh = np.array(d["Uin"], dtype=float)
    nxi, nu = B.shape
    nv = nu * N + nxi * N
    Hm = np.zeros((nv, nv))
    for k in range(N):
        Hm[k * nu:(k + 1) * nu, k * nu:(k + 1) * nu] = R
    for k in range(1, N + 1):
        s = nu * N + (k - 1) * nxi
        Hm[s:s + nxi, s:s + nxi] = P if k == N else Q
    Aeq = np.zeros((nxi * N, nv)); beq = np.zeros(nxi * N)
    xi0 = np.array([float(v) for v in xi0])
    for k in range(N):                      # xi_{k+1} - A xi_k - B u_k = 0
        r = k * nxi
        Aeq[r:r + nxi, nu * N + k * nxi: nu * N + (k + 1) * nxi] = np.eye(nxi)
        Aeq[r:r + nxi, k * nu:(k + 1) * nu] = -B
        if k == 0:
            beq[r:r + nxi] = A @ xi0
        else:
            Aeq[r:r + nxi, nu * N + (k - 1) * nxi: nu * N + k * nxi] = -A
    Ain = np.zeros((nu * N, nv))
    for k in range(N):
        Ain[k * nu:(k + 1) * nu, k * nu:(k + 1) * nu] = -Mh
    st, z = solve_qp(Hm, np.zeros(nv), A_in=Ain, b_in=np.zeros(nu * N), A_eq=Aeq, b_eq=beq, solver=solver)
    return st, (None if z is None else z[:nu * N].reshape(N, nu))


def condensed_qp_numeric(cqp, xi0, solver="clarabel"):
    """Numerical solve of the condensed form; returns (status, U as a flat numpy array)."""
    from .mpqp import solve_mpqp_numeric
    return solve_mpqp_numeric(cqp, xi0, solver)
