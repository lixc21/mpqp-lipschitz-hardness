"""Multi-parametric QPs (1), critical regions, Proposition 1, Example 1, Lemma 1, and Proposition 2.

Standard form (1) on a rational box domain X = [lo, hi] (Section II-A):
    min_{z in R^{n_z}}  1/2 z^T Q z + x^T H z + f^T z   s.t.  A z <= b + S x,   x in X.

For an index set I whose rows A_I are linearly independent, the KKT system
    Q z + A_I^T lam_I = -H^T x - f,    A_I z = b_I + S_I x
has the unique affine solution z_I(x) = K_I x + c_I, lam_I(x) = LK_I x + Lc_I.
The critical region of I is
    P_I = { x in X : A z_I(x) <= b + S x,  lam_I(x) >= 0 }.

By Proposition 1(c), the Euclidean Lipschitz constant L of the solution map z* is the largest
spectral norm ||K_I||_2 over all linearly independent index sets I with int(P_I) nonempty.
Full-dimensionality is certified exactly: either a rational interior point x with G x < h, or a
Motzkin certificate y >= 0, y != 0, G^T y = 0, h^T y <= 0 proving that {x : G x < h} is empty.
A floating-point LP solver (HiGHS) is used only to propose candidate certificates.
"""
import itertools
from dataclasses import dataclass
from fractions import Fraction

from .rational import (
    bitlen,
    ceil_log2,
    frac,
    is_positive_definite,
    matmul,
    matvec,
    norm2_sq_interval,
    primitive_row,
    rank,
    solve,
    transpose,
)

Fr = Fraction


@dataclass
class MPQP:
    """Strictly convex mpQP in standard form (1) over a box parameter domain X = [lo, hi]."""

    Q: list          # n_z x n_z symmetric positive definite
    H: list          # n_x x n_z
    f: list          # length n_z
    A: list          # n_c x n_z
    b: list          # length n_c
    S: list          # n_c x n_x
    lo: list         # length n_x (lower bounds of X)
    hi: list         # length n_x (upper bounds of X)

    @property
    def n_x(self):
        return len(self.lo)

    @property
    def n_z(self):
        return len(self.Q)

    @property
    def n_c(self):
        return len(self.A)

    def rhs(self, x):
        return [bi + s for bi, s in zip(self.b, matvec(self.S, x))]

    def slack(self, x, z):
        """Return b + S x - A z (nonnegative if and only if z is feasible)."""
        return [r - a for r, a in zip(self.rhs(x), matvec(self.A, z))]

    def gradient(self, x, z):
        """Return objective gradient Q z + H^T x + f."""
        Hx = matvec(transpose(self.H), x) if self.H else [Fr(0)] * self.n_z
        return [a + b + c for a, b, c in zip(matvec(self.Q, z), Hx, self.f)]

    def encoding_size(self, include_domain=True):
        """Binary encoding length (Section II-A) of (Q, H, f, A, b, S) and box inequalities of X."""
        tot = sum(bitlen(v) for r in self.Q for v in r)
        tot += sum(bitlen(v) for r in self.H for v in r)
        tot += sum(bitlen(v) for v in self.f)
        tot += sum(bitlen(v) for r in self.A for v in r)
        tot += sum(bitlen(v) for v in self.b)
        tot += sum(bitlen(v) for r in self.S for v in r)
        if include_domain:
            # 2 * n_x box inequalities: e_j^T x <= hi_j and -e_j^T x <= -lo_j
            nx = self.n_x
            row_lhs_bits = bitlen(1) + (nx - 1) * bitlen(0)
            tot += 2 * nx * row_lhs_bits
            tot += sum(bitlen(v) for v in self.hi) + sum(bitlen(-frac(v)) for v in self.lo)
        return tot

    def check_kkt(self, x, z, lam):
        """Exact verification of the (necessary and sufficient) KKT conditions of (1) at x."""
        x = [frac(v) for v in x]
        z = [frac(v) for v in z]
        lam = [frac(v) for v in lam]
        sl = self.slack(x, z)
        grad = self.gradient(x, z)
        AtL = matvec(transpose(self.A), lam) if self.n_c else [Fr(0)] * self.n_z
        res = dict(
            primal=all(s >= 0 for s in sl),
            dual=all(v >= 0 for v in lam),
            stationarity=all(g + a == 0 for g, a in zip(grad, AtL)),
            complementarity=all(v * s == 0 for v, s in zip(lam, sl)),
        )
        res["ok"] = all(res.values())
        return res

    # ------------------------------------------------------------------ Proposition 1
    def kkt_affine(self, index_set):
        """Return (K_I, c_I, LK_I, Lc_I) if A_I has linearly independent rows, else None."""
        index_set = list(index_set)
        nz, nx, k = self.n_z, self.n_x, len(index_set)
        AA = [self.A[i] for i in index_set]
        if k and rank(AA) < k:
            return None
        Hneg_T = (
            [[-self.H[j][i] for j in range(nx)] for i in range(nz)]
            if self.H
            else [[Fr(0)] * nx for _ in range(nz)]
        )
        KKT = [list(self.Q[i]) + [AA[r][i] for r in range(k)] for i in range(nz)] + [
            list(AA[r]) + [Fr(0)] * k for r in range(k)
        ]
        RHS = [Hneg_T[i] + [-self.f[i]] for i in range(nz)] + [
            list(self.S[i]) + [self.b[i]] for i in index_set
        ]
        X = solve(KKT, RHS)
        K = [row[:nx] for row in X[:nz]]
        c = [row[nx] for row in X[:nz]]
        LK = [row[:nx] for row in X[nz:]]
        Lc = [row[nx] for row in X[nz:]]
        return K, c, LK, Lc

    def critical_region(self, index_set, aff):
        """Return (G, h) describing the critical region P_I = {x : G x <= h} (including X)."""
        K, c, LK, Lc = aff
        G, h = [], []
        if self.n_c:
            AK = [
                [sum((a * K[j][t] for j, a in enumerate(row) if a), Fr(0)) for t in range(self.n_x)]
                for row in self.A
            ]
            Ac = matvec(self.A, c)
            for i in range(self.n_c):          # A(K_I x + c_I) <= b + S x
                G.append([AK[i][t] - self.S[i][t] for t in range(self.n_x)])
                h.append(self.b[i] - Ac[i])
        for r in range(len(LK)):               # LK_I x + Lc_I >= 0
            G.append([-v for v in LK[r]])
            h.append(Lc[r])
        for t in range(self.n_x):              # box domain X = [lo, hi]
            e = [Fr(0)] * self.n_x
            e[t] = Fr(1)
            G.append(e)
            h.append(frac(self.hi[t]))
            G.append([-v for v in e])
            h.append(-frac(self.lo[t]))
        return G, h

    def regions(self):
        """Enumerate all linearly independent index sets I (|I| <= min{n_z, n_c}) with exact
        gains K_I and exact full-dimensionality certificates."""
        out = []
        for size in range(0, min(self.n_z, self.n_c) + 1):
            for index_set in itertools.combinations(range(self.n_c), size):
                aff = self.kkt_affine(index_set)
                if aff is None:
                    continue
                G, h = self.critical_region(index_set, aff)
                fd, cert = interior_certificate(G, h)
                out.append(dict(active=index_set, K=aff[0], c=aff[1], fulldim=fd, cert=cert))
        return out

    def lipschitz_sq_prop1(self, rows=None, eps=Fr(1, 1 << 100), regions=None):
        """Exact rational interval [lo, hi] enclosing L^2 via Proposition 1(c).

        If `rows` is given (e.g., [0..n-1] for the first MPC input), computes the squared
        Lipschitz constant of the corresponding entries of z*.
        """
        regions = self.regions() if regions is None else regions
        lo = hi = Fr(0)
        for R in regions:
            if not R["fulldim"]:
                continue
            K = R["K"] if rows is None else [R["K"][i] for i in rows]
            a, b = norm2_sq_interval(K, eps)
            lo, hi = max(lo, a), max(hi, b)
        return lo, hi


def _norm_ge_tau_gram(KtK, tau):
    """Exact check of ||K||_2 >= tau from Gram matrix K^T K using Sylvester's criterion (Lemma 1)."""
    tau = frac(tau)
    assert tau >= 0
    if tau == 0:
        return True
    t2 = tau * tau
    nx = len(KtK)
    M = [[(t2 if i == j else Fr(0)) - KtK[i][j] for j in range(nx)] for i in range(nx)]
    return not is_positive_definite(M)


def check_index_set(qp, index_set, tau):
    """Lemma 1 (Section III-A): decide exactly whether `index_set` is linearly independent,
    has a full-dimensional critical region in X, and satisfies ||K_I||_2 >= tau."""
    index_set = tuple(index_set)
    tau = frac(tau)
    assert tau >= 0
    if len(index_set) > min(qp.n_z, qp.n_c) or len(set(index_set)) != len(index_set):
        return False
    if any(i < 0 or i >= qp.n_c for i in index_set):
        return False
    aff = qp.kkt_affine(index_set)
    if aff is None:
        return False
    G, h = qp.critical_region(index_set, aff)
    fd, _ = interior_certificate(G, h)
    if not fd:
        return False
    K = aff[0]
    KtK = matmul(transpose(K), K)
    return _norm_ge_tau_gram(KtK, tau)


def solve_lip_dec(qp, tau, regions=None):
    """Proposition 2 (Section V-C): solve Lip-DEC (Problem 1) exactly by enumerating all
    index sets I with |I| <= min{n_z, n_c} and testing ||K_I||_2 >= tau via Sylvester's criterion.

    Returns (True, witness_index_set) if L >= tau, else (False, None).
    """
    tau = frac(tau)
    assert tau >= 0
    if regions is not None:
        for R in regions:
            if R["fulldim"] and _norm_ge_tau_gram(matmul(transpose(R["K"]), R["K"]), tau):
                return True, R["active"]
        return False, None
    for size in range(0, min(qp.n_z, qp.n_c) + 1):
        for index_set in itertools.combinations(range(qp.n_c), size):
            if check_index_set(qp, index_set, tau):
                return True, index_set
    return False, None


def solve_lip_apx(qp, rho, regions=None):
    """Proposition 2 (Section V-C): solve Lip-APX_rho (Problem 2) exactly by bisection over
    [0, n_x * n_z * B] with B = 2^(4 * n_z * size) and t = ceil(log2(B * rho / (rho - 1))).

    Returns a rational L_hat >= 0 satisfying L_hat <= L <= rho * L_hat.
    """
    rho = frac(rho)
    assert rho > 1, "approximation ratio rho must satisfy rho > 1"
    regions = qp.regions() if regions is None else regions
    grams = [matmul(transpose(R["K"]), R["K"]) for R in regions if R["fulldim"]]
    assert grams, "no full-dimensional critical region found"

    # Entry bound B = 2^(4 * n_z * size) from the proof of Lemma 1
    size = qp.encoding_size(include_domain=True)
    exp_B = 4 * qp.n_z * size
    B = Fr(1 << exp_B)
    upper_init = Fr(qp.n_x * qp.n_z) * B
    c_rho = ceil_log2(rho / (rho - 1))
    t = exp_B + c_rho
    steps = ceil_log2(qp.n_x * qp.n_z) + exp_B + t

    lo, hi = Fr(0), upper_init
    for _ in range(steps):
        mid = (lo + hi) / 2
        if any(_norm_ge_tau_gram(G, mid) for G in grams):
            lo = mid
        else:
            hi = mid
    return lo


def example1():
    """Example 1 (Section II-A): min 1/2 ||z||_2^2 s.t. z_1 >= x, z_1 >= -x, z_2 >= x - 2 z_1
    on X = [-1, 1]. Here z*(x) = (|x|, 0) has L = 1, while I = {1, 3} (0-based: (0, 2)) gives
    the lower-dimensional critical region P_I = {0} with ||K_I||_2 = sqrt(2) > L."""
    return MPQP(
        Q=[[Fr(1), Fr(0)], [Fr(0), Fr(1)]],
        H=[[Fr(0), Fr(0)]],
        f=[Fr(0), Fr(0)],
        A=[[Fr(-1), Fr(0)], [Fr(-1), Fr(0)], [Fr(-2), Fr(-1)]],
        b=[Fr(0), Fr(0), Fr(0)],
        S=[[Fr(-1)], [Fr(1)], [Fr(-1)]],
        lo=[Fr(-1)],
        hi=[Fr(1)],
    )


def interior_certificate(G, h, dim=None):
    """Decide exactly whether {x : G x <= h} has nonempty interior.

    Returns (True, x) with G x < h (strictly, exact rationals) or (False, cert), where cert is
    a zero row with h < 0, an empty scalar interval, or a Motzkin certificate y >= 0, y != 0,
    G^T y = 0, h^T y <= 0.
    """
    orig_nx = len(G[0]) if G else (0 if dim is None else dim)
    rows = []
    for g, hh in zip(G, h):
        g, hh = primitive_row(g, hh)
        if all(v == 0 for v in g):
            if hh < 0:
                return False, ("zero-row", hh)
            continue
        rows.append((g, hh))
    if not rows:
        return True, [Fr(0)] * orig_nx
    G = [r[0] for r in rows]
    h = [r[1] for r in rows]
    nx = len(G[0])
    if nx == 1:
        lo = max((hh / g[0] for g, hh in rows if g[0] < 0), default=None)
        hi = min((hh / g[0] for g, hh in rows if g[0] > 0), default=None)
        if lo is not None and hi is not None and not lo < hi:
            return False, ("interval", lo, hi)
        if lo is not None and hi is not None:
            x = (lo + hi) / 2
        elif lo is not None:
            x = lo + 1
        elif hi is not None:
            x = hi - 1
        else:
            x = Fr(0)
        return True, [x]

    import numpy as np
    from scipy.optimize import linprog

    Gf = np.array([[float(v) for v in g] for g in G])
    hf = np.array([float(v) for v in h])
    # Solve max r s.t. G x + r 1 <= h, r <= 1 to propose an interior point
    c = np.zeros(nx + 1)
    c[-1] = -1.0
    res = linprog(
        c,
        A_ub=np.hstack([Gf, np.ones((len(G), 1))]),
        b_ub=hf,
        bounds=[(None, None)] * nx + [(None, 1.0)],
        method="highs",
    )
    if res.status == 0 and -res.fun > 1e-9:
        for cand in (
            _rationalize(res.x[:nx], 10 ** 6),
            _rationalize(res.x[:nx], 10 ** 12),
            [Fr(float(v)) for v in res.x[:nx]],
        ):
            if all(sum((a * b for a, b in zip(g, cand)), Fr(0)) < hh for g, hh in rows):
                return True, cand
        raise RuntimeError("LP found an interior point that could not be certified exactly")

    # Propose a Motzkin certificate: min h^T y s.t. G^T y = 0, 1^T y = 1, y >= 0
    A_eq = np.vstack([Gf.T, np.ones((1, len(G)))])
    b_eq = np.concatenate([np.zeros(nx), [1.0]])
    res = linprog(hf, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * len(G), method="highs-ds")
    if res.status == 0 and res.fun <= 1e-9:
        for lim in (10 ** 3, 10 ** 6, 10 ** 9):
            y = _rationalize(res.x, lim)
            ok = (
                all(v >= 0 for v in y)
                and any(v > 0 for v in y)
                and all(
                    sum((y[i] * G[i][t] for i in range(len(G))), Fr(0)) == 0 for t in range(nx)
                )
                and sum((yi * hi for yi, hi in zip(y, h)), Fr(0)) <= 0
            )
            if ok:
                return False, ("motzkin", y)
    raise RuntimeError("could not certify full-dimensionality")


def _rationalize(v, lim):
    return [Fr(float(t)).limit_denominator(lim) for t in v]


# ---------------------------------------------------------------------- numerical QP cross-checks
def solve_qp(P, q, A_in=None, b_in=None, A_eq=None, b_eq=None, solver="clarabel", tol=1e-10):
    """Floating-point solve of min 1/2 z^T P z + q^T z s.t. A_in z <= b_in, A_eq z = b_eq.

    Used only as an independent cross-check of the exact rational certificates in tests.
    """
    import numpy as np

    P = np.asarray(P, dtype=float)
    q = np.asarray(q, dtype=float)
    nz = len(q)
    A_in = np.zeros((0, nz)) if A_in is None else np.asarray(A_in, dtype=float)
    b_in = np.zeros(0) if b_in is None else np.asarray(b_in, dtype=float)
    A_eq = np.zeros((0, nz)) if A_eq is None else np.asarray(A_eq, dtype=float)
    b_eq = np.zeros(0) if b_eq is None else np.asarray(b_eq, dtype=float)
    if solver == "clarabel":
        import clarabel
        from scipy import sparse

        A = sparse.csc_matrix(np.vstack([A_eq, A_in]))
        b = np.concatenate([b_eq, b_in])
        cones = []
        if len(b_eq):
            cones.append(clarabel.ZeroConeT(len(b_eq)))
        if len(b_in):
            cones.append(clarabel.NonnegativeConeT(len(b_in)))
        st = clarabel.DefaultSettings()
        st.verbose = False
        st.tol_gap_abs = st.tol_gap_rel = tol
        st.tol_feas = tol
        st.tol_ktratio = 1e-10
        st.max_iter = 500
        s = clarabel.DefaultSolver(
            sparse.triu(sparse.csc_matrix(P)).tocsc(), q, A, b, cones, st
        )
        sol = s.solve()
        status = str(sol.status)
        return status, (np.array(sol.x) if status in ("Solved", "AlmostSolved") else None)
    if solver == "gurobi":
        import gurobipy as gp

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model(env=env)
        for k, v in dict(
            FeasibilityTol=1e-9, OptimalityTol=1e-9, Method=1, NumericFocus=3
        ).items():
            m.setParam(k, v)
        z = m.addMVar(nz, lb=-gp.GRB.INFINITY)
        m.setObjective(0.5 * (z @ P @ z) + q @ z)
        if len(b_in):
            m.addConstr(A_in @ z <= b_in)
        if len(b_eq):
            m.addConstr(A_eq @ z == b_eq)
        m.optimize()
        st = m.Status
        out = z.X.copy() if st == 2 else None
        m.dispose()
        env.dispose()
        return ("Solved" if st == 2 else f"gurobi status {st}"), out
    raise ValueError(f"unsupported solver: {solver}")


def solve_mpqp_numeric(qp, x, solver="clarabel"):
    """Floating-point solution z*(x) of `qp` at parameter `x`."""
    import numpy as np

    x = [frac(t) for t in x]
    Hx = matvec(transpose(qp.H), x) if qp.H else [Fr(0)] * qp.n_z
    q = [float(a + b) for a, b in zip(Hx, qp.f)]
    return solve_qp(
        np.array([[float(v) for v in r] for r in qp.Q]),
        q,
        A_in=[[float(v) for v in r] for r in qp.A],
        b_in=[float(v) for v in qp.rhs(x)],
        solver=solver,
    )


def gurobi_available():
    """Return True if gurobipy is installed and licensed to solve small models."""
    try:
        import gurobipy as gp

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except Exception:
        return False
