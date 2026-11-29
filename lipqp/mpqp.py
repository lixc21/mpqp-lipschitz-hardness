"""mpQPs of form (1) and Proposition 1 (Lipschitz constant by full-dimensional critical regions).

(1)   min_z 1/2 z^T Q z + x^T H z + f^T z   s.t.  A z <= b + S x,     x in X = [lo, hi] (a box).

For an index set A with linearly independent rows A_A, the KKT system of Sec. II-A
    Q z + A_A^T lam_A = -H^T x - f,    A_A z = b_A + S_A x
has the affine solution z_A(x) = K_A x + c_A, lam_A(x) = LK_A x + Lc_A, and the critical region
of A is P_A = {x in X : A z_A(x) <= b + S x, lam_A(x) >= 0} (`kkt_polyhedron`; earlier
revisions called P_A the KKT polyhedron).  Proposition 1(c):
    L_Pi = max{ ||Pi K_A||_2 : A linearly independent, int P_A nonempty }.
Full-dimensionality is decided with an exact certificate: either a rational interior point,
or a Motzkin certificate y >= 0, y != 0, G^T y = 0, h^T y <= 0 showing that G x < h has no
solution.  A floating-point LP (HiGHS) is only used to *find* the certificate.
"""
import itertools
from dataclasses import dataclass
from fractions import Fraction

from .rational import frac, matvec, transpose, solve, rank, primitive_row, norm2_sq_interval

Fr = Fraction


@dataclass
class MPQP:
    Q: list
    H: list          # n_x x n_z
    f: list
    A: list
    b: list
    S: list          # n_c x n_x
    lo: list         # box X = [lo, hi]
    hi: list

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
        """b + S x - A z  (>= 0 iff z is feasible)"""
        return [r - a for r, a in zip(self.rhs(x), matvec(self.A, z))]

    def gradient(self, x, z):
        """Q z + H^T x + f"""
        Hx = matvec(transpose(self.H), x) if self.H else [Fr(0)] * self.n_z
        return [a + b + c for a, b, c in zip(matvec(self.Q, z), Hx, self.f)]

    def check_kkt(self, x, z, lam):
        """Exact check of the (sufficient) KKT conditions of (1) at parameter x."""
        x, z, lam = [frac(v) for v in x], [frac(v) for v in z], [frac(v) for v in lam]
        sl = self.slack(x, z)
        grad = self.gradient(x, z)
        AtL = matvec(transpose(self.A), lam)
        res = dict(primal=all(s >= 0 for s in sl),
                   dual=all(v >= 0 for v in lam),
                   stationarity=all(g + a == 0 for g, a in zip(grad, AtL)),
                   complementarity=all(v * s == 0 for v, s in zip(lam, sl)))
        res["ok"] = all(res.values())
        return res

    # ------------------------------------------------------------------ Proposition 1
    def kkt_affine(self, active):
        """(K_A, c_A, LK_A, Lc_A) for a linearly independent index set, else None."""
        active = list(active)
        nz, nx, k = self.n_z, self.n_x, len(active)
        AA = [self.A[i] for i in active]
        if k and rank(AA) < k:
            return None
        Hneg_T = [[-self.H[j][i] for j in range(nx)] for i in range(nz)] if self.H else \
            [[Fr(0)] * nx for _ in range(nz)]
        KKT = [list(self.Q[i]) + [AA[r][i] for r in range(k)] for i in range(nz)] + \
              [list(AA[r]) + [Fr(0)] * k for r in range(k)]
        RHS = [Hneg_T[i] + [-self.f[i]] for i in range(nz)] + \
              [list(self.S[i]) + [self.b[i]] for i in active]
        X = solve(KKT, RHS)              # nonsingular for Q > 0 and independent rows (Sec. II-A)
        K = [row[:nx] for row in X[:nz]]
        c = [row[nx] for row in X[:nz]]
        LK = [row[:nx] for row in X[nz:]]
        Lc = [row[nx] for row in X[nz:]]
        return K, c, LK, Lc

    def kkt_polyhedron(self, active, aff):
        """Rows (g, h) with P_A = {x : g^T x <= h for all rows} (including the box)."""
        K, c, LK, Lc = aff
        G, h = [], []
        AK = [[sum((a * K[j][t] for j, a in enumerate(row) if a), Fr(0)) for t in range(self.n_x)]
              for row in self.A]
        Ac = matvec(self.A, c)
        for i in range(self.n_c):          # A(Kx + c) <= b + Sx
            G.append([AK[i][t] - self.S[i][t] for t in range(self.n_x)])
            h.append(self.b[i] - Ac[i])
        for r in range(len(LK)):           # LK x + Lc >= 0
            G.append([-v for v in LK[r]])
            h.append(Lc[r])
        for t in range(self.n_x):          # box
            e = [Fr(0)] * self.n_x
            e[t] = Fr(1)
            G.append(e); h.append(frac(self.hi[t]))
            G.append([-v for v in e]); h.append(-frac(self.lo[t]))
        return G, h

    def regions(self):
        """All linearly independent index sets with their gains and full-dimensionality."""
        out = []
        for size in range(0, min(self.n_z, self.n_c) + 1):
            for active in itertools.combinations(range(self.n_c), size):
                aff = self.kkt_affine(active)
                if aff is None:
                    continue
                G, h = self.kkt_polyhedron(active, aff)
                fd, cert = interior_certificate(G, h)
                out.append(dict(active=active, K=aff[0], c=aff[1], fulldim=fd, cert=cert))
        return out

    def lipschitz_sq_prop1(self, select=None, eps=Fr(1, 1 << 100), regions=None):
        """Exact interval [lo, hi] containing L_Pi^2 by Proposition 1(c) (select: rows of z)."""
        regions = self.regions() if regions is None else regions
        lo = hi = Fr(0)
        for R in regions:
            if not R["fulldim"]:
                continue
            K = R["K"] if select is None else [R["K"][i] for i in select]
            a, b = norm2_sq_interval(K, eps)
            lo, hi = max(lo, a), max(hi, b)
        return lo, hi


def interior_certificate(G, h):
    """Decide exactly whether {x : G x <= h} has nonempty interior.

    Returns (True, x) with G x < h (strictly, exact rationals) or (False, cert) where cert is a
    zero row with h < 0 or a Motzkin certificate y >= 0, y != 0, G^T y = 0, h^T y <= 0.
    """
    rows = []
    for g, hh in zip(G, h):
        g, hh = primitive_row(g, hh)
        if all(v == 0 for v in g):
            if hh < 0:
                return False, ("zero-row", hh)
            continue                       # 0 <= h: always satisfied, never binding
        rows.append((g, hh))
    G = [r[0] for r in rows]
    h = [r[1] for r in rows]
    nx = len(G[0]) if G else 0
    if nx == 1:                            # exact interval computation
        lo = max((hh / g[0] for g, hh in rows if g[0] < 0), default=None)
        hi = min((hh / g[0] for g, hh in rows if g[0] > 0), default=None)
        if lo is not None and hi is not None and not lo < hi:
            return False, ("interval", lo, hi)
        x = (lo + hi) / 2 if lo is not None and hi is not None else \
            (lo + 1 if lo is not None else (hi - 1 if hi is not None else Fr(0)))
        return True, [x]
    import numpy as np
    from scipy.optimize import linprog
    Gf = np.array([[float(v) for v in g] for g in G])
    hf = np.array([float(v) for v in h])
    # max r  s.t.  G x + r 1 <= h,  r <= 1
    c = np.zeros(nx + 1); c[-1] = -1.0
    res = linprog(c, A_ub=np.hstack([Gf, np.ones((len(G), 1))]), b_ub=hf,
                  bounds=[(None, None)] * nx + [(None, 1.0)], method="highs")
    if res.status == 0 and -res.fun > 1e-9:
        for cand in (_rationalize(res.x[:nx], 10 ** 6), _rationalize(res.x[:nx], 10 ** 12),
                     [Fr(float(v)) for v in res.x[:nx]]):
            if all(sum((a * b for a, b in zip(g, cand)), Fr(0)) < hh for g, hh in rows):
                return True, cand
        raise RuntimeError("LP found an interior point that could not be certified exactly")
    # Motzkin:  min h^T y  s.t.  G^T y = 0,  1^T y = 1,  y >= 0
    A_eq = np.vstack([Gf.T, np.ones((1, len(G)))])
    b_eq = np.concatenate([np.zeros(nx), [1.0]])
    res = linprog(hf, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * len(G), method="highs-ds")
    if res.status == 0 and res.fun <= 1e-9:
        for lim in (10 ** 3, 10 ** 6, 10 ** 9):
            y = _rationalize(res.x, lim)
            ok = all(v >= 0 for v in y) and any(v > 0 for v in y) and \
                all(sum((y[i] * G[i][t] for i in range(len(G))), Fr(0)) == 0 for t in range(nx)) and \
                sum((yi * hi for yi, hi in zip(y, h)), Fr(0)) <= 0
            if ok:
                return False, ("motzkin", y)
    raise RuntimeError("could not certify full-dimensionality either way")


def _rationalize(v, lim):
    return [Fr(float(t)).limit_denominator(lim) for t in v]


# ---------------------------------------------------------------------- numerical QP solves
def solve_qp(P, q, A_in=None, b_in=None, A_eq=None, b_eq=None, solver="clarabel", tol=1e-10):
    """Numerical solve of min 1/2 z^T P z + q^T z s.t. A_in z <= b_in, A_eq z = b_eq.
    Returns (status string, z as numpy array or None).  Floats only; used as an independent
    cross-check of the exact results."""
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
        s = clarabel.DefaultSolver(sparse.triu(sparse.csc_matrix(P)).tocsc(), q, A, b, cones, st)
        sol = s.solve()
        status = str(sol.status)
        return status, (np.array(sol.x) if status in ("Solved", "AlmostSolved") else None)
    if solver == "gurobi":
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model(env=env)
        # dual simplex for the convex QP: more accurate than barrier on these ill-conditioned data
        for k, v in dict(FeasibilityTol=1e-9, OptimalityTol=1e-9, Method=1, NumericFocus=3).items():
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
    raise ValueError(solver)


def solve_mpqp_numeric(qp, x, solver="clarabel"):
    """Numerical solution z*(x) of the mpQP qp at parameter x."""
    import numpy as np
    Hx = matvec(transpose(qp.H), x) if qp.H else [Fr(0)] * qp.n_z
    q = [float(a + b) for a, b in zip(Hx, qp.f)]
    return solve_qp(np.array([[float(v) for v in r] for r in qp.Q]), q,
                    A_in=[[float(v) for v in r] for r in qp.A],
                    b_in=[float(v) for v in qp.rhs([frac(t) for t in x])], solver=solver)


def gurobi_available():
    """True if gurobipy is installed and can solve a model (the pip package ships a
    size-limited license that suffices for all models in this repository)."""
    try:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except Exception:
        return False
