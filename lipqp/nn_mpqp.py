"""Theorem 2 (mpQP representation (5) with penalties (6), Section IV-A) and
Lemma 2 (output scaling with bounds (7)-(8), Section IV-B).

Given a rational ReLU network F : [0, 1]^d -> R^p with D >= 1 hidden layers (N hidden neurons):
  Forward bounds:
      U_0 = 1 (or B0 * 1 for ||x||_inf <= B0),  U_l = |W_l| U_{l-1} + |b_l|  (l = 1, ..., D),
      betabar_{D+1} = |W_{D+1}| U_D + |b_{D+1}|.
  Backward recursion (6):
      c_l = |W_{l+1}|^T betabar_{l+1},  gamma_l = ceil(1 + ||c_l||_inf),
      betabar_l = U_l + gamma_l 1 + c_l  (l = D, ..., 1).
  mpQP (5) over z = (z_1, ..., z_D, z_{D+1}) in R^(N + p) with 2 N + 2 p constraints:
      min_z  sum_{l=1}^D (1/2 ||z_l||_2^2 + gamma_l 1^T z_l) + 1/2 ||z_{D+1}||_2^2
      s.t.   z_l >= 0,  z_l >= W_l z_{l-1} + b_l   (l = 1, ..., D, z_0 := x),
             W_{D+1} z_D + b_{D+1} <= z_{D+1} <= W_{D+1} z_D + b_{D+1}.

On X = [0, 1]^d (and whenever ||x||_inf <= B0), Theorem 2 shows z*(x) = (h_1(x), ..., h_D(x), F(x)).
Scaling (W_{D+1}, b_{D+1}) by an integer kappa >= 1 yields M_kappa satisfying Lemma 2's bounds:
  (7)  kappa * Lip(F) <= L <= sqrt(Pbar^2 + kappa^2 * Lip(F)^2),
  (8)  size(M_kappa) <= size(M_1) * (1 + ceil(log2(kappa + 1))),
where Pbar = sum_{l=1}^D prod_{i=1}^l ||W_i||_abs.
"""
from dataclasses import dataclass
from fractions import Fraction

from .mpqp import MPQP
from .pwa import slopes, trace
from .rational import ceil_frac, frac

Fr = Fraction


@dataclass
class ReLUConstants:
    """Forward bounds and backward penalty recursion values from (6)."""

    U: list          # U[l] for l = 0, ..., D
    betabar: list    # betabar[l - 1] = betabar_l for l = 1, ..., D + 1
    c: list          # c[l - 1] = c_l for l = 1, ..., D
    gamma: list      # gamma[l - 1] = gamma_l (int) for l = 1, ..., D


def _absmatvec(W, v):
    return [sum((abs(w) * x for w, x in zip(row, v)), Fr(0)) for row in W]


def _absmatTvec(W, v):
    out = [Fr(0)] * len(W[0])
    for row, vi in zip(W, v):
        for j, w in enumerate(row):
            if w:
                out[j] += abs(w) * vi
    return out


def relu_constants(net, B0=1):
    """Compute the forward bounds and backward penalties gamma_l in (6)."""
    D = net.D
    U = [[frac(B0)] * net.d_in]
    for l in range(D):
        U.append([s + abs(bb) for s, bb in zip(_absmatvec(net.W[l], U[-1]), net.b[l])])
    betabar = [None] * (D + 1)
    c = [None] * D
    gamma = [None] * D
    betabar[D] = [s + abs(bb) for s, bb in zip(_absmatvec(net.W[D], U[D]), net.b[D])]
    for l in range(D, 0, -1):
        cl = _absmatTvec(net.W[l], betabar[l])
        gl = ceil_frac(1 + max(cl))
        c[l - 1], gamma[l - 1] = cl, gl
        betabar[l - 1] = [u + gl + ci for u, ci in zip(U[l], cl)]
    return ReLUConstants(U=U, betabar=betabar, c=c, gamma=gamma)


@dataclass
class ReLUMPQP:
    """Bundle holding a ReLU network, its penalty constants (6), and mpQP (5)."""

    net: object
    B0: Fraction
    consts: ReLUConstants
    qp: MPQP
    offsets: list     # offsets[l] = starting index of z_{l+1} in z (length D + 2)
    rows: dict        # constraint row ranges: 'alpha', 'beta', 'mu+', 'mu-'


def relu_mpqp(net, B0=None, lo=None, hi=None):
    """Build mpQP (5) with penalties (6) in standard form (1).

    By default, builds on X = [0, 1]^d with B0 = 1 (as in Theorem 2). Custom box bounds
    `lo, hi` may be passed; if `B0` is omitted, it defaults to max(|lo_j|, |hi_j|).
    """
    d = net.d_in
    if lo is None and hi is None:
        if B0 is None:
            lo = [Fr(0)] * d
            hi = [Fr(1)] * d
            B0 = Fr(1)
        else:
            B0 = frac(B0)
            lo = [-B0] * d
            hi = [B0] * d
    else:
        lo = [Fr(0)] * d if lo is None else [frac(v) for v in lo]
        hi = [Fr(1)] * d if hi is None else [frac(v) for v in hi]
        req = max(max(abs(a), abs(b)) for a, b in zip(lo, hi))
        B0 = req if B0 is None else frac(B0)
        assert B0 >= req, "B0 must upper-bound ||x||_inf on [lo, hi]"

    consts = relu_constants(net, B0)
    D, widths, p = net.D, net.widths, net.p
    off = [0]
    for w in widths:
        off.append(off[-1] + w)
    off.append(off[-1] + p)
    nz = off[-1]

    f = [Fr(0)] * nz
    for l in range(D):
        for j in range(widths[l]):
            f[off[l] + j] = Fr(consts.gamma[l])

    A, b, S = [], [], []
    rows = dict(alpha=[], beta=[])

    def new_row():
        return [Fr(0)] * nz

    for l in range(D):                          # alpha_l: -z_l <= 0
        start = len(A)
        for j in range(widths[l]):
            r = new_row()
            r[off[l] + j] = Fr(-1)
            A.append(r)
            b.append(Fr(0))
            S.append([Fr(0)] * d)
        rows["alpha"].append(range(start, len(A)))

    for l in range(D):                          # beta_l: W_l z_{l-1} - z_l <= -b_l
        start = len(A)
        for j in range(widths[l]):
            r = new_row()
            r[off[l] + j] = Fr(-1)
            if l == 0:
                s = [-w for w in net.W[0][j]]
            else:
                s = [Fr(0)] * d
                for k, w in enumerate(net.W[l][j]):
                    r[off[l - 1] + k] = w
            A.append(r)
            b.append(-net.b[l][j])
            S.append(s)
        rows["beta"].append(range(start, len(A)))

    for sign, key in ((1, "mu+"), (-1, "mu-")):
        start = len(A)
        for i in range(p):
            r = new_row()
            r[off[D] + i] = Fr(-sign)
            for k, w in enumerate(net.W[D][i]):
                r[off[D - 1] + k] = sign * w
            A.append(r)
            b.append(-sign * net.b[D][i])
            S.append([Fr(0)] * d)
        rows[key] = range(start, len(A))

    Q = [[Fr(int(i == j)) for j in range(nz)] for i in range(nz)]
    H = [[Fr(0)] * nz for _ in range(d)]
    qp = MPQP(Q=Q, H=H, f=f, A=A, b=b, S=S, lo=lo, hi=hi)
    assert qp.n_z == net.N + p and qp.n_c == 2 * net.N + 2 * p
    return ReLUMPQP(net=net, B0=B0, consts=consts, qp=qp, offsets=off, rows=rows)


def certificate(inst, x, active=None, out_sign=None):
    """Construct the candidate solution z = (h_1, ..., h_D, F)(x) and KKT multipliers
    (alpha, beta, mu^+, mu^-) from the proof of Theorem 2."""
    net, consts = inst.net, inst.consts
    D = net.D
    pre, hs, F = net.forward(x)
    if active is None:
        active = [[a > 0 for a in pre[l]] for l in range(D)]
    if out_sign is None:
        out_sign = [v >= 0 for v in F]

    beta = [None] * (D + 1)
    alpha = [None] * D
    beta[D] = list(F)
    min_sigma = None
    bb_ok = all(abs(v) <= bv for v, bv in zip(F, consts.betabar[D]))
    for l in range(D, 0, -1):
        Wn = net.W[l]
        t = [Fr(0)] * len(Wn[0])
        for row, bi in zip(Wn, beta[l]):
            if bi:
                for j, w in enumerate(row):
                    if w:
                        t[j] += w * bi
        sigma = [h + consts.gamma[l - 1] + tj for h, tj in zip(hs[l - 1], t)]
        mn = min(sigma)
        min_sigma = mn if min_sigma is None else min(min_sigma, mn)
        be = [sj if act else Fr(0) for sj, act in zip(sigma, active[l - 1])]
        alpha[l - 1] = [sj - bj for sj, bj in zip(sigma, be)]
        beta[l - 1] = be
        bb_ok = bb_ok and all(0 <= v <= bv for v, bv in zip(be, consts.betabar[l - 1]))

    mu_p = [v if sg else Fr(0) for v, sg in zip(F, out_sign)]
    mu_m = [Fr(0) if sg else -v for v, sg in zip(F, out_sign)]
    lam = [v for al in alpha for v in al] + [v for be in beta[:D] for v in be] + mu_p + mu_m
    z = [v for h in hs for v in h] + list(F)
    ties = sum(1 for a in pre for v in a if v == 0)
    return z, lam, dict(min_sigma=min_sigma, betabar_ok=bb_ok, ties=ties)


def check_point(inst, x):
    """Verify the exact KKT conditions of Theorem 2 at a single rational point `x`."""
    z, lam, info = certificate(inst, x)
    res = inst.qp.check_kkt(x, z, lam)
    res.update(info)
    res["ok"] = res["ok"] and info["min_sigma"] >= 1 and info["betabar_ok"]
    return res


def certify_interval(inst, lo=None, hi=None):
    """Exact verification that z*(x) = (h(x), F(x)) for every x in [lo, hi] (scalar input).

    Refines [lo, hi] into subintervals where no hidden pre-activation or output changes sign,
    so the candidate primal-dual pair is affine on each subinterval, and checks KKT at both
    endpoints (requiring either the multiplier or the slack to vanish at both endpoints).
    """
    net, qp = inst.net, inst.qp
    assert net.d_in == 1
    lo = qp.lo[0] if lo is None else frac(lo)
    hi = qp.hi[0] if hi is None else frac(hi)
    tr = trace(net, lo, hi, refine_output=True)
    pts = tr.pts
    n_cells = 0
    for i in range(len(pts) - 1):
        mid = (pts[i] + pts[i + 1]) / 2
        pre, _, F = net.forward([mid])
        active = [[a > 0 for a in layer] for layer in pre]
        out_sign = [v >= 0 for v in F]
        data = []
        for x in (pts[i], pts[i + 1]):
            z, lam, info = certificate(inst, [x], active, out_sign)
            res = qp.check_kkt([x], z, lam)
            if not (res["primal"] and res["dual"] and res["stationarity"] and info["min_sigma"] >= 1):
                return False, dict(cell=i, x=x, res=res)
            data.append((lam, qp.slack([x], z)))
        (l0, s0), (l1, s1) = data
        for r in range(qp.n_c):
            if not ((l0[r] == 0 and l1[r] == 0) or (s0[r] == 0 and s1[r] == 0)):
                return False, dict(cell=i, row=r)
        n_cells += 1
    return True, dict(cells=n_cells, points=len(pts))


def theta(net, B0=1):
    """Return theta = max{1, B0, ||W_i||_abs, ||b_i||_inf : i <= D + 1} from Remark 2."""
    return max([Fr(1), frac(B0)] + net.abs_norms() + [max(abs(v) for v in bl) for bl in net.b])


# ---------------------------------------------------------------------- Lemma 2 (output scaling)
def pbar(net):
    """Hidden-layer Lipschitz bound Pbar = sum_{l=1}^D prod_{i=1}^l ||W_i||_abs (Section IV-B)."""
    tot, prod = Fr(0), Fr(1)
    for nrm in net.abs_norms()[:net.D]:
        prod *= nrm
        tot += prod
    return tot


def sandwich(net, kappa, lo=Fr(0), hi=Fr(1)):
    """Exact squared Lipschitz constants on [lo, hi] (scalar input) for M_kappa in Lemma 2.

    Returns dict with LF2 = Lip(F)^2, Lh2 = Lip(h)^2, L2 = Lip(z*_kappa)^2,
    scaled_LF2 = (kappa * Lip(F))^2, Pbar, kappa, and number of affine subintervals.
    """
    kappa = frac(kappa)
    tr = trace(net, lo, hi)
    hid = [
        [v for layer in range(net.D) for v in tr.hidden[layer][i]] for i in range(len(tr.pts))
    ]
    sh = slopes(tr.pts, hid)
    sF = slopes(tr.pts, tr.out)
    LF2 = max(sum((v * v for v in s), Fr(0)) for s in sF)
    Lh2 = max(sum((v * v for v in s), Fr(0)) for s in sh)
    L2 = max(
        sum((v * v for v in a), Fr(0)) + kappa ** 2 * sum((v * v for v in b), Fr(0))
        for a, b in zip(sh, sF)
    )
    return dict(
        LF2=LF2,
        Lh2=Lh2,
        L2=L2,
        scaled_LF2=kappa ** 2 * LF2,
        Pbar=pbar(net),
        kappa=kappa,
        cells=len(tr.pts) - 1,
    )


def size_bits(qp, include_domain=True):
    """Binary encoding size of an mpQP (including box inequalities defining X by default)."""
    return qp.encoding_size(include_domain=include_domain)
