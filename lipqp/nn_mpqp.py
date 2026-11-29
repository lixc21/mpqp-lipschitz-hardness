"""Lemma 2 (mpQP representation of a ReLU network, Sec. IV-A) and Theorem 2 (transfer with
kappa and Pbar, Sec. IV-B).

Lemma 2.  U_0 = B0 1,  U_l = |W_l| U_{l-1} + |b_l| (l = 1..D),  betabar_{D+1} = |W_{D+1}| U_D + |b_{D+1}|,
and for l = D, ..., 1 (recursion (6), eq:gamma_rec):
    c_l = |W_{l+1}|^T betabar_{l+1},   gamma_l = ceil(1 + ||c_l||_inf),   betabar_l = U_l + gamma_l 1 + c_l.
The mpQP (7) (eq:nn_mpqp), in variables z = (z_1, ..., z_D, z_{D+1}),
    min  sum_l 1/2 ||z_l + gamma_l 1||^2 + 1/2 ||z_{D+1}||^2
    s.t. z_l >= 0,  z_l >= W_l z_{l-1} + b_l   (l = 1..D, z_0 := x),
         W_{D+1} z_D + b_{D+1} <= z_{D+1} <= W_{D+1} z_D + b_{D+1},
is, up to the constant sum_l d_l gamma_l^2 / 2, form (1) with Q = I, H = 0,
f = (gamma_1 1; ...; gamma_D 1; 0), n_z = N + p, n_c = 2N + 2p.  Row order of A z <= b + S x:
    alpha_l (l = 1..D):   -z_l <= 0
    beta_1            :   -z_1 <= -b_1 - W_1 x            (S block -W_1, b block -b_1)
    beta_l (l >= 2)   :   W_l z_{l-1} - z_l <= -b_l
    mu^+              :   W_{D+1} z_D - z_{D+1} <= -b_{D+1}
    mu^-              :  -W_{D+1} z_D + z_{D+1} <= b_{D+1}
Claim: z*(x) = (h_1(x), ..., h_D(x), F(x)) whenever ||x||_inf <= B0.

Theorem 2.  For an integer kappa >= 1, build Lemma 2 for kappa*F; with
    Pbar = sum_{l=1}^{D} prod_{i<=l} ||W_i||_abs,
L_Pi = kappa Lip(F) (Pi selects z_{D+1}) and kappa Lip(F) <= L <= sqrt(Pbar^2 + kappa^2 Lip(F)^2)
(sandwich (8), eq:sandwich).
"""
from dataclasses import dataclass
from fractions import Fraction

from .mpqp import MPQP
from .pwl import trace, slopes
from .rational import frac, ceil_frac

Fr = Fraction


@dataclass
class ReLUConstants:
    U: list          # U[l], l = 0..D
    betabar: list    # betabar[l-1] = betabar_l, l = 1..D+1
    c: list          # c[l-1] = c_l, l = 1..D
    gamma: list      # gamma[l-1] = gamma_l (int), l = 1..D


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
    D = net.D
    U = [[frac(B0)] * net.d_in]
    for l in range(D):
        U.append([s + abs(bb) for s, bb in zip(_absmatvec(net.W[l], U[-1]), net.b[l])])
    betabar = [None] * (D + 1)
    c = [None] * D
    gamma = [None] * D
    betabar[D] = [s + abs(bb) for s, bb in zip(_absmatvec(net.W[D], U[D]), net.b[D])]
    for l in range(D, 0, -1):                     # 1-based hidden layer l
        cl = _absmatTvec(net.W[l], betabar[l])   # |W_{l+1}|^T betabar_{l+1}
        gl = ceil_frac(1 + max(cl))
        c[l - 1], gamma[l - 1] = cl, gl
        betabar[l - 1] = [u + gl + ci for u, ci in zip(U[l], cl)]
    return ReLUConstants(U=U, betabar=betabar, c=c, gamma=gamma)


@dataclass
class ReLUMPQP:
    net: object
    B0: Fraction
    consts: ReLUConstants
    qp: MPQP
    offsets: list     # offsets[l] = first index of block z_{l+1} in z (l = 0..D); len D+2
    rows: dict        # row ranges: 'alpha', 'beta' (lists per layer), 'mu+', 'mu-'

    @property
    def objective_constant(self):
        return sum(Fr(w * g * g, 2) for w, g in zip(self.net.widths, self.consts.gamma))


def relu_mpqp(net, B0=1, lo=None, hi=None):
    """Form-(1) data of the mpQP (7) (eq:nn_mpqp).  The box X defaults to [-B0, B0]^d."""
    B0 = frac(B0)
    consts = relu_constants(net, B0)
    D, widths, p, d = net.D, net.widths, net.p, net.d_in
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

    for l in range(D):                      # alpha_l: -z_l <= 0
        start = len(A)
        for j in range(widths[l]):
            r = new_row(); r[off[l] + j] = Fr(-1)
            A.append(r); b.append(Fr(0)); S.append([Fr(0)] * d)
        rows["alpha"].append(range(start, len(A)))
    for l in range(D):                      # beta_l
        start = len(A)
        for j in range(widths[l]):
            r = new_row(); r[off[l] + j] = Fr(-1)
            s = [Fr(0)] * d
            if l == 0:
                s = [-w for w in net.W[0][j]]
            else:
                for k, w in enumerate(net.W[l][j]):
                    r[off[l - 1] + k] = w
            A.append(r); b.append(-net.b[l][j]); S.append(s)
        rows["beta"].append(range(start, len(A)))
    for sign, key in ((1, "mu+"), (-1, "mu-")):
        start = len(A)
        for i in range(p):
            r = new_row(); r[off[D] + i] = Fr(-sign)
            for k, w in enumerate(net.W[D][i]):
                r[off[D - 1] + k] = sign * w
            A.append(r); b.append(-sign * net.b[D][i]); S.append([Fr(0)] * d)
        rows[key] = range(start, len(A))
    Q = [[Fr(int(i == j)) for j in range(nz)] for i in range(nz)]
    H = [[Fr(0)] * nz for _ in range(d)]
    lo = [-B0] * d if lo is None else [frac(v) for v in lo]
    hi = [B0] * d if hi is None else [frac(v) for v in hi]
    qp = MPQP(Q=Q, H=H, f=f, A=A, b=b, S=S, lo=lo, hi=hi)
    assert qp.n_z == net.N + p and qp.n_c == 2 * net.N + 2 * p
    return ReLUMPQP(net=net, B0=B0, consts=consts, qp=qp, offsets=off, rows=rows)


def certificate(inst, x, active=None, out_sign=None):
    """Candidate z = (h_1..h_D, F)(x) and the multipliers of the proof of Lemma 2.

    active[l][j] (default: pre-activation > 0) decides (alpha, beta) = (0, s) or (s, 0);
    out_sign[i] (default: F_i(x) >= 0) decides mu^+ = F_i, mu^- = 0 or mu^+ = 0, mu^- = -F_i.
    Returns (z, lam, info) with info['min_s'] (proof: >= 1) and info['betabar_ok']."""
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
    min_s = None
    bb_ok = all(abs(v) <= bv for v, bv in zip(F, consts.betabar[D]))
    for l in range(D, 0, -1):
        Wn = net.W[l]                                  # W_{l+1}
        t = [Fr(0)] * len(Wn[0])
        for row, bi in zip(Wn, beta[l]):
            if bi:
                for j, w in enumerate(row):
                    if w:
                        t[j] += w * bi
        s = [h + consts.gamma[l - 1] + tj for h, tj in zip(hs[l - 1], t)]
        mn = min(s)
        min_s = mn if min_s is None else min(min_s, mn)
        be = [sj if act else Fr(0) for sj, act in zip(s, active[l - 1])]
        alpha[l - 1] = [sj - bj for sj, bj in zip(s, be)]
        beta[l - 1] = be
        bb_ok = bb_ok and all(0 <= v <= bv for v, bv in zip(be, consts.betabar[l - 1]))
    mu_p = [v if sg else Fr(0) for v, sg in zip(F, out_sign)]
    mu_m = [Fr(0) if sg else -v for v, sg in zip(F, out_sign)]
    lam = [v for al in alpha for v in al] + [v for be in beta[:D] for v in be] + mu_p + mu_m
    z = [v for h in hs for v in h] + list(F)
    return z, lam, dict(min_s=min_s, betabar_ok=bb_ok, ties=sum(1 for a in pre for v in a if v == 0))


def check_point(inst, x):
    """Exact KKT certificate of Lemma 2 at x: returns the check_kkt dict plus proof invariants."""
    z, lam, info = certificate(inst, x)
    res = inst.qp.check_kkt(x, z, lam)
    res.update(info)
    res["ok"] = res["ok"] and info["min_s"] >= 1 and info["betabar_ok"]
    return res


def certify_interval(inst, lo=None, hi=None):
    """Exact proof that z*(x) = (h(x), F(x)) for EVERY x in [lo, hi] (scalar input).

    On each cell of the breakpoint refinement (output zeros included) the sign pattern of all
    pre-activations and outputs is constant in the interior; with that pattern, the candidate z and
    the multipliers of the proof are affine on the cell.  We check at both cell endpoints:
    stationarity, primal and dual feasibility, and, for every constraint, that the multiplier is
    zero at both endpoints or the slack is zero at both endpoints.  By affinity these then hold on
    the whole cell, so the KKT conditions (sufficient) hold for every x in [lo, hi]."""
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
            if not (res["primal"] and res["dual"] and res["stationarity"] and info["min_s"] >= 1):
                return False, dict(cell=i, x=x, res=res)
            data.append((lam, qp.slack([x], z)))
        (l0, s0), (l1, s1) = data
        for r in range(qp.n_c):
            if not ((l0[r] == 0 and l1[r] == 0) or (s0[r] == 0 and s1[r] == 0)):
                return False, dict(cell=i, row=r)
        n_cells += 1
    return True, dict(cells=n_cells, points=len(pts))


def theta(net, B0=1):
    """theta = max{1, B0, ||W_i||_abs, ||b_i||_inf : i <= D+1}"""
    return max([Fr(1), frac(B0)] + net.abs_norms() + [max(abs(v) for v in bl) for bl in net.b])


# ---------------------------------------------------------------------- Theorem 2
def pbar(net):
    """Pbar = sum_{l=1}^{D} prod_{i<=l} ||W_i||_abs (does not involve the output layer)."""
    tot, prod = Fr(0), Fr(1)
    for nrm in net.abs_norms()[:net.D]:
        prod *= nrm
        tot += prod
    return tot


def sandwich(net, kappa, lo=Fr(0), hi=Fr(1)):
    """Exact Lipschitz data on [lo, hi] (scalar input) of z*_kappa = (h_1..h_D, kappa F):
    LF = Lip(F) (p = 1) or LF2 = Lip(F)^2, Lh2 = Lip(h_{1:D})^2, L2 = L^2, LPi2 = L_Pi^2."""
    kappa = frac(kappa)
    tr = trace(net, lo, hi)
    hid = [[v for layer in range(net.D) for v in tr.hidden[layer][i]] for i in range(len(tr.pts))]
    sh = slopes(tr.pts, hid)
    sF = slopes(tr.pts, tr.out)
    LF2 = max(sum((v * v for v in s), Fr(0)) for s in sF)
    Lh2 = max(sum((v * v for v in s), Fr(0)) for s in sh)
    L2 = max(sum((v * v for v in a), Fr(0)) + kappa ** 2 * sum((v * v for v in b), Fr(0))
             for a, b in zip(sh, sF))
    return dict(LF2=LF2, Lh2=Lh2, L2=L2, LPi2=kappa ** 2 * LF2, Pbar=pbar(net), kappa=kappa,
                cells=len(tr.pts) - 1)


def size_bits(qp):
    """Encoding length of the form-(1) data (sum of Schrijver lengths of all entries)."""
    from .rational import bitlen
    tot = sum(bitlen(v) for r in qp.Q for v in r) + sum(bitlen(v) for r in qp.H for v in r)
    tot += sum(bitlen(v) for v in qp.f) + sum(bitlen(v) for r in qp.A for v in r)
    tot += sum(bitlen(v) for v in qp.b) + sum(bitlen(v) for r in qp.S for v in r)
    return tot
