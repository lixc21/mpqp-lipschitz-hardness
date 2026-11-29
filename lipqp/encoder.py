"""Lemma 3 (one-dimensional encoder, Sec. V-A).

g(t) = ReLU(2t) - 2 ReLU(2t - 1),  T_k = g^{o k},  I_j = [j 2^-n, (j+1) 2^-n],
T~_j = T_{n+1}|_{I_j} (atomic tent),  gc_k(j) = j_{k-1} XOR j_k  (reflected Gray code).

E_n = (chi_1, ..., chi_n, T_{n+1}) : R -> R^{n+1} with n+1 hidden layers, built as in the
proof of Lemma 3: hidden layer l (= 1..n+1) holds the main pair
    a_l = ReLU(2 T_{l-1}),  c_l = ReLU(2 T_{l-1} - 1)      (so T_l = a_l - 2 c_l),
read from x (weight 2) for l = 1 and from (a_{l-1}, c_{l-1}) with weights (2, -4) otherwise;
for bit k (= 1..n), the ramp r_k := c_{n-k+1} = ReLU(2 T_{n-k} - 1) of the main chain feeds
k tent pairs in layers n-k+2..n+1 (first pair: weight 2 on r_k; later pairs: (2, -4) on the
previous pair), and chi_k := T_k(r_k) is read out as a - 2c from its pair in layer n+1.
Layer l thus holds l pairs (2l neurons); hidden weights are in {2, -4}, readout weights in
{1, -2}, biases in {0, -1}.
"""
from dataclasses import dataclass
from fractions import Fraction

from .network import SparseBuilder

Fr = Fraction


def g(t):
    t = Fr(t)
    return max(2 * t, Fr(0)) - 2 * max(2 * t - 1, Fr(0))


def T(k, t):
    t = Fr(t)
    for _ in range(k):
        t = g(t)
    return t


def gc(j):
    """reflected Gray code of j as an integer: bit k-1 is gc_k(j) = j_{k-1} XOR j_k"""
    return j ^ (j >> 1)


def gc_bits(j, n):
    """(gc_1(j), ..., gc_n(j))"""
    v = gc(j)
    return [(v >> (k - 1)) & 1 for k in range(1, n + 1)]


def atom(n, x):
    """(j, T~_j(x)) for x in [0,1]: the atomic interval index (j = 2^n - 1 at x = 1) and the
    atomic tent value 2^{n+1} dist(x, 2^-n Z)."""
    x = Fr(x)
    N = 1 << n
    j = min(int(x * N), N - 1)
    return j, (1 << (n + 1)) * min(x - Fr(j, N), Fr(j + 1, N) - x)


@dataclass
class Encoder:
    n: int
    net: object          # ReLUNet (hidden layers 1..n+1, output (chi_1..chi_n, T_{n+1}))
    builder: object      # SparseBuilder (to append layers, e.g. the MAX-CUT networks of maxcut.py)
    main: dict           # main[l] = (index of a_l, index of c_l) in hidden layer l
    chain: dict          # chain[k][l] = (index of a, index of c) of bit k's pair in layer l


def build_encoder(n):
    assert n >= 1
    sb = SparseBuilder(1)
    main = {}
    chain = {k: {} for k in range(1, n + 1)}
    for l in range(1, n + 2):
        L = []
        if l == 1:
            src = {0: 2}
        else:
            ia, ic = main[l - 1]
            src = {ia: 2, ic: -4}
        main[l] = (len(L), len(L) + 1)
        L += [(dict(src), 0), (dict(src), -1)]
        for k in range(1, n + 1):
            first = n - k + 2
            if l < first:
                continue
            if l == first:
                s = {main[l - 1][1]: 2}          # reads r_k = c_{n-k+1}
            else:
                pa, pc = chain[k][l - 1]
                s = {pa: 2, pc: -4}
            chain[k][l] = (len(L), len(L) + 1)
            L += [(dict(s), 0), (dict(s), -1)]
        sb.add_layer(L)
    out = []
    for k in range(1, n + 1):
        ia, ic = chain[k][n + 1]
        out.append(({ia: 1, ic: -2}, 0))           # chi_k
    ia, ic = main[n + 1]
    out.append(({ia: 1, ic: -2}, 0))               # T_{n+1}
    sb.out = out
    return Encoder(n=n, net=sb.to_net(), builder=sb, main=main, chain=chain)


def encoder_formula(n, x):
    """Right-hand side of (9) (eq:enc): T~_j(x) (gc(j), 1) for x in I_j (x in [0,1])."""
    j, t = atom(n, x)
    return [b * t for b in gc_bits(j, n)] + [t]
