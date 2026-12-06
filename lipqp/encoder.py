"""Lemma 3 (Section V-A): Gray-code tent encoder E_n : [0, 1] -> R^(n + 1).

Using the tent map g(t) = ReLU(2t) - 2 ReLU(2t - 1) and T_k = g^{o k}, partition [0, 1] into
2^n subintervals I_j = [j 2^(-n), (j + 1) 2^(-n)]. On each I_j, T_tilde_j = T_{n+1}|_{I_j} is
a single tent of height 1 with slopes +/- 2^(n + 1), and gc(j) in {0, 1}^n is the reflected
Gray code with gc_k(j) = (j_{k-1} + j_k) mod 2 (j_n := 0). The encoder map (9) is
    E_n(x) = T_tilde_j(x) * (gc(j), 1) = (chi_1(x), ..., chi_n(x), T_{n+1}(x)),   x in I_j.

The network has n + 1 hidden layers (layer l holds l pairs (a, e), i.e., 2l neurons, for
(n + 1)(n + 2) hidden neurons total) and integer weights and biases in {-4, ..., 4}.
"""
from dataclasses import dataclass
from fractions import Fraction

from .network import SparseBuilder

Fr = Fraction


def g(t):
    """Tent map g(t) = ReLU(2t) - 2 ReLU(2t - 1) on [0, 1]."""
    t = Fr(t)
    return max(2 * t, Fr(0)) - 2 * max(2 * t - 1, Fr(0))


def T(k, t):
    """Iterated tent map T_k(t) = g(T_{k-1}(t)), with T_0(t) = t."""
    t = Fr(t)
    for _ in range(k):
        t = g(t)
    return t


def gc(j):
    """Reflected binary Gray code of j as an integer (bit k - 1 is gc_k(j))."""
    return j ^ (j >> 1)


def gc_bits(j, n):
    """Return [gc_1(j), ..., gc_n(j)] in {0, 1}^n (as in Section V-A and Fig. 1)."""
    v = gc(j)
    return [(v >> (k - 1)) & 1 for k in range(1, n + 1)]


def subinterval_tent(n, x):
    """Return (j, T_tilde_j(x)) for x in [0, 1], with j = 2^n - 1 at x = 1."""
    x = Fr(x)
    assert 0 <= x <= 1
    N = 1 << n
    j = min(int(x * N), N - 1)
    return j, (1 << (n + 1)) * min(x - Fr(j, N), Fr(j + 1, N) - x)


@dataclass
class Encoder:
    """Gray-code encoder E_n along with neuron indices in each hidden layer."""

    n: int
    net: object          # ReLUNet with n + 1 hidden layers and output (chi_1..chi_n, T_{n+1})
    builder: object      # SparseBuilder holding hidden layers 1..n+1
    main: dict           # main[l] = (idx_a, idx_e) of main tent pair in hidden layer l
    chain: dict          # chain[k][l] = (idx_a, idx_e) of bit k's pair in hidden layer l
    readout: dict        # readout[k] (1..n) -> chi_k dict; readout[n+1] -> T_{n+1} dict


def build_encoder(n):
    """Build the (n + 1)-hidden-layer ReLU network realizing E_n from the proof of Lemma 3."""
    assert n >= 1
    sb = SparseBuilder(1)
    main = {}
    chain = {k: {} for k in range(1, n + 1)}
    for l in range(1, n + 2):
        layer = []
        if l == 1:
            src = {0: 2}
        else:
            ia, ie = main[l - 1]
            src = {ia: 2, ie: -4}
        main[l] = (len(layer), len(layer) + 1)
        layer += [(dict(src), 0), (dict(src), -1)]
        for k in range(1, n + 1):
            start_layer = n - k + 2
            if l < start_layer:
                continue
            if l == start_layer:
                s = {main[l - 1][1]: 2}            # reads r_k = e_{n-k+1} = ReLU(2 T_{n-k} - 1)
            else:
                pa, pe = chain[k][l - 1]
                s = {pa: 2, pe: -4}
            chain[k][l] = (len(layer), len(layer) + 1)
            layer += [(dict(s), 0), (dict(s), -1)]
        sb.add_layer(layer)

    readout = {}
    out = []
    for k in range(1, n + 1):
        ia, ie = chain[k][n + 1]
        rd = {ia: 1, ie: -2}
        readout[k] = rd
        out.append((dict(rd), 0))                  # chi_k = a - 2 e
    ia, ie = main[n + 1]
    rd_t = {ia: 1, ie: -2}
    readout[n + 1] = rd_t
    out.append((dict(rd_t), 0))                    # T_{n+1} = a - 2 e
    sb.out = out
    return Encoder(n=n, net=sb.to_net(), builder=sb, main=main, chain=chain, readout=readout)


def encoder_formula(n, x):
    """Evaluate the right-hand side of (9): T_tilde_j(x) * (gc(j), 1) for x in [0, 1]."""
    j, t = subinterval_tent(n, x)
    return [b * t for b in gc_bits(j, n)] + [t]
