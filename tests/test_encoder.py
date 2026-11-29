"""Lemma 3 (one-dimensional encoder, identity (9)) and its last claim (max formula) for homogenized
networks (Boolean witnesses)."""
import itertools
from fractions import Fraction as Fr

import pytest

from conftest import random_net, rng
from lipqp.encoder import build_encoder, encoder_formula, gc, gc_bits, atom
from lipqp.network import ReLUNet, compose
from lipqp.pwl import trace, slopes, lip_scalar


def test_gray_code():
    for n in range(1, 13):
        N = 1 << n
        assert sorted(gc(j) for j in range(N)) == list(range(N))          # bijection onto {0,1}^n
        for j in range(N):
            for k in range(1, n + 1):
                jb = lambda i: (j >> i) & 1
                assert gc_bits(j, n)[k - 1] == jb(k - 1) ^ jb(k)            # gc_k(j) = j_{k-1} xor j_k
                # I_j lies in the support S_k of r_k iff j mod 2^{k+1} in [2^{k-1}, 3 2^{k-1})
                assert gc_bits(j, n)[k - 1] == int((j % (1 << (k + 1))) in range(1 << (k - 1), 3 << (k - 1)))


@pytest.mark.parametrize("n", range(1, 9))
def test_encoder_structure(n):
    enc = build_encoder(n)
    net = enc.net
    assert net.D == n + 1                                              # n+1 hidden layers
    assert net.widths == [2 * l for l in range(1, n + 2)]              # 2l neurons in layer l
    assert net.N == (n + 1) * (n + 2)
    hidden = {w for Wl in net.W[:-1] for row in Wl for w in row if w}
    readout = {w for row in net.W[-1] for w in row if w}
    assert hidden <= {2, -4} and readout <= {1, -2}
    assert net.nonzero_weights() <= {-4, -2, 1, 2}                     # weights in {-4,-2,1,2}
    assert net.biases() <= {0, -1} and set(net.b[-1]) == {0}           # biases in {0,-1}
    assert net.abs_norms()[:-1] == [12 * l - 8 for l in range(1, n + 2)]


@pytest.mark.parametrize("n", range(1, 9))
def test_encoder_identity(n):
    """E_n(x) = T~_j(x) (gc(j), 1) on every I_j.  The trace points together with the grid 2^-(n+1) Z
    split [0,1] into cells on which both sides are affine; equality at all these points therefore
    proves the identity on the whole of [0,1]."""
    enc = build_encoder(n)
    grid = [Fr(i, 1 << (n + 1)) for i in range((1 << (n + 1)) + 1)]
    tr = trace(enc.net, 0, 1, extra=grid)
    for x, v in zip(tr.pts, tr.out):
        assert v == encoder_formula(n, x)
    assert set(grid) <= set(tr.pts)
    R = rng(n)
    for _ in range(30):                                                 # non-dyadic rationals
        x = Fr(R.randint(0, 10 ** 6), 10 ** 6 + R.choice([1, 3, 7]))
        assert enc.net([x]) == encoder_formula(n, x)
    assert lip_scalar(tr.pts, [[v[-1]] for v in tr.out]) == 2 ** (n + 1)   # Lip(T_{n+1})
    if n >= 2:                                                           # E_n = 0 off [0,1] (arXiv remark)
        for lo, hi in ((-1, 0), (1, 2)):
            assert all(all(t == 0 for t in v) for v in trace(enc.net, lo, hi).out)


def bias_free_phi(R, n):
    """random positively homogeneous network R^{n+1} -> R (no biases)"""
    return random_net(R, n + 1, [R.randint(1, 4) for _ in range(R.randint(1, 3))], 1, bias=False)


@pytest.mark.parametrize("n", range(1, 7))
def test_homogeneous_composition(n):
    """phi o E_n = phi(gc(j),1) T~_j on I_j; slopes are +-2^{n+1} phi(s,1);
    Lip = 2^{n+1} max_s |phi(s,1)|; max = max{0, max_s phi(s,1)}."""
    enc = build_encoder(n)
    R = rng(100 + n)
    for _ in range(6):
        phi = bias_free_phi(R, n)
        net = compose(phi, enc.net)
        assert net.D == n + 1 + phi.D
        vals = {j: phi(gc_bits(j, n) + [1])[0] for j in range(1 << n)}
        tr = trace(net, 0, 1, extra=[Fr(i, 1 << (n + 1)) for i in range((1 << (n + 1)) + 1)])
        for x, v in zip(tr.pts, tr.out):
            j, t = atom(n, x)
            assert v[0] == vals[j] * t
        for i, s in enumerate(slopes(tr.pts, tr.out)):
            j, _ = atom(n, (tr.pts[i] + tr.pts[i + 1]) / 2)
            assert abs(s[0]) == 2 ** (n + 1) * abs(vals[j])
        allv = [phi(list(s) + [1])[0] for s in itertools.product((0, 1), repeat=n)]
        assert lip_scalar(tr.pts, tr.out) == 2 ** (n + 1) * max(abs(v) for v in allv)
        assert max(v[0] for v in tr.out) == max(0, max(allv))


def homogenize(f):
    """Biases become weights on carriers t_l = ReLU(t_{l-1}), t_0 = t (homogenization)."""
    W, b = [], []
    d = f.d_in
    for l in range(f.D + 1):
        Wl = [list(row) + [bias] for row, bias in zip(f.W[l], f.b[l])]
        if l < f.D:
            Wl.append([Fr(0)] * (len(Wl[0]) - 1) + [Fr(1)])            # carrier
        W.append(Wl)
        b.append([Fr(0)] * len(Wl))
    return ReLUNet(W, b)


@pytest.mark.parametrize("n", range(1, 6))
def test_boolean_witnesses(n):
    """Last claim of Lemma 3 for homogenized random networks f:
    max_[0,1] fhat o E_n = max{0, max_{s in {0,1}^n} f(s)}."""
    enc = build_encoder(n)
    R = rng(200 + n)
    for _ in range(6):
        f = random_net(R, n, [R.randint(1, 4) for _ in range(R.randint(1, 3))], 1)
        fh = homogenize(f)
        for s in itertools.product((0, 1), repeat=n):
            assert fh(list(s) + [1]) == f(list(s))
        y = [Fr(R.randint(-9, 9), 4) for _ in range(n + 1)]
        lam = Fr(R.randint(0, 9), 7)
        assert fh([lam * v for v in y])[0] == lam * fh(y)[0]            # positive homogeneity
        tr = trace(compose(fh, enc.net), 0, 1)
        assert max(v[0] for v in tr.out) == max(0, max(f(list(s))[0] for s in
                                                         itertools.product((0, 1), repeat=n)))


def test_encoder_n3_data():
    """n = 3: chi_1, chi_2, chi_3 carry tents
    exactly on I_j for j in {1,2,5,6}, {2,3,4,5}, {4,5,6,7};
    Gray code labels gc_3 gc_2 gc_1 = 000,001,011,010,110,111,101,100; dashed ramps r_k = ReLU(2 T_{3-k} - 1)
    are the polylines (1/8,0)-(1/4,1)-(3/8,0), (5/8,0)-(3/4,1)-(7/8,0); (1/4,0)-(1/2,1)-(3/4,0); (1/2,0)-(1,1)."""
    n = 3
    enc = build_encoder(n)
    support = {k: {j for j in range(8) if gc_bits(j, n)[k - 1]} for k in (1, 2, 3)}
    assert support == {1: {1, 2, 5, 6}, 2: {2, 3, 4, 5}, 3: {4, 5, 6, 7}}
    assert ["".join(str(b) for b in reversed(gc_bits(j, n))) for j in range(8)] == \
        ["000", "001", "011", "010", "110", "111", "101", "100"]
    tr = trace(enc.net, 0, 1, extra=[Fr(i, 16) for i in range(17)])
    for x, v in zip(tr.pts, tr.out):                    # tents of height 1 (T~_j(I_j) = [0,1])
        j, t = atom(n, x)
        assert v == [b * t for b in gc_bits(j, n)] + [t] and t <= 1
    ramps = {1: [(Fr(1, 8), 0), (Fr(1, 4), 1), (Fr(3, 8), 0), (Fr(5, 8), 0), (Fr(3, 4), 1), (Fr(7, 8), 0)],
             2: [(Fr(1, 4), 0), (Fr(1, 2), 1), (Fr(3, 4), 0)], 3: [(Fr(1, 2), 0), (Fr(1), 1)]}
    for k, pts in ramps.items():
        layer = n - k + 1                                # r_k = c_{n-k+1}
        ic = enc.main[layer][1]
        for x, val in pts:
            assert enc.net.forward([x])[1][layer - 1][ic] == val
        for x in (Fr(0), Fr(1, 16), Fr(15, 16)):         # zero outside the dashed segments
            if not any(a < x < b for a, b in [(Fr(1, 8), Fr(3, 8)), (Fr(5, 8), Fr(7, 8))] if k == 1) and \
                    not (k == 2 and Fr(1, 4) < x < Fr(3, 4)) and not (k == 3 and x > Fr(1, 2)):
                assert enc.net.forward([x])[1][layer - 1][ic] == 0
