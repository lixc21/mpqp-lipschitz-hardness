"""Lemma 3 and Fig. 1 (Section V-A): Gray-code tent encoder E_n in (9)."""
import itertools
from fractions import Fraction as Fr

import pytest

from conftest import random_net, rng
from lipqp.encoder import build_encoder, encoder_formula, gc, gc_bits, subinterval_tent
from lipqp.network import compose
from lipqp.pwa import lip_scalar, slopes, trace


def test_gray_code_bijection_and_support():
    """Verify gc is a bijection onto {0, 1}^n and matches the modular interval characterization."""
    for n in range(1, 12):
        N = 1 << n
        assert sorted(gc(j) for j in range(N)) == list(range(N))
        for j in range(N):
            bits = gc_bits(j, n)
            for k in range(1, n + 1):
                bit_prev = (j >> (k - 1)) & 1
                bit_curr = (j >> k) & 1
                assert bits[k - 1] == (bit_prev ^ bit_curr)
                in_Sk = (j % (1 << (k + 1))) in range(1 << (k - 1), 3 << (k - 1))
                assert bits[k - 1] == int(in_Sk)


@pytest.mark.parametrize("n", range(1, 9))
def test_encoder_structure(n):
    """n + 1 hidden layers, width 2 l in layer l, (n+1)(n+2) hidden neurons, weights in {-4..4}."""
    enc = build_encoder(n)
    net = enc.net
    assert net.D == n + 1
    assert net.widths == [2 * l for l in range(1, n + 2)]
    assert net.N == (n + 1) * (n + 2)
    hidden_w = {w for Wl in net.W[:-1] for row in Wl for w in row if w}
    out_w = {w for row in net.W[-1] for w in row if w}
    assert hidden_w <= {2, -4}
    assert out_w <= {1, -2}
    assert net.biases() <= {0, -1}
    assert set(net.b[-1]) == {0}


@pytest.mark.parametrize("n", range(1, 9))
def test_encoder_identity(n):
    """Verify E_n(x) = T_tilde_j(x) * (gc(j), 1) on every point of [0, 1] via breakpoint trace."""
    enc = build_encoder(n)
    grid = [Fr(i, 1 << (n + 1)) for i in range((1 << (n + 1)) + 1)]
    tr = trace(enc.net, 0, 1, extra=grid)
    assert tr.pts == grid  # no extra breakpoints strictly inside any half-subinterval
    for x, v in zip(tr.pts, tr.out):
        assert v == encoder_formula(n, x)

    R = rng(n)
    for _ in range(30):
        x = Fr(R.randint(0, 10 ** 6), 10 ** 6 + R.choice([1, 3, 7]))
        assert enc.net([x]) == encoder_formula(n, x)
    assert lip_scalar(tr.pts, [[v[-1]] for v in tr.out]) == 1 << (n + 1)


@pytest.mark.parametrize("n", range(1, 7))
def test_zero_bias_composition(n):
    """Composing any zero-bias network psi with E_n gives psi(gc(j), 1) * T_tilde_j on each I_j."""
    enc = build_encoder(n)
    R = rng(100 + n)
    for _ in range(5):
        widths = [R.randint(1, 4) for _ in range(R.randint(1, 2))]
        psi = random_net(R, n + 1, widths, 1, bias=False)
        net = compose(psi, enc.net)
        assert net.D == n + 1 + psi.D
        vals = {j: psi(gc_bits(j, n) + [1])[0] for j in range(1 << n)}
        grid = [Fr(i, 1 << (n + 1)) for i in range((1 << (n + 1)) + 1)]
        tr = trace(net, 0, 1, extra=grid)
        for x, v in zip(tr.pts, tr.out):
            j, t = subinterval_tent(n, x)
            assert v[0] == vals[j] * t
        for i, sl in enumerate(slopes(tr.pts, tr.out)):
            j, _ = subinterval_tent(n, (tr.pts[i] + tr.pts[i + 1]) / 2)
            assert abs(sl[0]) == (1 << (n + 1)) * abs(vals[j])
        all_v = [psi(list(s) + [1])[0] for s in itertools.product((0, 1), repeat=n)]
        assert lip_scalar(tr.pts, tr.out) == (1 << (n + 1)) * max(abs(v) for v in all_v)


def test_fig1_encoder_n3():
    """Verify the n = 3 encoder plotted in Fig. 1 of the paper."""
    n = 3
    enc = build_encoder(n)
    labels = ["".join(str(b) for b in gc_bits(j, n)) for j in range(8)]
    assert labels == ["000", "100", "110", "010", "011", "111", "101", "001"]
    support = {k: {j for j in range(8) if gc_bits(j, n)[k - 1]} for k in (1, 2, 3)}
    assert support == {1: {1, 2, 5, 6}, 2: {2, 3, 4, 5}, 3: {4, 5, 6, 7}}
    # Check intermediate ramp outputs r_k = e_{n-k+1} = ReLU(2 T_{3-k} - 1)
    ramps = {
        1: [(Fr(1, 8), 0), (Fr(1, 4), 1), (Fr(3, 8), 0), (Fr(5, 8), 0), (Fr(3, 4), 1), (Fr(7, 8), 0)],
        2: [(Fr(1, 4), 0), (Fr(1, 2), 1), (Fr(3, 4), 0)],
        3: [(Fr(1, 2), 0), (Fr(1), 1)],
    }
    for k, pts in ramps.items():
        layer = n - k + 1
        ie = enc.main[layer][1]
        for x, val in pts:
            assert enc.net.forward([x])[1][layer - 1][ie] == val
