"""ReLU networks with exact rational data (paper, Sec. IV-A).

A network F: R^d -> R^p with D hidden layers computes
    h_0 = x,  h_l = ReLU(W_l h_{l-1} + b_l)  (l = 1..D),  F(x) = W_{D+1} h_D + b_{D+1}.
`ReLUNet.W[l-1]` is W_l and `ReLUNet.b[l-1]` is b_l (l = 1..D+1).
"""
from fractions import Fraction

from .rational import frac

Fr = Fraction


def _num(v):
    """Store integral weights as int (faster Fraction arithmetic), others as Fraction."""
    v = frac(v)
    return v.numerator if v.denominator == 1 else v


class ReLUNet:
    def __init__(self, weights, biases):
        assert len(weights) == len(biases) >= 1
        self.W = [[[frac(w) for w in row] for row in Wl] for Wl in weights]
        self.b = [[frac(v) for v in bl] for bl in biases]
        for l in range(len(self.W)):
            assert len(self.W[l]) == len(self.b[l]), "W_l and b_l have different heights"
            if l > 0:
                assert all(len(row) == len(self.W[l - 1]) for row in self.W[l]), "dimension mismatch"
        self._rows = None

    # ------------------------------------------------------------------ structure
    @property
    def D(self):
        """number of hidden layers"""
        return len(self.W) - 1

    @property
    def d_in(self):
        return len(self.W[0][0])

    @property
    def p(self):
        return len(self.W[-1])

    @property
    def widths(self):
        return [len(self.W[l]) for l in range(self.D)]

    @property
    def N(self):
        """number of hidden neurons"""
        return sum(self.widths)

    def abs_norms(self):
        """[||W_1||_abs, ..., ||W_{D+1}||_abs], ||W||_abs = sum_ij |w_ij|"""
        return [sum((abs(w) for row in Wl for w in row), Fr(0)) for Wl in self.W]

    def nonzero_weights(self):
        return {w for Wl in self.W for row in Wl for w in row if w != 0}

    def biases(self):
        return {v for bl in self.b for v in bl}

    def nnz(self, l):
        """number of nonzero entries of W_l (1-based l)"""
        return sum(1 for row in self.W[l - 1] for w in row if w != 0)

    def scaled(self, kappa):
        """The network kappa*F: output layer (W_{D+1}, b_{D+1}) multiplied by kappa."""
        kappa = frac(kappa)
        W = [Wl for Wl in self.W[:-1]] + [[[kappa * w for w in row] for row in self.W[-1]]]
        b = [bl for bl in self.b[:-1]] + [[kappa * v for v in self.b[-1]]]
        return ReLUNet(W, b)

    # ------------------------------------------------------------------ evaluation
    def sparse_rows(self):
        if self._rows is None:
            self._rows = [[([(j, _num(w)) for j, w in enumerate(row) if w != 0], _num(bias))
                           for row, bias in zip(Wl, bl)] for Wl, bl in zip(self.W, self.b)]
        return self._rows

    def affine(self, l, v):
        """W_{l+1} v + b_{l+1} (0-based layer index l = 0..D)."""
        out = []
        for row, bias in self.sparse_rows()[l]:
            acc = Fr(bias)
            for j, w in row:
                vj = v[j]
                if vj:
                    acc += w * vj
            out.append(acc)
        return out

    def forward(self, x):
        """Exact evaluation.  Returns (pre-activations [a_1..a_D], hidden [h_1..h_D], F(x))."""
        h = [frac(v) for v in x]
        pre, hidden = [], []
        for l in range(self.D):
            a = self.affine(l, h)
            h = [v if v > 0 else Fr(0) for v in a]
            pre.append(a)
            hidden.append(h)
        return pre, hidden, self.affine(self.D, h)

    def __call__(self, x):
        return self.forward(x)[2]


def relu(v):
    return [t if t > 0 else Fr(0) for t in v]


class SparseBuilder:
    """Helper to write a network neuron by neuron: a neuron is ({index in previous layer: weight}, bias)."""

    def __init__(self, d_in):
        self.d_in = d_in
        self.layers = []
        self.out = []

    def add_layer(self, neurons):
        self.layers.append(list(neurons))
        return len(self.layers)

    def width(self, l):
        """width of hidden layer l (1-based); l = 0 is the input"""
        return self.d_in if l == 0 else len(self.layers[l - 1])

    def to_net(self):
        dims = [self.d_in] + [len(L) for L in self.layers]
        W, b = [], []
        for l, L in enumerate(self.layers + [self.out]):
            Wl = [[Fr(0)] * dims[l] for _ in L]
            for i, (wd, bias) in enumerate(L):
                for j, w in wd.items():
                    Wl[i][j] = Fr(w)
            W.append(Wl)
            b.append([Fr(bias) for (_, bias) in L])
        return ReLUNet(W, b)


def compose(outer, inner):
    """The network outer o inner, obtained by merging inner's affine output layer into outer's
    first hidden layer (no extra layer).  Requires outer.D >= 1."""
    assert outer.d_in == inner.p and outer.D >= 1
    Wo, bo = outer.W[0], outer.b[0]
    Wi, bi = inner.W[-1], inner.b[-1]
    W1 = [[sum((w * Wi[k][j] for k, w in enumerate(row) if w), Fr(0)) for j in range(len(Wi[0]))]
          for row in Wo]
    b1 = [bias + sum((w * bi[k] for k, w in enumerate(row) if w), Fr(0)) for row, bias in zip(Wo, bo)]
    return ReLUNet(inner.W[:-1] + [W1] + outer.W[1:], inner.b[:-1] + [b1] + outer.b[1:])
