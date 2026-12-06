"""ReLU networks with exact rational weights and biases (Section IV-A).

A network F : [0, 1]^d -> R^p with D >= 1 nonempty hidden layers computes, from h_0 = x,
    h_l = ReLU(W_l h_{l-1} + b_l)  (l = 1, ..., D),     F(x) = W_{D+1} h_D + b_{D+1},
where ReLU(t) = max{t, 0} acts entrywise. In `ReLUNet`, `W[l - 1]` is W_l and `b[l - 1]` is b_l.
"""
from fractions import Fraction

from .rational import bitlen, frac

Fr = Fraction


def _compact(v):
    """Store integer values as Python int (faster arithmetic with Fractions)."""
    v = frac(v)
    return v.numerator if v.denominator == 1 else v


class ReLUNet:
    """Feedforward ReLU network with exact rational weights and biases."""

    def __init__(self, weights, biases):
        assert len(weights) == len(biases) >= 2, "network must have at least one hidden layer"
        self.W = [[[frac(w) for w in row] for row in Wl] for Wl in weights]
        self.b = [[frac(v) for v in bl] for bl in biases]
        for l, (Wl, bl) in enumerate(zip(self.W, self.b)):
            assert len(Wl) >= 1, f"layer {l + 1} must be nonempty"
            assert len(Wl) == len(bl), "weight matrix and bias vector row counts differ"
            if l == 0:
                d_in = len(Wl[0])
                assert d_in >= 1 and all(len(row) == d_in for row in Wl), "inconsistent input size"
            else:
                prev = len(self.W[l - 1])
                assert all(len(row) == prev for row in Wl), "adjacent layer dimension mismatch"
        self._rows = None

    @property
    def D(self):
        """Number of hidden layers."""
        return len(self.W) - 1

    @property
    def d_in(self):
        """Input dimension d."""
        return len(self.W[0][0])

    @property
    def p(self):
        """Output dimension p."""
        return len(self.W[-1])

    @property
    def widths(self):
        """List of hidden layer widths [n_1, ..., n_D]."""
        return [len(self.W[l]) for l in range(self.D)]

    @property
    def N(self):
        """Total number of hidden neurons."""
        return sum(self.widths)

    def abs_norms(self):
        """Return [||W_1||_abs, ..., ||W_{D+1}||_abs], where ||W||_abs = sum_{i,j} |w_{ij}|."""
        return [sum((abs(w) for row in Wl for w in row), Fr(0)) for Wl in self.W]

    def encoding_size(self):
        """Total binary encoding length size(F) of all weights and biases (Section IV-A)."""
        return sum(bitlen(w) for Wl in self.W for row in Wl for w in row) + sum(
            bitlen(v) for bl in self.b for v in bl
        )

    def nonzero_weights(self):
        return {w for Wl in self.W for row in Wl for w in row if w != 0}

    def biases(self):
        return {v for bl in self.b for v in bl}

    def nnz(self, l):
        """Number of nonzero entries in W_l (1-based index l = 1, ..., D + 1)."""
        return sum(1 for row in self.W[l - 1] for w in row if w != 0)

    def scaled(self, kappa):
        """Return kappa * F obtained by scaling only the output layer (W_{D+1}, b_{D+1}) by kappa."""
        kappa = frac(kappa)
        W = [Wl for Wl in self.W[:-1]] + [[[kappa * w for w in row] for row in self.W[-1]]]
        b = [bl for bl in self.b[:-1]] + [[kappa * v for v in self.b[-1]]]
        return ReLUNet(W, b)

    def sparse_rows(self):
        if self._rows is None:
            self._rows = [
                [
                    ([(j, _compact(w)) for j, w in enumerate(row) if w != 0], _compact(bias))
                    for row, bias in zip(Wl, bl)
                ]
                for Wl, bl in zip(self.W, self.b)
            ]
        return self._rows

    def affine(self, l, v):
        """Evaluate W_{l+1} v + b_{l+1} (0-based layer index l = 0, ..., D)."""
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
        """Exact forward pass. Returns (pre_activations [1..D], hidden_outputs [1..D], F(x))."""
        h = [frac(v) for v in x]
        assert len(h) == self.d_in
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
    """Entrywise ReLU(t) = max{t, 0}."""
    return [t if t > 0 else Fr(0) for t in v]


class SparseBuilder:
    """Helper for constructing a ReLUNet neuron by neuron from sparse weight dicts."""

    def __init__(self, d_in):
        self.d_in = d_in
        self.layers = []
        self.out = []

    def add_layer(self, neurons):
        self.layers.append(list(neurons))
        return len(self.layers)

    def width(self, l):
        """Width of layer l (1-based; l = 0 is the input dimension)."""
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
    """Return outer o inner by absorbing inner's affine output layer into outer's first hidden layer.

    Produces a feedforward ReLU network with inner.D + outer.D hidden layers.
    """
    assert outer.d_in == inner.p and outer.D >= 1
    Wo, bo = outer.W[0], outer.b[0]
    Wi, bi = inner.W[-1], inner.b[-1]
    W1 = [
        [sum((w * Wi[k][j] for k, w in enumerate(row) if w), Fr(0)) for j in range(len(Wi[0]))]
        for row in Wo
    ]
    b1 = [
        bias + sum((w * bi[k] for k, w in enumerate(row) if w), Fr(0))
        for row, bias in zip(Wo, bo)
    ]
    return ReLUNet(inner.W[:-1] + [W1] + outer.W[1:], inner.b[:-1] + [b1] + outer.b[1:])
