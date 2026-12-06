"""Definition 2 and Lemma 4 (Section V-A): scalar-input MAX-2SAT network F_{C,k}.

A MAX-2SAT formula C is a list of m two-literal clauses (l, l'), where l' = l is allowed.
Each literal is encoded as a pair (var_index, negated) with 1 <= var_index <= n and negated
a bool: (i, False) represents s_i and (i, True) represents not s_i.

Given (C, k) with 1 <= k <= m, `build_max2sat_net(n, clauses, k)` stacks two zero-bias hidden
layers on top of the Gray-code encoder E_n of Lemma 3 (`lipqp.encoder.build_encoder`), merging
E_n's affine readout directly into layer n + 2:
  - Hidden layer n + 2: for each clause (l, l'), ReLU(chi_l) and (if l' != l) ReLU(chi_{l'} - chi_l),
    plus 2 k - 1 copies of ReLU(T_{n+1}) (keeping all weights in {-4, ..., 4}).
  - Hidden layer n + 3: one neuron ReLU(2 * sum(clause neurons) - sum(copies)).
  - Output layer: passes that single neuron through with weight 1 and bias 0.

The resulting network F_{C,k} : [0, 1] -> R has n + 3 hidden layers, at most
(n + 1)(n + 2) + 4 m hidden neurons, integer weights and biases in {-4, ..., 4}, and satisfies
    Lip(F_{C,k}) = 2^(n + 1) * max{0, 2 * MAX2SAT(C) - 2 k + 1},
which equals 0 if MAX2SAT(C) < k and is at least 2^(n + 1) if MAX2SAT(C) >= k.
"""
import itertools

from .encoder import build_encoder
from .network import SparseBuilder


def _validate_clauses(n, clauses):
    assert n >= 1, "n must be at least 1"
    for cl in clauses:
        assert len(cl) == 2, f"each MAX-2SAT clause must have two literals, got {cl!r}"
        for var, neg in cl:
            assert 1 <= var <= n and isinstance(neg, bool), f"invalid literal {(var, neg)!r}"


def _lincomb(d1, d2, coeff=1):
    out = dict(d1)
    for idx, val in d2.items():
        out[idx] = out.get(idx, 0) + coeff * val
    return {idx: val for idx, val in out.items() if val != 0}


def _literal_weights(lit, readout, n):
    var, neg = lit
    if not neg:
        return dict(readout[var])
    return _lincomb(readout[n + 1], readout[var], coeff=-1)


def count_satisfied(assignment, clauses):
    """Number of clauses in `clauses` satisfied by Boolean vector `assignment` in {0, 1}^n."""
    total = 0
    for cl in clauses:
        if any((assignment[i - 1] == 0) if neg else (assignment[i - 1] == 1) for i, neg in cl):
            total += 1
    return total


def max2sat_value(n, clauses):
    """Exact maximum number of satisfiable clauses MAX2SAT(C) by enumeration over {0, 1}^n."""
    _validate_clauses(n, clauses)
    return max(count_satisfied(s, clauses) for s in itertools.product((0, 1), repeat=n))


def build_max2sat_net(n, clauses, k):
    """Construct the scalar-input ReLU network F_{C,k} : [0, 1] -> R of Lemma 4 as a ReLUNet."""
    _validate_clauses(n, clauses)
    m = len(clauses)
    assert 1 <= k <= m, f"threshold k must lie in 1..{m}, got {k}"

    enc = build_encoder(n)
    readout = enc.readout
    sb = SparseBuilder(1)
    for layer in enc.builder.layers:
        sb.add_layer(layer)

    # Hidden layer n + 2 (zero biases): clause neurons plus 2k - 1 copies of ReLU(T_{n+1})
    clause_layer = []
    for l1, l2 in clauses:
        w1 = _literal_weights(l1, readout, n)
        clause_layer.append((w1, 0))
        if l2 != l1:
            w2 = _literal_weights(l2, readout, n)
            clause_layer.append((_lincomb(w2, w1, coeff=-1), 0))
    n_clause_neurons = len(clause_layer)
    for _ in range(2 * k - 1):
        clause_layer.append((dict(readout[n + 1]), 0))
    sb.add_layer(clause_layer)

    # Hidden layer n + 3 (one neuron, zero bias) and identity output layer
    thr_weights = {i: 2 for i in range(n_clause_neurons)}
    for i in range(n_clause_neurons, len(clause_layer)):
        thr_weights[i] = -1
    sb.add_layer([(thr_weights, 0)])
    sb.out = [({0: 1}, 0)]
    return sb.to_net()


def random_formula(n, m, rng, require_all_vars=False):
    """Sample a random list of m two-literal clauses over n variables (l' = l allowed)."""
    assert n >= 1 and m >= 1
    if require_all_vars:
        assert n <= 2 * m, "cannot cover n variables with fewer than n/2 two-literal clauses"
    while True:
        clauses = [
            ((rng.randint(1, n), rng.random() < 0.5), (rng.randint(1, n), rng.random() < 0.5))
            for _ in range(m)
        ]
        if not require_all_vars:
            return clauses
        used = {v for cl in clauses for v, _ in cl}
        if len(used) == n:
            return clauses


def gjs_formula():
    """The 4-variable, 10-clause MAX-2SAT formula from Garey, Johnson, and Stockmeyer (1976)
    representing one 3SAT clause (a or b or c) with auxiliary variable d; MAX2SAT = 7."""
    a, b, c, d = 1, 2, 3, 4
    return [
        ((a, False), (a, False)),
        ((b, False), (b, False)),
        ((c, False), (c, False)),
        ((d, False), (d, False)),
        ((a, True), (b, True)),
        ((a, True), (c, True)),
        ((b, True), (c, True)),
        ((a, False), (d, True)),
        ((b, False), (d, True)),
        ((c, False), (d, True)),
    ]
