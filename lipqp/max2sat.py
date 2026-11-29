"""Lemma 4 (MAX-2SAT networks F_C and H_{C,k}; lem:max2sat, Sec. V-B), built layer by layer on
top of the one-dimensional encoder of Lemma 3 (lem:encoder), and an exact check of the lemma.
Standard library only:
    python lipqp/max2sat.py
Clauses are random pairs of literals, including l'=l and {s_i, not s_i}; plus the
10-clause gadget of Garey-Johnson-Stockmeyer.

Network (layer by layer, as in the proofs of Lemmas 3 and 4):
  hidden layers 1..n+1 : encoder E_n = (chi_1..chi_n, T_{n+1}) as pairs (a,e)
  hidden layer n+2     : per clause l or l':  ReLU(y_l), ReLU(y_l' - y_l)  (zero if l'=l)
                         [H only] 2k-1 copies of ReLU(y_{n+1})
  hidden layer n+3     : [H only] ReLU(2*sum(clause neurons) - sum(copies))
  y_l = y_i (l = s_i) or y_{n+1} - y_i (l = not s_i), y = E_n(x).

Checks, for every instance:
  (0) all nonzero weights in {+-1,+-2,+-4}, all biases in {0,-1};
  (1) no hidden pre-activation changes sign strictly inside any cell of the grid
      2^{-(n+1)} Z on [0,1]  => the network is affine on each cell (exact proof
      for this instance), so grid slopes are all slopes;
  (2) on I_j: F = q(gc(j)) * T_{n+1}  at all grid points;
  (3) Lip_[0,1](F) = 2^{n+1} * MAX2SAT(phi);
  (4) Lip_[0,1](H_k) = 2^{n+1} * max(0, 2*MAX2SAT - 2k + 1) for the tested k;
  (5) depth n+2 (F) or n+3 (H); 2l neurons in layer l <= n+1; widths as in Lemma 4;
  (6) H_k is positive somewhere on [0,1] iff MAX2SAT >= k.
"""
from fractions import Fraction as Fr
import itertools
import random
import sys


def relu(t):
    return t if t > 0 else Fr(0)


def build_encoder(n):
    """Return list of hidden layers; each layer = list of neurons (weights dict, bias).
    Neuron inputs refer to indices of the previous layer ('x' for layer 1).
    Also return readout: dict name -> {index_in_last_layer: weight}."""
    layers = []
    # layer 1: main pair only
    layers.append([({'x': Fr(2)}, Fr(0)), ({'x': Fr(2)}, Fr(-1))])
    main = (0, 1)              # indices of (a_l, e_l) in current layer
    chains = {}                # k -> (idx_a, idx_e) of its latest pair
    for ell in range(2, n + 2):
        prev_main = main
        layer = []
        # main pair: reads 2T_{l-1} = 2a - 4e
        w = {prev_main[0]: Fr(2), prev_main[1]: Fr(-4)}
        layer.append((dict(w), Fr(0)))
        layer.append((dict(w), Fr(-1)))
        new_main = (0, 1)
        new_chains = {}
        # continuing chains
        for k, (ia, ie) in sorted(chains.items()):
            w = {ia: Fr(2), ie: Fr(-4)}
            layer.append((dict(w), Fr(0)))
            layer.append((dict(w), Fr(-1)))
            new_chains[k] = (len(layer) - 2, len(layer) - 1)
        # chain k starts in layer n-k+2, reading r_k = e_{n-k+1} = prev main e
        k = n - ell + 2
        if 1 <= k <= n:
            w = {prev_main[1]: Fr(2)}
            layer.append((dict(w), Fr(0)))
            layer.append((dict(w), Fr(-1)))
            new_chains[k] = (len(layer) - 2, len(layer) - 1)
        layers.append(layer)
        main, chains = new_main, new_chains
    assert len(layers) == n + 1
    for ell, layer in enumerate(layers, 1):
        assert len(layer) == 2 * ell, (ell, len(layer))
    assert sorted(chains) == list(range(1, n + 1))
    # readouts y_1..y_n = chi_k, y_{n+1} = T_{n+1}; each = a - 2e
    readout = {}
    for k, (ia, ie) in chains.items():
        readout[k] = {ia: Fr(1), ie: Fr(-2)}
    readout[n + 1] = {main[0]: Fr(1), main[1]: Fr(-2)}
    return layers, readout


def add(d, e, c=Fr(1)):
    out = dict(d)
    for key, v in e.items():
        out[key] = out.get(key, Fr(0)) + c * v
    return {key: v for key, v in out.items() if v != 0}


def literal(lit, readout, n):
    i, neg = lit                    # variable index 1..n, negated?
    if not neg:
        return dict(readout[i])
    return add(readout[n + 1], readout[i], Fr(-1))


def build_net(n, clauses, k=None):
    layers, readout = build_encoder(n)
    clause_layer = []
    for cl in clauses:
        l1 = literal(cl[0], readout, n)
        clause_layer.append((l1, Fr(0)))
        if cl[-1] != cl[0]:          # as in the proof: no second neuron if l' = l
            l2 = literal(cl[-1], readout, n)
            clause_layer.append((add(l2, l1, Fr(-1)), Fr(0)))
    nclause = len(clause_layer)
    if k is not None:
        for _ in range(2 * k - 1):
            clause_layer.append((dict(readout[n + 1]), Fr(0)))
    layers.append(clause_layer)
    if k is None:
        out = {i: Fr(1) for i in range(nclause)}
    else:
        w = {i: Fr(2) for i in range(nclause)}
        for i in range(nclause, len(clause_layer)):
            w[i] = Fr(-1)
        layers.append([(w, Fr(0))])
        out = {0: Fr(1)}
    return layers, out


def forward(layers, out, x, record=None):
    h = None
    for li, layer in enumerate(layers):
        new = []
        for ni, (w, b) in enumerate(layer):
            if li == 0:
                p = w['x'] * x + b
            else:
                p = sum((c * h[j] for j, c in w.items()), Fr(0)) + b
            if record is not None:
                record.append(p)
            new.append(relu(p))
        h = new
    return sum((c * h[j] for j, c in out.items()), Fr(0))


def T(m, x):
    for _ in range(m):
        x = 2 * x if x <= Fr(1, 2) else 2 - 2 * x
    return x


def gc(j, n):
    return [((j >> (k - 1)) & 1) ^ ((j >> k) & 1) for k in range(1, n + 1)]


def q(s, clauses):
    cnt = 0
    for cl in clauses:
        if any((s[i - 1] == 0) if neg else (s[i - 1] == 1) for i, neg in cl):
            cnt += 1
    return cnt


def check(n, clauses, ks):
    m = len(clauses)
    best = max(q(list(s), clauses) for s in itertools.product([0, 1], repeat=n))
    N = 2 ** (n + 1)
    grid = [Fr(i, N) for i in range(N + 1)]
    results = {}
    for k in [None] + ks:
        layers, out = build_net(n, clauses, k)
        # (0) weights and biases
        for layer in layers:
            for w, b in layer:
                assert all(v in (-4, -2, -1, 1, 2, 4) for v in w.values()), w
                assert b in (0, -1)
        assert all(v in (-4, -2, -1, 1, 2, 4) for v in out.values())
        vals, recs = [], []
        for x in grid:
            r = []
            vals.append(forward(layers, out, x, r))
            recs.append(r)
        # (1) affine on every grid cell
        for t in range(N):
            for p0, p1 in zip(recs[t], recs[t + 1]):
                assert not (p0 > 0 and p1 < 0) and not (p0 < 0 and p1 > 0), \
                    ("kink inside cell", n, k, t)
        slopes = [abs((vals[t + 1] - vals[t]) * N) for t in range(N)]
        lip = max(slopes)
        if k is None:
            # (2) identity on each atomic interval I_j = [2j, 2j+2] / N
            for t, x in enumerate(grid):
                j = min(t // 2, 2 ** n - 1)
                cand = [j] if t % 2 else [jj for jj in (t // 2 - 1, t // 2) if 0 <= jj < 2 ** n]
                for jj in cand:
                    assert vals[t] == q(gc(jj, n), clauses) * T(n + 1, x), (n, t, jj)
            # (3)
            assert lip == 2 ** (n + 1) * best, (lip, best)
        else:
            # (4)
            assert lip == 2 ** (n + 1) * max(0, 2 * best - 2 * k + 1), (k, lip, best)
            # (6) positive somewhere on [0,1] iff MAX2SAT >= k (max of a PL function with
            #     kinks on the grid is attained on the grid)
            assert (max(vals) > 0) == (best >= k), (k, max(vals), best)
        # (5) depth and widths as stated in the lemma
        m = len(clauses)
        assert len(layers) == (n + 2 if k is None else n + 3)
        for ell in range(1, n + 2):
            assert len(layers[ell - 1]) == 2 * ell
        assert len(layers[n + 1]) <= (2 * m if k is None else 2 * m + 2 * k - 1)
        if k is not None:
            assert len(layers[n + 2]) == 1
        results[k] = lip
    return best, results


def random_instance(n, m, rng):
    clauses = []
    for _ in range(m):
        i, j = rng.randint(1, n), rng.randint(1, n)   # same variable allowed
        clauses.append(((i, rng.random() < 0.5), (j, rng.random() < 0.5)))
    return clauses


def main():
    rng = random.Random(20261128)
    count = 0
    for n in range(1, 8):
        for trial in range(25 if n <= 4 else (8 if n <= 6 else 4)):
            m = rng.randint(1, 3 * n + 2)
            clauses = random_instance(n, m, rng)
            ks = sorted(set([1, m] + [rng.randint(1, m) for _ in range(2)]))
            best, res = check(n, clauses, ks)
            count += 1
    # GJS-style gadget instance: 10 clauses from (a or b or c)
    a, b, c, d = 1, 2, 3, 4
    gjs = [((a, False),), ((b, False),), ((c, False),), ((d, False),),
           ((a, True), (b, True)), ((a, True), (c, True)), ((b, True), (c, True)),
           ((a, False), (d, True)), ((b, False), (d, True)), ((c, False), (d, True))]
    best, res = check(4, gjs, list(range(1, 11)))
    assert best == 7, best
    count += 1
    print(f"OK: {count} instances, n=1..7, all checks (0)-(6) passed; GJS gadget MAX2SAT=7")


if __name__ == '__main__':
    sys.exit(main())
