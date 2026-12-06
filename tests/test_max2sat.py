"""Definition 2 and Lemma 4 (Section V-A): scalar-input MAX-2SAT network F_{C,k}."""
from fractions import Fraction as Fr

import pytest

from conftest import rng
from lipqp.encoder import gc_bits, subinterval_tent
from lipqp.max2sat import (
    build_max2sat_net,
    count_satisfied,
    gjs_formula,
    max2sat_value,
    random_formula,
)
from lipqp.pwa import lip_scalar, trace

ALLOWED_WEIGHTS = {-4, -2, -1, 1, 2, 4}


def _check_formula_and_k(n, clauses, k, best):
    m = len(clauses)
    net = build_max2sat_net(n, clauses, k)
    assert net.D == n + 3
    assert net.widths[: n + 1] == [2 * l for l in range(1, n + 2)]
    assert net.widths[n + 1] <= 2 * m + 2 * k - 1 <= 4 * m - 1
    assert net.widths[n + 2] == 1
    assert net.nonzero_weights() <= ALLOWED_WEIGHTS
    assert net.biases() <= {0, -1}
    assert set(net.b[n + 1]) == {0} and set(net.b[n + 2]) == {0} and set(net.b[n + 3]) == {0}

    grid = [Fr(i, 1 << (n + 1)) for i in range((1 << (n + 1)) + 1)]
    tr = trace(net, 0, 1, extra=grid)
    assert tr.pts == grid  # no unintended breakpoints inside any half-subinterval

    for x, v in zip(tr.pts, tr.out):
        j, t = subinterval_tent(n, x)
        sat = count_satisfied(gc_bits(j, n), clauses)
        assert v[0] == max(0, 2 * sat - 2 * k + 1) * t

    lip = lip_scalar(tr.pts, tr.out)
    assert lip == (1 << (n + 1)) * max(0, 2 * best - 2 * k + 1)
    if best < k:
        assert lip == 0 and all(v[0] == 0 for v in tr.out)
    else:
        assert lip >= 1 << (n + 1)


def test_degenerate_single_clauses():
    """Check repeated literals (l' = l) and tautological pairs {s_i, not s_i} (weights hit +/- 4)."""
    for n in (1, 2):
        lits = [(i, neg) for i in range(1, n + 1) for neg in (False, True)]
        for l1 in lits:
            for l2 in lits:
                clauses = [(l1, l2)]
                _check_formula_and_k(n, clauses, 1, max2sat_value(n, clauses))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_random_formulas_all_k(n):
    R = rng(1000 + n)
    for _ in range(5 if n <= 3 else 3):
        m = R.randint(max(1, (n + 1) // 2), 3 * n + 2)
        clauses = random_formula(n, m, R, require_all_vars=True)
        best = max2sat_value(n, clauses)
        for k in range(1, m + 1):
            _check_formula_and_k(n, clauses, k, best)


def test_gjs_1976_formula():
    """10-clause, 4-variable formula of Garey, Johnson, and Stockmeyer (1976), MAX2SAT = 7."""
    clauses = gjs_formula()
    best = max2sat_value(4, clauses)
    assert best == 7
    for k in range(1, 11):
        _check_formula_and_k(4, clauses, k, best)
