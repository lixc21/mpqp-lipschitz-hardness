"""Lemma 4 (MAX-2SAT networks F_C and H_{C,k}, Sec. V-B), checked exactly.

Uses lipqp/max2sat.py, which builds F_C and H_{C,k} layer by layer as in the proof
and checks, in exact rational arithmetic: (0) weights in {+-1,+-2,+-4}, biases in {0,-1};
(1) no pre-activation changes sign inside a cell of 2^{-(n+1)}Z, so the network is affine on
each cell; (2) F_C = q(gc(j)) T_{n+1} on I_j; (3) Lip(F_C) = 2^{n+1} MAX2SAT;
(4) Lip(H_{C,k}) = 2^{n+1} max{0, 2 MAX2SAT - 2k + 1}; (5) depth and widths;
(6) H_{C,k} > 0 somewhere iff MAX2SAT >= k.
"""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lipqp import max2sat as m2s  # noqa: E402


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_random_formulas(n):
    rng = random.Random(1000 + n)
    for _ in range(6 if n <= 3 else 3):
        m = rng.randint(1, 3 * n + 2)
        clauses = m2s.random_instance(n, m, rng)
        m2s.check(n, clauses, list(range(1, m + 1)))      # asserts (0)-(6) for every k


def test_gjs_gadget():
    a, b, c, d = 1, 2, 3, 4
    gjs = [((a, False),), ((b, False),), ((c, False),), ((d, False),),
           ((a, True), (b, True)), ((a, True), (c, True)), ((b, True), (c, True)),
           ((a, False), (d, True)), ((b, False), (d, True)), ((c, False), (d, True))]
    best, res = m2s.check(4, gjs, list(range(1, 11)))
    assert best == 7
    assert res[None] == 2 ** 5 * 7
