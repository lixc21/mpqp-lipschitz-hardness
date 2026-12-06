"""Theorem 3 (Section V-B), Corollary 2, and smoke test of examples/quickstart.py."""
import decimal
import os
import subprocess
import sys
from fractions import Fraction as Fr

import pytest

from lipqp import thm3
from lipqp.max2sat import gjs_formula, max2sat_value
from lipqp.nn_mpqp import certify_interval, sandwich


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_theorem3_decision_small_formula(k):
    """Exact end-to-end check of Theorem 3(a) on a 2-variable, 4-clause formula (MAX2SAT = 3)."""
    clauses = [
        ((1, False), (1, False)),
        ((2, False), (2, False)),
        ((1, False), (2, False)),
        ((1, True), (1, True)),
    ]
    best = max2sat_value(2, clauses)
    assert best == 3
    red = thm3.decision_instance(2, clauses, k)
    ok, _ = certify_interval(red["inst"])
    assert ok
    s = sandwich(red["net"], red["kappa"], 0, 1)
    Pb, tau = red["Pbar"], red["tau"]
    if best >= k:
        assert s["L2"] >= tau * tau
    else:
        assert s["L2"] <= Pb * Pb < red["kappa"] ** 2 < tau * tau


def test_theorem3_decision_gjs_boundary():
    """Exact separation right at k = 7 (satisfiable) and k = 8 (unsatisfiable) for GJS formula."""
    clauses = gjs_formula()
    for k, expected in ((7, True), (8, False)):
        red = thm3.decision_instance(4, clauses, k)
        ok, _ = certify_interval(red["inst"])
        assert ok
        s = sandwich(red["net"], red["kappa"], 0, 1)
        assert (s["L2"] >= red["tau"] ** 2) == expected
        if not expected:
            assert s["L2"] <= red["Pbar"] ** 2


def test_theorem3_approx_inequality_chain():
    """High-precision check of every intermediate inequality in the proof of Theorem 3(b)."""
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        clauses = [((1, False), (1, False))]
        for eps in (Fr(1, 10), Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(9, 10)):
            info = thm3.approx_parameters(1, clauses, 1, eps)
            size1, Pb, r = info["size1"], info["Pbar"], info["r"]
            assert r >= 2
            assert r % 2 == 0 or r >= 2 * (int(Pb) + 1).bit_length()
            # (1) Lemma 2 size bound: size(M_{2^r}) <= size_1 * (r + 2) <= 2 * size_1 * r <= r^(1+eps)/2
            D = decimal.Decimal
            e_d = D(eps.numerator) / D(eps.denominator)
            r_d = D(r)
            s1_d = D(size1)
            lhs = s1_d * (r_d + 2)
            mid = 2 * s1_d * r_d
            rhs = (r_d ** (1 + e_d)) / 2
            assert lhs <= mid <= rhs
            # (2) Raising to 1 - eps gives size(M_kappa)^(1 - eps) <= (r/2) * (2 / r^eps)^eps < r/2
            factor = (D(2) / (r_d ** e_d)) ** e_d
            assert factor < 1
            assert rhs ** (1 - e_d) < r_d / 2
            # (3) 2^(r/2) >= Pbar + 1 > Pbar (verified in log scale to avoid Decimal exponent overflow)
            assert r_d * D(2).ln() / 2 >= (D(Pb.numerator) / D(Pb.denominator) + 1).ln()
            if r <= 10000:
                assert (1 << (r // 2)) >= Pb + 1


def test_quickstart_example_runs():
    """Ensure examples/quickstart.py runs without errors."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(root, "examples", "quickstart.py")
    res = subprocess.run([sys.executable, script], cwd=root, capture_output=True, text=True, check=True)
    assert "exact KKT ok = True" in res.stdout
    assert "Lip-APX (rho = 1.01)" in res.stdout
