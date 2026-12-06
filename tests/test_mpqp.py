"""Proposition 1, Example 1, Lemma 1, and Proposition 2 (Sections II-A, III-A, V-C)."""
from fractions import Fraction as Fr
from math import comb

from lipqp.mpqp import (
    MPQP,
    check_index_set,
    example1,
    interior_certificate,
    solve_lip_apx,
    solve_lip_dec,
)
from lipqp.rational import ceil_log2, eye, is_positive_definite, norm2_sq_interval, scale


def test_example1():
    """Example 1: z*(x) = (|x|, 0) has L = 1, while I = {1, 3} gives P_I = {0} and ||K_I||_2 = sqrt(2)."""
    qp = example1()
    regs = {R["active"]: R for R in qp.regions()}
    r13 = regs[(0, 2)]
    assert r13["K"] == [[Fr(1)], [Fr(-1)]]
    assert not r13["fulldim"]
    assert norm2_sq_interval(r13["K"]) == (2, 2)
    assert qp.lipschitz_sq_prop1() == (1, 1)

    aff = qp.kkt_affine((0, 2))
    assert aff[2] == [[Fr(3)], [Fr(-1)]]
    G, h = qp.critical_region((0, 2), aff)
    ok, cert = interior_certificate(G, h)
    assert not ok and cert[1] == cert[2] == 0

    for x in (Fr(-1), Fr(-1, 3), Fr(0), Fr(1, 2), Fr(1)):
        lam = [max(x, Fr(0)), max(-x, Fr(0)), Fr(0)]
        assert qp.check_kkt([x], [abs(x), Fr(0)], lam)["ok"]


def test_lemma1_check_index_set():
    """Lemma 1: exact verification of linear independence, full-dimensionality, and ||K_I||_2 >= tau."""
    qp = example1()
    assert check_index_set(qp, (0,), tau=0)
    assert check_index_set(qp, (0,), tau=1)
    assert not check_index_set(qp, (0,), tau=Fr(101, 100))
    # Lower-dimensional index set {1, 3} has ||K||_2 = sqrt(2) > 1 but must be rejected
    assert not check_index_set(qp, (0, 2), tau=1)
    # Linearly dependent index set {1, 2} (both have row [-1, 0]) must be rejected
    assert not check_index_set(qp, (0, 1), tau=0)
    # Out-of-bounds or oversized index set
    assert not check_index_set(qp, (0, 1, 2), tau=0)
    assert not check_index_set(qp, (3,), tau=0)


def test_sylvester_zero_pivot_no_div_by_zero():
    """Exact LDL^T without pivoting halts at the first nonpositive pivot (no ZeroDivisionError)."""
    # Leading principal minors: 1, 0, -1
    M = [[Fr(1), Fr(1), Fr(0)], [Fr(1), Fr(1), Fr(1)], [Fr(0), Fr(1), Fr(2)]]
    assert not is_positive_definite(M)
    assert not is_positive_definite([[Fr(0), Fr(0)], [Fr(0), Fr(1)]])
    assert is_positive_definite([[Fr(2), Fr(-1)], [Fr(-1), Fr(2)]])


def test_proposition2_unconstrained_and_zero_lipschitz():
    """Proposition 2 edge cases: n_c = 0 (unconstrained) and L = 0 (constant solution map)."""
    # Unconstrained: min 1/2 ||z||^2 + x^T H z  =>  z*(x) = -H^T x, ||K||_2 = sqrt(2)
    qp_free = MPQP(
        Q=eye(2),
        H=[[Fr(-1), Fr(-1)], [Fr(0), Fr(0)]],
        f=[Fr(0), Fr(0)],
        A=[],
        b=[],
        S=[],
        lo=[Fr(-1), Fr(-1)],
        hi=[Fr(1), Fr(1)],
    )
    ok, wit = solve_lip_dec(qp_free, Fr(14, 10))
    assert ok and wit == ()
    ok_hi, _ = solve_lip_dec(qp_free, Fr(15, 10))
    assert not ok_hi
    L_hat = solve_lip_apx(qp_free, Fr(101, 100))
    assert L_hat * L_hat <= 2 <= (Fr(101, 100) * L_hat) ** 2

    # Constant solution map z*(x) = 0 forced by z <= 0 and z >= 0 (LICQ fails everywhere)
    qp_zero = MPQP(
        Q=[[Fr(1)]],
        H=[[Fr(-1)]],
        f=[Fr(0)],
        A=[[Fr(1)], [Fr(-1)]],
        b=[Fr(0), Fr(0)],
        S=[[Fr(0)], [Fr(0)]],
        lo=[Fr(-1)],
        hi=[Fr(1)],
    )
    assert solve_lip_dec(qp_zero, 0)[0]
    assert not solve_lip_dec(qp_zero, Fr(1, 1000))[0]
    assert solve_lip_apx(qp_zero, Fr(2)) == 0


def test_proposition2_example1_and_count_bound():
    """Exact Lip-DEC, Lip-APX_rho on Example 1, and candidate count bound N_c."""
    qp = example1()
    assert solve_lip_dec(qp, 1)[0]
    assert not solve_lip_dec(qp, Fr(1001, 1000))[0]
    for rho in (Fr(2), Fr(101, 100), Fr(10001, 10000)):
        L_hat = solve_lip_apx(qp, rho)
        assert Fr(0) < L_hat <= Fr(1) <= rho * L_hat

    for nc in range(0, 16):
        for nz in range(1, 16):
            Nc = sum(comb(nc, j) for j in range(min(nz, nc) + 1))
            assert Nc <= min(1 << nc, (nc + 1) ** nz)


def test_projection_many_regions():
    """min 1/2 ||z - x||^2 s.t. z >= 0 on [-1, 1]^n_x has 2^n_x full-dimensional regions yet L = 1."""
    for nx in (1, 2, 3):
        I_mat = eye(nx)
        qp = MPQP(
            Q=I_mat,
            H=scale(-1, I_mat),
            f=[Fr(0)] * nx,
            A=scale(-1, I_mat),
            b=[Fr(0)] * nx,
            S=[[Fr(0)] * nx for _ in range(nx)],
            lo=[Fr(-1)] * nx,
            hi=[Fr(1)] * nx,
        )
        regs = [R for R in qp.regions() if R["fulldim"]]
        assert len(regs) == 1 << nx
        assert qp.lipschitz_sq_prop1(regions=regs) == (1, 1)


def test_interior_certificate_empty_and_ceil_log2():
    ok, pt = interior_certificate([], [], dim=2)
    assert ok and pt == [Fr(0), Fr(0)]
    ok0, pt0 = interior_certificate([[Fr(0), Fr(0)]], [Fr(1)])
    assert ok0 and pt0 == [Fr(0), Fr(0)]
    bad, _ = interior_certificate([[Fr(0), Fr(0)]], [Fr(-1)])
    assert not bad

    for q in (Fr(1, 8), Fr(1, 5), Fr(1, 2), Fr(3, 4), Fr(1), Fr(3, 2), Fr(2), Fr(3), Fr(1 << 80) + 1):
        k = ceil_log2(q)
        if k >= 0:
            assert Fr(1 << k) >= q
            assert (Fr(1 << (k - 1)) if k > 0 else Fr(1, 2)) < q
        else:
            assert Fr(1, 1 << (-k)) >= q
            assert Fr(1, 1 << (1 - k)) < q
