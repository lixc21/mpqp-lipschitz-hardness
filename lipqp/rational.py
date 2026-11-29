"""Exact rational linear algebra on small dense matrices (lists of Fractions).

Everything that the paper states as an identity is checked with these routines,
so no floating point enters an exact check.  The only non-elementary routine is
`eig_max_interval`, which isolates the largest eigenvalue of a symmetric rational
matrix by exact real-root isolation of its characteristic polynomial (sympy).
"""
from fractions import Fraction
from math import gcd, isqrt

Fr = Fraction


class SingularMatrixError(ValueError):
    pass


def frac(x):
    return x if isinstance(x, Fraction) else Fraction(x)


def zeros(r, c):
    return [[Fr(0)] * c for _ in range(r)]


def eye(n):
    return [[Fr(int(i == j)) for j in range(n)] for i in range(n)]


def ones(r, c):
    return [[Fr(1)] * c for _ in range(r)]


def to_frac_matrix(A):
    return [[frac(v) for v in row] for row in A]


def transpose(A):
    return [list(col) for col in zip(*A)] if A else []


def matmul(A, B):
    Bt = transpose(B)
    return [[sum((a * b for a, b in zip(row, col) if a and b), Fr(0)) for col in Bt] for row in A]


def matvec(A, v):
    return [sum((a * x for a, x in zip(row, v) if a and x), Fr(0)) for row in A]


def add(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def sub(A, B):
    return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def scale(c, A):
    c = frac(c)
    return [[c * a for a in row] for row in A]


def block(rows_of_blocks):
    """Assemble a block matrix from a list of block rows (each a list of matrices)."""
    out = []
    for brow in rows_of_blocks:
        height = len(brow[0])
        for i in range(height):
            out.append([v for blk in brow for v in blk[i]])
    return out


def blockdiag(blocks):
    n = sum(len(b[0]) for b in blocks)
    out = []
    off = 0
    for b in blocks:
        w = len(b[0])
        for row in b:
            out.append([Fr(0)] * off + list(row) + [Fr(0)] * (n - off - w))
        off += w
    return out


def is_zero(A):
    return all(v == 0 for row in A for v in row)


def solve(A, B):
    """Solve A X = B exactly (A square, B a matrix).  Raises SingularMatrixError."""
    n = len(A)
    k = len(B[0]) if B else 0
    M = [list(map(frac, A[i])) + list(map(frac, B[i])) for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            raise SingularMatrixError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        p = M[col][col]
        if p != 1:
            M[col] = [v / p for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]
    return [row[n:n + k] for row in M]


def inv(A):
    return solve(A, eye(len(A)))


def rank(A):
    if not A:
        return 0
    M = [list(map(frac, row)) for row in A]
    r = 0
    ncol = len(M[0])
    for col in range(ncol):
        piv = next((i for i in range(r, len(M)) if M[i][col] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        for i in range(r + 1, len(M)):
            if M[i][col] != 0:
                f = M[i][col] / M[r][col]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        r += 1
        if r == len(M):
            break
    return r


def is_symmetric(A):
    return all(A[i][j] == A[j][i] for i in range(len(A)) for j in range(i))


def is_positive_definite(A):
    """Exact test for a symmetric rational matrix: all pivots of the LDL^T
    factorization without pivoting are positive (Sylvester's criterion)."""
    assert is_symmetric(A)
    M = [list(map(frac, row)) for row in A]
    n = len(M)
    for k in range(n):
        if M[k][k] <= 0:
            return False
        for i in range(k + 1, n):
            if M[i][k] != 0:
                f = M[i][k] / M[k][k]
                M[i] = [a - f * b for a, b in zip(M[i], M[k])]
    return True


def ceil_frac(q):
    q = frac(q)
    return -((-q.numerator) // q.denominator)


def floor_frac(q):
    q = frac(q)
    return q.numerator // q.denominator


def sqrt_bounds(q, bits=128):
    """Rationals lo <= sqrt(q) <= hi with hi - lo = 2^-bits (q >= 0)."""
    q = frac(q)
    assert q >= 0
    a = isqrt((q.numerator << (2 * bits)) // q.denominator)
    return Fr(a, 1 << bits), Fr(a + 1, 1 << bits)


def primitive_row(g, h):
    """Scale the inequality g^T x <= h by a positive rational so that all numbers are
    coprime integers (does not change the inequality)."""
    vals = [frac(v) for v in g] + [frac(h)]
    den = 1
    for v in vals:
        den = den * v.denominator // gcd(den, v.denominator)
    ints = [int(v * den) for v in vals]
    gg = 0
    for v in ints:
        gg = gcd(gg, abs(v))
    if gg == 0:
        return [Fr(0)] * len(g), Fr(0)
    ints = [v // gg for v in ints]
    return [Fr(v) for v in ints[:-1]], Fr(ints[-1])


def eig_max_interval(S, eps=Fr(1, 1 << 100)):
    """Exact isolating interval [lo, hi] (rational, hi - lo <= eps) of the largest
    eigenvalue of the symmetric rational matrix S (real-root isolation of the
    characteristic polynomial; sympy)."""
    import sympy as sp

    assert is_symmetric(S)
    n = len(S)
    M = sp.Matrix(n, n, lambda i, j: sp.Rational(S[i][j].numerator, S[i][j].denominator))
    lam = sp.Symbol("lam")
    poly = sp.Poly(M.charpoly(lam).as_expr(), lam)
    ivs = poly.intervals(eps=sp.Rational(eps.numerator, eps.denominator))
    (a, b), _ = max(ivs, key=lambda t: t[0][0])
    a, b = sp.Rational(a), sp.Rational(b)
    return Fr(int(a.p), int(a.q)), Fr(int(b.p), int(b.q))


def norm2_sq_interval(K, eps=Fr(1, 1 << 100)):
    """Exact interval for ||K||_2^2 = lambda_max(K K^T) (or K^T K, whichever is smaller)."""
    if not K or not K[0]:
        return Fr(0), Fr(0)
    if len(K) <= len(K[0]):
        S = matmul(K, transpose(K))
    else:
        S = matmul(transpose(K), K)
    if len(S) == 1:
        return S[0][0], S[0][0]
    return eig_max_interval(S, eps)


def bitlen_int(a):
    """Schrijver encoding length of an integer: 1 + ceil(log2(|a| + 1))."""
    return 1 + abs(int(a)).bit_length()


def bitlen(q):
    """Schrijver encoding length of a rational p/q (lowest terms):
    1 + ceil(log2(|p| + 1)) + ceil(log2(q + 1))."""
    q = frac(q)
    return 1 + abs(q.numerator).bit_length() + q.denominator.bit_length()
