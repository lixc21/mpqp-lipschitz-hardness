"""MAX-CUT networks F_G and H_{G,k} (lipqp.maxcut; auxiliary networks, not used in the paper).

The current paper uses the MAX-2SAT networks of Lemma 4 instead (tests/test_max2sat.py); these
networks are built on the same encoder (Lemma 3) and are kept as further exact checks.
To keep the exhaustive runs fast, the trace of the common encoder layers 1..n+1 is computed once per n
and resumed (`start=`) for every graph; `test_resume_equals_full_trace` checks that this gives the same
result as tracing the full network."""
import functools
from fractions import Fraction as Fr

import pytest

from conftest import rng
from lipqp.encoder import build_encoder, gc_bits, atom
from lipqp.maxcut import (Graph, all_simple_graphs, random_multigraph, build_FG, build_HGk,
                          pbar_closed_form, complete_graph)
from lipqp.nn_mpqp import pbar
from lipqp.pwl import trace, lip_scalar

WEIGHTS = {-4, -2, -1, 1, 2}


@functools.lru_cache(maxsize=None)
def encoder_trace(n):
    enc = build_encoder(n)
    tr = trace(enc.net, 0, 1, extra=[Fr(i, 1 << (n + 1)) for i in range((1 << (n + 1)) + 1)])
    return enc.net, tr.pts, tr.hidden[-1]


def net_trace(net, n):
    enc, pts, last = encoder_trace(n)
    assert net.W[:n + 1] == enc.W[:n + 1] and net.b[:n + 1] == enc.b[:n + 1]   # same encoder layers
    return trace(net, start=(n + 1, pts, last))


def check_F(G):
    n, m, mu = G.n, G.m, G.maxcut()
    F = build_FG(G)
    assert F.D == n + 2 and F.widths == [2 * l for l in range(1, n + 2)] + [2 * m]
    assert max(F.widths) == max(2 * n + 2, 2 * m)
    assert F.nonzero_weights() <= WEIGHTS and F.biases() <= {0, -1}
    assert F.abs_norms() == [12 * l - 8 for l in range(1, n + 2)] + [12 * m, 2 * m]
    tr = net_trace(F, n)
    for x, v in zip(tr.pts, tr.out):                    # F_G = CUT(gc(j)) T~_j on I_j
        j, t = atom(n, x)
        assert v[0] == G.cut(gc_bits(j, n)) * t
    L = lip_scalar(tr.pts, tr.out)
    assert L == 2 ** (n + 1) * mu                        # Lip(F_G) = 2^{n+1} MAXCUT
    return L


def check_H(G, k):
    n, m, mu = G.n, G.m, G.maxcut()
    H = build_HGk(G, k)
    assert H.D == n + 3
    assert H.widths == [2 * l for l in range(1, n + 2)] + [2 * m + 2 * k - 1, 1]
    assert max(H.widths) == max(2 * n + 2, 2 * m + 2 * k - 1)
    assert H.nonzero_weights() <= WEIGHTS and H.biases() <= {0, -1}
    assert H.abs_norms() == [12 * l - 8 for l in range(1, n + 2)] + [12 * m + 3 * (2 * k - 1),
                                                                      4 * m + 2 * k - 1, 1]
    tr = net_trace(H, n)
    for x, v in zip(tr.pts, tr.out):                    # H = (2 CUT(gc(j)) - 2k + 1)^+ T~_j on I_j
        j, t = atom(n, x)
        assert v[0] == max(0, 2 * G.cut(gc_bits(j, n)) - 2 * k + 1) * t
    L = lip_scalar(tr.pts, tr.out)
    assert L == 2 ** (n + 1) * max(0, 2 * mu - 2 * k + 1)            # as for H_{C,k} in Lemma 4(b)
    assert (L == 0) == (mu < k) and (mu < k or L >= 2 ** (n + 1))     # gap 0 vs >= 2^{n+1}
    mx = max(v[0] for v in tr.out)
    assert mx == max(0, 2 * mu - 2 * k + 1) and (mx > 0) == (mu >= k)  # positivity
    return L


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_F_all_simple_graphs(n):
    count = 0
    for G in all_simple_graphs(n):
        check_F(G)
        count += 1
    assert count == 2 ** (n * (n - 1) // 2) - 1


@pytest.mark.parametrize("n", [2, 3, 4])
def test_H_all_simple_graphs_all_k(n):
    for G in all_simple_graphs(n):
        for k in range(1, G.m + 1):
            check_H(G, k)


def test_H_n5_threshold_sides():
    """n = 5: every simple graph, k = MAXCUT (YES, Lip = 2^{n+1}) and k = MAXCUT+1 (NO, Lip = 0)."""
    for G in all_simple_graphs(5):
        mu = G.maxcut()
        for k in (mu, mu + 1):
            if 1 <= k <= G.m:
                check_H(G, k)


@pytest.mark.parametrize("n", [6, 7, 8])
def test_random_multigraphs(n):
    R = rng(1669 + n)
    for _ in range(3):
        G = random_multigraph(R, n)
        check_F(G)
        mu = G.maxcut()
        for k in sorted({1, mu, mu + 1, G.m} & set(range(1, G.m + 1))):
            check_H(G, k)


def test_resume_equals_full_trace():
    R = rng(5)
    for n in (2, 3, 4):
        G = random_multigraph(R, n)
        for net in (build_FG(G), build_HGk(G, max(1, G.maxcut()))):
            full = trace(net, 0, 1, extra=[Fr(i, 1 << (n + 1)) for i in range((1 << (n + 1)) + 1)])
            res = net_trace(net, n)
            assert full.pts == res.pts and full.out == res.out


def test_pbar_closed_form():
    R = rng(11)
    for n in (2, 3, 4):
        for _ in range(3):
            G = random_multigraph(R, n)
            assert pbar(build_FG(G)) == pbar_closed_form(n, G.m)
            for k in (1, G.m):
                assert pbar(build_HGk(G, k)) == pbar_closed_form(n, G.m, k)


def test_worked_example_K3():
    """Worked example K3: Lip(F) = 32, Lip(H) = 48, 16, 0 for k = 1, 2, 3."""
    G = complete_graph(3)
    assert check_F(G) == 32
    assert [check_H(G, k) for k in (1, 2, 3)] == [48, 16, 0]


def test_multigraph_parallel_edges():
    G = Graph(3, [(1, 2), (1, 2), (2, 1), (2, 3)])      # parallel edges with both orientations
    assert G.maxcut() == 4
    assert check_F(G) == 2 ** 4 * 4
