"""Graphs (Definition 1) and the MAX-CUT networks F_G, H_{G,k}.

Definition 1: a loopless multigraph G = (V, E), V = {1..n}, m edges counted with multiplicity;
C in {0,+-1}^{m x n} is the oriented incidence matrix (row of edge (u,v): +1 at u, -1 at v);
CUT(s) = ||Cs||^2, MAXCUT(G) = max_{s in {0,1}^n} CUT(s).

The paper builds its scalar-input networks from MAX-2SAT (Lemma 4, lipqp/max2sat.py).  The
MAX-CUT networks F_G and H_{G,k} below are auxiliary: the tests use them as further exact checks
of the encoder (Lemma 3) and of the transfer (Theorem 2).  Built on top of the encoder E_n = (chi_1..chi_n, T_{n+1}) of Lemma 3:
  F_G     = sum_{uv in E} |chi_u - chi_v|:
            layer n+2 holds ReLU(chi_u - chi_v), ReLU(chi_v - chi_u) for every edge (weights
            +-1, +-2 on the pairs (a, c) of bits u, v, since chi = a - 2c); output weights 1.
  H_{G,k} = ReLU(2 F_G - (2k-1) T_{n+1}):
            layer n+2 additionally holds 2k-1 copies of ReLU(T_{n+1}) = ReLU(a_{n+1} - 2 c_{n+1});
            layer n+3 is the single neuron ReLU(2 sum(edge neurons) - sum(copies)); output weight 1.
All weights are in {-4,-2,-1,1,2} and all biases in {0,-1}.
"""
import itertools
import random
from dataclasses import dataclass, field

from .encoder import build_encoder
from .network import SparseBuilder


@dataclass
class Graph:
    n: int
    edges: list                      # list of (u, v), 1 <= u, v <= n, u != v; repeats = parallel edges
    name: str = ""
    _mc: int = field(default=None, repr=False)

    def __post_init__(self):
        self.edges = [tuple(e) for e in self.edges]
        assert all(1 <= u <= self.n and 1 <= v <= self.n and u != v for u, v in self.edges)

    @property
    def m(self):
        return len(self.edges)

    def incidence(self):
        """C (m x n integers): row of edge (u, v) is e_u^T - e_v^T"""
        C = [[0] * self.n for _ in self.edges]
        for r, (u, v) in enumerate(self.edges):
            C[r][u - 1], C[r][v - 1] = 1, -1
        return C

    def cut(self, s):
        return sum(1 for u, v in self.edges if s[u - 1] != s[v - 1])

    def maxcut(self):
        """brute force over {0,1}^n"""
        if self._mc is None:
            self._mc = max(self.cut(s) for s in itertools.product((0, 1), repeat=self.n))
        return self._mc

    def components(self):
        adj = {v: set() for v in range(1, self.n + 1)}
        for u, v in self.edges:
            adj[u].add(v)
            adj[v].add(u)
        seen, comps = set(), []
        for v in range(1, self.n + 1):
            if v in seen:
                continue
            stack, comp = [v], []
            seen.add(v)
            while stack:
                a = stack.pop()
                comp.append(a)
                for b in adj[a]:
                    if b not in seen:
                        seen.add(b)
                        stack.append(b)
            comps.append(sorted(comp))
        return comps


def all_simple_graphs(n):
    """All simple graphs with at least one edge on the labelled vertex set {1..n}."""
    pairs = list(itertools.combinations(range(1, n + 1), 2))
    for mask in range(1, 1 << len(pairs)):
        yield Graph(n, [p for i, p in enumerate(pairs) if mask >> i & 1])


def random_multigraph(rng, n, max_mult=3, p_zero=0.4):
    """Random loopless multigraph with random orientations (isolated vertices possible)."""
    edges = []
    for u, v in itertools.combinations(range(1, n + 1), 2):
        if rng.random() < p_zero:
            continue
        for _ in range(rng.randint(1, max_mult)):
            edges.append((u, v) if rng.random() < 0.5 else (v, u))
    if not edges:
        edges = [(1, 2)]
    rng.shuffle(edges)
    return Graph(n, edges)


def complete_graph(n):
    return Graph(n, list(itertools.combinations(range(1, n + 1), 2)), name=f"K{n}")


def cycle_graph(n):
    return Graph(n, [(i, i % n + 1) for i in range(1, n + 1)], name=f"C{n}")


def _edge_layer(enc, graph):
    n = enc.n
    neurons = []
    for (u, v) in graph.edges:
        au, cu = enc.chain[u][n + 1]
        av, cv = enc.chain[v][n + 1]
        neurons.append(({au: 1, cu: -2, av: -1, cv: 2}, 0))     # ReLU(chi_u - chi_v)
        neurons.append(({au: -1, cu: 2, av: 1, cv: -2}, 0))     # ReLU(chi_v - chi_u)
    return neurons


def build_FG(graph):
    """F_G = sum_{uv in E} |chi_u - chi_v| (n+2 hidden layers, widths 2,4,..,2n+2, 2m);
    Lip_[0,1](F_G) = 2^{n+1} MAXCUT(G)."""
    enc = build_encoder(graph.n)
    sb = SparseBuilder(1)
    for L in enc.builder.layers:
        sb.add_layer(L)
    edge = _edge_layer(enc, graph)
    sb.add_layer(edge)
    sb.out = [({i: 1 for i in range(len(edge))}, 0)]
    return sb.to_net()


def build_HGk(graph, k):
    """Network computing H_{G,k} on [0,1] (n+3 hidden layers,
    widths 2,4,..,2n+2, 2m+2k-1, 1), with 2k-1 replicated carriers;
    Lip_[0,1](H_{G,k}) = 2^{n+1} max{0, 2 MAXCUT(G) - 2k + 1}."""
    assert 1 <= k, "k >= 1"
    enc = build_encoder(graph.n)
    n = graph.n
    sb = SparseBuilder(1)
    for L in enc.builder.layers:
        sb.add_layer(L)
    edge = _edge_layer(enc, graph)
    am, cm = enc.main[n + 1]
    carriers = [({am: 1, cm: -2}, 0) for _ in range(2 * k - 1)]   # ReLU(T_{n+1})
    sb.add_layer(edge + carriers)
    thr = {i: 2 for i in range(len(edge))}
    thr.update({len(edge) + i: -1 for i in range(2 * k - 1)})
    sb.add_layer([(thr, 0)])
    sb.out = [({0: 1}, 0)]
    return sb.to_net()


def pbar_closed_form(n, m, k=None):
    """Pbar = sum_l prod_{i<=l} ||W_i||_abs for F_G (k=None) or H_{G,k}, with
    ||W_l||_abs = 12l - 8 (l <= n+1), 12m (+ 3(2k-1)) for layer n+2, 4m + 2k - 1 for layer n+3."""
    a = [12 * l - 8 for l in range(1, n + 2)]
    a += [12 * m] if k is None else [12 * m + 3 * (2 * k - 1), 4 * m + 2 * k - 1]
    tot, prod = 0, 1
    for v in a:
        prod *= v
        tot += prod
    return tot


def rng_default(seed=1669):
    return random.Random(seed)
