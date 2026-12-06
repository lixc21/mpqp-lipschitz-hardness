"""Simple undirected graphs and MAX-CUT (Definition 1, Section III-B).

A simple undirected graph G has vertices 1, ..., n and m edges with no loops or parallel edges.
Each edge is oriented arbitrarily to form the incidence matrix C in {0, +1, -1}^{m x n}, with
+1 at u and -1 at v for oriented edge (u, v). For any s in {0, 1}^n, CUT(s) = ||C s||_2^2.
"""
import itertools
from dataclasses import dataclass, field


@dataclass
class Graph:
    """Simple undirected graph on vertices {1, ..., n}."""

    n: int
    edges: list          # list of (u, v) with 1 <= u, v <= n, u != v, no duplicate undirected edges
    name: str = ""
    _mc: int = field(default=None, repr=False)

    def __post_init__(self):
        self.edges = [tuple(e) for e in self.edges]
        assert self.n >= 1, "graph must have at least one vertex"
        seen = set()
        for u, v in self.edges:
            assert 1 <= u <= self.n and 1 <= v <= self.n and u != v, f"invalid edge {(u, v)}"
            key = (min(u, v), max(u, v))
            assert key not in seen, f"parallel edge {key} is not allowed in a simple graph"
            seen.add(key)

    @property
    def m(self):
        return len(self.edges)

    def incidence(self):
        """Return oriented incidence matrix C (m x n integers): row of (u, v) is e_u^T - e_v^T."""
        C = [[0] * self.n for _ in self.edges]
        for r, (u, v) in enumerate(self.edges):
            C[r][u - 1], C[r][v - 1] = 1, -1
        return C

    def cut(self, s):
        """Cut value CUT(s) for a binary vector s in {0, 1}^n."""
        return sum(1 for u, v in self.edges if s[u - 1] != s[v - 1])

    def maxcut(self):
        """Exact maximum cut MAXCUT(G) by enumeration over {0, 1}^n."""
        if self._mc is None:
            self._mc = max(self.cut(s) for s in itertools.product((0, 1), repeat=self.n))
        return self._mc

    def components(self):
        """Connected components as sorted lists of vertices."""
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
    """Yield every simple graph with at least one edge on the labeled vertex set {1, ..., n}."""
    pairs = list(itertools.combinations(range(1, n + 1), 2))
    for mask in range(1, 1 << len(pairs)):
        yield Graph(n, [p for i, p in enumerate(pairs) if mask >> i & 1])


def random_simple_graph(rng, n, p=0.5, name=""):
    """Random simple graph with at least one edge and random edge orientations."""
    edges = []
    for u, v in itertools.combinations(range(1, n + 1), 2):
        if rng.random() < p:
            edges.append((u, v) if rng.random() < 0.5 else (v, u))
    if not edges:
        edges = [(1, 2)]
    rng.shuffle(edges)
    return Graph(n, edges, name=name)


def complete_graph(n):
    """Complete graph K_n."""
    return Graph(n, list(itertools.combinations(range(1, n + 1), 2)), name=f"K{n}")


def cycle_graph(n):
    """Cycle graph C_n (n >= 3)."""
    assert n >= 3
    return Graph(n, [(i, i % n + 1) for i in range(1, n + 1)], name=f"C{n}")


def petersen_graph():
    """The 10-vertex, 15-edge Petersen graph (MAXCUT = 12)."""
    outer = [(i, i % 5 + 1) for i in range(1, 6)]
    spokes = [(i, i + 5) for i in range(1, 6)]
    inner = [(6 + i, 6 + (i + 2) % 5) for i in range(5)]
    return Graph(10, outer + spokes + inner, name="Petersen")
