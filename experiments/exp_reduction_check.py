"""Data of Fig. 1 (Section VI of the paper): exact checks of the reductions on small instances.

Panel (a), Theorem 1 and Section III-B.  For small graphs G, the Lipschitz constant L of the mpQP (3)
  and that of the first input of the MPC problem (5) (horizons 1 and, for n <= 5, 2) are computed
  by Proposition 1(c): every linearly independent index set is enumerated, full-dimensionality of
  its critical region is decided by an exact certificate, and the gain norms are enclosed in
  rational arithmetic.  No formula from the proof of Theorem 1 is used.

Panel (b), Corollary 4.  For 17 MAX-2SAT formulas and every k = 1..m (115 pairs), the solution map
  of the mpQP (7) of Lemma 2 for the network H_{C,k} of Lemma 4 (n_x = 1, X = [0,1]) is certified
  exactly: on each interval where no pre-activation or output changes sign, the point and the
  multipliers of the proof of Lemma 2 are affine and satisfy the KKT conditions at both endpoints
  (lipqp.nn_mpqp.certify_interval).  The Lipschitz constant of the last entry is its largest slope.

  python experiments/exp_reduction_check.py      # writes results/reduction_check/{a,b_max2sat}
  python experiments/plot_reduction_check.py     # writes results/reduction_check_figs/
One JSON file per instance; existing files are skipped.
"""
import argparse
import itertools
import json
import os
import random
import sys
import time
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from lipqp import thm1, mpc                                   # noqa: E402
from lipqp import max2sat as m2s                              # noqa: E402
from lipqp.maxcut import Graph, complete_graph, cycle_graph    # noqa: E402
from lipqp.network import ReLUNet                             # noqa: E402
from lipqp.nn_mpqp import relu_mpqp, certify_interval, sandwich  # noqa: E402
from lipqp.rational import sqrt_bounds                         # noqa: E402


def gnp(n, p, seed):
    """Simple G(n,p) graph with at least one edge (vertices 1..n)."""
    R = random.Random(seed)
    while True:
        edges = [(i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1) if R.random() < p]
        if edges:
            return Graph(n, edges, name=f"G({n},{p})#{seed}")
        seed += 1000


def petersen():
    outer = [(i, i % 5 + 1) for i in range(1, 6)]
    spokes = [(i, i + 5) for i in range(1, 6)]
    inner = [(6 + i, 6 + (i + 2) % 5) for i in range(5)]
    return Graph(10, outer + spokes + inner, name="Petersen")


def graphs_a():
    gs = [cycle_graph(4), cycle_graph(5), complete_graph(4), complete_graph(5),
          Graph(4, [(1, 2), (2, 3), (3, 1), (1, 4)], name="paw")]
    for n in (5, 6, 7, 8):
        for p in (0.3, 0.5, 0.7):
            for s in range(2):
                gs.append(gnp(n, p, 100 * n + 10 * int(10 * p) + s))
    gs.append(petersen())
    return gs


def fstr(q):
    return f"{q.numerator}/{q.denominator}" if isinstance(q, Fr) else str(q)


def run_a(G, out):
    path = os.path.join(out, "a", f"{G.name.replace('/', '_').replace('#', '_')}.json")
    if os.path.exists(path):
        return
    n, m, mu = G.n, G.m, G.maxcut()
    q = 16 * m
    rec = dict(panel="a", graph=G.name, n=n, m=m, edges=G.edges if hasattr(G, "edges") else None,
               maxcut=mu, q=q, delta=fstr(Fr(1, q)))
    t = time.time()
    qp, d = thm1.instance(G, q)
    regs = qp.regions()
    lo, hi = qp.lipschitz_sq_prop1(regions=regs)
    rec.update(thm1_L2_lo=float(lo), thm1_L2_hi=float(hi), thm1_L2_exact_lo=fstr(lo),
               thm1_fulldim=sum(R["fulldim"] for R in regs), thm1_sets=len(regs),
               thm1_time=time.time() - t, n_x=qp.n_x, n_z=qp.n_z, n_c=qp.n_c)
    for N in (1, 2):
        if N == 2 and n > 5:
            continue
        t = time.time()
        c = mpc.condensed(mpc.data(G, q), N)
        lo0, hi0 = c.lipschitz_sq_prop1(select=list(range(n)))
        rec[f"mpc{N}_L2_lo"], rec[f"mpc{N}_L2_hi"] = float(lo0), float(hi0)
        rec[f"mpc{N}_time"] = time.time() - t
        rec[f"mpc{N}_dims"] = dict(n_x=c.n_x, n_z=c.n_z, n_c=c.n_c)
    # bound (4) of Theorem 1: |L - sqrt(n mu)| <= delta sqrt(2m)
    Lm, Lp = sqrt_bounds(lo)[0], sqrt_bounds(hi)[1]
    r0, r1 = sqrt_bounds(n * mu)
    rec["abs_L_minus_sqrt_n_mu"] = float(max(abs(Lp - r0), abs(r1 - Lm)))
    rec["bound_delta_sqrt_2m"] = float(Fr(1, q) * sqrt_bounds(2 * m)[1])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(f"(a) {G.name:16s} n={n} m={m} MAXCUT={mu}  L2/n={float(lo)/n:.5f}  "
          + "  ".join(f"mpc{N}={rec[f'mpc{N}_L2_lo']/n:.5f}" for N in (1, 2) if f"mpc{N}_L2_lo" in rec),
          flush=True)


def max2sat_relunet(n, clauses, k):
    """The network H_{C,k} of Lemma 4, built layer by layer by lipqp.max2sat, as a ReLUNet."""
    layers, out = m2s.build_net(n, clauses, k)
    W, b = [], []
    prev = 1
    for layer in layers:
        rows = []
        for w, bias in layer:
            row = [0] * prev
            for key, v in w.items():
                row[0 if key == "x" else key] = v
            rows.append(row)
        W.append(rows)
        b.append([bias for _, bias in layer])
        prev = len(layer)
    W.append([[out.get(j, 0) for j in range(prev)]])
    b.append([0])
    return ReLUNet(W, b)


def formulas_b():
    """Random MAX-2SAT formulas (literal = (variable, negated); l' = l allowed) and the GJS gadget."""
    R = random.Random(20261128)
    out = []
    for n, m in ((2, 3), (2, 4), (3, 4), (3, 5), (3, 6), (4, 5), (4, 6), (4, 7), (5, 6), (5, 8)):
        cl = [((R.randint(1, n), R.random() < 0.5), (R.randint(1, n), R.random() < 0.5)) for _ in range(m)]
        out.append((f"rand n={n} m={m}", n, cl))
    a_, b_, c_, d_ = 1, 2, 3, 4
    gjs = [((a_, False), (a_, False)), ((b_, False), (b_, False)), ((c_, False), (c_, False)),
           ((d_, False), (d_, False)), ((a_, True), (b_, True)), ((a_, True), (c_, True)),
           ((b_, True), (c_, True)), ((a_, False), (d_, True)), ((b_, False), (d_, True)),
           ((c_, False), (d_, True))]
    out.append(("GJS gadget", 4, gjs))
    # dense formulas, which are not all satisfiable, so that MAX2SAT < k occurs for several k
    full2 = [((1, s), (2, t)) for s in (False, True) for t in (False, True)]
    out.append(("all clauses n=2", 2, full2))
    out.append(("all clauses x2 n=2", 2, full2 + full2))
    R2 = random.Random(1669)
    for n, m in ((2, 7), (3, 9), (3, 11), (4, 12)):
        cl = [((R2.randint(1, n), R2.random() < 0.5), (R2.randint(1, n), R2.random() < 0.5)) for _ in range(m)]
        out.append((f"dense n={n} m={m}", n, cl))
    return out


def run_b(name, n, clauses, k, out):
    tag = name.replace(" ", "_").replace("=", "")
    path = os.path.join(out, "b_max2sat", f"{tag}_k{k:02d}.json")
    if os.path.exists(path):
        return
    m = len(clauses)
    best = max(m2s.q(list(s), clauses) for s in itertools.product([0, 1], repeat=n))
    t = time.time()
    net = max2sat_relunet(n, clauses, k)
    inst = relu_mpqp(net, 1, lo=[0], hi=[1])
    ok, info = certify_interval(inst)
    s = sandwich(net, 1)
    LPi2 = s["LPi2"]                       # squared Lipschitz constant of the last entry z_{D+1}
    r_lo, r_hi = sqrt_bounds(LPi2 / 4 ** (n + 1))
    rec = dict(panel="b", source="MAX-2SAT", formula=name, n=n, m=m, clauses=clauses, max2sat=best, k=k,
               certified=bool(ok), cells=info.get("cells"), n_x=1, n_z=inst.qp.n_z, n_c=inst.qp.n_c,
               D=net.D, LPi2=fstr(LPi2), ratio=float(r_lo), ratio_hi=float(r_hi),
               predicted_ratio=max(0, 2 * best - 2 * k + 1), time=time.time() - t)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(f"(b) {name:18s} n={n} m={m} MAX2SAT={best} k={k:2d}  certified={ok}  "
          f"Lip/2^(n+1)={rec['ratio']:.4f} (predicted {rec['predicted_ratio']})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/reduction_check")
    ap.add_argument("--panel", choices=["a", "b", "both"], default="both")
    a = ap.parse_args()
    if a.panel in ("b", "both"):
        for name, n, clauses in formulas_b():
            for k in range(1, len(clauses) + 1):
                run_b(name, n, clauses, k, a.out)
    if a.panel in ("a", "both"):
        for G in graphs_a():
            run_a(G, a.out)


if __name__ == "__main__":
    main()
