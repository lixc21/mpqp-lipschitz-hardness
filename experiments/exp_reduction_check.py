"""Generate exact numerical verification data for Fig. 2 (Section VI of the paper).

Panel (a) -- Theorem 1 (Section III-B):
  For 30 simple graphs G (4 <= n <= 10) with q = 16 m, compute the exact Lipschitz constant L of
  mpQP (3) via Proposition 1(c) (enumerating every linearly independent index set, certifying
  full-dimensionality exactly, and enclosing ||K_I||_2^2 in rational intervals of width <= 2^-100).
  Checks both |L - sqrt(n * MAXCUT(G))| <= delta * sqrt(2 m) and exact separation across the
  rational threshold tau for every k = 1, ..., m (251 test thresholds total).

Panel (b) -- Theorem 3 (Section V-B):
  For 17 MAX-2SAT formulas (115 pairs (C, k), 2 <= n <= 5, k = 1..m), construct F_{C,k} (Lemma 4),
  compute the exact hidden-layer bound Pbar, set kappa = ceil(Pbar) + 1 (Theorem 3(a)), and build
  the scaled mpQP M_kappa on X = [0, 1] (Theorem 2 and Lemma 2). Verify exact KKT optimality on
  every affine subinterval (`certify_interval`) and check exact separation of L / Pbar.

Usage:
  python experiments/exp_reduction_check.py             # skip existing files
  python experiments/exp_reduction_check.py --force     # recompute all 145 JSON files (~6 min)
  python experiments/plot_reduction_check.py            # render Fig. 2 PDF
"""
import argparse
import json
import os
import random
import sys
import time
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from lipqp import mpc, thm1                                         # noqa: E402
from lipqp.max2sat import (                                         # noqa: E402
    build_max2sat_net,
    gjs_formula,
    max2sat_value,
)
from lipqp.maxcut import (                                          # noqa: E402
    Graph,
    complete_graph,
    cycle_graph,
    petersen_graph,
)
from lipqp.nn_mpqp import certify_interval, pbar, relu_mpqp, sandwich  # noqa: E402
from lipqp.rational import ceil_frac, sqrt_bounds                   # noqa: E402


def random_gnp(n, p, seed):
    """Simple Erdos-Renyi graph G(n, p) with at least one edge on vertices {1, ..., n}."""
    rng = random.Random(seed)
    while True:
        edges = [
            (i, j)
            for i in range(1, n + 1)
            for j in range(i + 1, n + 1)
            if rng.random() < p
        ]
        if edges:
            return Graph(n, edges, name=f"G({n},{p})#{seed}")
        seed += 1000


def graphs_panel_a():
    """The 30 simple graphs used in Fig. 2(a) (4 <= n <= 10)."""
    gs = [
        cycle_graph(4),
        cycle_graph(5),
        complete_graph(4),
        complete_graph(5),
        Graph(4, [(1, 2), (2, 3), (3, 1), (1, 4)], name="paw"),
    ]
    for n in (5, 6, 7, 8):
        for p in (0.3, 0.5, 0.7):
            for s in range(2):
                gs.append(random_gnp(n, p, 100 * n + 10 * int(10 * p) + s))
    gs.append(petersen_graph())
    return gs


def _fstr(q):
    return f"{q.numerator}/{q.denominator}" if isinstance(q, Fr) else str(q)


def run_panel_a(G, out, with_mpc=False, force=False):
    path = os.path.join(out, "a", f"{G.name.replace('/', '_').replace('#', '_')}.json")
    if os.path.exists(path) and not force:
        return
    n, m, mu = G.n, G.m, G.maxcut()
    q = 16 * m
    rec = dict(
        panel="a",
        graph=G.name,
        n=n,
        m=m,
        edges=G.edges,
        maxcut=mu,
        q=q,
        delta=_fstr(Fr(1, q)),
    )
    t0 = time.time()
    qp, _ = thm1.instance(G, q)
    regs = qp.regions()
    lo, hi = qp.lipschitz_sq_prop1(regions=regs)
    rec.update(
        thm1_L2_lo=float(lo),
        thm1_L2_hi=float(hi),
        thm1_L2_exact_lo=_fstr(lo),
        thm1_L2_exact_hi=_fstr(hi),
        thm1_fulldim=sum(R["fulldim"] for R in regs),
        thm1_sets=len(regs),
        thm1_time=time.time() - t0,
        n_x=qp.n_x,
        n_z=qp.n_z,
        n_c=qp.n_c,
    )
    if with_mpc:
        for horizon in (1, 2):
            if horizon == 2 and n > 5:
                continue
            tm = time.time()
            cqp = mpc.condensed(mpc.data(G, q), horizon)
            lo0, hi0 = cqp.lipschitz_sq_prop1(rows=list(range(n)))
            rec[f"mpc{horizon}_L2_lo"] = float(lo0)
            rec[f"mpc{horizon}_L2_hi"] = float(hi0)
            rec[f"mpc{horizon}_time"] = time.time() - tm
            rec[f"mpc{horizon}_dims"] = dict(n_x=cqp.n_x, n_z=cqp.n_z, n_c=cqp.n_c)

    # Perturbation bound from Theorem 1: |L - sqrt(n * MAXCUT(G))| <= delta * sqrt(2 m)
    L_lo, L_hi = sqrt_bounds(lo)[0], sqrt_bounds(hi)[1]
    r_lo, r_hi = sqrt_bounds(n * mu)
    rec["abs_L_minus_sqrt_n_mu"] = float(max(abs(L_hi - r_lo), abs(r_hi - L_lo)))
    rec["bound_delta_sqrt_2m"] = float(Fr(1, q) * sqrt_bounds(2 * m)[1])

    # Exact threshold separation across k = 1, ..., m
    tau_ok = True
    for k in range(1, m + 1):
        tau = thm1.threshold(m, n, k)
        if mu >= k:
            tau_ok = tau_ok and (lo > tau * tau)
        else:
            tau_ok = tau_ok and (hi < tau * tau)
    rec["tau_separation_ok"] = bool(tau_ok)
    assert tau_ok, f"threshold separation failed for {G.name}"

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(
        f"(a) {G.name:16s} n={n} m={m} MAXCUT={mu}  L^2/n={float(lo) / n:.5f}  tau_ok={tau_ok}",
        flush=True,
    )


def formulas_panel_b():
    """The 17 MAX-2SAT formulas used in Fig. 2(b) (115 pairs (C, k) total, 2 <= n <= 5)."""
    rng1 = random.Random(20261128)
    out = []
    for n, m in (
        (2, 3), (2, 4), (3, 4), (3, 5), (3, 6),
        (4, 5), (4, 6), (4, 7), (5, 6), (5, 8),
    ):
        cl = [
            ((rng1.randint(1, n), rng1.random() < 0.5), (rng1.randint(1, n), rng1.random() < 0.5))
            for _ in range(m)
        ]
        out.append((f"rand n={n} m={m}", n, cl))

    # 4-variable, 10-clause formula from Garey, Johnson, and Stockmeyer (1976), MAX2SAT = 7
    out.append(("GJS gadget", 4, gjs_formula()))

    # Dense formulas (not all clauses satisfiable simultaneously, giving MAX2SAT(C) < k cases)
    full2 = [((1, s), (2, t)) for s in (False, True) for t in (False, True)]
    out.append(("all clauses n=2", 2, full2))
    out.append(("all clauses x2 n=2", 2, full2 + full2))

    rng2 = random.Random(1669)
    for n, m in ((2, 7), (3, 9), (3, 11), (4, 12)):
        cl = [
            ((rng2.randint(1, n), rng2.random() < 0.5), (rng2.randint(1, n), rng2.random() < 0.5))
            for _ in range(m)
        ]
        out.append((f"dense n={n} m={m}", n, cl))
    return out


def run_panel_b(name, n, clauses, k, out, force=False):
    tag = name.replace(" ", "_").replace("=", "")
    path = os.path.join(out, "b_max2sat", f"{tag}_k{k:02d}.json")
    if os.path.exists(path) and not force:
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        if "certified_kappa" in old and "L_over_Pbar_lo" in old:
            return
    m = len(clauses)
    best = max2sat_value(n, clauses)
    t0 = time.time()
    net = build_max2sat_net(n, clauses, k)
    Pb = pbar(net)
    kappa = ceil_frac(Pb) + 1
    inst_kappa = relu_mpqp(net.scaled(kappa), lo=[0], hi=[1])
    ok, info = certify_interval(inst_kappa)
    s = sandwich(net, kappa)
    L2 = s["L2"]                  # exact L^2 of M_kappa
    LF2 = s["LF2"]                # exact Lip(F_{C,k})^2
    Lh2 = s["Lh2"]                # exact Lip(h)^2 of hidden layers
    scaled_LF2 = s["scaled_LF2"]  # exact (kappa * Lip(F_{C,k}))^2
    Pb2 = Pb * Pb
    r_lo, r_hi = sqrt_bounds(L2 / Pb2)
    f_lo, f_hi = sqrt_bounds(LF2 / Fr(4 ** (n + 1)))
    tau = Fr(kappa) * (1 << (n + 1))
    if best < k:
        bound_ok = (L2 <= Pb2) and (L2 < tau * tau)
    else:
        bound_ok = (
            (L2 >= tau * tau)
            and (L2 > (Pb * (1 << (n + 1))) ** 2)
            and (L2 > (8 * Pb) ** 2)
        )
    assert ok and bound_ok, f"verification failed for {name} k={k}: ok={ok}, bound_ok={bound_ok}"

    rec = dict(
        panel="b",
        source="MAX-2SAT",
        formula=name,
        n=n,
        m=m,
        clauses=clauses,
        max2sat=best,
        k=k,
        certified_kappa=bool(ok),
        bound_ok=bool(bound_ok),
        cells=info.get("cells"),
        n_x=1,
        n_z=inst_kappa.qp.n_z,
        n_c=inst_kappa.qp.n_c,
        D=net.D,
        Pbar=_fstr(Pb),
        kappa=int(kappa),
        tau=_fstr(tau),
        L2_kappa=_fstr(L2),
        Lh2=_fstr(Lh2),
        LF2=_fstr(LF2),
        scaled_LF2=_fstr(scaled_LF2),
        L_over_Pbar_lo=float(r_lo),
        L_over_Pbar_hi=float(r_hi),
        F_ratio_lo=float(f_lo),
        F_ratio_hi=float(f_hi),
        predicted_F_ratio=max(0, 2 * best - 2 * k + 1),
        time=time.time() - t0,
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(
        f"(b) {name:18s} n={n} m={m} MAX2SAT={best} k={k:2d}  ok={ok}  "
        f"L/Pbar={rec['L_over_Pbar_lo']:.4g}  bound_ok={bound_ok}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Verify Theorems 1 and 3 and write Fig. 2 data.")
    ap.add_argument("--out", default="results/reduction_check", help="output directory")
    ap.add_argument("--panel", choices=["a", "b", "both"], default="both")
    ap.add_argument("--with-mpc", action="store_true", help="also check condensed MPC (4)")
    ap.add_argument("--force", action="store_true", help="recompute existing JSON files")
    args = ap.parse_args()
    if args.panel in ("b", "both"):
        for name, n, clauses in formulas_panel_b():
            for k in range(1, len(clauses) + 1):
                run_panel_b(name, n, clauses, k, args.out, force=args.force)
    if args.panel in ("a", "both"):
        for G in graphs_panel_a():
            run_panel_a(G, args.out, with_mpc=args.with_mpc, force=args.force)


if __name__ == "__main__":
    main()
