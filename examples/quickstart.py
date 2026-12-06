"""Five small, self-contained examples illustrating the main results of the paper.

Run from the repository root:
    python examples/quickstart.py
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lipqp import (                                                 # noqa: E402
    ReLUNet,
    check_index_set,
    example1,
    pbar,
    relu_mpqp,
    size_bits,
    solve_lip_apx,
    solve_lip_dec,
)
from lipqp import mpc, thm1, thm3                                   # noqa: E402
from lipqp.max2sat import build_max2sat_net, max2sat_value          # noqa: E402
from lipqp.maxcut import complete_graph                             # noqa: E402
from lipqp.nn_mpqp import certify_interval, sandwich                # noqa: E402
from lipqp.pwa import lipschitz                                     # noqa: E402
from lipqp.rational import norm2_sq_interval                        # noqa: E402


def demo_example1():
    print("=== 1. Example 1 (Proposition 1: exclude lower-dimensional regions) ===")
    qp = example1()
    regs = {R["active"]: R for R in qp.regions()}
    L2_lo, L2_hi = qp.lipschitz_sq_prop1(regions=list(regs.values()))
    k13_sq = norm2_sq_interval(regs[(0, 2)]["K"])[0]
    print(f"  Full-dimensional Lipschitz constant: L^2 = {L2_lo} (exact: {L2_lo == L2_hi})")
    print(f"  Index set {{1, 3}}: full-dimensional = {regs[(0, 2)]['fulldim']}, ||K_{{1,3}}||_2^2 = {k13_sq}")


def demo_fixed_dim_algorithms():
    print("\n=== 2. Lemma 1 & Proposition 2 (exact check, Lip-DEC, Lip-APX) ===")
    qp = example1()
    print(f"  check_index_set({{1}}, tau=1)   = {check_index_set(qp, (0,), tau=1)}")
    print(f"  check_index_set({{1,3}}, tau=1) = {check_index_set(qp, (0, 2), tau=1)}")
    ok_1, wit_1 = solve_lip_dec(qp, tau=1)
    ok_2, wit_2 = solve_lip_dec(qp, tau=Fr(101, 100))
    print(f"  Lip-DEC (tau = 1):    {ok_1}, witness = {wit_1}")
    print(f"  Lip-DEC (tau = 1.01): {ok_2}, witness = {wit_2}")
    L_hat = solve_lip_apx(qp, rho=Fr(101, 100))
    print(f"  Lip-APX (rho = 1.01): L_hat ~= {float(L_hat):.6f}  (satisfies L_hat <= 1 <= 1.01 * L_hat)")


def demo_thm1_and_mpc():
    print("\n=== 3. Theorem 1 & Remark 1 (MAX-CUT on triangle K_3 -> mpQP -> linear MPC) ===")
    G = complete_graph(3)
    qp, d = thm1.instance(G)
    L2_lo, L2_hi = qp.lipschitz_sq_prop1()
    print(f"  K_3: n = {G.n}, m = {G.m}, MAXCUT = {G.maxcut()}, q = {d['q']}, omega = {d['omega']}")
    print(f"  mpQP (3) integer data: L^2 / n ~= {float(L2_lo) / G.n:.6f}")
    for k in (1, 2, 3):
        tau = thm1.threshold(G.m, G.n, k)
        decided = L2_lo >= tau * tau
        print(f"    k = {k}: tau = {float(tau):.4f}, L >= tau -> {decided} (MAXCUT >= k is {G.maxcut() >= k})")

    mpc_data = mpc.data(G)
    cqp = mpc.condensed(mpc_data, horizon=3)
    xi0 = [Fr(1, 2), Fr(-1, 4), Fr(3, 4), Fr(1, 5), Fr(-2, 5), Fr(0)]
    res, U = mpc.certify_condensed(mpc_data, cqp, xi0)
    z_ref = thm1.z_star(d, [-v for v in xi0[:G.m]])
    print(f"  Linear MPC (4), N_h = 3: exact KKT ok = {res['ok']}, u_0*(xi_0) == z*(-x_0): {U[:G.n] == z_ref}")


def demo_relu_to_mpqp():
    print("\n=== 4. Theorem 2 & Lemma 2 (ReLU network -> mpQP & output scaling) ===")
    # F(x) = ReLU(2x - 1) - ReLU(x) on [0, 1] (1 hidden layer, 2 neurons)
    net = ReLUNet(
        weights=[[[2], [1]], [[1, -1]]],
        biases=[[-1, 0], [0]],
    )
    inst1 = relu_mpqp(net)
    ok, info = certify_interval(inst1)
    Pb = pbar(net)
    print(f"  Network: D = {net.D}, N = {net.N}, penalties gamma = {inst1.consts.gamma}, Pbar = {Pb}")
    print(f"  mpQP (5) on [0, 1]: n_z = {inst1.qp.n_z}, n_c = {inst1.qp.n_c}, exact KKT on [0,1] = {ok} ({info['cells']} pieces)")
    for kappa in (1, 10, 100):
        inst_k = relu_mpqp(net.scaled(kappa))
        s = sandwich(net, kappa)
        print(
            f"    kappa = {kappa:3d}: L ~= {float(s['L2']) ** 0.5:7.3f}, "
            f"kappa*Lip(F) = {float(s['scaled_LF2']) ** 0.5:6.2f}, "
            f"size(M_kappa) = {size_bits(inst_k.qp)} bits"
        )


def demo_max2sat_and_thm3():
    print("\n=== 5. Lemmas 3-4 & Theorem 3 (scalar-parameter MAX-2SAT reduction) ===")
    n = 2
    clauses = [
        ((1, False), (1, False)),   # s_1
        ((2, False), (2, False)),   # s_2
        ((1, False), (2, False)),   # s_1 or s_2
        ((1, True), (1, True)),     # not s_1
    ]
    opt = max2sat_value(n, clauses)
    print(f"  Formula C = {{s_1, s_2, s_1 v s_2, not s_1}}: n = {n}, m = {len(clauses)}, MAX2SAT = {opt}")
    for k in (3, 4):
        F_net = build_max2sat_net(n, clauses, k)
        lip_F = lipschitz(F_net, 0, 1)
        red = thm3.decision_instance(n, clauses, k)
        ok, _ = certify_interval(red["inst"])
        s = sandwich(F_net, red["kappa"])
        L_val = float(s["L2"]) ** 0.5
        print(
            f"    k = {k}: Lip(F_{{C,k}}) = {lip_F}, "
            f"L / Pbar ~= {L_val / float(red['Pbar']):.4g}, "
            f"L >= tau -> {s['L2'] >= red['tau'] ** 2} (KKT certified = {ok})"
        )


def main():
    demo_example1()
    demo_fixed_dim_algorithms()
    demo_thm1_and_mpc()
    demo_relu_to_mpqp()
    demo_max2sat_and_thm3()


if __name__ == "__main__":
    main()
