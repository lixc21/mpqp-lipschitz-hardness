"""Exact rational implementations for the paper:
"NP-Hardness of Computing Lipschitz Constants for Multi-Parametric Quadratic Programs"
by Xingchen Li, Kunpeng Liu, and Keyou You.

Modules (numbered as in the paper):
  rational  Exact linear algebra on Fractions, Sylvester test, encoding length (Sec. II-A, III-A)
  mpqp      mpQP (1), critical regions, Proposition 1, Example 1, Lemma 1, Proposition 2 (Sec. II, III-A, V-C)
  maxcut    Simple undirected graphs, incidence matrix C, CUT(s), MAXCUT(G) (Def. 1, Sec. III-B)
  thm1      Theorem 1: MAX-CUT reduction to mpQP (3) and threshold tau (Sec. III-B)
  mpc       Remark 1: linear MPC embedding (4) and its first optimal input u_0* (Sec. III-B)
  network   Rational ReLU networks and sparse layer builder (Sec. IV-A)
  pwa       Exact piecewise affine breakpoint tracing for scalar-input networks (Sec. IV-V)
  nn_mpqp   Theorem 2 (mpQP (5), penalties (6), Remark 2) and Lemma 2 (bounds (7)-(8)) (Sec. IV)
  encoder   Lemma 3: Gray-code tent encoder E_n in (9) (Sec. V-A)
  max2sat   Definition 2 and Lemma 4: scalar-input MAX-2SAT network F_{C,k} (Sec. V-A)
  thm3      Theorem 3: scalar-parameter Lip-DEC and Lip-APX_rho reductions (Sec. V-B)
"""
from .maxcut import Graph
from .mpqp import MPQP, example1, check_index_set, solve_lip_dec, solve_lip_apx
from .network import ReLUNet
from .nn_mpqp import relu_mpqp, pbar, size_bits

__all__ = [
    "Graph",
    "MPQP",
    "ReLUNet",
    "example1",
    "check_index_set",
    "solve_lip_dec",
    "solve_lip_apx",
    "relu_mpqp",
    "pbar",
    "size_bits",
]
__version__ = "1.0.0"
