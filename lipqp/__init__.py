"""lipqp: exact implementations of the constructions in
"NP-Hardness of Computing Lipschitz Constants for Multi-Parametric Quadratic Programs"
(IEEE TAC Technical Note 26-1669, revised version).

Modules (numbering of the current revision; see README.md for the LaTeX labels)
  rational  exact linear algebra on Fractions
  network   ReLU networks with rational data                        (Sec. IV-A)
  pwl       exact breakpoints / Lipschitz constants, scalar input    (Sec. IV-V)
  mpqp      form (1), critical regions, Proposition 1, QP solves    (Sec. II-A)
  thm1      Theorem 1: the mpQP (3) and the parameter choices        (Sec. III-A)
  mpc       the MPC problem (5) and its first input                  (Sec. III-B)
  encoder   Lemma 3 (one-dimensional encoder)                        (Sec. V-A)
  maxcut    Definition 1 (graphs); auxiliary MAX-CUT networks used in the tests (Sec. III-A)
  nn_mpqp   Lemma 2 (mpQP (7) of a network), Theorem 2 (kappa, Pbar) (Sec. IV-A, IV-B)
  max2sat   Lemma 4 (MAX-2SAT networks F_C, H_{C,k})                (Sec. V-B)
"""
__version__ = "1.0.0"
