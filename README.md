# mpqp-lipschitz-hardness

Code for the paper

> X. Li, K. Liu, and K. You, "NP-Hardness of Computing Lipschitz Constants for Multi-Parametric
> Quadratic Programs," submitted to IEEE Transactions on Automatic Control.
> Preliminary version: arXiv:2606.03862.

The code implements the constructions of the paper and checks them in exact rational arithmetic on
small instances. It also computes the data of Fig. 1.

| Paper | Code |
|---|---|
| Problem (1), critical regions, Proposition 1, Example 1 | `lipqp/mpqp.py` |
| Theorem 1: mpQP (3), bound (4) | `lipqp/thm1.py` (graphs in `lipqp/maxcut.py`) |
| Section III-B: MPC problem (5) | `lipqp/mpc.py` |
| Lemma 2: recursion (6), mpQP (7); Theorem 2: bound (8) | `lipqp/nn_mpqp.py` |
| Lemma 3: encoder, identity (9) | `lipqp/encoder.py` |
| Lemma 4: MAX-2SAT networks | `lipqp/max2sat.py` |
| Fig. 1 (Section VI) | `experiments/exp_reduction_check.py`, `experiments/plot_reduction_check.py` |

Corollary 3 is not implemented: its networks are those of Froese, Grillo, and Skutella.
`lipqp/mpc.py` uses the solution of the discrete-time algebraic Riccati equation as terminal
weight instead of the identity in (5); both give the same condensed problem, as explained in the
module.

## What is exact

* All data, solutions, and multipliers are Python `Fraction`s, and equalities are checked with `==`.
* The Lipschitz constant of an mpQP is computed by Proposition 1(c). Every linearly independent index
  set is enumerated, and the full-dimensionality of its critical region is decided by an exact
  certificate (a floating-point LP only proposes the certificate). The gain norms are enclosed in
  rational intervals.
* For a scalar-input network, the breakpoints are computed exactly, and the Lipschitz constant is
  the largest slope.
* Optimality is certified by checking the KKT conditions exactly.

## Usage

```
pip install -r requirements.txt
python -m pytest                              # all checks, about 1.5 min
python experiments/exp_reduction_check.py     # data of Fig. 1 in results/reduction_check/
python experiments/plot_reduction_check.py    # Fig. 1 in results/reduction_check_figs/
```

The files in `results/reduction_check/` are the data of the paper. The first script skips existing
files, so delete the directory to recompute them (about 6 min). Tested with Python 3.14.

## License

MIT, see `LICENSE`.
