# mpqp-lipschitz-hardness

Exact rational Python implementations and reproducibility scripts for the paper:

> **Xingchen Li, Kunpeng Liu, and Keyou You**, *"NP-Hardness of Computing Lipschitz Constants for Multi-Parametric Quadratic Programs,"* submitted to *IEEE Transactions on Automatic Control*.  
> Preliminary version: *Proc. 65th IEEE Conf. Decis. Control (CDC)*, 2026 (to appear; preprint [arXiv:2606.03862](https://arxiv.org/abs/2606.03862)).

Computing the Euclidean Lipschitz constant $L$ of a strictly convex multi-parametric quadratic program (mpQP) solution map $z^*(x)$ reduces to finding the largest spectral norm $\|K_{\mathcal{I}}\|_2$ across all **full-dimensional** critical regions $P_{\mathcal{I}}$. This repository implements every construction, exact certificate, and reduction in the paper in exact rational arithmetic (`fractions.Fraction`), and reproduces Fig. 2 of the paper.

---

## At a Glance

### Complexity by Problem Dimensions

Given an mpQP with $n_z$ decision variables, $n_x$ parameters, $n_c$ inequality constraints, and rational input size $\mathrm{size}$:

| Regime | Decision problem (`Lip-DEC`: is $L \ge \tau$?) | Approximation (`Lip-APX`$_\rho$: $\widehat L \le L \le \rho \widehat L$) | Paper reference |
|---|---|---|---|
| **General** ($n_x, n_z, n_c$ free) | **Strongly NP-complete** (embeds into standard linear MPC) | NP-hard to approximate (inherited from $n_x = 1$ below) | Corollary 1, Theorem 1, Remark 1 |
| **Scalar parameter** ($n_x = 1$) | **NP-complete** (in the ordinary sense) | **NP-hard** for $\rho = 2^{\mathrm{size}^{1-\varepsilon}}$ (any fixed $\varepsilon \in (0,1)$) | Theorem 3(a)--(b), Remark 3 |
| **Fixed $n_c$ or fixed $n_z$** | **Polynomial time** | **Polynomial time** for any rational $\rho > 1$ | Proposition 2 |

### Two Complementary Reduction Routes

| Route | Source problem | Parameter dimension | Entry size | Linear MPC embedding | Main conclusion |
|---|---|---|---|---|---|
| **Direct route** (Theorem 1) | `MAX-CUT` on simple graphs | $n_x = m$ (number of edges) | Polynomial integer entries | **Yes** (exact, eq. (4)) | Strong NP-completeness of `Lip-DEC` |
| **ReLU-network route** (Theorems 2 & 3) | `MAX-2SAT` via Gray-code network $F_{\mathcal{C},k}$ | **$n_x = 1$** (scalar) | Exponential integers (polynomial bit-length) | No (general multi-layer mpQP) | NP-completeness and $2^{\mathrm{size}^{1-\varepsilon}}$ inapproximability at $n_x = 1$ |

---

## Visual Walkthrough

All four figures below are generated directly from `lipqp` and `results/reduction_check/` via `python experiments/make_readme_figures.py`.

### 1. Why Lower-Dimensional Critical Regions Must Be Excluded (Example 1)

Even when an index set $\mathcal{I}$ has linearly independent active rows, its critical region $P_{\mathcal{I}}$ can collapse to a lower-dimensional set whose formal affine gain matrix $K_{\mathcal{I}}$ overestimates the true Lipschitz constant. In **Example 1** ($z^*(x) = (|x|, 0)$ on $[-1,1]$), the singleton region $P_{\{1,3\}} = \{0\}$ has $\|K_{\{1,3\}}\|_2 = \sqrt{2}$, while the true Lipschitz constant is $L = 1$ (attained on the full-dimensional regions $P_{\{1\}} = [0,1]$ and $P_{\{2\}} = [-1,0]$).

![Example 1: full-dimensional vs. 0-D region gain norms](docs/figures/example1.png)

### 2. Encoding All $2^n$ Boolean Assignments on $[0, 1]$ (Paper Fig. 1, Lemma 3)

For scalar-parameter hardness ($n_x = 1$), a shallow-per-bit ReLU network $\mathcal{E}_n : [0,1] \to \mathbb{R}^{n+1}$ (depth $n+2$, width $O(1)$ per layer) folds $[0,1]$ into $2^n$ subintervals. On each subinterval $j \in \{0, \dots, 2^n - 1\}$, its first $n$ outputs hold the $n$-bit binary reflected Gray code $\mathrm{gc}(j) \in \{0,1\}^n$ constant, while the last output $t_n(x)$ traces a tent of slope $\pm 2^{n+1}$ that vanishes outside the subinterval.

![Gray-code tent encoder E_3 on the unit interval](docs/figures/encoder_n3.png)

### 3. Turning `MAX-2SAT` into a Sharp Slope Gap (Lemma 4)

Stacking a small clause-counting gadget on top of $\mathcal{E}_n$ produces a scalar-input ReLU network $F_{\mathcal{C},k} : [0,1] \to \mathbb{R}$ whose piecewise affine slope is:
- **at least $2^{n+1}$** whenever at least one assignment satisfies $\ge k$ clauses, and
- **identically $0$** whenever every assignment satisfies $< k$ clauses.

Below, for $\mathcal{C} = \{s_1,\, s_2,\, s_1 \vee s_2,\, \neg s_1\}$ ($n = 2$, $\mathrm{MAX2SAT}(\mathcal{C}) = 3$), the Lipschitz constant drops from $24$ ($k=2$) and $8 = 2^{2+1}$ ($k=3$) to $0$ ($k=4$). Embedding $\kappa F_{\mathcal{C},k}$ into an mpQP via **Theorem 2** and scaling $\kappa$ via **Lemma 2** creates an arbitrarily large multiplicative gap for $L$.

![MAX-2SAT network F_{C,k} for k = 2, 3, 4](docs/figures/max2sat_demo.png)

### 4. Exact Verification on Small Instances (Paper Fig. 2, Section VI)

Across **30 simple graphs** ($n \le 7$, 251 `(G, k)` threshold checks) for Theorem 1 and **115 `MAX-2SAT` `(C, k)` pairs** ($n \le 4$) for Lemma 4 and Theorem 3, exact rational certificates match the theoretical bounds on every instance:

![Exact verification of Theorem 1 and Theorem 3](docs/figures/reduction_check.png)

---

## Quick Start & Small Examples

### Installation

```bash
pip install -r requirements.txt
```

Core exact-arithmetic modules (`lipqp`) require only the Python standard library (`fractions`, `math`) plus `sympy` (for real-root isolation in spectral-norm intervals) and `scipy` (to propose LP certificates that are then verified exactly over `Fraction`). Plotting uses `matplotlib`; optional floating-point cross-checks in `pytest` use `cvxpy`/`clarabel` (or `gurobipy` if installed). Tested with Python 3.11 and 3.12.

### Run All Five Worked Examples

```bash
python examples/quickstart.py
```

Excerpt of the output:

```text
=== 1. Example 1 (Proposition 1: exclude lower-dimensional regions) ===
  Full-dimensional Lipschitz constant: L^2 = 1 (exact: True)
  Index set {1, 3}: full-dimensional = False, ||K_{1,3}||_2^2 = 2

=== 2. Lemma 1 & Proposition 2 (exact check, Lip-DEC, Lip-APX) ===
  check_index_set({1}, tau=1)   = True
  check_index_set({1,3}, tau=1) = False
  Lip-DEC (tau = 1):    True, witness = (0,)
  Lip-DEC (tau = 1.01): False, witness = None
  Lip-APX (rho = 1.01): L_hat ~= 1.000000  (satisfies L_hat <= 1 <= 1.01 * L_hat)

=== 3. Theorem 1 & Remark 1 (MAX-CUT on triangle K_3 -> mpQP -> linear MPC) ===
  K_3: n = 3, m = 3, MAXCUT = 2, q = 48, omega = 145
  mpQP (3) integer data: L^2 / n ~= 2.028067
    k = 1: tau = 1.2083, L >= tau -> True (MAXCUT >= k is True)
    k = 2: tau = 2.0833, L >= tau -> True (MAXCUT >= k is True)
    k = 3: tau = 2.7083, L >= tau -> False (MAXCUT >= k is False)
  Linear MPC (4), N_h = 3: exact KKT ok = True, u_0*(xi_0) == z*(-x_0): True

=== 4. Theorem 2 & Lemma 2 (ReLU network -> mpQP & output scaling) ===
  Network: D = 1, N = 2, penalties gamma = [5], Pbar = 3
  mpQP (5) on [0, 1]: n_z = 3, n_c = 6, exact KKT on [0,1] = True (2 pieces)
    kappa =   1: L ~=   2.449, kappa*Lip(F) =   1.00, size(M_kappa) = 124 bits
    kappa =  10: L ~=  10.247, kappa*Lip(F) =  10.00, size(M_kappa) = 148 bits
    kappa = 100: L ~= 100.025, kappa*Lip(F) = 100.00, size(M_kappa) = 174 bits

=== 5. Lemmas 3-4 & Theorem 3 (scalar-parameter MAX-2SAT reduction) ===
  Formula C = {s_1, s_2, s_1 v s_2, not s_1}: n = 2, m = 4, MAX2SAT = 3
    k = 3: Lip(F_{C,k}) = 8, L / Pbar ~= 8, L >= tau -> True (KKT certified = True)
    k = 4: Lip(F_{C,k}) = 0, L / Pbar ~= 2.35e-05, L >= tau -> False (KKT certified = True)
```

### Minimal Python Snippets

**Check an index set and solve `Lip-DEC` / `Lip-APX` (Example 1, Lemma 1, Proposition 2):**

```python
from fractions import Fraction as Fr
from lipqp import example1, check_index_set, solve_lip_dec, solve_lip_apx

qp = example1()                                # 0-based row indices: (0,) is {1}, (0, 2) is {1, 3}
print(check_index_set(qp, (0,), tau=1))        # True  (full-dimensional, ||K_{1}||_2 = 1)
print(check_index_set(qp, (0, 2), tau=1))      # False (P_{1,3} = {0} is not full-dimensional)
print(solve_lip_dec(qp, tau=1))                # (True, (0,))
print(solve_lip_apx(qp, rho=Fr(101, 100)))     # rational L_hat with L_hat <= 1 <= 1.01 * L_hat
```

**Reduce `MAX-CUT` on the triangle $K_3$ to mpQP (3) and linear MPC (4) (Theorem 1, Remark 1):**

```python
from fractions import Fraction as Fr
from lipqp import mpc, thm1
from lipqp.maxcut import complete_graph

G = complete_graph(3)                          # n = 3, m = 3, MAXCUT(K_3) = 2
qp, d = thm1.instance(G)
L2_lo, _ = qp.lipschitz_sq_prop1()
tau2 = thm1.threshold(G.m, G.n, k=2)
tau3 = thm1.threshold(G.m, G.n, k=3)
print(L2_lo >= tau2 * tau2, L2_lo >= tau3 * tau3)  # True, False

md = mpc.data(G)                               # exact terminal weight P = I_{m+n}
cqp = mpc.condensed(md, horizon=3)
xi0 = [Fr(1, 2), Fr(-1, 4), Fr(3, 4), Fr(1, 5), Fr(-2, 5), Fr(0)]
res, U = mpc.certify_condensed(md, cqp, xi0)
print(res["ok"], U[:G.n] == thm1.z_star(d, [-v for v in xi0[:G.m]]))  # True, True
```

**Embed a ReLU network into mpQP (5) and inspect the Lemma 2 scaling bound (Theorem 2, Lemma 2):**

```python
from lipqp import ReLUNet, relu_mpqp
from lipqp.nn_mpqp import certify_interval, sandwich

net = ReLUNet(weights=[[[2], [1]], [[1, -1]]], biases=[[-1, 0], [0]])
inst = relu_mpqp(net)                          # exact penalties gamma via eq. (6)
ok, _ = certify_interval(inst)                 # exact KKT check on every piece of [0, 1]
s = sandwich(net, kappa=100)                   # kappa * Lip(F) <= L <= kappa * Lip(F) + Pbar
print(ok, float(s["L2"]) ** 0.5)               # True, ~100.025
```

**Build the scalar-parameter `MAX-2SAT` mpQP (Lemmas 3--4, Theorem 3):**

```python
from lipqp import thm3
from lipqp.nn_mpqp import certify_interval, sandwich

clauses = [((1, False), (1, False)), ((2, False), (2, False)),
           ((1, False), (2, False)), ((1, True), (1, True))]
red = thm3.decision_instance(n=2, clauses=clauses, k=3)
ok, _ = certify_interval(red["inst"])
s = sandwich(red["net"], red["kappa"])
print(ok, s["L2"] >= red["tau"] ** 2)          # True, True
```

---

## Paper-to-Code Map

All equation, lemma, theorem, and figure numbers match the paper:

| Paper item | Section | Module / script | Key functions & classes |
|---|---|---|---|
| Standard mpQP (1), Assumption 1, Lipschitz def. (2), Proposition 1, Example 1 | II-A | `lipqp/mpqp.py` | `MPQP`, `critical_region`, `regions`, `lipschitz_sq_prop1`, `example1` |
| Problems 1 & 2 (`Lip-DEC`, `Lip-APX`$_\rho$) | II-B | `lipqp/mpqp.py` | `solve_lip_dec`, `solve_lip_apx` |
| Lemma 1 (exact index-set check) & Corollary 1 (`Lip-DEC` $\in$ NP) | III-A | `lipqp/mpqp.py`, `lipqp/rational.py` | `check_index_set`, `MPQP.encoding_size`, `is_positive_definite`, `bitlen` |
| Definition 1 (`MAX-CUT` on simple undirected graphs) | III-B | `lipqp/maxcut.py` | `Graph`, `incidence`, `cut`, `maxcut` |
| Theorem 1: mpQP (3) and threshold $\tau$ | III-B | `lipqp/thm1.py` | `matrices`, `instance`, `z_star`, `multiplier`, `gain`, `threshold` |
| Remark 1: linear MPC embedding (4) with terminal weight $I_{m+n}$ | III-B | `lipqp/mpc.py` | `data`, `u0_formula`, `condensed`, `certify_condensed` |
| Rational ReLU networks and sparse builder | IV-A | `lipqp/network.py` | `ReLUNet`, `SparseBuilder` |
| Theorem 2: mpQP (5), penalties (6), Remark 2 (polynomial size) | IV-A | `lipqp/nn_mpqp.py` | `relu_constants`, `relu_mpqp`, `check_point`, `certify_interval`, `size_bits` |
| Lemma 2: output-scaling bounds (7)--(8) | IV-B | `lipqp/nn_mpqp.py` | `pbar`, `sandwich`, `size_bits` |
| Exact scalar piecewise affine tracing | IV--V | `lipqp/pwa.py` | `trace`, `lipschitz` |
| Lemma 3 & Fig. 1: Gray-code tent encoder $\mathcal{E}_n$ in (9) | V-A | `lipqp/encoder.py` | `gc_bits`, `build_encoder`, `subinterval_tent` |
| Definition 2, Lemma 4 & Corollary 2: network $F_{\mathcal{C},k}$ | V-A | `lipqp/max2sat.py` | `count_satisfied`, `max2sat_value`, `build_max2sat_net`, `gjs_formula` |
| Theorem 3(a)--(b) & Remark 3: scalar-parameter reductions | V-B | `lipqp/thm3.py` | `decision_instance`, `approx_exponent`, `approx_parameters` |
| Proposition 2: fixed-$n_c$ and fixed-$n_z$ exact algorithms | V-C | `lipqp/mpqp.py` | `solve_lip_dec`, `solve_lip_apx` |
| Fig. 2: exact verification on small instances | VI | `experiments/` | `exp_reduction_check.py`, `plot_reduction_check.py` |

---

## What Is Exact

* **Arbitrary-precision rationals.** Every matrix entry, primal solution, dual multiplier, breakpoint, and encoding size is stored as a Python `fractions.Fraction`. Equalities are checked with `==`, never floating-point tolerances.
* **Certified full-dimensionality.** For each index set $\mathcal{I}$ with linearly independent rows of $A_{\mathcal{I}}$, `scipy.optimize.linprog` only proposes a witness. Full-dimensionality is certified either by an exact rational strictly interior point $(x, \mu)$ or by an exact rational Motzkin/Farkas certificate of empty interior.
* **Exact spectral-norm inequalities and enclosures.** The decision test $\|K_{\mathcal{I}}\|_2 \ge \tau$ checks positive definiteness of $\tau^2 I - K_{\mathcal{I}}^\top K_{\mathcal{I}}$ via leading principal minors (Sylvester's criterion over `Fraction`, without division-by-zero pivoting issues). Rational intervals for $\|K_{\mathcal{I}}\|_2^2$ use SymPy exact real-root isolation on the characteristic polynomial.
* **Exact KKT certification.** For any scalar-input network embedded via Theorem 2, `pwa.trace` partitions $[0,1]$ into exact rational affine intervals and `certify_interval` checks the exact KKT conditions of mpQP (5) at every interval endpoint (by convexity of the KKT polyhedral optimality conditions on each linear piece, endpoint certification establishes exact optimality on the entire interval $[0,1]$).

---

## Running Tests & Reproducing Figures

```bash
# Run the full test suite (174 passed, 1 skipped in ~19 s without Gurobi)
python -m pytest -q

# Reproduce the exact verification data for Fig. 2 in results/reduction_check/
# (skips existing precomputed JSON files; pass --force to recompute from scratch, ~6 min)
python experiments/exp_reduction_check.py

# Regenerate Paper Fig. 2 (results/reduction_check_figs/fig_reduction_check.pdf)
python experiments/plot_reduction_check.py

# Regenerate the four README figures in docs/figures/
python experiments/make_readme_figures.py
```

The 145 JSON files stored in `results/reduction_check/` (30 graphs in `a/` and 115 `MAX-2SAT` pairs in `b_max2sat/`) are the exact precomputed data used to generate Fig. 2 of the paper. Running `exp_reduction_check.py` without `--force` leaves them intact and finishes immediately.

---

## Repository Layout

```text
mpqp-lipschitz-hardness/
├── lipqp/                         # Core exact-rational package
│   ├── rational.py                # Exact Fraction linear algebra, Sylvester test, bit-length
│   ├── mpqp.py                    # mpQP (1), Prop. 1, Example 1, Lemma 1, Prop. 2
│   ├── maxcut.py                  # Simple undirected graphs and exact MAX-CUT
│   ├── thm1.py                    # Theorem 1: MAX-CUT -> mpQP (3)
│   ├── mpc.py                     # Remark 1: linear MPC embedding (4)
│   ├── network.py                 # Rational ReLU networks and SparseBuilder
│   ├── pwa.py                     # Exact scalar piecewise affine tracing
│   ├── nn_mpqp.py                 # Theorem 2 (mpQP (5)-(6)) and Lemma 2 ((7)-(8))
│   ├── encoder.py                 # Lemma 3: Gray-code tent encoder E_n (9)
│   ├── max2sat.py                 # Definition 2 & Lemma 4: MAX-2SAT network F_{C,k}
│   └── thm3.py                    # Theorem 3: scalar-parameter reductions
├── examples/
│   └── quickstart.py              # Five small runnable demonstrations
├── experiments/
│   ├── exp_reduction_check.py     # Exact verification dataset generator (Fig. 2)
│   ├── plot_reduction_check.py    # Paper Fig. 2 PDF plotting script
│   └── make_readme_figures.py     # Generates docs/figures/*.png
├── tests/                         # 9 pytest modules covering every module and result
├── docs/figures/                  # PNG figures displayed in this README
├── results/
│   ├── reduction_check/           # 145 precomputed exact JSON certificates (Paper Fig. 2)
│   └── reduction_check_figs/      # Generated fig_reduction_check.pdf
├── requirements.txt
└── LICENSE                        # MIT License
```

---

## Citation

If you use this code, please cite the journal submission (and/or the preliminary version):

```bibtex
@unpublished{li2026np,
  title  = {{NP}-Hardness of Computing {Lipschitz} Constants for Multi-Parametric Quadratic Programs},
  author = {Li, Xingchen and Liu, Kunpeng and You, Keyou},
  note   = {Submitted to IEEE Transactions on Automatic Control},
  year   = {2026}
}

@inproceedings{li2026conference,
  title     = {{APX}-Hardness of Computing {Lipschitz} Constants for Multi-Parametric Quadratic Programs},
  author    = {Li, Xingchen and Liu, Kunpeng and You, Keyou},
  booktitle = {Proc.\ 65th IEEE Conf.\ Decis.\ Control},
  year      = {2026},
  note      = {to appear; preprint arXiv:2606.03862, Jun. 2026}
}
```

## License

MIT License. See [LICENSE](LICENSE).
