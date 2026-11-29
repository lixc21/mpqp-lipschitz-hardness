"""Fig. 1 of the paper (Sec. VI, numerical check of the reductions); one IEEE column, two panels.

Reads the JSON files written by exp_reduction_check.py; recomputes nothing.

  python experiments/plot_reduction_check.py

(a) Theorem 1 and Sec. III-B: L^2/n against MAXCUT(G) for the mpQP (3) and for the first
    input of the MPC problem (5) (N_h = 1 and N_h = 2 share one marker; the values coincide).
(b) Corollary 4: Lipschitz constant of the output of H_{C,k} on [0,1] (= the Lipschitz constant of the last entry of the solution map of the mpQP of
    Lemma 2), divided by 2^{n+1}, against MAX2SAT(C) - k; dotted line max{0, 2x+1} (Lemma 4).
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/reduction_check"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/reduction_check_figs"
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK2, GRID = "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 6.5, "legend.handletextpad": 0.3,
    "legend.borderaxespad": 0.2, "legend.labelspacing": 0.25, "pdf.fonttype": 42,
})


def load(sub):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(SRC, sub, "*.json")))]


A, B = load("a"), load("b_max2sat")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 1.55), gridspec_kw=dict(wspace=0.42))

# (a) mpQP (3) and first input of MPC (5)
mx = max(r["maxcut"] for r in A) + 1
ax1.plot([0, mx], [0, mx], color=INK2, lw=0.6, ls=":", zorder=1)
ax1.scatter([r["maxcut"] for r in A], [r["thm1_L2_lo"] / r["n"] for r in A], s=22, facecolors="none",
            edgecolors=BLUE, linewidths=0.9, zorder=3, label="mpQP (3)")
mpc = [(r["maxcut"], r[f"mpc{h}_L2_lo"] / r["n"]) for h in (1, 2) for r in A if f"mpc{h}_L2_lo" in r]
ax1.scatter([p[0] for p in mpc], [p[1] for p in mpc], s=14, marker="x", color=ORANGE, linewidths=0.8,
            zorder=4, label="MPC (5)")
ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
ax1.set_xlim(0, mx)
ax1.set_ylim(0, mx)
ax1.set_xlabel(r"$\mathrm{MAXCUT}(G)$", labelpad=1)
ax1.set_ylabel(r"$L^2/n$", labelpad=1)
ax1.legend(loc="upper left", handlelength=1.0)
ax1.set_title("(a)", fontsize=7.5, loc="left", pad=2)

# (b) MAX-2SAT networks H_{C,k}; coinciding points overlap
xs = [r["max2sat"] - r["k"] for r in B]
lo, hi = min(xs), max(xs)
ax2.plot([lo - 0.6, -0.5, hi + 0.6], [0, 0, 2 * hi + 2.2], color=INK2, lw=0.6, ls=":", zorder=1)
ax2.scatter(xs, [r["ratio"] for r in B], s=22, facecolors="none", edgecolors=BLUE, linewidths=0.9, zorder=3)
ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
ax2.set_xlim(lo - 0.6, hi + 0.6)
ax2.set_ylim(-0.6, 2 * hi + 2)
ax2.set_xlabel(r"$\mathrm{MAX2SAT}(\mathcal{C})-k$", labelpad=1)
ax2.set_ylabel(r"$\mathrm{Lip}(H_{\mathcal{C},k})/2^{n+1}$", labelpad=1)
ax2.set_title("(b)", fontsize=7.5, loc="left", pad=2)

fig.subplots_adjust(left=0.105, right=0.985, bottom=0.235, top=0.9)
fig.savefig(os.path.join(OUT, "fig_reduction_check.pdf"), dpi=300)
print("written", OUT, "panel a:", len(A), "graphs,", len(mpc), "MPC points; panel b:", len(B), "pairs")
