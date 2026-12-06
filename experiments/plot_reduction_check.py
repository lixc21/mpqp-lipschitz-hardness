"""Plot Fig. 2 of the paper (Section VI: numerical verification of the reductions).

Reads the precomputed JSON files written by `exp_reduction_check.py`; recomputes nothing.

Usage:
  python experiments/plot_reduction_check.py
  python experiments/plot_reduction_check.py [src_dir] [out_dir]

Panels:
  (a) Theorem 1 (Section III-B): exact L^2 / n versus MAXCUT(G) for 30 simple graphs (4 <= n <= 10),
      compared with the line y = x.
  (b) Theorem 3 (Section V-B): normalized Lipschitz constant L / Pbar (log scale) for the scaled
      mpQP M_kappa (kappa = ceil(Pbar) + 1) versus MAX2SAT(C) - k across 115 pairs (2 <= n <= 5).
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/reduction_check"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/reduction_check_figs"
os.makedirs(OUT, exist_ok=True)

BLUE = "#2a78d6"
ORANGE = "#d95f02"
INK = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 6.5,
    "legend.handletextpad": 0.3,
    "legend.borderaxespad": 0.25,
    "legend.labelspacing": 0.25,
    "pdf.fonttype": 42,
})


def load_panel(sub):
    files = sorted(glob.glob(os.path.join(SRC, sub, "*.json")))
    return [json.load(open(fp, encoding="utf-8")) for fp in files]


def main():
    panel_a = load_panel("a")
    panel_b = load_panel("b_max2sat")
    assert panel_a and panel_b, f"no JSON files found under {SRC}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 1.458), gridspec_kw=dict(wspace=0.45))

    # (a) Theorem 1: L^2 / n vs MAXCUT(G)
    mx = max(r["maxcut"] for r in panel_a) + 1
    ax1.scatter(
        [r["maxcut"] for r in panel_a],
        [r["thm1_L2_lo"] / r["n"] for r in panel_a],
        s=18,
        facecolors="none",
        edgecolors=BLUE,
        linewidths=0.85,
        zorder=3,
        label="mpQP",
    )
    ax1.plot([0, mx], [0, mx], color=INK, lw=0.7, ls=":", zorder=1, label=r"$y=x$")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax1.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax1.set_xlim(0, mx)
    ax1.set_ylim(0, mx)
    ax1.set_xlabel(r"$\mathrm{MAXCUT}(G)$", labelpad=1.5)
    ax1.set_ylabel(r"$L^2/n$", labelpad=1.5)
    ax1.legend(loc="upper left", handlelength=1.1)
    ax1.set_title("(a)", fontsize=7.5, loc="left", pad=2.5)

    # (b) Theorem 3: L / Pbar vs MAX2SAT(C) - k (log scale)
    below = [r for r in panel_b if r["max2sat"] < r["k"]]
    above = [r for r in panel_b if r["max2sat"] >= r["k"]]
    xs = [r["max2sat"] - r["k"] for r in panel_b]
    xlo, xhi = min(xs) - 0.8, max(xs) + 0.8

    ax2.axhline(1.0, color=INK, lw=0.65, ls=":", zorder=1)
    ax2.axvline(-0.5, color=INK, lw=0.65, ls=":", zorder=1)
    ax2.scatter(
        [r["max2sat"] - r["k"] for r in above],
        [r["L_over_Pbar_lo"] for r in above],
        s=14,
        marker="o",
        facecolors="none",
        edgecolors=BLUE,
        linewidths=0.75,
        zorder=3,
        label=r"$\geq k$",
    )
    ax2.scatter(
        [r["max2sat"] - r["k"] for r in below],
        [r["L_over_Pbar_lo"] for r in below],
        s=14,
        marker="o",
        facecolors="none",
        edgecolors=ORANGE,
        linewidths=0.75,
        zorder=3,
        label=r"$< k$",
    )
    ax2.set_yscale("log")
    ax2.set_xlim(xlo, xhi)
    ax2.set_ylim(2e-10, 6e3)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax2.yaxis.set_major_locator(FixedLocator([1e-9, 1e-6, 1e-3, 1e0, 1e3]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.text(xlo + 0.25, 2.2, r"$y=1$", fontsize=6.0, color=INK, ha="left", va="bottom")
    ax2.legend(loc="lower right", handlelength=0.8)
    ax2.set_xlabel(r"$\mathrm{MAX2SAT}(\mathcal{C})-k$", labelpad=1.5)
    ax2.set_ylabel(r"$L/\bar{P}$", labelpad=1.0)
    ax2.set_title("(b)", fontsize=7.5, loc="left", pad=2.5)

    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.245, top=0.89)
    pdf_path = os.path.join(OUT, "fig_reduction_check.pdf")
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)
    print(f"written {pdf_path} (panel a: {len(panel_a)} graphs; panel b: {len(panel_b)} pairs)")


if __name__ == "__main__":
    main()
