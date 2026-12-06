"""Generate the PNG figures displayed in README.md directly from `lipqp` and `results/`.

Outputs written to `docs/figures/`:
  1. example1.png         -- Why lower-dimensional critical regions must be excluded (Example 1)
  2. encoder_n3.png       -- Gray-code tent encoder E_3(x) (Paper Fig. 1, Lemma 3)
  3. max2sat_demo.png     -- Scalar MAX-2SAT network F_{C,k}(x) for k = 2, 3, 4 (Lemma 4)
  4. reduction_check.png  -- Exact verification of Theorems 1 and 3 (Paper Fig. 2, Section VI)

Usage:
  python experiments/make_readme_figures.py
"""
import glob
import json
import math
import os
import sys
from fractions import Fraction as Fr

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from lipqp.encoder import build_encoder, gc_bits          # noqa: E402
from lipqp.max2sat import build_max2sat_net, count_satisfied  # noqa: E402
from lipqp.mpqp import example1                           # noqa: E402
from lipqp.pwa import trace, lip_scalar                   # noqa: E402

OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)

BLUE = "#1f77b4"
BLUE_LIGHT = "#2a78d6"
ORANGE = "#d95f02"
TEAL = "#1b9e77"
INK = "#3f3f3c"
GRID = "#e4e3df"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.75,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 8.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def make_example1():
    """Plot Example 1: z*(x) = (|x|, 0) vs spurious gain of P_{1,3} = {0}."""
    qp = example1()
    regs = {R["active"]: R for R in qp.regions()}
    assert not regs[(0, 2)]["fulldim"]
    xs = [-1.0, 0.0, 1.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw=dict(wspace=0.35, width_ratios=[1.3, 1.0]))

    # Left: solution map components and affine candidate z_{1,3}(x) = (x, -x)
    ax1.plot(xs, [1.0, 0.0, 1.0], color=BLUE, lw=2.0, label=r"$z_1^*(x)=|x|$ (active $P_{\{2\}}, P_{\{1\}}$)")
    ax1.plot(xs, [0.0, 0.0, 0.0], color=TEAL, lw=2.0, label=r"$z_2^*(x)=0$")
    ax1.plot([-0.75, 0.75], [-0.75, 0.75], color=ORANGE, lw=1.2, ls="--", alpha=0.85,
             label=r"$z_{\{1,3\}}(x)=(x,-x)$")
    ax1.plot([-0.75, 0.75], [0.75, -0.75], color=ORANGE, lw=1.2, ls="--", alpha=0.85)
    ax1.scatter([0.0], [0.0], s=48, color=ORANGE, zorder=5, label=r"$P_{\{1,3\}}=\{0\}$ (0-D)")
    ax1.set_xlim(-1.05, 1.05)
    ax1.set_ylim(-0.98, 1.15)
    ax1.set_xlabel(r"Parameter $x \in [-1, 1]$")
    ax1.set_ylabel("Decision entries")
    ax1.set_title("(a) Solution map vs. candidate on $P_{\\{1,3\\}}=\\{0\\}$", loc="left", fontsize=9.3)
    ax1.legend(
        loc="lower center",
        fontsize=7.3,
        ncol=2,
        columnspacing=0.9,
        handlelength=1.6,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
        borderpad=0.3,
    )

    # Right: gain spectral norms
    labels = [r"$P_{\{1\}}=[0,1]$", r"$P_{\{2\}}=[-1,0]$", r"$P_{\{1,3\}}=\{0\}$"]
    vals = [1.0, 1.0, math.sqrt(2.0)]
    colors = [BLUE, BLUE, ORANGE]
    bars = ax2.bar(labels, vals, color=colors, width=0.55, edgecolor=INK, linewidth=0.6)
    ax2.axhline(1.0, color=INK, lw=0.9, ls=":", label=r"True $L = 1$")
    for bar, v, tag in zip(bars, vals, ["1", "1", r"$\sqrt{2}\approx1.41$"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.05, tag,
                 ha="center", va="bottom", fontsize=8.3, color=INK)
    ax2.set_ylim(0, 1.75)
    ax2.set_ylabel(r"Gain norm $\|K_{\mathcal{I}}\|_2$")
    ax2.set_title("(b) Full-dim. vs. 0-D region norms", loc="left", fontsize=9.3)
    ax2.tick_params(axis="x", labelsize=7.7)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.19, top=0.86)
    p = os.path.join(OUT, "example1.png")
    fig.savefig(p, dpi=240)
    plt.close(fig)
    print("written", p)


def make_encoder_n3():
    """Plot Paper Fig. 1: Gray-code encoder E_3(x) evaluated directly from `build_encoder(3)`."""
    n = 3
    enc = build_encoder(n)
    grid = [Fr(i, 1 << (n + 1)) for i in range((1 << (n + 1)) + 1)]
    tr = trace(enc.net, 0, 1, extra=grid)
    xs = [float(x) for x in tr.pts]
    ys = [[float(v[k]) for v in tr.out] for k in range(n + 1)]
    row_labels = [r"$\chi_1(x)$", r"$\chi_2(x)$", r"$\chi_3(x)$", r"$T_4(x)$"]
    row_colors = [BLUE, BLUE, BLUE, ORANGE]

    fig, axes = plt.subplots(4, 1, figsize=(6.8, 3.1), sharex=True, gridspec_kw=dict(hspace=0.32))
    for r, ax in enumerate(axes):
        for j in range(1, 8):
            ax.axvline(j / 8.0, color="#c8c8c8", lw=0.65, ls="--", zorder=1)
        ax.plot(xs, ys[r], color=row_colors[r], lw=1.7, zorder=3)
        ax.set_ylim(-0.08, 1.15)
        ax.set_yticks([0, 1])
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRID, ls=":", lw=0.6)
        ax.text(1.015, 0.5, row_labels[r], transform=ax.transAxes, va="center", ha="left", fontsize=9.5)
        if r == 0:
            for j in range(8):
                bits = "".join(str(b) for b in gc_bits(j, n))
                ax.text((j + 0.5) / 8.0, 1.24, bits, ha="center", va="bottom",
                        fontsize=8.5, family="monospace", color=INK)
            ax.set_title(r"Gray-code bits $\mathrm{gc}_1(j)\,\mathrm{gc}_2(j)\,\mathrm{gc}_3(j)$ above each subinterval $I_j$",
                         fontsize=9.2, pad=18, color=INK)

    ticks = [k / 8.0 for k in range(9)]
    tlabels = ["0"] + [rf"$\frac{{{k}}}{{8}}$" for k in range(1, 8)] + ["1"]
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels(tlabels)
    axes[-1].set_xlim(0, 1)
    axes[-1].set_xlabel(r"$x \in [0, 1]$", labelpad=2)

    fig.subplots_adjust(left=0.06, right=0.90, bottom=0.14, top=0.84)
    p = os.path.join(OUT, "encoder_n3.png")
    fig.savefig(p, dpi=240)
    plt.close(fig)
    print("written", p)


def make_max2sat_demo():
    """Plot Lemma 4 on a 2-variable, 4-clause MAX-2SAT formula with optimum 3."""
    n = 2
    clauses = [
        ((1, False), (1, False)),   # s_1
        ((2, False), (2, False)),   # s_2
        ((1, False), (2, False)),   # s_1 or s_2
        ((1, True), (1, True)),     # not s_1
    ]
    sat_counts = [count_satisfied(gc_bits(j, n), clauses) for j in range(4)]
    assert sat_counts == [1, 2, 3, 3]

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.35), sharey=True, gridspec_kw=dict(wspace=0.14))
    configs = [
        (2, BLUE, r"$k = 2 < 3$ ($\mathrm{Lip}=24$)"),
        (3, TEAL, r"$k = 3 = \mathrm{MAX2SAT}$ ($\mathrm{Lip}=8$)"),
        (4, ORANGE, r"$k = 4 > 3$ ($\mathrm{Lip}=0$)"),
    ]
    for ax, (k, color, title) in zip(axes, configs):
        net = build_max2sat_net(n, clauses, k)
        tr = trace(net, 0, 1, extra=[Fr(i, 8) for i in range(9)])
        lip = lip_scalar(tr.pts, tr.out)
        assert lip == 8 * max(0, 2 * 3 - 2 * k + 1)
        xs = [float(x) for x in tr.pts]
        ys = [float(v[0]) for v in tr.out]
        for j in range(1, 4):
            ax.axvline(j / 4.0, color="#c8c8c8", lw=0.65, ls="--", zorder=1)
        ax.plot(xs, ys, color=color, lw=2.0, zorder=3)
        ax.fill_between(xs, 0, ys, color=color, alpha=0.14, zorder=2)
        for j in range(4):
            bits = "".join(str(b) for b in gc_bits(j, n))
            ax.text((j + 0.5) / 4.0, 3.22, f"{bits}\n({sat_counts[j]})",
                    ha="center", va="bottom", fontsize=7.2, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.15, 3.95)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"])
        ax.set_xlabel(r"$x \in [0, 1]$")
        ax.set_title(title, fontsize=8.8, pad=6)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(r"$F_{\mathcal{C},k}(x)$")
    axes[0].set_yticks([0, 1, 2, 3])
    fig.suptitle(
        r"Lemma 4: $\mathcal{C}=\{s_1,\ s_2,\ s_1\vee s_2,\ \neg s_1\}$ ($\mathrm{MAX2SAT}=3$); labels show $\mathrm{gc}(j)$ and satisfied count",
        fontsize=9.2,
        y=0.98,
    )
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.20, top=0.79)
    p = os.path.join(OUT, "max2sat_demo.png")
    fig.savefig(p, dpi=240)
    plt.close(fig)
    print("written", p)


def make_reduction_check():
    """Render Paper Fig. 2 as a crisp wide PNG for README.md."""
    src = os.path.join(ROOT, "results", "reduction_check")
    panel_a = [json.load(open(fp, encoding="utf-8")) for fp in sorted(glob.glob(os.path.join(src, "a", "*.json")))]
    panel_b = [json.load(open(fp, encoding="utf-8")) for fp in sorted(glob.glob(os.path.join(src, "b_max2sat", "*.json")))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw=dict(wspace=0.35))

    mx = max(r["maxcut"] for r in panel_a) + 1
    ax1.scatter(
        [r["maxcut"] for r in panel_a],
        [r["thm1_L2_lo"] / r["n"] for r in panel_a],
        s=36, facecolors="none", edgecolors=BLUE_LIGHT, linewidths=1.3, zorder=3, label="mpQP (3)",
    )
    ax1.plot([0, mx], [0, mx], color=INK, lw=1.0, ls=":", zorder=1, label=r"$y = x$")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax1.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax1.set_xlim(0, mx)
    ax1.set_ylim(0, mx)
    ax1.set_xlabel(r"$\mathrm{MAXCUT}(G)$")
    ax1.set_ylabel(r"$L^2 / n$")
    ax1.legend(loc="upper left")
    ax1.set_title("(a) Theorem 1: 30 simple graphs ($4 \\leq n \\leq 10$)", loc="left", fontsize=9.3)

    below = [r for r in panel_b if r["max2sat"] < r["k"]]
    above = [r for r in panel_b if r["max2sat"] >= r["k"]]
    xs = [r["max2sat"] - r["k"] for r in panel_b]
    xlo, xhi = min(xs) - 0.8, max(xs) + 0.8
    ax2.axhline(1.0, color=INK, lw=0.95, ls=":", zorder=1)
    ax2.axvline(-0.5, color=INK, lw=0.95, ls=":", zorder=1)
    ax2.scatter(
        [r["max2sat"] - r["k"] for r in above],
        [r["L_over_Pbar_lo"] for r in above],
        s=28, facecolors="none", edgecolors=BLUE_LIGHT, linewidths=1.1, zorder=3, label=r"$\mathrm{MAX2SAT} \geq k$",
    )
    ax2.scatter(
        [r["max2sat"] - r["k"] for r in below],
        [r["L_over_Pbar_lo"] for r in below],
        s=28, facecolors="none", edgecolors=ORANGE, linewidths=1.1, zorder=3, label=r"$\mathrm{MAX2SAT} < k$",
    )
    ax2.set_yscale("log")
    ax2.set_xlim(xlo, xhi)
    ax2.set_ylim(2e-10, 6e3)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax2.yaxis.set_major_locator(FixedLocator([1e-9, 1e-6, 1e-3, 1e0, 1e3]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.text(xlo + 0.3, 2.3, r"$y = 1$", fontsize=8.0, color=INK, ha="left", va="bottom")
    ax2.legend(loc="lower right", fontsize=8.0)
    ax2.set_xlabel(r"$\mathrm{MAX2SAT}(\mathcal{C}) - k$")
    ax2.set_ylabel(r"$L / \bar{P}$")
    ax2.set_title("(b) Theorem 3: 115 MAX-2SAT pairs ($2 \\leq n \\leq 5$)", loc="left", fontsize=9.3)

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.18, top=0.87)
    p = os.path.join(OUT, "reduction_check.png")
    fig.savefig(p, dpi=240)
    plt.close(fig)
    print("written", p)


def main():
    make_example1()
    make_encoder_n3()
    make_max2sat_demo()
    make_reduction_check()


if __name__ == "__main__":
    main()
