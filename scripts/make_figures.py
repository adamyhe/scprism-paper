#!/usr/bin/env python3
"""Generate publication-quality figures (PDF + PNG) and OUP LaTeX Table 1 for scprism.

Formatted on a strict 178 mm (7.008 in) Swiss grid for OUP Bioinformatics / GigaScience:
  - 1 main figure (Fig. 1: architecture schematic, TCGA-GBM parity, runtime, scaling)
  - 1 compact double-column Table 1 (OUP \\toprule/\\midrule/\\botrule)
  - 4 supplementary figures (Figs. S1-S4) on a shared 3-square column grid

All panel bounding boxes, spines, gutters, and panel letters are positioned in exact
inches with bbox_inches=None so every PDF is exactly 178 mm wide at true printed font
sizes (zero silent rescaling, zero misaligned baselines, zero wasted whitespace).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# Exact Oxford Bioinformatics / GigaScience double-column width = 178 mm (7.008 in)
WIDTH_MM = 178.0
WIDTH_IN = WIDTH_MM / 25.4

# Shared 3-square column grid across 7.008 in:
# 3 squares of 1.66 in + 0.64 in left margin + two 0.66 in gutters = 6.94 in (0.068 in right pad)
GRID3_S = 1.66
GRID3_X = (0.64, 2.96, 5.28)
GRID3_LBL_X = (0.04, 2.36, 4.68)
RIGHT_EDGE = 6.94

# Unified, restrained publication palette
C = {
    "ink": "#111827",
    "slate_dark": "#334155",
    "slate_mid": "#64748B",
    "slate_light": "#CBD5E1",
    "bg_tint": "#F8FAFC",
    "bg_edge": "#E2E8F0",
    "teal": "#0F766E",       # InstaPrism CUDA
    "teal_soft": "#CCFBF1",
    "cobalt": "#1D4ED8",     # BayesPrism Exact CUDA (Triton)
    "cobalt_soft": "#DBEAFE",
    "ochre": "#D97706",      # BayesPrism Poisson CUDA (Triton) / Ref update / M-step
    "ochre_soft": "#FEF3C7",
    "crimson": "#B91C1C",    # Malignant / tumor highlight
    "crimson_soft": "#FEE2E2",
    "plum": "#7E22CE",       # Tumor embedding highlight
    "plum_soft": "#F3E8FF",
}

CELL_COLORS = {
    "tumor": "#B91C1C",
    "myeloid": "#1D4ED8",
    "oligo": "#0F766E",
    "pericyte": "#D97706",
    "endothelial": "#64748B",
    "tcell": "#7E22CE",
}

BACKEND_LABELS = {
    "r_bayesprism": "R BayesPrism",
    "r_instaprism": "R InstaPrism",
    "instaprism_cpu_1t": "InstaPrism CPU (1t)",
    "instaprism_cpu_8t": "InstaPrism CPU (8t)",
    "instaprism_cpu": "InstaPrism CPU (8t)",
    "instaprism_cuda": "InstaPrism CUDA",
    "bayesprism_exact_cuda_triton": "BayesPrism Exact CUDA",
    "bayesprism_poisson_cuda": "BayesPrism Poisson CUDA",
    "bayesprism_exact_numpy_8t": "BayesPrism Exact CPU (8t)",
    "bayesprism_poisson_numpy_8t": "BayesPrism Poisson CPU (8t)",
}

BACKEND_COLORS = {
    "r_bayesprism": C["slate_light"],
    "r_instaprism": "#94A3B8",
    "instaprism_cpu_1t": "#94A3B8",
    "instaprism_cpu_8t": C["slate_dark"],
    "instaprism_cpu": C["slate_dark"],
    "instaprism_cuda": C["teal"],
    "bayesprism_exact_cuda_triton": C["cobalt"],
    "bayesprism_poisson_cuda": C["ochre"],
}


def _configure_style() -> None:
    font_dir = Path(__file__).resolve().parent / "fonts"
    registered_arimo = False
    if font_dir.is_dir():
        for ttf in sorted(font_dir.glob("Arimo-*.ttf")):
            fm.fontManager.addfont(str(ttf))
            registered_arimo = True

    sans_stack = ["Arimo", "Arial", "Helvetica", "DejaVu Sans"] if registered_arimo else [
        "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"
    ]

    rc: dict[str, Any] = {
        "font.family": "sans-serif",
        "font.sans-serif": sans_stack,
        "font.size": 6.8,
        "axes.labelsize": 7.0,
        "axes.labelcolor": C["ink"],
        "axes.labelpad": 2.8,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "xtick.color": C["slate_dark"],
        "ytick.color": C["slate_dark"],
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,
        "legend.fontsize": 6.0,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": C["slate_dark"],
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    if registered_arimo:
        rc.update(
            {
                "mathtext.fontset": "custom",
                "mathtext.rm": "Arimo",
                "mathtext.it": "Arimo:italic",
                "mathtext.bf": "Arimo:bold",
                "mathtext.cal": "Arimo:italic",
                "mathtext.default": "regular",
            }
        )
    plt.rcParams.update(rc)


def _ax_in(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    """Place an Axes at exact inch coordinates (x, y, w, h) inside fig."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def _label_in(fig: plt.Figure, letter: str, x: float, y: float) -> None:
    """Place a bold 8.5 pt panel letter at exact inch coordinates (x, y)."""
    fw, fh = fig.get_size_inches()
    fig.text(
        x / fw,
        y / fh,
        letter,
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="black",
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Exact physical dimensions preserved (no silent tight-bbox rescaling)
    fig.savefig(out_dir / f"{stem}.pdf", dpi=400, bbox_inches=None)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    print(f"Wrote {out_dir / stem}.pdf and .png")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _fmt_time(s: float) -> str:
    if s < 0.01:
        return f"{s * 1e3:.2f} ms"
    if s < 1.0:
        return f"{s * 1e3:.0f} ms"
    if s < 10.0:
        return f"{s:.2f} s"
    if s < 1000.0:
        return f"{s:.1f} s"
    return f"{s:,.0f} s"


# ---------------------------------------------------------------------------
# Visual tensor-flow architecture schematic (Fig 1a)
# ---------------------------------------------------------------------------
def _draw_matrix_glyph(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    kind: str,
    color: str,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    if kind == "sparse":
        ax.add_patch(
            mpatches.Rectangle((x, y), w, h, facecolor="white", edgecolor=color, lw=0.75, zorder=3)
        )
        xs = x + (0.12 + 0.76 * rng.random(22)) * w
        ys = y + (0.12 + 0.76 * rng.random(22)) * h
        ax.scatter(xs, ys, s=3.0, color=C["slate_mid"], edgecolors="none", zorder=4)
    elif kind == "dense":
        nr, nc = 5, 6
        cw, ch = w / nc, h / nr
        for i in range(nr):
            for j in range(nc):
                alpha = 0.14 + 0.55 * rng.random()
                ax.add_patch(
                    mpatches.Rectangle(
                        (x + j * cw, y + i * ch),
                        cw,
                        ch,
                        facecolor=color,
                        alpha=alpha,
                        edgecolor="white",
                        lw=0.25,
                        zorder=3,
                    )
                )
        ax.add_patch(
            mpatches.Rectangle((x, y), w, h, facecolor="none", edgecolor=color, lw=0.75, zorder=4)
        )
    elif kind == "bands":
        nb = 4
        bh = h / nb
        alphas = [0.22, 0.42, 0.18, 0.34]
        for i in range(nb):
            ax.add_patch(
                mpatches.Rectangle(
                    (x, y + i * bh),
                    w,
                    bh,
                    facecolor=color,
                    alpha=alphas[i % len(alphas)],
                    edgecolor="white",
                    lw=0.35,
                    zorder=3,
                )
            )
        ax.add_patch(
            mpatches.Rectangle((x, y), w, h, facecolor="none", edgecolor=color, lw=0.75, zorder=4)
        )
    elif kind == "fractions":
        nr = 5
        rh = h / nr
        cols = [C["crimson"], C["cobalt"], C["teal"], C["ochre"], C["slate_mid"]]
        for i in range(nr):
            props = rng.dirichlet([2.2, 1.4, 0.9, 0.6, 0.5])
            left = x
            for p, col in zip(props, cols):
                ax.add_patch(
                    mpatches.Rectangle(
                        (left, y + i * rh),
                        w * p,
                        rh,
                        facecolor=col,
                        alpha=0.86,
                        edgecolor="white",
                        lw=0.3,
                        zorder=3,
                    )
                )
                left += w * p
        ax.add_patch(
            mpatches.Rectangle((x, y), w, h, facecolor="none", edgecolor=color, lw=0.75, zorder=4)
        )


def _draw_crossed_cube(ax: plt.Axes, x: float, y: float, s: float) -> None:
    dx, dy = s * 0.42, s * 0.30
    front = [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]
    top = [(x, y + s), (x + dx, y + s + dy), (x + s + dx, y + s + dy), (x + s, y + s)]
    right = [(x + s, y), (x + s + dx, y + dy), (x + s + dx, y + s + dy), (x + s, y + s)]
    for poly, fc in [(front, "#F1F5F9"), (top, "#E2E8F0"), (right, "#CBD5E1")]:
        ax.add_patch(
            mpatches.Polygon(poly, closed=True, facecolor=fc, edgecolor=C["slate_mid"], lw=0.55, zorder=3)
        )
    ax.plot(
        [x - 0.05, x + s + dx + 0.05],
        [y - 0.04, y + s + dy + 0.04],
        color=C["crimson"],
        lw=1.3,
        zorder=5,
    )


def _draw_architecture(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 10.60)
    ax.set_ylim(0.08, 2.48)
    ax.axis("off")

    zones = [
        (0.04, 2.54, "Inputs & collapse"),
        (2.78, 3.10, "Initial inference"),
        (6.08, 2.16, "Reference update"),
        (8.42, 2.14, "Final & embedding"),
    ]
    for zx, zw, zlabel in zones:
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (zx, 0.12),
                zw,
                2.08,
                boxstyle="round,pad=0.02,rounding_size=0.07",
                facecolor=C["bg_tint"],
                edgecolor=C["bg_edge"],
                lw=0.55,
                zorder=0,
            )
        )
        ax.text(
            zx + zw / 2,
            2.26,
            zlabel,
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color=C["slate_dark"],
        )

    def arrow(x0: float, y0: float, x1: float, y1: float, color: str = C["slate_dark"], ls: str = "-") -> None:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.32,head_width=0.16",
                color=color,
                lw=0.85,
                ls=ls,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=4,
        )

    # Zone 1: Sparse scRNA CSR -> state reference phi; Bulk X (right-aligned with phi)
    _draw_matrix_glyph(ax, 0.22, 1.38, 0.66, 0.54, kind="sparse", color=C["slate_dark"], seed=1)
    ax.text(0.55, 1.97, "scRNA CSR", ha="center", va="bottom", fontsize=5.8, color=C["slate_mid"])
    ax.text(0.55, 1.31, r"$R_{M \times G}$", ha="center", va="top", fontsize=6.0, color=C["ink"])

    arrow(0.94, 1.65, 1.30, 1.65)

    _draw_matrix_glyph(ax, 1.36, 1.40, 0.86, 0.50, kind="bands", color=C["slate_dark"], seed=2)
    ax.text(1.79, 1.95, "States", ha="center", va="bottom", fontsize=5.8, color=C["slate_mid"])
    ax.text(1.79, 1.32, r"$\phi_{K \times G}$", ha="center", va="top", fontsize=6.0, color=C["ink"])

    _draw_matrix_glyph(ax, 1.36, 0.36, 0.86, 0.52, kind="dense", color=C["slate_dark"], seed=3)
    ax.text(1.79, 0.93, "Bulk", ha="center", va="bottom", fontsize=5.8, color=C["slate_mid"])
    ax.text(1.79, 0.29, r"$X_{N \times G}$", ha="center", va="top", fontsize=6.0, color=C["ink"])

    # Subtle AnnData / array entry badge linking to both R and X
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.22, 0.42), 0.66, 0.42,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor="white", edgecolor=C["slate_light"], lw=0.65, ls="--", zorder=3,
        )
    )
    ax.text(0.55, 0.70, "AnnData", ha="center", va="center", fontsize=5.5, fontweight="bold", color=C["slate_dark"], zorder=4)
    ax.text(0.55, 0.53, "/ array", ha="center", va="center", fontsize=5.2, color=C["slate_mid"], zorder=4)
    ax.plot([0.55, 0.55], [0.87, 1.07], color=C["slate_mid"], lw=0.65, ls=":", zorder=2)
    ax.plot([0.92, 1.32], [0.62, 0.62], color=C["slate_mid"], lw=0.65, ls=":", zorder=2)

    # Merge both inputs (phi and X) -> single arrow into mutually exclusive solver container
    in_x = 2.40
    solver_mid_y = 1.32
    ax.plot([2.28, in_x, in_x, 2.28], [1.65, 1.65, 0.62, 0.62], color=C["slate_dark"], lw=0.8, zorder=3)
    arrow(in_x, solver_mid_y, 2.90, solver_mid_y)

    # Zone 2: Dashed "choose one" solver container (InstaPrism OR BayesPrism) + crossed (N x G x K) cube
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (2.94, 0.62), 1.46, 1.40,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            facecolor="white", edgecolor=C["slate_mid"], lw=0.75, ls="--", zorder=2,
        )
    )

    ax.add_patch(
        mpatches.FancyBboxPatch(
            (3.04, 1.48), 1.26, 0.46,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=C["teal_soft"], edgecolor=C["teal"], lw=0.85, zorder=3,
        )
    )
    ax.text(3.67, 1.79, "InstaPrism", ha="center", va="center", fontsize=6.3, fontweight="bold", color=C["teal"], zorder=4)
    ax.text(3.67, 1.60, "GEMM / graph", ha="center", va="center", fontsize=5.5, color=C["ink"], zorder=4)

    # Centered "or" divider pill between mutually exclusive solvers
    ax.plot([3.12, 3.46], [1.32, 1.32], color=C["slate_light"], lw=0.7, zorder=3)
    ax.plot([3.88, 4.22], [1.32, 1.32], color=C["slate_light"], lw=0.7, zorder=3)
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (3.52, 1.24), 0.30, 0.16,
            boxstyle="round,pad=0.01,rounding_size=0.07",
            facecolor=C["bg_tint"], edgecolor=C["slate_light"], lw=0.65, zorder=4,
        )
    )
    ax.text(3.67, 1.32, "or", ha="center", va="center", fontsize=5.4, fontweight="bold", style="italic", color=C["slate_mid"], zorder=5)

    ax.add_patch(
        mpatches.FancyBboxPatch(
            (3.04, 0.70), 1.26, 0.46,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=C["cobalt_soft"], edgecolor=C["cobalt"], lw=0.85, zorder=3,
        )
    )
    ax.text(3.67, 1.01, "BayesPrism", ha="center", va="center", fontsize=6.3, fontweight="bold", color=C["cobalt"], zorder=4)
    ax.text(3.67, 0.82, "Numba / Triton", ha="center", va="center", fontsize=5.5, color=C["ink"], zorder=4)

    # Crossed-out 3D tensor annotation cleanly below the solver container (applies to both solvers)
    _draw_crossed_cube(ax, 3.06, 0.24, 0.20)
    ax.text(3.40, 0.36, r"no $N \times G \times K$", ha="left", va="center", fontsize=5.6, fontweight="bold", color=C["crimson"])

    # Single stem out of solver container -> symmetric fork to BOTH Z_gt and Z_{ng,mal}
    out_x = 4.64
    ax.plot([4.42, out_x], [solver_mid_y, solver_mid_y], color=C["slate_dark"], lw=0.8, zorder=3)
    ax.plot([out_x, out_x], [0.64, 1.60], color=C["slate_dark"], lw=0.8, zorder=3)
    arrow(out_x, 1.60, 4.92, 1.60)
    arrow(out_x, 0.64, 4.92, 0.64)

    _draw_matrix_glyph(ax, 4.98, 1.32, 0.48, 0.56, kind="bands", color=C["ochre"], seed=4)
    ax.text(5.22, 1.24, r"$Z_{gt}$", ha="center", va="top", fontsize=6.2, color=C["ink"])

    _draw_matrix_glyph(ax, 4.98, 0.42, 0.76, 0.44, kind="dense", color=C["crimson"], seed=5)
    ax.text(5.36, 0.34, r"$Z_{ng,\mathrm{mal}}$", ha="center", va="top", fontsize=6.1, color=C["ink"])

    # Zone 3: Factored reference update (psi_env shared + psi_mal per-sample)
    arrow(5.54, 1.60, 6.26, 1.60, color=C["ochre"])
    arrow(5.80, 0.64, 6.26, 0.64, color=C["crimson"])

    _draw_matrix_glyph(ax, 6.32, 1.34, 0.88, 0.48, kind="bands", color=C["slate_dark"], seed=6)
    ax.text(6.76, 1.88, "SIMD MAP", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C["ochre"])
    ax.text(6.76, 1.26, r"$\psi_{\mathrm{env}}$ (shared)", ha="center", va="top", fontsize=5.8, color=C["ink"])

    _draw_matrix_glyph(ax, 6.32, 0.42, 0.88, 0.46, kind="dense", color=C["crimson"], seed=7)
    ax.text(6.76, 0.94, "MLE", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C["crimson"])
    ax.text(6.76, 0.34, r"$\psi_{\mathrm{mal}}$ (per-sample)", ha="center", va="top", fontsize=5.8, color=C["ink"])

    bx = 7.46
    ax.plot([7.28, bx, bx, 7.28], [1.58, 1.58, 0.65, 0.65], color=C["slate_dark"], lw=0.8, zorder=3)
    ax.text(bx + 0.08, 1.12, "Factored\nref", ha="left", va="center", fontsize=5.6, color=C["slate_dark"])
    arrow(bx, 1.50, 8.52, 1.50)

    # Zone 4: Final pass + optional conditional EM embedding
    _draw_matrix_glyph(ax, 8.58, 1.22, 0.90, 0.62, kind="fractions", color=C["slate_dark"], seed=8)
    ax.text(9.03, 1.90, "Final pass", ha="center", va="bottom", fontsize=5.8, color=C["slate_mid"])
    ax.text(9.03, 1.14, r"$\theta_f, \theta_{\mathrm{cv}}$", ha="center", va="top", fontsize=6.2, color=C["ink"])

    ax.text(10.06, 1.62, "AnnData", ha="center", va="center", fontsize=5.5, fontweight="bold", color=C["slate_dark"])
    ax.text(10.06, 1.44, r"$Z$ / markers", ha="center", va="center", fontsize=5.3, color=C["slate_mid"])
    arrow(9.52, 1.53, 9.68, 1.53, color=C["slate_mid"], ls=":")

    arrow(9.03, 0.92, 9.03, 0.74, color=C["plum"], ls="--")
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (8.54, 0.24), 1.90, 0.44,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=C["plum_soft"], edgecolor=C["plum"], lw=0.75, zorder=3,
        )
    )
    ax.text(9.49, 0.52, "Conditional EM", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C["plum"], zorder=4)
    ax.text(9.49, 0.34, r"Fixed-point / Gibbs ($\eta, \omega$)", ha="center", va="center", fontsize=5.3, color=C["ink"], zorder=4)


# ---------------------------------------------------------------------------
# Main Figure 1 (178 mm x 3.96 in; tight vertical rhythm, exact spine alignment)
# ---------------------------------------------------------------------------
def make_fig1(results_dir: Path, out_dir: Path) -> None:
    b1 = _load_json(results_dir / "b1_gbm_deconv.json")
    b1_arr = np.load(results_dir / "b1_gbm_deconv_arrays.npz", allow_pickle=True)
    b2 = _load_json(results_dir / "b2_scaling.json")
    r_path = results_dir / "b1_r_gbm.json"
    b1_r = _load_json(r_path) if r_path.exists() else None

    fig = plt.figure(figsize=(WIDTH_IN, 3.84))

    # Row 0: Full-width schematic (aligned cleanly from left edge to RIGHT_EDGE)
    ax_a = _ax_in(fig, 0.14, 2.12, RIGHT_EDGE - 0.14, 1.62)
    _draw_architecture(ax_a)
    _label_in(fig, "a", 0.04, 3.66)

    # Row 1: Exact matched top/bottom spines (y = 0.42..1.86, H = 1.44 in)
    y_bot, h_bot = 0.42, 1.44
    lbl_y = y_bot + h_bot + 0.07

    # Panel b: TCGA-GBM concordance (strict 1.44 x 1.44 square)
    ax_b = _ax_in(fig, 0.50, y_bot, h_bot, h_bot)
    r_bp = b1_arr["r_bayesprism_theta_final"]
    r_cols = list(b1_arr["r_bayesprism_theta_final__cols"])
    py_cols = list(b1_arr["cell_types"])
    col_idx = [py_cols.index(c) for c in r_cols]
    py_bp = b1_arr["bayesprism_exact_cuda_triton__theta_final"][:, col_idx]

    for j, cname in enumerate(r_cols):
        ax_b.scatter(
            r_bp[:, j],
            py_bp[:, j],
            s=6.5,
            alpha=0.72,
            color=CELL_COLORS.get(cname, C["slate_mid"]),
            edgecolors="none",
            label=cname,
            rasterized=True,
        )
    ax_b.plot([0, 1], [0, 1], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    bp_row = next(r for r in b1["rows"] if r["label"] == "bayesprism_exact_cuda_triton")
    acc = bp_row["accuracy"]["vs_r_bayesprism_theta_final"]
    ax_b.text(
        0.04,
        0.95,
        f"$r = {acc['pearson_r']:.6f}$\n" + r"$\max|\Delta| = $" + f"{acc['max_abs_diff']:.1e}",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=5.8,
        color=C["ink"],
    )
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.02, 1.02)
    ax_b.set_xticks([0, 0.5, 1.0])
    ax_b.set_yticks([0, 0.5, 1.0])
    ax_b.set_xlabel(r"R BayesPrism $\theta_f$")
    ax_b.set_ylabel(r"scprism Exact CUDA $\theta_f$")
    ax_b.legend(
        loc="lower right",
        fontsize=5.4,
        markerscale=1.2,
        handletextpad=0.2,
        labelspacing=0.22,
        borderpad=0.1,
    )
    _label_in(fig, "b", 0.04, lbl_y)

    # Panel c: Paired TCGA-GBM wall time (left) + peak memory (right), shared y-axis
    ax_c = _ax_in(fig, 2.78, y_bot, 1.24, h_bot)
    ax_cm = _ax_in(fig, 4.14, y_bot, 0.90, h_bot)
    rows = [dict(r, is_r=False) for r in b1["rows"]]
    if b1_r:
        r_by_lbl = {rr["label"]: rr for rr in b1_r.get("rows", [])}
        # Pick fastest R InstaPrism workflow across core counts + 8-core R BayesPrism
        r_ip_candidates = [
            rr for rr in b1_r.get("rows", [])
            if rr.get("tool") == "R_InstaPrism" and rr.get("update", True)
        ]
        if r_ip_candidates:
            best_ip = min(r_ip_candidates, key=lambda rr: rr["timing"]["total"]["median_s"])
            rows.append(
                {
                    "label": f"r_instaprism_{best_ip['n_cores']}c",
                    "is_r": True,
                    "timing": {
                        "total": {"median_s": best_ip["timing"]["total"]["median_s"]},
                        "initial_inference": {"median_s": best_ip["timing"]["total"]["median_s"]},
                        "reference_update": {"median_s": 0.0},
                        "final_theta": {"median_s": 0.0},
                    },
                    "memory": dict(best_ip["memory"]),
                }
            )
        if "r_bayesprism_maxit500_8t" in r_by_lbl:
            rbp = r_by_lbl["r_bayesprism_maxit500_8t"]
            rows.append(
                {
                    "label": f"r_bayesprism_{rbp['n_cores']}c",
                    "is_r": True,
                    "timing": {
                        "total": {"median_s": rbp["timing"]["total"]["median_s"]},
                        "initial_inference": {"median_s": rbp["timing"]["total"]["median_s"]},
                        "reference_update": {"median_s": 0.0},
                        "final_theta": {"median_s": 0.0},
                    },
                    "memory": dict(rbp["memory"]),
                }
            )
    rows.sort(key=lambda r: r["timing"]["total"]["median_s"])
    short_y = {
        "r_bayesprism_8c": "R BP (8c)",
        "r_instaprism_4c": "R IP (4c)",
        "r_instaprism_2c": "R IP (2c)",
        "r_instaprism_1c": "R IP (1c)",
        "r_instaprism_8c": "R IP (8c)",
        "instaprism_cpu_1t": "IP CPU (1t)",
        "instaprism_cpu_8t": "IP CPU (8t)",
        "instaprism_cuda": "IP CUDA",
        "bayesprism_exact_cuda_triton": "BP Exact CUDA",
        "bayesprism_poisson_cuda": "BP Pois CUDA",
        "bayesprism_exact_numpy_8t": "BP Exact CPU (8t)",
        "bayesprism_poisson_numpy_8t": "BP Pois CPU (8t)",
    }
    y = np.arange(len(rows))
    is_r = np.array([r["is_r"] for r in rows], dtype=bool)
    init_s = np.array([r["timing"]["initial_inference"]["median_s"] for r in rows])
    upd_s = np.array([r["timing"]["reference_update"]["median_s"] for r in rows])
    fin_s = np.array([r["timing"]["final_theta"]["median_s"] for r in rows])
    tot_s = np.array([r["timing"]["total"]["median_s"] for r in rows])

    py_mask = ~is_r
    ax_c.barh(y[py_mask], init_s[py_mask], height=0.56, color=C["slate_dark"], label="Initial")
    ax_c.barh(y[py_mask], upd_s[py_mask], left=init_s[py_mask], height=0.56, color=C["ochre"], label="Ref upd.")
    ax_c.barh(y[py_mask], fin_s[py_mask], left=init_s[py_mask] + upd_s[py_mask], height=0.56, color="#94A3B8", label="Final")
    if np.any(is_r):
        ax_c.barh(
            y[is_r],
            tot_s[is_r],
            height=0.56,
            color="#E2E8F0",
            edgecolor=C["slate_mid"],
            linewidth=0.6,
            label="R ref",
        )
    for i, val in enumerate(tot_s):
        ax_c.text(val * 1.28, i, _fmt_time(val), va="center", ha="left", fontsize=5.1, color=C["ink"])

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.025, max(tot_s) * 140.0)
    ax_c.set_xticks([0.1, 1, 10, 100, 1000])
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([short_y.get(r["label"], r["label"]) for r in rows], fontsize=5.5)
    ax_c.set_xlabel("Wall time (s)")
    ax_c.legend(loc="lower right", fontsize=4.8, handlelength=0.85, labelspacing=0.18, borderpad=0.1)

    # Paired right sub-panel: Peak Memory (VRAM for CUDA, Host RSS for CPU/R)
    mem_vals = np.array(
        [
            float(r["memory"]["peak_vram_alloc_mb"])
            if (r["memory"].get("peak_vram_alloc_mb") or 0) > 0
            else float(r["memory"]["peak_rss_mb"])
            for r in rows
        ]
    )
    is_vram = np.array([(r["memory"].get("peak_vram_alloc_mb") or 0) > 0 for r in rows], dtype=bool)
    is_rss_py = (~is_vram) & (~is_r)
    ax_cm.barh(y[is_vram], mem_vals[is_vram], height=0.56, color=C["teal"], label="VRAM")
    ax_cm.barh(y[is_rss_py], mem_vals[is_rss_py], height=0.56, color=C["slate_mid"], label="RSS")
    if np.any(is_r):
        ax_cm.barh(
            y[is_r],
            mem_vals[is_r],
            height=0.56,
            color="#E2E8F0",
            edgecolor=C["slate_mid"],
            linewidth=0.6,
        )
    for i, (mv, rrow) in enumerate(zip(mem_vals, rows)):
        lbl_m = f"{mv:,.0f}*" if rrow["label"].startswith("r_bayesprism") else f"{mv:,.0f}"
        ax_cm.text(mv * 1.24, i, lbl_m, va="center", ha="left", fontsize=5.0, color=C["ink"])
    ax_cm.set_xscale("log")
    ax_cm.set_xlim(30, 110000)
    ax_cm.set_xticks([100, 1000, 10000])
    ax_cm.set_yticks(y)
    ax_cm.set_yticklabels([])
    ax_cm.tick_params(axis="y", length=0)
    ax_cm.set_xlabel("Peak mem (MB)")
    ax_cm.legend(loc="lower right", fontsize=4.8, handlelength=0.85, labelspacing=0.18, borderpad=0.1)
    _label_in(fig, "c", 2.00, lbl_y)

    # Panel d: Cohort scaling N = 50..5,000 (strict 1.44 x 1.44 square, flush right)
    ax_d = _ax_in(fig, RIGHT_EDGE - h_bot, y_bot, h_bot, h_bot)
    tumor_rows = [r for r in b2["cohort_scaling"] if r["tumor_mode"] and r["N"] >= 50]
    direct_specs = [
        ("bayesprism_exact_cuda_triton", "^", "BP Exact CUDA", (0.72, 2.05, "right")),
        ("bayesprism_poisson_cuda", "D", "BP Pois\nCUDA", (1.52, 0.26, "right")),
        ("instaprism_cpu", "s", "IP CPU (8t)", (1.42, 0.25, "right")),
        ("instaprism_cuda", "o", "IP CUDA", (1.42, 0.24, "right")),
    ]
    for lbl, marker, short_name, (fx, fy, ha) in direct_specs:
        pts = sorted((r for r in tumor_rows if r["label"] == lbl), key=lambda r: r["N"])
        if not pts:
            continue
        ns = [r["N"] for r in pts]
        ts = [r["timing"]["total"]["median_s"] for r in pts]
        col = BACKEND_COLORS[lbl]
        ax_d.plot(ns, ts, marker=marker, ms=3.2, lw=1.3, color=col)
        ax_d.text(
            ns[-1] * fx,
            ts[-1] * fy,
            short_name,
            ha=ha,
            va="center",
            fontsize=5.3,
            fontweight="bold",
            color=col,
        )

    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(32, 10500)
    ax_d.set_ylim(0.03, 900)
    ax_d.set_xticks([100, 1000, 10000])
    ax_d.set_yticks([0.1, 1, 10, 100])
    ax_d.set_xlabel("Cohort size $N$")
    ax_d.set_ylabel("Wall time (s)")
    _label_in(fig, "d", 5.08, lbl_y)

    _save(fig, out_dir, "fig1_scprism_overview")


# ---------------------------------------------------------------------------
# Supplementary Figure S1: Concordance with R implementations (theta_f & theta_cv)
# (2-row x 2-panel Swiss grid)
# ---------------------------------------------------------------------------
def make_figS1(results_dir: Path, out_dir: Path) -> None:
    from scipy import stats

    b1_arr = np.load(results_dir / "b1_gbm_deconv_arrays.npz", allow_pickle=True)

    s = 2.16
    x_cols = [1.06, 4.34]
    lbl_xs = [0.48, 3.76]
    y_bot = 0.44
    y_top = 3.04
    lbl_y_bot = y_bot + s + 0.08
    lbl_y_top = y_top + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 5.42))

    r_bp = b1_arr["r_bayesprism_theta_final"]
    r_bp_cols = list(b1_arr["r_bayesprism_theta_final__cols"])
    r_ip = b1_arr["r_instaprism_theta_ct"]
    r_ip_cols = list(b1_arr["r_instaprism_theta_ct__cols"])
    py_cols = list(b1_arr["cell_types"])
    idx_bp = [py_cols.index(c) for c in r_bp_cols]
    idx_ip = [py_cols.index(c) for c in r_ip_cols]

    # Panel a (top-left): Fraction parity with R across all 6 backends
    ax_a = _ax_in(fig, x_cols[0], y_top, s, s)
    err_specs = [
        ("IP\nCPU", np.abs(b1_arr["instaprism_cpu_8t__theta_ini_ct"][:, idx_ip] - r_ip).ravel(), C["slate_dark"]),
        ("IP\nCUDA", np.abs(b1_arr["instaprism_cuda__theta_ini_ct"][:, idx_ip] - r_ip).ravel(), C["teal"]),
        ("BP Ex.\nCPU", np.abs(b1_arr["bayesprism_exact_numpy_8t__theta_final"][:, idx_bp] - r_bp).ravel(), C["slate_mid"]),
        ("BP Po.\nCPU", np.abs(b1_arr["bayesprism_poisson_numpy_8t__theta_final"][:, idx_bp] - r_bp).ravel(), C["plum"]),
        ("BP Ex.\nCUDA", np.abs(b1_arr["bayesprism_exact_cuda_triton__theta_final"][:, idx_bp] - r_bp).ravel(), C["cobalt"]),
        ("BP Po.\nCUDA", np.abs(b1_arr["bayesprism_poisson_cuda__theta_final"][:, idx_bp] - r_bp).ravel(), C["ochre"]),
    ]
    xs = np.arange(len(err_specs))
    for i, (_, vals, col) in enumerate(err_specs):
        pos = np.clip(vals, 1e-16, None)
        q25, q50, q75 = np.percentile(pos, [25, 50, 75])
        mx = float(pos.max())
        ax_a.bar(i, q75 - q25, bottom=q25, width=0.50, color=col, alpha=0.24, edgecolor=col, lw=0.75)
        ax_a.hlines(q50, i - 0.25, i + 0.25, color=col, lw=1.7)
        ax_a.vlines(i, q75, mx, color=col, lw=0.85)
        ax_a.scatter([i], [mx], s=16, color=col, zorder=5)
        y_txt = mx * (3.0 if i < 2 else (2.4 if i % 2 == 0 else 7.2))
        ax_a.text(i, y_txt, f"{mx:.1e}", ha="center", va="bottom", fontsize=5.1, color=C["ink"])

    ax_a.axvline(1.5, ls=":", lw=0.65, color=C["slate_light"])
    ax_a.text(0.5, 1.5e-2, "vs R-IP", ha="center", va="bottom", fontsize=5.6, color=C["slate_mid"])
    ax_a.text(3.5, 1.5e-2, "vs R-BP", ha="center", va="bottom", fontsize=5.6, color=C["slate_mid"])
    ax_a.set_yscale("log")
    ax_a.set_ylim(1e-16, 1.0e-1)
    ax_a.set_xlim(-0.55, len(err_specs) - 0.45)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([sp[0] for sp in err_specs], fontsize=5.3)
    ax_a.set_ylabel(r"$|\theta_{\mathrm{scprism}} - \theta_{\mathrm{R}}|$")
    _label_in(fig, "a", lbl_xs[0], lbl_y_top)

    # Panel b (top-right): Ratio CV_scprism / CV_R across all 4 Gibbs modes (theta >= 0.05)
    r_cv = b1_arr["r_bayesprism_theta_cv_final"]
    active = (r_bp >= 1e-4) & np.isfinite(r_cv) & (r_cv > 0.0)
    stable = (r_bp >= 0.05) & np.isfinite(r_cv) & (r_cv > 0.0)

    ax_b = _ax_in(fig, x_cols[1], y_top, s, s)
    ratio_specs = [
        ("Exact\nCPU (8t)", "bayesprism_exact_numpy_8t", C["slate_dark"]),
        ("Exact\nCUDA", "bayesprism_exact_cuda_triton", C["cobalt"]),
        ("Poisson\nCPU (8t)", "bayesprism_poisson_numpy_8t", C["plum"]),
        ("Poisson\nCUDA", "bayesprism_poisson_cuda", C["ochre"]),
    ]
    ax_b.axhline(1.0, ls="--", lw=0.75, color=C["slate_mid"], zorder=0)
    for i, (_, lbl, col) in enumerate(ratio_specs):
        p_cv = b1_arr[f"{lbl}__theta_cv_final"][:, idx_bp]
        ms = stable & np.isfinite(p_cv) & (p_cv > 0.0)
        ratios = p_cv[ms] / r_cv[ms]
        q05, q25, q50, q75, q95 = np.percentile(ratios, [5, 25, 50, 75, 95])
        ax_b.bar(i, q75 - q25, bottom=q25, width=0.44, color=col, alpha=0.26, edgecolor=col, lw=0.75)
        ax_b.hlines(q50, i - 0.22, i + 0.22, color=col, lw=1.8)
        ax_b.vlines(i, q05, q25, color=col, lw=0.85)
        ax_b.vlines(i, q75, q95, color=col, lw=0.85)
        ax_b.hlines([q05, q95], i - 0.10, i + 0.10, color=col, lw=0.75)
        ax_b.text(i, q95 + 0.025, f"{q50:.3f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=col)
    ax_b.set_xlim(-0.55, len(ratio_specs) - 0.45)
    ax_b.set_ylim(0.74, 1.38)
    ax_b.set_xticks(np.arange(len(ratio_specs)))
    ax_b.set_xticklabels([sp[0] for sp in ratio_specs], fontsize=5.5)
    ax_b.set_ylabel(r"$\theta_{\mathrm{cv,scprism}} / \theta_{\mathrm{cv,R}}$ ($\theta \geq 0.05$)")
    _label_in(fig, "b", lbl_xs[1], lbl_y_top)

    # Row 2 (c, d): Strict 1:1 square posterior CV scatters vs R BayesPrism
    cv_panels = [
        (
            0,
            "c",
            [
                ("bayesprism_exact_numpy_8t", "Exact CPU (8t)", C["slate_dark"], "o"),
                ("bayesprism_exact_cuda_triton", "Exact CUDA", C["cobalt"], "^"),
            ],
            r"Exact Gibbs $\theta_{\mathrm{cv}}$",
        ),
        (
            1,
            "d",
            [
                ("bayesprism_poisson_numpy_8t", "Poisson CPU (8t)", C["plum"], "o"),
                ("bayesprism_poisson_cuda", "Poisson CUDA", C["ochre"], "^"),
            ],
            r"Poisson Gibbs $\theta_{\mathrm{cv}}$",
        ),
    ]
    for col_idx, letter, series, ylabel in cv_panels:
        ax_s = _ax_in(fig, x_cols[col_idx], y_bot, s, s)
        for lbl, short_name, col, marker in series:
            p_cv = b1_arr[f"{lbl}__theta_cv_final"][:, idx_bp]
            mm = active & np.isfinite(p_cv) & (p_cv > 0.0)
            ms = stable & np.isfinite(p_cv) & (p_cv > 0.0)
            rho = float(stats.spearmanr(p_cv[mm], r_cv[mm]).statistic)
            r_st = float(np.corrcoef(p_cv[ms], r_cv[ms])[0, 1])
            ax_s.scatter(
                r_cv[mm],
                p_cv[mm],
                s=6.0,
                alpha=0.28,
                color=col,
                marker=marker,
                edgecolors="none",
                rasterized=True,
                label=f"{short_name} ($\\rho={rho:.3f}$, $r={r_st:.2f}$)",
            )
        ax_s.plot([4e-4, 2.5], [4e-4, 2.5], "--", lw=0.7, color=C["slate_mid"], zorder=0)
        ax_s.set_xscale("log")
        ax_s.set_yscale("log")
        ax_s.set_xlim(4e-4, 2.5)
        ax_s.set_ylim(4e-4, 2.5)
        ax_s.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
        ax_s.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
        ax_s.set_xlabel(r"R BayesPrism $\theta_{\mathrm{cv}}$")
        ax_s.set_ylabel(ylabel)
        ax_s.legend(
            loc="lower right",
            fontsize=5.2,
            markerscale=1.4,
            handletextpad=0.25,
            labelspacing=0.26,
            borderpad=0.12,
        )
        _label_in(fig, letter, lbl_xs[col_idx], lbl_y_bot)

    _save(fig, out_dir, "figS1_parity_calibration")


# ---------------------------------------------------------------------------
# Supplementary Figure S2: GPU kernel fusion and VRAM scaling (1-row, 2 panels)
# ---------------------------------------------------------------------------
def make_figS2(results_dir: Path, out_dir: Path) -> None:
    b2 = _load_json(results_dir / "b2_scaling.json")
    b3 = _load_json(results_dir / "b3_ablations.json")

    y_bot, h_pan = 0.44, 1.48
    lbl_y = y_bot + h_pan + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 2.22))

    # Panel a: Eager PyTorch vs. fused Triton GPU Gibbs (Time + Peak VRAM)
    ax_at = _ax_in(fig, 0.94, y_bot, 1.54, h_pan)
    ax_av = _ax_in(fig, 2.60, y_bot, 1.46, h_pan)
    b3d = {r["label"]: r for r in b3["gpu_gibbs_ablation"]}
    ab_rows = [
        ("Torch Exact", b3d["torch_exact_notriton"]["seconds"], b3d["torch_exact_notriton"]["peak_vram_alloc_mb"], C["slate_light"]),
        ("Triton Exact", b3d["triton_exact_merged"]["seconds"], b3d["triton_exact_merged"]["peak_vram_alloc_mb"], C["cobalt"]),
        ("Torch Poisson", b3d["torch_poisson_notriton"]["seconds"], b3d["torch_poisson_notriton"]["peak_vram_alloc_mb"], C["slate_light"]),
        ("Triton Poisson", b3d["triton_poisson_merged"]["seconds"], b3d["triton_poisson_merged"]["peak_vram_alloc_mb"], C["ochre"]),
    ][::-1]
    ya = np.arange(len(ab_rows))
    ax_at.barh(ya, [r[1] for r in ab_rows], height=0.52, color=[r[3] for r in ab_rows])
    ax_at.set_xscale("log")
    ax_at.set_xlim(0.3, 190)
    ax_at.set_xticks([1, 10, 100])
    ax_at.set_yticks(ya)
    ax_at.set_yticklabels([r[0] for r in ab_rows], fontsize=5.8)
    ax_at.set_xlabel("Time (s)")
    for i, r in enumerate(ab_rows):
        ax_at.text(r[1] * 1.18, i, f"{r[1] + 1e-9:.2f} s", va="center", ha="left", fontsize=5.4, color=C["ink"])

    ax_av.barh(ya, [r[2] for r in ab_rows], height=0.52, color=[r[3] for r in ab_rows])
    ax_av.set_xlim(0, 480)
    ax_av.set_xticks([0, 200, 400])
    ax_av.tick_params(axis="y", labelleft=False)
    ax_av.set_xlabel("Peak VRAM (MB)")
    for i, r in enumerate(ab_rows):
        ax_av.text(r[2] + 9, i, f"{r[2]:.0f} MB", va="center", ha="left", fontsize=5.4, color=C["ink"])

    for sub in (ax_at, ax_av):
        sub.axhline(1.5, ls=":", lw=0.6, color=C["slate_light"])
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y)

    # Panel b: Peak GPU VRAM scaling vs cohort size N (tumor mode, N >= 50)
    ax_b = _ax_in(fig, 4.92, y_bot, RIGHT_EDGE - 4.92, h_pan)
    tumor_sc = [r for r in b2["cohort_scaling"] if r["tumor_mode"] and r["N"] >= 50]
    for lbl, name, col, mk, ls in [
        ("instaprism_cuda", "IP CUDA", C["teal"], "o", "-"),
        ("bayesprism_exact_cuda_triton", "BP Exact", C["cobalt"], "s", "-"),
        ("bayesprism_poisson_cuda", "BP Pois", C["ochre"], "^", "--"),
    ]:
        pts = sorted(
            [r for r in tumor_sc if r["label"] == lbl and r["memory"].get("peak_vram_alloc_mb")],
            key=lambda r: r["N"],
        )
        if not pts:
            continue
        ns = [r["N"] for r in pts]
        vrams = [r["memory"]["peak_vram_alloc_mb"] for r in pts]
        ax_b.plot(
            ns,
            vrams,
            linestyle=ls,
            marker=mk,
            ms=3.4 if lbl != "bayesprism_poisson_cuda" else 2.6,
            lw=1.35 if lbl != "bayesprism_poisson_cuda" else 1.05,
            color=col,
            label=name,
            zorder=4 if lbl == "bayesprism_poisson_cuda" else 3,
        )
    ax_b.set_xscale("log")
    ax_b.set_xlim(32, 8500)
    ax_b.set_ylim(0, 365)
    ax_b.set_xticks([100, 1000, 10000])
    ax_b.set_xlabel(r"Cohort size $N$")
    ax_b.set_ylabel("Peak VRAM (MB)")
    ax_b.annotate("269 MB", xy=(1000, 269.3), xytext=(650, 288), ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=C["cobalt"])
    ax_b.annotate("301 MB", xy=(5000, 300.7), xytext=(5500, 320), ha="right", va="bottom", fontsize=5.4, fontweight="bold", color=C["teal"])
    ax_b.legend(loc="lower right", fontsize=5.3, handlelength=1.15, borderpad=0.1, labelspacing=0.22)
    _label_in(fig, "b", 4.38, lbl_y)

    _save(fig, out_dir, "figS2_gpu_efficiency")


# ---------------------------------------------------------------------------
# Supplementary Figure S3: Host memory footprint, on-demand Z reconstruction,
# and sparse reference ingestion (1-row, 3 panels on GRID3)
# ---------------------------------------------------------------------------
def make_figS3(results_dir: Path, out_dir: Path) -> None:
    b2 = _load_json(results_dir / "b2_scaling.json")
    b3 = _load_json(results_dir / "b3_ablations.json")

    y_bot, h_bot = 0.44, GRID3_S
    lbl_y = y_bot + h_bot + 0.08
    w_pan = GRID3_S
    fig = plt.figure(figsize=(WIDTH_IN, 2.34))

    # Panel a: Cell-state Z bypass
    ax_a = _ax_in(fig, GRID3_X[0], y_bot, w_pan, h_bot)
    b3c = {(r["label"], int(r["keep_cell_state_z"])): r["python_tracemalloc_peak_mb"] for r in b3["keep_cell_state_z"]}
    cfgs = [("IP\nCPU", "instaprism_cpu"), ("IP\nCUDA", "instaprism_cuda"), ("BP\nCUDA", "bayesprism_cuda_triton")]
    x = np.arange(len(cfgs))
    w = 0.34
    keep_mb = [b3c[(k, 1)] for _, k in cfgs]
    drop_mb = [b3c[(k, 0)] for _, k in cfgs]
    ax_a.bar(x - w / 2, keep_mb, width=w, color=C["slate_light"], label="Keep state Z")
    ax_a.bar(x + w / 2, drop_mb, width=w, color=C["teal"], label="Default")
    for i, (km, dm) in enumerate(zip(keep_mb, drop_mb)):
        ax_a.text(i + w / 2, dm + 55, f"{km / dm:.0f}x", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C["teal"])
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([c[0] for c in cfgs], fontsize=5.6)
    ax_a.set_ylim(0, max(keep_mb) * 1.32)
    ax_a.set_ylabel("Peak host RAM (MB)")
    ax_a.legend(loc="upper right", fontsize=5.3, handlelength=0.95)
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y)

    # Panel b: On-demand batched Z rebuild
    ax_b = _ax_in(fig, GRID3_X[1], y_bot, w_pan, h_bot)
    b3e = {r["mode"]: r["timing"]["median_s"] * 1e3 for r in b2["rebuild_z"]}
    blbls = ["1", "2", "3", "6\nbatch", "6\nloop"]
    bvals = [
        b3e["rebuild_cell_type_z_1_types"],
        b3e["rebuild_cell_type_z_2_types"],
        b3e["rebuild_cell_type_z_3_types"],
        b3e["rebuild_cell_type_z_6_types"],
        b3e["loop_get_exp_all_types"],
    ]
    bcols = [C["slate_light"], C["slate_light"], C["slate_light"], C["teal"], C["slate_dark"]]
    ax_b.bar(np.arange(len(bvals)), bvals, width=0.56, color=bcols)
    for i, v in enumerate(bvals):
        ax_b.text(i, v + 4, f"{v:.0f}", ha="center", va="bottom", fontsize=5.6, color=C["ink"])
    ax_b.set_xticks(np.arange(len(blbls)))
    ax_b.set_xticklabels(blbls, fontsize=5.5)
    ax_b.set_ylim(0, max(bvals) * 1.20)
    ax_b.set_xlabel("Cell types requested")
    ax_b.set_ylabel("Wall time (ms)")
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y)

    # Panel c: Sparse CSR reference collapse (stacked Time & RAM matching row height)
    gap_c = 0.14
    h_sub = (h_bot - gap_c) / 2.0
    ax_cm = _ax_in(fig, GRID3_X[2], y_bot, w_pan, h_sub)
    ax_ct = _ax_in(fig, GRID3_X[2], y_bot + h_sub + gap_c, w_pan, h_sub)
    sp = b2["reference_collapse"]
    ms = [r["M_cells"] / 1e3 for r in sp]
    ts = [r["seconds"] for r in sp]
    mbs = [r["tracemalloc_peak_mb"] for r in sp]

    ax_ct.plot(ms, ts, "-o", ms=3.2, lw=1.35, color=C["slate_dark"])
    ax_ct.set_ylabel("Time (s)")
    ax_ct.set_ylim(0, max(ts) * 1.25)
    ax_ct.set_xticks([0, 100, 200])
    ax_ct.tick_params(axis="x", labelbottom=False)

    ax_cm.plot(ms, mbs, "-s", ms=3.2, lw=1.35, color=C["ochre"])
    ax_cm.set_ylabel("RAM (MB)")
    ax_cm.set_xlabel(r"scRNA cells $M$ ($\times 10^3$)")
    ax_cm.set_xticks([0, 100, 200])
    ax_cm.set_ylim(0, max(mbs) * 1.28)
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y)

    _save(fig, out_dir, "figS3_host_memory_sparse")


# ---------------------------------------------------------------------------
# Main Figure 2: Constrained fixed-point tumor-program embedding (1-row, 3 panels)
# ---------------------------------------------------------------------------
def make_fig2(results_dir: Path, out_dir: Path) -> None:
    b4 = _load_json(results_dir / "b4_embedding.json")
    b4_arr = np.load(results_dir / "b4_embedding_arrays.npz")

    y_bot, h_pan = 0.44, 1.44
    lbl_y = y_bot + h_pan + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 2.16))

    # Panel a: 20-cycle E-step / M-step wall time (Fixed-point vs. Gibbs MCEM)
    ax_a = _ax_in(fig, 1.18, y_bot, 1.80, h_pan)
    b4_rows = sorted(b4["rows"], key=lambda r: r["timing"]["total"]["median_s"])
    y4 = np.arange(len(b4_rows))
    e_s = np.array([r["timing"]["e_step"]["median_s"] for r in b4_rows])
    m_s = np.array([r["timing"]["m_step"]["median_s"] for r in b4_rows])
    t4 = np.array([r["timing"]["total"]["median_s"] for r in b4_rows])
    emb_labels = {
        "instaprism_cpu_1t": "Fixed-point CPU (1t)",
        "instaprism_cpu_8t": "Fixed-point CPU (8t)",
        "instaprism_cuda": "Fixed-point CUDA",
        "bayesprism_poisson_cuda": "Gibbs Poisson CUDA",
        "bayesprism_exact_cuda_triton": "Gibbs Exact CUDA",
    }

    ax_a.barh(y4, e_s, height=0.54, color=C["slate_dark"], label="E-step")
    ax_a.barh(y4, m_s, left=e_s, height=0.54, color=C["ochre"], label="M-step")
    for i, val in enumerate(t4):
        ax_a.text(val * 1.14, i, f"{val:.2f} s", va="center", ha="left", fontsize=5.5, color=C["ink"])
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.22, 160)
    ax_a.set_xticks([1, 10, 100])
    ax_a.set_yticks(y4)
    ax_a.set_yticklabels([emb_labels.get(r["label"], r["label"]) for r in b4_rows], fontsize=5.7)
    ax_a.set_xlabel("20-cycle wall time (s)")
    ax_a.legend(loc="lower right", fontsize=5.3, handlelength=0.95, borderpad=0.1, labelspacing=0.2)
    _label_in(fig, "a", 0.04, lbl_y)

    # Panel b: Program-weight (omega) parity — Fixed-point CUDA vs. Exact CUDA Gibbs
    ax_b = _ax_in(fig, 3.54, y_bot, h_pan, h_pan)
    omega_ex = b4_arr["bayesprism_exact_cuda_triton__omega"].ravel()
    omega_fp = b4_arr["instaprism_cuda__omega"].ravel()
    fp_row = next(r for r in b4["rows"] if r["label"] == "instaprism_cuda")
    acc_om = fp_row["omega_vs_ref"]
    ax_b.scatter(omega_ex, omega_fp, s=6.5, alpha=0.55, color=C["teal"], edgecolors="none", rasterized=True)
    lim_om = max(float(omega_ex.max()), float(omega_fp.max())) * 1.04
    ax_b.plot([0, lim_om], [0, lim_om], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    ax_b.text(
        0.04,
        0.95,
        f"$r = {acc_om['pearson_r']:.5f}$\nRMSE = {acc_om['rmse']:.2e}",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=5.5,
        color=C["ink"],
    )
    ax_b.set_xlim(-0.02, lim_om)
    ax_b.set_ylim(-0.02, lim_om)
    ax_b.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_xlabel(r"Gibbs Exact CUDA $\omega$")
    ax_b.set_ylabel(r"Fixed-point CUDA $\omega$")
    _label_in(fig, "b", 3.06, lbl_y)

    # Panel c: Program log-expression (log1p(1e6 * eta)) parity — Fixed-point vs. Exact Gibbs
    ax_c = _ax_in(fig, 5.50, y_bot, h_pan, h_pan)
    eta_ex = np.log1p(b4_arr["bayesprism_exact_cuda_triton__eta"].ravel() * 1e6)
    eta_fp = np.log1p(b4_arr["instaprism_cuda__eta"].ravel() * 1e6)
    acc_eta = fp_row["log_eta_vs_ref"]
    ax_c.scatter(eta_ex, eta_fp, s=2.2, alpha=0.22, color=C["cobalt"], edgecolors="none", rasterized=True)
    lim_eta = max(float(eta_ex.max()), float(eta_fp.max())) * 1.03
    ax_c.plot([0, lim_eta], [0, lim_eta], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    ax_c.text(
        0.04,
        0.95,
        f"$r = {acc_eta['pearson_r']:.5f}$\nRMSE = {acc_eta['rmse']:.2e}",
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=5.5,
        color=C["ink"],
    )
    ax_c.set_xlim(-0.2, lim_eta)
    ax_c.set_ylim(-0.2, lim_eta)
    ax_c.set_xticks([0, 2, 4, 6, 8, 10])
    ax_c.set_yticks([0, 2, 4, 6, 8, 10])
    ax_c.set_xlabel(r"Gibbs Exact $\log(1 + 10^6 \eta)$")
    ax_c.set_ylabel(r"Fixed-point $\log(1 + 10^6 \eta)$")
    _label_in(fig, "c", 5.04, lbl_y)

    _save(fig, out_dir, "fig2_tumor_embedding")


# ---------------------------------------------------------------------------
# Supplementary Figure S4: Embedding Gibbs ELBO & Poisson parity (3-square row)
# ---------------------------------------------------------------------------
def make_figS4(results_dir: Path, out_dir: Path) -> None:
    b4 = _load_json(results_dir / "b4_embedding.json")
    b4_arr = np.load(results_dir / "b4_embedding_arrays.npz")

    y_bot, s = 0.44, GRID3_S
    lbl_y = y_bot + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 2.34))

    # Panel a: Embedding objective trajectory
    ax_a = _ax_in(fig, GRID3_X[0], y_bot, s, s)
    elbo = np.asarray(b4_arr["bayesprism_exact_cuda_triton__elbo"], dtype=float)
    cycles = np.arange(1, len(elbo) + 1)
    ax_a.plot(cycles, (elbo - elbo[0]) / 1e8, "-o", ms=2.6, lw=1.3, color=C["cobalt"])
    ax_a.axhline(0.0, ls=":", lw=0.6, color=C["slate_light"])
    ax_a.set_xlabel("EM cycle")
    ax_a.set_ylabel(r"$\Delta(-\mathrm{ELBO})$ ($\times 10^8$)")
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y)

    # Panel b: Poisson CUDA Gibbs vs. Exact CUDA Gibbs omega
    ax_b = _ax_in(fig, GRID3_X[1], y_bot, s, s)
    omega_ex = b4_arr["bayesprism_exact_cuda_triton__omega"].ravel()
    omega_po = b4_arr["bayesprism_poisson_cuda__omega"].ravel()
    po_row = next(r for r in b4["rows"] if r["label"] == "bayesprism_poisson_cuda")
    acc_om = po_row["omega_vs_ref"]
    ax_b.scatter(omega_ex, omega_po, s=7, alpha=0.55, color=C["ochre"], edgecolors="none", rasterized=True)
    lim_om = max(float(omega_ex.max()), float(omega_po.max())) * 1.04
    ax_b.plot([0, lim_om], [0, lim_om], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    ax_b.text(
        0.04,
        0.95,
        f"$r = {acc_om['pearson_r']:.5f}$\nRMSE = {acc_om['rmse']:.2e}",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=5.6,
        color=C["ink"],
    )
    ax_b.set_xlim(-0.02, lim_om)
    ax_b.set_ylim(-0.02, lim_om)
    ax_b.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_xlabel(r"Gibbs Exact CUDA $\omega$")
    ax_b.set_ylabel(r"Gibbs Poisson CUDA $\omega$")
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y)

    # Panel c: Poisson CUDA Gibbs vs. Exact CUDA Gibbs log-eta
    ax_c = _ax_in(fig, GRID3_X[2], y_bot, s, s)
    eta_ex = np.log1p(b4_arr["bayesprism_exact_cuda_triton__eta"].ravel() * 1e6)
    eta_po = np.log1p(b4_arr["bayesprism_poisson_cuda__eta"].ravel() * 1e6)
    acc_eta = po_row["log_eta_vs_ref"]
    ax_c.scatter(eta_ex, eta_po, s=2.2, alpha=0.22, color=C["ochre"], edgecolors="none", rasterized=True)
    lim_eta = max(float(eta_ex.max()), float(eta_po.max())) * 1.03
    ax_c.plot([0, lim_eta], [0, lim_eta], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    ax_c.text(
        0.04,
        0.95,
        f"$r = {acc_eta['pearson_r']:.5f}$\nRMSE = {acc_eta['rmse']:.2e}",
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=5.6,
        color=C["ink"],
    )
    ax_c.set_xlim(-0.2, lim_eta)
    ax_c.set_ylim(-0.2, lim_eta)
    ax_c.set_xticks([0, 2, 4, 6, 8, 10])
    ax_c.set_yticks([0, 2, 4, 6, 8, 10])
    ax_c.set_xlabel(r"Gibbs Exact $\log(1 + 10^6 \eta)$")
    ax_c.set_ylabel(r"Gibbs Poisson $\log(1 + 10^6 \eta)$")
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y)

    _save(fig, out_dir, "figS4_tumor_embedding")


# ---------------------------------------------------------------------------
# Supplementary Figure S5: Hybrid fixed-point + single-pass Gibbs uncertainty
# (3-square row, matches Fig. S4 Swiss grid)
# ---------------------------------------------------------------------------
def make_figS5(results_dir: Path, out_dir: Path) -> None:
    b6_path = results_dir / "b6_hybrid_cv.json"
    if not b6_path.exists():
        print(f"Skipping Fig. S5 ({b6_path} not found)")
        return
    b6 = _load_json(b6_path)
    b6_arr = np.load(results_dir / "b6_hybrid_cv_arrays.npz")
    b1 = _load_json(results_dir / "b1_gbm_deconv.json")

    y_bot, s = 0.44, GRID3_S
    lbl_y = y_bot + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 2.34))

    dec_by = {r["label"]: r for r in b6["deconvolution"]}
    emb_by = {r["label"]: r for r in b6["embedding"]}
    b1_by = {r["label"]: r for r in b1["rows"]}

    # Panel a: Deconvolution theta_cv parity (Hybrid compute_cv=True vs. Full Exact CUDA Gibbs)
    ax_a = _ax_in(fig, GRID3_X[0], y_bot, s, s)
    bp_th = b6_arr["deconv__full_bp_exact_cuda__theta"]
    bp_cv = b6_arr["deconv__full_bp_exact_cuda__theta_cv"]
    for lbl, name, col, mk, sz in [
        ("hybrid_exact_cpu_8t", "Hybrid CPU (8t)", C["slate_mid"], "s", 6.5),
        ("hybrid_exact_cuda", "Hybrid CUDA", C["plum"], "o", 7.0),
    ]:
        if f"deconv__{lbl}__theta_cv" not in b6_arr:
            continue
        hv = b6_arr[f"deconv__{lbl}__theta_cv"]
        mask = (bp_th >= 1e-4) & np.isfinite(bp_cv) & np.isfinite(hv) & (bp_cv > 0) & (hv > 0)
        m_act = dec_by[lbl]["cv_vs_full_bp_cuda"]["active_1e4"]
        m_sub = dec_by[lbl]["cv_vs_full_bp_cuda"]["substantial_005"]
        ax_a.scatter(
            bp_cv[mask],
            hv[mask],
            s=sz,
            alpha=0.42 if "cpu" in lbl else 0.55,
            color=col,
            marker=mk,
            edgecolors="none",
            label=f"{name} ($\\rho$={m_act['spearman_rho']:.3f}, med={m_sub['median_ratio']:.3f})",
            rasterized=True,
        )
    ax_a.plot([3e-4, 3.0], [3e-4, 3.0], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(3e-4, 3.0)
    ax_a.set_ylim(3e-4, 3.0)
    ax_a.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_a.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_a.set_xlabel(r"Full Exact CUDA Gibbs $\theta_{\mathrm{cv}}$")
    ax_a.set_ylabel(r"Hybrid $\theta_{\mathrm{cv}}$ (compute_cv)")
    ax_a.legend(
        loc="lower right",
        fontsize=4.6,
        markerscale=1.1,
        handletextpad=0.2,
        labelspacing=0.22,
        borderpad=0.1,
    )
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y)

    # Panel b: Embedding omega_cv parity (Hybrid FP + 1 Gibbs pass vs. 20-cycle Exact CUDA Gibbs)
    ax_b = _ax_in(fig, GRID3_X[1], y_bot, s, s)
    eb_om = b6_arr["embed__full_gibbs_exact_cuda__omega"]
    eb_cv = b6_arr["embed__full_gibbs_exact_cuda__omega_cv"]
    for lbl, name, col, mk, sz in [
        ("hybrid_exact_cpu_8t", "Hybrid CPU (8t)", C["slate_mid"], "s", 6.5),
        ("hybrid_exact_cuda", "Hybrid CUDA", C["plum"], "o", 7.0),
    ]:
        if f"embed__{lbl}__omega_cv" not in b6_arr:
            continue
        hv = b6_arr[f"embed__{lbl}__omega_cv"]
        mask = (eb_om >= 1e-4) & np.isfinite(eb_cv) & np.isfinite(hv) & (eb_cv > 0) & (hv > 0)
        m_act = emb_by[lbl]["cv_vs_full_gibbs_cuda"]["active_1e4"]
        m_sub = emb_by[lbl]["cv_vs_full_gibbs_cuda"]["substantial_005"]
        ax_b.scatter(
            eb_cv[mask],
            hv[mask],
            s=sz,
            alpha=0.42 if "cpu" in lbl else 0.55,
            color=col,
            marker=mk,
            edgecolors="none",
            label=f"{name} ($\\rho$={m_act['spearman_rho']:.3f}, med={m_sub['median_ratio']:.3f})",
            rasterized=True,
        )
    ax_b.plot([3e-4, 3.0], [3e-4, 3.0], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(3e-4, 3.0)
    ax_b.set_ylim(3e-4, 3.0)
    ax_b.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_b.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_b.set_xlabel(r"20-cycle Exact CUDA Gibbs $\omega_{\mathrm{cv}}$")
    ax_b.set_ylabel(r"Hybrid $\omega_{\mathrm{cv}}$ (compute_cv)")
    ax_b.legend(
        loc="lower right",
        fontsize=4.6,
        markerscale=1.1,
        handletextpad=0.2,
        labelspacing=0.22,
        borderpad=0.1,
    )
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y)

    # Panel c: Wall-time comparison (Fixed-point vs. Hybrid compute_cv=True vs. Full Gibbs)
    ax_c = _ax_in(fig, GRID3_X[2], y_bot, s, s)
    groups = ["Deconv\nCUDA", "Deconv\nCPU (8t)", "Embed\nCUDA"]
    fp_vals = [
        dec_by["ip_cuda"]["timing"]["median_s"],
        dec_by["ip_cpu_8t"]["timing"]["median_s"],
        emb_by["fp_cuda"]["timing"]["median_s"],
    ]
    hyb_vals = [
        dec_by["hybrid_exact_cuda"]["timing"]["median_s"],
        dec_by["hybrid_exact_cpu_8t"]["timing"]["median_s"],
        emb_by["hybrid_exact_cuda"]["timing"]["median_s"],
    ]
    full_vals = [
        dec_by["full_bp_exact_cuda"]["timing"]["median_s"],
        b1_by["bayesprism_exact_numpy_8t"]["timing"]["total"]["median_s"],
        emb_by["full_gibbs_exact_cuda"]["timing"]["median_s"],
    ]
    x = np.arange(len(groups))
    w = 0.25
    bars_fp = ax_c.bar(x - w, fp_vals, width=w, color=C["teal"], label="Fixed-point")
    bars_hyb = ax_c.bar(x, hyb_vals, width=w, color=C["plum"], label="Hybrid CV")
    bars_full = ax_c.bar(x + w, full_vals, width=w, color=C["cobalt"], label="Full Gibbs")
    for bars in (bars_fp, bars_hyb, bars_full):
        for bar in bars:
            v = bar.get_height()
            txt = f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 1.18,
                txt,
                ha="center",
                va="bottom",
                fontsize=4.7,
                color=C["ink"],
            )
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.04, 1500)
    ax_c.set_yticks([0.1, 1, 10, 100, 1000])
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(groups, fontsize=5.6)
    ax_c.set_ylabel("Wall time (s)")
    ax_c.legend(
        loc="upper left",
        fontsize=4.8,
        handlelength=0.9,
        labelspacing=0.18,
        borderpad=0.1,
    )
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y)

    _save(fig, out_dir, "figS5_hybrid_cv")


# ---------------------------------------------------------------------------
# Supplementary Table S1: Full TCGA-GBM deconvolution summary (one-column supp)
# ---------------------------------------------------------------------------
def make_tableS1(results_dir: Path, tables_dir: Path) -> None:
    b1 = _load_json(results_dir / "b1_gbm_deconv.json")
    r_path = results_dir / "b1_r_gbm.json"
    b1_r = _load_json(r_path) if r_path.exists() else None

    lines = [
        r"\begin{table}[ht!]",
        r"\caption{TCGA-GBM deconvolution benchmark summary ($N=169$ samples, $G=16{,}145$ genes, $K_{\mathrm{state}}=73$ cell states, $C=6$ cell types) on AMD Ryzen 7 9800X3D + NVIDIA RTX 5080. Stage columns report median initial inference / reference update / final pass times (single run for R BayesPrism and CPU Gibbs at matched $\texttt{maxit}=500$); Host RSS is isolated process peak resident set size (CUDA rows include $\sim$1\,GB of static PyTorch/CUDA runtime overhead); VRAM is peak allocated GPU memory; parity is maximum absolute difference $\max|\Delta|$ vs. R InstaPrism initial $\theta^{(0)}$ (R-IP) or R BayesPrism final $\theta_f$ (R-BP). $^*$Parent R process RSS (excluding 8 worker processes). $^\dagger$R InstaPrism initial / \texttt{InstaPrism\_update} at its fastest core count on this CPU (4 cores; 1/2/4/8-core medians: 36.38/34.96/34.66/45.13\,s).}\label{tab:S1}",
        r"\centering",
        r"\footnotesize",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccc@{}}",
        r"\toprule",
        r"Method & Total (s) & Init / Upd / Final (s) & Host RSS (MB) & VRAM (MB) & Parity ($\max|\Delta|$) \\",
        r"\midrule",
    ]

    if b1_r:
        r_by_lbl = {rr["label"]: rr for rr in b1_r.get("rows", [])}
        added_r = False
        if "r_bayesprism_maxit500_8t" in r_by_lbl:
            rr = r_by_lbl["r_bayesprism_maxit500_8t"]
            tot = rr["timing"]["total"]["median_s"]
            rss = f"{rr['memory']['peak_rss_mb']:,.0f}$^*$"
            lines.append(
                f"R BayesPrism ({rr['n_cores']}c) & {tot:.1f} & --- & {rss} & --- & Ref. \\\\"
            )
            added_r = True
        r_ip_candidates = [
            rr for rr in b1_r.get("rows", [])
            if rr.get("tool") == "R_InstaPrism" and rr.get("update", True)
        ]
        if r_ip_candidates:
            best_ip = min(r_ip_candidates, key=lambda rr: rr["timing"]["total"]["median_s"])
            tot = best_ip["timing"]["total"]["median_s"]
            t_init = best_ip["timing"]["initial_inference"]["median_s"]
            t_upd = best_ip["timing"]["update_and_final"]["median_s"]
            rss = f"{best_ip['memory']['peak_rss_mb']:,.0f}"
            lines.append(
                f"R InstaPrism ({best_ip['n_cores']}c)$^\\dagger$ & {tot:.2f} & {t_init:.2f} / {t_upd:.2f}$^\\dagger$ & {rss} & --- & Ref. \\\\"
            )
            added_r = True
        if added_r:
            lines.append(r"\midrule")

    order = [
        "instaprism_cpu_1t",
        "instaprism_cpu_8t",
        "instaprism_cuda",
        "bayesprism_poisson_numpy_8t",
        "bayesprism_exact_numpy_8t",
        "bayesprism_poisson_cuda",
        "bayesprism_exact_cuda_triton",
    ]
    rows_by_lbl = {r["label"]: r for r in b1["rows"]}
    for lbl in order:
        if lbl not in rows_by_lbl:
            continue
        r = rows_by_lbl[lbl]
        name = BACKEND_LABELS[lbl]
        t = r["timing"]
        tot = t["total"]["median_s"]
        tot_str = f"{tot:.1f}" if tot >= 100.0 else (f"{tot:.2f}" if tot >= 10.0 else f"{tot:.3f}")
        stages = f"{t['initial_inference']['median_s']:.2f} / {t['reference_update']['median_s']:.2f} / {t['final_theta']['median_s']:.2f}"
        rss_str = f"{r['memory']['peak_rss_mb']:,.0f}"
        vram = r["memory"].get("peak_vram_alloc_mb")
        vram_str = f"{vram:,.0f}" if (vram and vram > 0) else "---"
        if lbl.startswith("instaprism"):
            par = f"{r['accuracy']['vs_r_instaprism_theta_ini_ct']['max_abs_diff']:.2e} (R-IP)"
        else:
            par = f"{r['accuracy']['vs_r_bayesprism_theta_final']['max_abs_diff']:.2e} (R-BP)"
        lines.append(f"{name} & {tot_str} & {stages} & {rss_str} & {vram_str} & {par} \\\\")

    lines.extend(
        [
            r"\botrule",
            r"\end{tabular*}",
            r"\end{table}",
        ]
    )
    tables_dir.mkdir(parents=True, exist_ok=True)
    out = tables_dir / "tableS1_summary.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scprism OUP figures and Supplementary Table S1")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "fig")
    parser.add_argument("--tables-dir", type=Path, default=Path(__file__).resolve().parent.parent / "tables")
    args = parser.parse_args()

    _configure_style()
    make_fig1(args.results_dir, args.out_dir)
    make_fig2(args.results_dir, args.out_dir)
    make_figS1(args.results_dir, args.out_dir)
    make_figS2(args.results_dir, args.out_dir)
    make_figS3(args.results_dir, args.out_dir)
    make_figS4(args.results_dir, args.out_dir)
    make_figS5(args.results_dir, args.out_dir)
    make_tableS1(args.results_dir, args.tables_dir)


if __name__ == "__main__":
    main()
