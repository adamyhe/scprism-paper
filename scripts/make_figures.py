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
    ax.text(9.49, 0.34, r"programs $\eta, \omega$", ha="center", va="center", fontsize=5.6, color=C["ink"], zorder=4)


# ---------------------------------------------------------------------------
# Main Figure 1 (178 mm x 3.96 in; tight vertical rhythm, exact spine alignment)
# ---------------------------------------------------------------------------
def make_fig1(results_dir: Path, out_dir: Path) -> None:
    b1 = _load_json(results_dir / "b1_gbm_deconv.json")
    b1_arr = np.load(results_dir / "b1_gbm_deconv_arrays.npz", allow_pickle=True)
    b2 = _load_json(results_dir / "b2_scaling.json")
    r_path = results_dir / "b1_r_gbm.json"
    b1_r = _load_json(r_path) if r_path.exists() else None

    fig = plt.figure(figsize=(WIDTH_IN, 3.98))

    # Row 0: Full-width schematic (aligned cleanly from left edge to RIGHT_EDGE)
    ax_a = _ax_in(fig, 0.14, 2.26, RIGHT_EDGE - 0.14, 1.62)
    _draw_architecture(ax_a)
    _label_in(fig, "a", 0.04, 3.80)

    # Row 1: Exact matched top/bottom spines (y = 0.42..2.00, H = 1.58 in)
    y_bot, h_bot = 0.42, 1.58
    lbl_y = y_bot + h_bot + 0.07

    # Panel b: TCGA-GBM concordance (strict 1.58 x 1.58 square)
    ax_b = _ax_in(fig, 0.58, y_bot, h_bot, h_bot)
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

    # Panel c: TCGA-GBM runtime breakdown (exact same height 1.58 in as b and d!)
    ax_c = _ax_in(fig, 3.04, y_bot, 1.62, h_bot)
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
    ax_c.barh(y[py_mask], upd_s[py_mask], left=init_s[py_mask], height=0.56, color=C["ochre"], label="Ref update")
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
        ax_c.text(val * 1.28, i, _fmt_time(val), va="center", ha="left", fontsize=5.5, color=C["ink"])

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.025, max(tot_s) * 65.0)
    ax_c.set_xticks([0.1, 1, 10, 100, 1000])
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([short_y.get(r["label"], r["label"]) for r in rows], fontsize=5.8)
    ax_c.set_xlabel("TCGA-GBM wall time (s)")
    ax_c.legend(loc="lower right", fontsize=5.1, handlelength=0.95, labelspacing=0.20, borderpad=0.1)
    _label_in(fig, "c", 2.26, lbl_y)

    # Panel d: Cohort scaling N = 10..5,000 (strict 1.58 x 1.58 square, flush right)
    ax_d = _ax_in(fig, RIGHT_EDGE - h_bot, y_bot, h_bot, h_bot)
    tumor_rows = [r for r in b2["cohort_scaling"] if r["tumor_mode"]]
    direct_specs = [
        ("bayesprism_exact_cuda_triton", "^", "BP Exact CUDA", (0.85, 1.45, "right")),
        ("bayesprism_poisson_cuda", "D", "BP Pois\nCUDA", (1.22, 0.80, "left")),
        ("instaprism_cpu", "s", "IP CPU (8t)", (1.42, 0.12, "right")),
        ("instaprism_cuda", "o", "IP CUDA", (1.42, 0.17, "right")),
    ]
    for lbl, marker, short_name, (fx, fy, ha) in direct_specs:
        pts = sorted((r for r in tumor_rows if r["label"] == lbl), key=lambda r: r["N"])
        if not pts:
            continue
        ns = [r["N"] for r in pts]
        ts = [r["timing"]["total"]["median_s"] for r in pts]
        col = BACKEND_COLORS[lbl]
        ax_d.plot(ns, ts, marker=marker, ms=3.3, lw=1.3, color=col)
        ax_d.text(
            ns[-1] * fx,
            ts[-1] * fy,
            short_name,
            ha=ha,
            va="center",
            fontsize=5.5,
            fontweight="bold",
            color=col,
        )

    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(7, 10500)
    ax_d.set_ylim(0.03, 160)
    ax_d.set_xlabel("Cohort size $N$")
    ax_d.set_ylabel("Wall time (s)")
    _label_in(fig, "d", 4.78, lbl_y)

    _save(fig, out_dir, "fig1_scprism_overview")


# ---------------------------------------------------------------------------
# Supplementary Figure S1: Parity, ground-truth RMSE, calibration & CV parity
# (2-row x 3-square Swiss grid)
# ---------------------------------------------------------------------------
def make_figS1(results_dir: Path, out_dir: Path) -> None:
    from scipy import stats

    b1_arr = np.load(results_dir / "b1_gbm_deconv_arrays.npz", allow_pickle=True)
    b5 = _load_json(results_dir / "b5_ground_truth.json")
    b5_arr = np.load(results_dir / "b5_ground_truth_arrays.npz", allow_pickle=True)

    s = GRID3_S
    y_bot = 0.44
    y_top = 2.66
    lbl_y_bot = y_bot + s + 0.08
    lbl_y_top = y_top + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 4.58))

    # Panel a: Fraction parity with R across all 6 backends
    ax_a = _ax_in(fig, GRID3_X[0], y_top, s, s)
    r_bp = b1_arr["r_bayesprism_theta_final"]
    r_bp_cols = list(b1_arr["r_bayesprism_theta_final__cols"])
    r_ip = b1_arr["r_instaprism_theta_ct"]
    r_ip_cols = list(b1_arr["r_instaprism_theta_ct__cols"])
    py_cols = list(b1_arr["cell_types"])
    idx_bp = [py_cols.index(c) for c in r_bp_cols]
    idx_ip = [py_cols.index(c) for c in r_ip_cols]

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
        ax_a.bar(i, q75 - q25, bottom=q25, width=0.50, color=col, alpha=0.24, edgecolor=col, lw=0.7)
        ax_a.hlines(q50, i - 0.25, i + 0.25, color=col, lw=1.6)
        ax_a.vlines(i, q75, mx, color=col, lw=0.8)
        ax_a.scatter([i], [mx], s=14, color=col, zorder=5)
        y_txt = mx * (3.2 if i < 2 else (2.4 if i % 2 == 0 else 8.0))
        ax_a.text(i, y_txt, f"{mx:.1e}", ha="center", va="bottom", fontsize=4.6, color=C["ink"])

    ax_a.axvline(1.5, ls=":", lw=0.6, color=C["slate_light"])
    ax_a.text(0.5, 1.4e-2, "vs R-IP", ha="center", va="bottom", fontsize=5.4, color=C["slate_mid"])
    ax_a.text(3.5, 1.4e-2, "vs R-BP", ha="center", va="bottom", fontsize=5.4, color=C["slate_mid"])
    ax_a.set_yscale("log")
    ax_a.set_ylim(1e-16, 1.0e-1)
    ax_a.set_xlim(-0.55, len(err_specs) - 0.45)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([sp[0] for sp in err_specs], fontsize=5.0)
    ax_a.set_ylabel(r"$|\theta_{\mathrm{scprism}} - \theta_{\mathrm{R}}|$")
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y_top)

    # Panel b: Ground-truth RMSE
    ax_b = _ax_in(fig, GRID3_X[1], y_top, s, s)
    regimes = ["non_tumor_balanced", "tumor_heterogeneous", "tumor_low_depth"]
    regime_labels = ["Non-tumor\n500K", "Tumor\n500K", "Tumor\n50K"]
    methods = [
        ("instaprism_cuda", "IP CUDA", C["teal"]),
        ("bayesprism_exact_cuda_triton", "BP Exact CUDA", C["cobalt"]),
        ("bayesprism_poisson_cuda", "BP Pois CUDA", C["ochre"]),
    ]
    x = np.arange(len(regimes))
    w = 0.25
    for k, (mlbl, mname, col) in enumerate(methods):
        vals = [
            next(r for r in b5["rows"] if r["scenario"] == reg and r["label"] == mlbl)["final_vs_true"]["rmse"]
            for reg in regimes
        ]
        ax_b.bar(x + (k - 1) * w, vals, width=w * 0.9, color=col, label=mname)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(regime_labels, fontsize=5.8)
    ax_b.set_ylim(0, 0.032)
    ax_b.set_ylabel(r"Final $\theta$ RMSE")
    ax_b.legend(loc="upper left", fontsize=5.6, handlelength=1.0)
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y_top)

    # Panel c: Gibbs uncertainty calibration
    ax_c = _ax_in(fig, GRID3_X[2], y_top, s, s)
    for reg, col, lbl in [
        ("tumor_heterogeneous", C["cobalt"], "500K"),
        ("tumor_low_depth", C["ochre"], "50K"),
    ]:
        row = next(r for r in b5["rows"] if r["scenario"] == reg and r["label"] == "bayesprism_exact_cuda_triton")
        rho = row["uncertainty_calibration"]["sd_vs_abs_err_spearman"]
        th_true = b5_arr[f"{reg}__theta_true"].ravel()
        th_hat = b5_arr[f"{reg}__bayesprism_exact_cuda_triton__theta_final"].ravel()
        sd = th_hat * b5_arr[f"{reg}__bayesprism_exact_cuda_triton__theta_cv_final"].ravel()
        err = np.abs(th_hat - th_true)
        mask = (sd > 1e-5) & (err > 1e-5)
        ax_c.scatter(sd[mask], err[mask], s=4.5, alpha=0.14, color=col, edgecolors="none", rasterized=True)
        qs = np.quantile(sd[mask], np.linspace(0, 1, 9))
        bx_list, by_list = [], []
        for q0, q1 in zip(qs[:-1], qs[1:]):
            in_b = mask & (sd >= q0) & (sd <= q1)
            if in_b.sum() >= 5:
                bx_list.append(float(np.median(sd[in_b])))
                by_list.append(float(np.median(err[in_b])))
        ax_c.plot(bx_list, by_list, "-o", ms=3.0, lw=1.35, color=col, label=f"{lbl} ($\\rho={rho:.2f}$)")

    ax_c.plot([1.2e-4, 4e-2], [1.2e-4, 4e-2], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(1.2e-4, 4e-2)
    ax_c.set_ylim(1.2e-4, 1.5e-1)
    ax_c.set_xlabel(r"Posterior SD ($\theta \cdot \mathrm{CV}$)")
    ax_c.set_ylabel(r"$|\hat{\theta} - \theta_{\mathrm{true}}|$")
    ax_c.legend(loc="upper left", fontsize=5.5, handlelength=1.1)
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y_top)

    # Row 2 (d, e, f): Posterior CV parity vs R BayesPrism across all 4 Gibbs modes
    r_cv = b1_arr["r_bayesprism_theta_cv_final"]
    active = (r_bp >= 1e-4) & np.isfinite(r_cv) & (r_cv > 0.0)
    stable = (r_bp >= 0.05) & np.isfinite(r_cv) & (r_cv > 0.0)

    cv_panels = [
        (
            0,
            "d",
            [
                ("bayesprism_exact_numpy_8t", "Exact CPU (8t)", C["slate_dark"], "o"),
                ("bayesprism_exact_cuda_triton", "Exact CUDA", C["cobalt"], "^"),
            ],
            r"Exact Gibbs $\theta_{\mathrm{cv}}$",
        ),
        (
            1,
            "e",
            [
                ("bayesprism_poisson_numpy_8t", "Pois CPU (8t)", C["plum"], "o"),
                ("bayesprism_poisson_cuda", "Pois CUDA", C["ochre"], "^"),
            ],
            r"Poisson Gibbs $\theta_{\mathrm{cv}}$",
        ),
    ]
    for col_idx, letter, series, ylabel in cv_panels:
        ax_s = _ax_in(fig, GRID3_X[col_idx], y_bot, s, s)
        for lbl, short_name, col, marker in series:
            p_cv = b1_arr[f"{lbl}__theta_cv_final"][:, idx_bp]
            mm = active & np.isfinite(p_cv) & (p_cv > 0.0)
            ms = stable & np.isfinite(p_cv) & (p_cv > 0.0)
            rho = float(stats.spearmanr(p_cv[mm], r_cv[mm]).statistic)
            r_st = float(np.corrcoef(p_cv[ms], r_cv[ms])[0, 1])
            ax_s.scatter(
                r_cv[mm],
                p_cv[mm],
                s=5.0,
                alpha=0.28,
                color=col,
                marker=marker,
                edgecolors="none",
                rasterized=True,
                label=f"{short_name} ($\\rho={rho:.3f}$, $r={r_st:.2f}$)",
            )
        ax_s.plot([4e-4, 2.5], [4e-4, 2.5], "--", lw=0.65, color=C["slate_mid"], zorder=0)
        ax_s.set_xscale("log")
        ax_s.set_yscale("log")
        ax_s.set_xlim(4e-4, 2.5)
        ax_s.set_ylim(4e-4, 2.5)
        ax_s.set_xlabel(r"R BayesPrism $\theta_{\mathrm{cv}}$")
        ax_s.set_ylabel(ylabel)
        ax_s.legend(
            loc="lower right",
            fontsize=4.7,
            markerscale=1.4,
            handletextpad=0.2,
            labelspacing=0.22,
            borderpad=0.1,
        )
        _label_in(fig, letter, GRID3_LBL_X[col_idx], lbl_y_bot)

    # Panel f: Ratio CV_scprism / CV_R across all 4 Gibbs modes (theta >= 0.05)
    ax_f = _ax_in(fig, GRID3_X[2], y_bot, s, s)
    ratio_specs = [
        ("Exact\nCPU", "bayesprism_exact_numpy_8t", C["slate_dark"]),
        ("Exact\nCUDA", "bayesprism_exact_cuda_triton", C["cobalt"]),
        ("Pois\nCPU", "bayesprism_poisson_numpy_8t", C["plum"]),
        ("Pois\nCUDA", "bayesprism_poisson_cuda", C["ochre"]),
    ]
    ax_f.axhline(1.0, ls="--", lw=0.75, color=C["slate_mid"], zorder=0)
    for i, (_, lbl, col) in enumerate(ratio_specs):
        p_cv = b1_arr[f"{lbl}__theta_cv_final"][:, idx_bp]
        ms = stable & np.isfinite(p_cv) & (p_cv > 0.0)
        ratios = p_cv[ms] / r_cv[ms]
        q05, q25, q50, q75, q95 = np.percentile(ratios, [5, 25, 50, 75, 95])
        ax_f.bar(i, q75 - q25, bottom=q25, width=0.46, color=col, alpha=0.26, edgecolor=col, lw=0.75)
        ax_f.hlines(q50, i - 0.23, i + 0.23, color=col, lw=1.75)
        ax_f.vlines(i, q05, q25, color=col, lw=0.8)
        ax_f.vlines(i, q75, q95, color=col, lw=0.8)
        ax_f.hlines([q05, q95], i - 0.10, i + 0.10, color=col, lw=0.7)
        ax_f.text(i, q95 + 0.03, f"{q50:.3f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=col)
    ax_f.set_xlim(-0.55, len(ratio_specs) - 0.45)
    ax_f.set_ylim(0.72, 1.38)
    ax_f.set_xticks(np.arange(len(ratio_specs)))
    ax_f.set_xticklabels([sp[0] for sp in ratio_specs], fontsize=5.6)
    ax_f.set_ylabel(r"$\theta_{\mathrm{cv,scprism}} / \theta_{\mathrm{cv,R}}$ ($\theta \geq 0.05$)")
    _label_in(fig, "f", GRID3_LBL_X[2], lbl_y_bot)

    _save(fig, out_dir, "figS1_parity_calibration")


# ---------------------------------------------------------------------------
# Supplementary Figure S2: Triton fusion (Row 0 full width) + 3-square Row 1
# ---------------------------------------------------------------------------
def make_figS2(results_dir: Path, out_dir: Path) -> None:
    b2 = _load_json(results_dir / "b2_scaling.json")
    b3 = _load_json(results_dir / "b3_ablations.json")

    fig = plt.figure(figsize=(WIDTH_IN, 3.96))

    # Row 0: Full-width paired Time & Peak VRAM horizontal bars (zero dead space)
    y_top_bot, h_top = 2.66, 1.12
    x_a0 = 0.88
    gap_a = 0.24
    w_each = (RIGHT_EDGE - x_a0 - gap_a) / 2.0
    ax_at = _ax_in(fig, x_a0, y_top_bot, w_each, h_top)
    ax_av = _ax_in(fig, x_a0 + w_each + gap_a, y_top_bot, w_each, h_top)

    b3d = {r["label"]: r for r in b3["gpu_gibbs_ablation"]}
    ab_rows = [
        ("Torch Exact", b3d["torch_exact_notriton"]["seconds"], b3d["torch_exact_notriton"]["peak_vram_alloc_mb"], C["slate_light"]),
        ("Triton Exact", b3d["triton_exact_merged"]["seconds"], b3d["triton_exact_merged"]["peak_vram_alloc_mb"], C["cobalt"]),
        ("Torch Poisson", b3d["torch_poisson_notriton"]["seconds"], b3d["torch_poisson_notriton"]["peak_vram_alloc_mb"], C["slate_light"]),
        ("Triton Poisson", b3d["triton_poisson_merged"]["seconds"], b3d["triton_poisson_merged"]["peak_vram_alloc_mb"], C["ochre"]),
    ][::-1]
    ya = np.arange(len(ab_rows))
    ax_at.barh(ya, [r[1] for r in ab_rows], height=0.54, color=[r[3] for r in ab_rows])
    ax_at.set_xscale("log")
    ax_at.set_xlim(0.3, 120)
    ax_at.set_yticks(ya)
    ax_at.set_yticklabels([r[0] for r in ab_rows], fontsize=6.0)
    ax_at.set_xlabel("Time (s)")
    for i, r in enumerate(ab_rows):
        ax_at.text(r[1] * 1.16, i, f"{r[1] + 1e-9:.2f} s", va="center", ha="left", fontsize=5.7, color=C["ink"])

    ax_av.barh(ya, [r[2] for r in ab_rows], height=0.54, color=[r[3] for r in ab_rows])
    ax_av.set_xlim(0, 440)
    ax_av.set_xticks([0, 100, 200, 300, 400])
    ax_av.tick_params(axis="y", labelleft=False)
    ax_av.set_xlabel("Peak VRAM (MB)")
    for i, r in enumerate(ab_rows):
        ax_av.text(r[2] + 8, i, f"{r[2]:.0f} MB", va="center", ha="left", fontsize=5.7, color=C["ink"])

    for sub in (ax_at, ax_av):
        sub.axhline(1.5, ls=":", lw=0.6, color=C["slate_light"])
    _label_in(fig, "a", GRID3_LBL_X[0], y_top_bot + h_top + 0.04)

    # Row 1: Shared 3-square column grid (b, c, d)
    y_bot, s = 0.44, GRID3_S
    lbl_y = y_bot + s + 0.07

    # Panel b: CPU thread scaling
    ax_b = _ax_in(fig, GRID3_X[0], y_bot, s, s)
    b3a = b3["thread_scaling"]
    threads = [r["n_jobs"] for r in b3a]
    tot = [r["timing"]["total"]["median_s"] for r in b3a]
    upd = [r["timing"]["reference_update"]["median_s"] for r in b3a]
    ax_b.plot(threads, tot, "-o", ms=3.8, lw=1.35, color=C["slate_dark"])
    ax_b.plot(threads, upd, "--s", ms=3.4, lw=1.2, color=C["ochre"])
    ax_b.text(7.7, tot[-1] + 0.22, "Total", ha="right", va="bottom", fontsize=5.8, fontweight="bold", color=C["slate_dark"])
    ax_b.text(7.7, upd[-1] + 0.16, "Ref update", ha="right", va="bottom", fontsize=5.8, fontweight="bold", color=C["ochre"])
    ax_b.set_xticks(threads)
    ax_b.set_ylim(-0.08, max(tot) * 1.10)
    ax_b.set_xlabel("CPU threads")
    ax_b.set_ylabel("Wall time (s)")
    _label_in(fig, "b", GRID3_LBL_X[0], lbl_y)

    # Panel c: MAP CG optimizer budget
    ax_c = _ax_in(fig, GRID3_X[1], y_bot, s, s)
    b3b = {r["opt_max_iter"]: r for r in b3["opt_max_iter_tradeoff"]}
    t500 = b3b[500]["seconds"]
    t100k = b3b[100000]["seconds"]
    ax_c.bar([0, 1], [t500, t100k], width=0.46, color=[C["teal"], C["slate_light"]])
    ax_c.text(0, t500 + 0.08, f"{t500:.2f} s", ha="center", va="bottom", fontsize=5.8, color=C["ink"])
    ax_c.text(1, t100k + 0.08, f"{t100k:.2f} s", ha="center", va="bottom", fontsize=5.8, color=C["ink"])
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["500", "100,000"])
    ax_c.set_ylim(0, t100k * 1.22)
    ax_c.set_xlabel("Max CG iterations")
    ax_c.set_ylabel("Wall time (s)")
    _label_in(fig, "c", GRID3_LBL_X[1], lbl_y)

    # Panel d: Tumor vs non-tumor scaling
    ax_d = _ax_in(fig, GRID3_X[2], y_bot, s, s)
    groups = [
        ("CPU\n169", "instaprism_cpu", 169),
        ("CUDA\n169", "instaprism_cuda", 169),
        ("CPU\n1000", "instaprism_cpu", 1000),
        ("CUDA\n1000", "instaprism_cuda", 1000),
    ]
    t_yes, t_no = [], []
    for _, lbl, nval in groups:
        t_yes.append(next(r for r in b2["cohort_scaling"] if r["label"] == lbl and r["N"] == nval and r["tumor_mode"])["timing"]["total"]["median_s"])
        t_no.append(next(r for r in b2["cohort_scaling"] if r["label"] == lbl and r["N"] == nval and not r["tumor_mode"])["timing"]["total"]["median_s"])
    xg = np.arange(len(groups))
    w = 0.34
    ax_d.bar(xg - w / 2, t_yes, width=w, color=C["slate_dark"], label="Tumor")
    ax_d.bar(xg + w / 2, t_no, width=w, color=C["slate_light"], label="Non-tumor")
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.05, 18)
    ax_d.set_xticks(xg)
    ax_d.set_xticklabels([g[0] for g in groups], fontsize=5.8)
    ax_d.set_ylabel("Wall time (s)")
    ax_d.legend(loc="upper left", fontsize=5.6, handlelength=1.0)
    _label_in(fig, "d", GRID3_LBL_X[2], lbl_y)

    _save(fig, out_dir, "figS2_kernels_ablations")


# ---------------------------------------------------------------------------
# Supplementary Figure S3: Host memory & sparse ingestion (exact 3-square grid)
# ---------------------------------------------------------------------------
def make_figS3(results_dir: Path, out_dir: Path) -> None:
    b2 = _load_json(results_dir / "b2_scaling.json")
    b3 = _load_json(results_dir / "b3_ablations.json")

    y_bot, s = 0.44, GRID3_S
    lbl_y = y_bot + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 2.34))

    # Panel a: Cell-state Z bypass
    ax_a = _ax_in(fig, GRID3_X[0], y_bot, s, s)
    b3c = {(r["label"], int(r["keep_cell_state_z"])): r["python_tracemalloc_peak_mb"] for r in b3["keep_cell_state_z"]}
    cfgs = [("IP\nCPU", "instaprism_cpu"), ("IP\nCUDA", "instaprism_cuda"), ("BP\nCUDA", "bayesprism_cuda_triton")]
    x = np.arange(len(cfgs))
    w = 0.34
    keep_mb = [b3c[(k, 1)] for _, k in cfgs]
    drop_mb = [b3c[(k, 0)] for _, k in cfgs]
    ax_a.bar(x - w / 2, keep_mb, width=w, color=C["slate_light"], label="Keep state Z")
    ax_a.bar(x + w / 2, drop_mb, width=w, color=C["teal"], label="Default")
    for i, (km, dm) in enumerate(zip(keep_mb, drop_mb)):
        ax_a.text(i + w / 2, dm + 55, f"{km / dm:.0f}x", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C["teal"])
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([c[0] for c in cfgs], fontsize=5.8)
    ax_a.set_ylim(0, max(keep_mb) * 1.28)
    ax_a.set_ylabel("Peak host RAM (MB)")
    ax_a.legend(loc="upper right", fontsize=5.5, handlelength=1.0)
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y)

    # Panel b: On-demand batched Z rebuild
    ax_b = _ax_in(fig, GRID3_X[1], y_bot, s, s)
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
        ax_b.text(i, v + 14, f"{v:.0f}", ha="center", va="bottom", fontsize=5.7, color=C["ink"])
    ax_b.set_xticks(np.arange(len(blbls)))
    ax_b.set_xticklabels(blbls, fontsize=5.8)
    ax_b.set_ylim(0, max(bvals) * 1.20)
    ax_b.set_xlabel("Cell types requested")
    ax_b.set_ylabel("Wall time (ms)")
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y)

    # Panel c: Two stacked panels whose top/bottom spines match a & b identically!
    gap_c = 0.14
    h_sub = (s - gap_c) / 2.0
    ax_cm = _ax_in(fig, GRID3_X[2], y_bot, s, h_sub)
    ax_ct = _ax_in(fig, GRID3_X[2], y_bot + h_sub + gap_c, s, h_sub)
    sp = b2["reference_collapse"]
    ms = [r["M_cells"] / 1e3 for r in sp]
    ts = [r["seconds"] for r in sp]
    mbs = [r["tracemalloc_peak_mb"] for r in sp]

    ax_ct.plot(ms, ts, "-o", ms=3.4, lw=1.35, color=C["slate_dark"])
    ax_ct.set_ylabel("Time (s)")
    ax_ct.set_ylim(0, max(ts) * 1.25)
    ax_ct.set_xticks([0, 100, 200])
    ax_ct.tick_params(axis="x", labelbottom=False)

    ax_cm.plot(ms, mbs, "-s", ms=3.4, lw=1.35, color=C["ochre"])
    ax_cm.set_ylabel("RAM (MB)")
    ax_cm.set_xlabel(r"scRNA cells $M$ ($\times 10^3$)")
    ax_cm.set_xticks([0, 100, 200])
    ax_cm.set_ylim(0, max(mbs) * 1.28)
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y)

    _save(fig, out_dir, "figS3_memory_ingestion")


# ---------------------------------------------------------------------------
# Supplementary Figure S4: Embedding runtime (Row 0 full width) + 3-square Row 1
# ---------------------------------------------------------------------------
def make_figS4(results_dir: Path, out_dir: Path) -> None:
    b4 = _load_json(results_dir / "b4_embedding.json")
    b4_arr = np.load(results_dir / "b4_embedding_arrays.npz")

    fig = plt.figure(figsize=(WIDTH_IN, 4.04))

    # Row 0: Full-width horizontal E-step / M-step bar chart
    y_top_bot, h_top = 2.66, 1.20
    x_a0 = 1.48
    ax_a = _ax_in(fig, x_a0, y_top_bot, RIGHT_EDGE - x_a0, h_top)
    b4_rows = sorted(b4["rows"], key=lambda r: r["timing"]["total"]["median_s"])
    y4 = np.arange(len(b4_rows))
    e_s = np.array([r["timing"]["e_step"]["median_s"] for r in b4_rows])
    m_s = np.array([r["timing"]["m_step"]["median_s"] for r in b4_rows])
    t4 = np.array([r["timing"]["total"]["median_s"] for r in b4_rows])

    ax_a.barh(y4, e_s, height=0.54, color=C["slate_dark"], label="E-step")
    ax_a.barh(y4, m_s, left=e_s, height=0.54, color=C["ochre"], label="M-step")
    for i, val in enumerate(t4):
        ax_a.text(val * 1.12, i, f"{val:.2f} s", va="center", ha="left", fontsize=5.8, color=C["ink"])
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.25, 95)
    ax_a.set_yticks(y4)
    ax_a.set_yticklabels([BACKEND_LABELS.get(r["label"], r["label"]) for r in b4_rows], fontsize=6.0)
    ax_a.set_xlabel("20-cycle embedding wall time (s)")
    ax_a.legend(loc="lower right", fontsize=5.8, handlelength=1.1)
    _label_in(fig, "a", GRID3_LBL_X[0], y_top_bot + h_top + 0.04)

    # Row 1: Shared 3-square column grid (b, c, d)
    y_bot, s = 0.44, GRID3_S
    lbl_y = y_bot + s + 0.07

    # Panel b: Embedding objective trajectory
    ax_b = _ax_in(fig, GRID3_X[0], y_bot, s, s)
    elbo = np.asarray(b4_arr["bayesprism_exact_cuda_triton__elbo"], dtype=float)
    cycles = np.arange(1, len(elbo) + 1)
    ax_b.plot(cycles, (elbo - elbo[0]) / 1e8, "-o", ms=2.6, lw=1.3, color=C["cobalt"])
    ax_b.axhline(0.0, ls=":", lw=0.6, color=C["slate_light"])
    ax_b.set_xlabel("EM cycle")
    ax_b.set_ylabel(r"$\Delta(-\mathrm{ELBO})$ ($\times 10^8$)")
    _label_in(fig, "b", GRID3_LBL_X[0], lbl_y)

    # Panels c & d: Strictly square omega parity plots
    omega_ex = b4_arr["bayesprism_exact_cuda_triton__omega"].ravel()
    for col_idx, lbl, ylabel, col, letter in [
        (1, "instaprism_cuda", r"InstaPrism CUDA $\omega$", C["teal"], "c"),
        (2, "bayesprism_poisson_cuda", r"Poisson CUDA Gibbs $\omega$", C["ochre"], "d"),
    ]:
        ax_sub = _ax_in(fig, GRID3_X[col_idx], y_bot, s, s)
        om = b4_arr[f"{lbl}__omega"].ravel()
        row = next(r for r in b4["rows"] if r["label"] == lbl)
        acc = row["omega_vs_ref"]
        ax_sub.scatter(omega_ex, om, s=7, alpha=0.55, color=col, edgecolors="none", rasterized=True)
        lim = max(float(omega_ex.max()), float(om.max())) * 1.04
        ax_sub.plot([0, lim], [0, lim], "--", lw=0.65, color=C["slate_mid"], zorder=0)
        ax_sub.text(
            0.04,
            0.95,
            f"$r = {acc['pearson_r']:.5f}$\nRMSE = {acc['rmse']:.2e}",
            transform=ax_sub.transAxes,
            va="top",
            ha="left",
            fontsize=5.6,
            color=C["ink"],
        )
        ax_sub.set_xlim(-0.02, lim)
        ax_sub.set_ylim(-0.02, lim)
        ax_sub.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        ax_sub.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax_sub.set_xlabel(r"Exact CUDA Gibbs $\omega$")
        ax_sub.set_ylabel(ylabel)
        _label_in(fig, letter, GRID3_LBL_X[col_idx], lbl_y)

    _save(fig, out_dir, "figS4_tumor_embedding")


# ---------------------------------------------------------------------------
# Table 1: OUP-compatible double-column summary table (\toprule/\midrule/\botrule)
# ---------------------------------------------------------------------------
def make_table1(results_dir: Path, tables_dir: Path) -> None:
    b1 = _load_json(results_dir / "b1_gbm_deconv.json")
    b4 = _load_json(results_dir / "b4_embedding.json")
    r_path = results_dir / "b1_r_gbm.json"
    b1_r = _load_json(r_path) if r_path.exists() else None

    b4_by_lbl = {r["label"]: r for r in b4["rows"]}
    lines = [
        r"\begin{table*}[t]",
        r"\caption{TCGA-GBM deconvolution ($N=169$ samples, $G=16{,}145$ genes, $K_{\mathrm{state}}=73$ cell states, $C=6$ cell types) and 20-cycle tumor embedding ($K_{\mathrm{prog}}=5$ programs) on AMD Ryzen 7 9800X3D + NVIDIA RTX 5080. Stage columns report median initial inference / reference update / final pass times (single run for R BayesPrism and CPU Gibbs at matched $\texttt{maxit}=500$); peak memory is host resident set size (RSS) or allocated GPU VRAM; parity is maximum absolute difference $\max|\Delta|$ vs. R InstaPrism initial $\theta^{(0)}$ (R-IP) or R BayesPrism final $\theta_f$ (R-BP). $^*$Parent R process RSS (excluding 8 worker processes). $^\dagger$R InstaPrism initial / \texttt{InstaPrism\_update} at its fastest core count on this CPU (4 cores; 1/2/4/8-core medians: 36.38/34.96/34.66/45.13\,s).}\label{tab:summary}",
        r"\centering",
        r"\footnotesize",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccc@{}}",
        r"\toprule",
        r"Method & Total (s) & Init / Upd / Final (s) & Peak Mem & Parity ($\max|\Delta|$) & Embed (s) \\",
        r"\midrule",
    ]

    if b1_r:
        r_by_lbl = {rr["label"]: rr for rr in b1_r.get("rows", [])}
        added_r = False
        if "r_bayesprism_maxit500_8t" in r_by_lbl:
            rr = r_by_lbl["r_bayesprism_maxit500_8t"]
            tot = rr["timing"]["total"]["median_s"]
            rss = f"{rr['memory']['peak_rss_mb']:.0f} MB RSS$^*$"
            lines.append(
                f"R BayesPrism ({rr['n_cores']}c) & {tot:.1f} & --- & {rss} & Ref. & --- \\\\"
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
            rss = f"{best_ip['memory']['peak_rss_mb']:.0f} MB RSS"
            lines.append(
                f"R InstaPrism ({best_ip['n_cores']}c)$^\\dagger$ & {tot:.2f} & {t_init:.2f} / {t_upd:.2f}$^\\dagger$ & {rss} & Ref. & --- \\\\"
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
        vram = r["memory"].get("peak_vram_alloc_mb")
        if vram and vram > 0:
            mem = f"{vram:.0f} MB VRAM"
        else:
            mem = f"{r['memory']['peak_rss_mb']:.0f} MB RSS"
        if lbl.startswith("instaprism"):
            par = f"{r['accuracy']['vs_r_instaprism_theta_ini_ct']['max_abs_diff']:.2e} (R-IP)"
        else:
            par = f"{r['accuracy']['vs_r_bayesprism_theta_final']['max_abs_diff']:.2e} (R-BP)"
        emb = f"{b4_by_lbl[lbl]['timing']['total']['median_s']:.2f}" if lbl in b4_by_lbl else "---"
        lines.append(f"{name} & {tot_str} & {stages} & {mem} & {par} & {emb} \\\\")

    lines.extend(
        [
            r"\botrule",
            r"\end{tabular*}",
            r"\end{table*}",
        ]
    )
    tables_dir.mkdir(parents=True, exist_ok=True)
    out = tables_dir / "table1_summary.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scprism OUP figures and Table 1")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "fig")
    parser.add_argument("--tables-dir", type=Path, default=Path(__file__).resolve().parent.parent / "tables")
    args = parser.parse_args()

    _configure_style()
    make_fig1(args.results_dir, args.out_dir)
    make_figS1(args.results_dir, args.out_dir)
    make_figS2(args.results_dir, args.out_dir)
    make_figS3(args.results_dir, args.out_dir)
    make_figS4(args.results_dir, args.out_dir)
    make_table1(args.results_dir, args.tables_dir)


if __name__ == "__main__":
    main()
