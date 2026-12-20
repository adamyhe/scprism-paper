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
    "bayesprism_exact_cuda_triton": "BayesPrism CUDA",
    "bayesprism_exact_numpy_8t": "BayesPrism CPU (8t)",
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
    ax.text(1.79, 1.32, r"$\phi_{K_{\mathrm{state}} \times G}$", ha="center", va="top", fontsize=5.8, color=C["ink"])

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
    ax.text(3.67, 1.60, "Fixed-point", ha="center", va="center", fontsize=5.5, color=C["ink"], zorder=4)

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
    ax.text(3.67, 0.82, "Gibbs sampling", ha="center", va="center", fontsize=5.5, color=C["ink"], zorder=4)

    # Crossed-out 3D tensor annotation cleanly below the solver container (applies to both solvers)
    _draw_crossed_cube(ax, 2.98, 0.24, 0.20)
    ax.text(3.31, 0.36, r"no $N \times G \times K_{\mathrm{state}}$", ha="left", va="center", fontsize=5.3, fontweight="bold", color=C["crimson"])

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
    ax.text(6.76, 1.88, "MAP", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C["ochre"])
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
    ax.text(9.03, 1.90, "Final (FP / Gibbs)", ha="center", va="bottom", fontsize=5.6, color=C["slate_mid"])
    ax.text(9.03, 1.14, r"$\theta_f, \theta_{\mathrm{cv}}$", ha="center", va="top", fontsize=6.2, color=C["ink"])

    ax.text(10.09, 1.62, "AnnData", ha="center", va="center", fontsize=5.4, fontweight="bold", color=C["slate_dark"])
    ax.text(10.09, 1.44, r"cell-type $Z$", ha="center", va="center", fontsize=5.0, color=C["slate_mid"])
    arrow(9.52, 1.53, 9.66, 1.53, color=C["slate_mid"], ls=":")

    arrow(9.03, 0.92, 9.03, 0.74, color=C["plum"], ls="--")
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (8.54, 0.24), 1.90, 0.44,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=C["plum_soft"], edgecolor=C["plum"], lw=0.75, zorder=3,
        )
    )
    ax.text(9.49, 0.52, "Conditional EM", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C["plum"], zorder=4)
    ax.text(9.49, 0.34, r"Fixed-point / Gibbs ($\eta, \omega, \omega_{\mathrm{cv}}$)", ha="center", va="center", fontsize=5.1, color=C["ink"], zorder=4)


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
    ax_b.set_ylabel(r"scprism CUDA Gibbs $\theta_f$")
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
    rows = [dict(r, is_r=False) for r in b1["rows"] if "poisson" not in r["label"]]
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
        "bayesprism_exact_cuda_triton": "BP CUDA",
        "bayesprism_exact_numpy_8t": "BP CPU (8t)",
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
    ax_c.set_xlim(0.012, max(tot_s) * 140.0)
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
        ("bayesprism_exact_cuda_triton", "^", "BP CUDA", (0.72, 2.05, "right")),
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
# (1-row x 3-square Swiss grid)
# ---------------------------------------------------------------------------
def make_figS1(results_dir: Path, out_dir: Path) -> None:
    from scipy import stats

    b1_arr = np.load(results_dir / "b1_gbm_deconv_arrays.npz", allow_pickle=True)

    y_bot, s = 0.44, GRID3_S
    lbl_y = y_bot + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 2.34))

    r_bp = b1_arr["r_bayesprism_theta_final"]
    r_bp_cols = list(b1_arr["r_bayesprism_theta_final__cols"])
    r_ip = b1_arr["r_instaprism_theta_ct"]
    r_ip_cols = list(b1_arr["r_instaprism_theta_ct__cols"])
    py_cols = list(b1_arr["cell_types"])
    idx_bp = [py_cols.index(c) for c in r_bp_cols]
    idx_ip = [py_cols.index(c) for c in r_ip_cols]

    # Panel a: Fraction parity with R across all 4 core backends
    ax_a = _ax_in(fig, GRID3_X[0], y_bot, s, s)
    err_specs = [
        ("IP\nCPU", np.abs(b1_arr["instaprism_cpu_8t__theta_ini_ct"][:, idx_ip] - r_ip).ravel(), C["slate_dark"]),
        ("IP\nCUDA", np.abs(b1_arr["instaprism_cuda__theta_ini_ct"][:, idx_ip] - r_ip).ravel(), C["teal"]),
        ("BP\nCPU", np.abs(b1_arr["bayesprism_exact_numpy_8t__theta_final"][:, idx_bp] - r_bp).ravel(), C["slate_mid"]),
        ("BP\nCUDA", np.abs(b1_arr["bayesprism_exact_cuda_triton__theta_final"][:, idx_bp] - r_bp).ravel(), C["cobalt"]),
    ]
    xs = np.arange(len(err_specs))
    for i, (_, vals, col) in enumerate(err_specs):
        pos = np.clip(vals, 1e-16, None)
        q25, q50, q75 = np.percentile(pos, [25, 50, 75])
        mx = float(pos.max())
        ax_a.bar(i, q75 - q25, bottom=q25, width=0.46, color=col, alpha=0.24, edgecolor=col, lw=0.75)
        ax_a.hlines(q50, i - 0.23, i + 0.23, color=col, lw=1.7)
        ax_a.vlines(i, q75, mx, color=col, lw=0.85)
        ax_a.scatter([i], [mx], s=15, color=col, zorder=5)
        y_txt = mx * (3.0 if i < 2 else (2.6 if i == 2 else 6.0))
        ax_a.text(i, y_txt, f"{mx:.1e}", ha="center", va="bottom", fontsize=5.0, color=C["ink"])

    ax_a.axvline(1.5, ls=":", lw=0.65, color=C["slate_light"])
    ax_a.text(0.5, 1.5e-2, "vs R-IP", ha="center", va="bottom", fontsize=5.4, color=C["slate_mid"])
    ax_a.text(2.5, 1.5e-2, "vs R-BP", ha="center", va="bottom", fontsize=5.4, color=C["slate_mid"])
    ax_a.set_yscale("log")
    ax_a.set_ylim(1e-16, 1.0e-1)
    ax_a.set_xlim(-0.55, len(err_specs) - 0.45)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([sp[0] for sp in err_specs], fontsize=5.3)
    ax_a.set_ylabel(r"$|\theta_{\mathrm{scprism}} - \theta_{\mathrm{R}}|$")
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y)

    # Panel b: Ratio CV_scprism / CV_R for CPU and CUDA Gibbs (theta >= 0.05)
    r_cv = b1_arr["r_bayesprism_theta_cv_final"]
    active = (r_bp >= 1e-4) & np.isfinite(r_cv) & (r_cv > 0.0)
    stable = (r_bp >= 0.05) & np.isfinite(r_cv) & (r_cv > 0.0)

    ax_b = _ax_in(fig, GRID3_X[1], y_bot, s, s)
    ratio_specs = [
        ("BP CPU\n(8t)", "bayesprism_exact_numpy_8t", C["slate_dark"]),
        ("BP\nCUDA", "bayesprism_exact_cuda_triton", C["cobalt"]),
    ]
    ax_b.axhline(1.0, ls="--", lw=0.75, color=C["slate_mid"], zorder=0)
    for i, (_, lbl, col) in enumerate(ratio_specs):
        p_cv = b1_arr[f"{lbl}__theta_cv_final"][:, idx_bp]
        ms = stable & np.isfinite(p_cv) & (p_cv > 0.0)
        ratios = p_cv[ms] / r_cv[ms]
        q05, q25, q50, q75, q95 = np.percentile(ratios, [5, 25, 50, 75, 95])
        ax_b.bar(i, q75 - q25, bottom=q25, width=0.38, color=col, alpha=0.26, edgecolor=col, lw=0.75)
        ax_b.hlines(q50, i - 0.19, i + 0.19, color=col, lw=1.8)
        ax_b.vlines(i, q05, q25, color=col, lw=0.85)
        ax_b.vlines(i, q75, q95, color=col, lw=0.85)
        ax_b.hlines([q05, q95], i - 0.09, i + 0.09, color=col, lw=0.75)
        ax_b.text(i, q95 + 0.02, f"{q50:.3f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=col)
    ax_b.set_xlim(-0.65, 1.65)
    ax_b.set_ylim(0.76, 1.32)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels([sp[0] for sp in ratio_specs], fontsize=5.5)
    ax_b.set_ylabel(r"$\theta_{\mathrm{cv,scprism}} / \theta_{\mathrm{cv,R}}$ ($\theta \geq 0.05$)")
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y)

    # Panel c: Strict 1:1 square posterior CV scatter vs R BayesPrism
    ax_c = _ax_in(fig, GRID3_X[2], y_bot, s, s)
    for lbl, short_name, col, marker in [
        ("bayesprism_exact_numpy_8t", "CPU (8t)", C["slate_dark"], "o"),
        ("bayesprism_exact_cuda_triton", "CUDA", C["cobalt"], "^"),
    ]:
        p_cv = b1_arr[f"{lbl}__theta_cv_final"][:, idx_bp]
        mm = active & np.isfinite(p_cv) & (p_cv > 0.0)
        ms = stable & np.isfinite(p_cv) & (p_cv > 0.0)
        rho = float(stats.spearmanr(p_cv[mm], r_cv[mm]).statistic)
        r_st = float(np.corrcoef(p_cv[ms], r_cv[ms])[0, 1])
        ax_c.scatter(
            r_cv[mm],
            p_cv[mm],
            s=5.8,
            alpha=0.28,
            color=col,
            marker=marker,
            edgecolors="none",
            rasterized=True,
            label=f"{short_name} ($\\rho={rho:.3f}$, $r={r_st:.2f}$)",
        )
    ax_c.plot([4e-4, 2.5], [4e-4, 2.5], "--", lw=0.7, color=C["slate_mid"], zorder=0)
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(4e-4, 2.5)
    ax_c.set_ylim(4e-4, 2.5)
    ax_c.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_c.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_c.set_xlabel(r"R BayesPrism $\theta_{\mathrm{cv}}$")
    ax_c.set_ylabel(r"scprism Gibbs $\theta_{\mathrm{cv}}$")
    ax_c.legend(
        loc="lower right",
        fontsize=4.9,
        markerscale=1.3,
        handletextpad=0.22,
        labelspacing=0.24,
        borderpad=0.1,
    )
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y)

    _save(fig, out_dir, "figS1_parity_calibration")


# ---------------------------------------------------------------------------
# Supplementary Figure S2: Memory scaling and sparse references (2x2 Swiss grid)
# ---------------------------------------------------------------------------
def make_figS2(results_dir: Path, out_dir: Path) -> None:
    b2 = _load_json(results_dir / "b2_scaling.json")
    b3 = _load_json(results_dir / "b3_ablations.json")

    w_pan = 2.52
    h_pan = 1.62
    x_cols = [0.84, 4.36]
    lbl_xs = [0.24, 3.76]
    y_bot = 0.44
    y_top = 2.58
    lbl_y_bot = y_bot + h_pan + 0.08
    lbl_y_top = y_top + h_pan + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 4.44))

    # Panel a (top-left): Peak GPU VRAM scaling vs cohort size N (tumor mode, N >= 50)
    ax_a = _ax_in(fig, x_cols[0], y_top, w_pan, h_pan)
    tumor_sc = [r for r in b2["cohort_scaling"] if r["tumor_mode"] and r["N"] >= 50]
    for lbl, name, col, mk, ls in [
        ("instaprism_cuda", "IP CUDA", C["teal"], "o", "-"),
        ("bayesprism_exact_cuda_triton", "BP CUDA", C["cobalt"], "s", "-"),
    ]:
        pts = sorted(
            [r for r in tumor_sc if r["label"] == lbl and r["memory"].get("peak_vram_alloc_mb")],
            key=lambda r: r["N"],
        )
        if not pts:
            continue
        ns = [r["N"] for r in pts]
        vrams = [r["memory"]["peak_vram_alloc_mb"] for r in pts]
        ax_a.plot(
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
    ax_a.set_xscale("log")
    ax_a.set_xlim(32, 8500)
    ax_a.set_ylim(0, 365)
    ax_a.set_xticks([100, 1000, 10000])
    ax_a.set_xlabel(r"Cohort size $N$")
    ax_a.set_ylabel("Peak VRAM (MB)")
    bp_vrams = [
        r["memory"]["peak_vram_alloc_mb"]
        for r in tumor_sc
        if r["label"] == "bayesprism_exact_cuda_triton" and r["memory"].get("peak_vram_alloc_mb")
    ]
    ip_vrams = [
        r["memory"]["peak_vram_alloc_mb"]
        for r in tumor_sc
        if r["label"] == "instaprism_cuda" and r["memory"].get("peak_vram_alloc_mb")
    ]
    bp_max = max(bp_vrams)
    ip_max = max(ip_vrams)
    ax_a.annotate(
        f"{bp_max:.0f} MB",
        xy=(1000, bp_max),
        xytext=(650, bp_max + 14),
        ha="center",
        va="bottom",
        fontsize=5.5,
        fontweight="bold",
        color=C["cobalt"],
    )
    ax_a.annotate(
        f"{ip_max:.0f} MB",
        xy=(5000, ip_max),
        xytext=(5500, ip_max + 16),
        ha="right",
        va="bottom",
        fontsize=5.5,
        fontweight="bold",
        color=C["teal"],
    )
    ax_a.legend(loc="lower right", fontsize=5.4, handlelength=1.15, borderpad=0.1, labelspacing=0.22)
    _label_in(fig, "a", lbl_xs[0], lbl_y_top)

    # Panel b (top-right): Cell-state Z bypass (peak Python tracemalloc RAM)
    ax_b = _ax_in(fig, x_cols[1], y_top, w_pan, h_pan)
    b3c = {(r["label"], int(r["keep_cell_state_z"])): r["python_tracemalloc_peak_mb"] for r in b3["keep_cell_state_z"]}
    cfgs = [("IP CPU", "instaprism_cpu"), ("IP CUDA", "instaprism_cuda"), ("BP CUDA", "bayesprism_cuda_triton")]
    x = np.arange(len(cfgs))
    w = 0.34
    keep_mb = [b3c[(k, 1)] for _, k in cfgs]
    drop_mb = [b3c[(k, 0)] for _, k in cfgs]
    ax_b.bar(x - w / 2, keep_mb, width=w, color=C["slate_light"], label="Keep state Z")
    ax_b.bar(x + w / 2, drop_mb, width=w, color=C["teal"], label="Default")
    for i, (km, dm) in enumerate(zip(keep_mb, drop_mb)):
        ax_b.text(i + w / 2, dm + 55, f"{km / dm:.0f}x", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C["teal"])
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([c[0] for c in cfgs], fontsize=5.8)
    ax_b.set_ylim(0, max(keep_mb) * 1.32)
    ax_b.set_ylabel("Peak Python RAM (MB)")
    ax_b.legend(loc="upper right", fontsize=5.4, handlelength=0.95)
    _label_in(fig, "b", lbl_xs[1], lbl_y_top)

    # Panel c (bottom-left): On-demand batched Z rebuild
    ax_c = _ax_in(fig, x_cols[0], y_bot, w_pan, h_pan)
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
    ax_c.bar(np.arange(len(bvals)), bvals, width=0.52, color=bcols)
    for i, v in enumerate(bvals):
        ax_c.text(i, v + 3.5, f"{v:.0f}", ha="center", va="bottom", fontsize=5.7, color=C["ink"])
    ax_c.set_xticks(np.arange(len(blbls)))
    ax_c.set_xticklabels(blbls, fontsize=5.6)
    ax_c.set_ylim(0, max(bvals) * 1.20)
    ax_c.set_xlabel("Cell types requested")
    ax_c.set_ylabel("Wall time (ms)")
    _label_in(fig, "c", lbl_xs[0], lbl_y_bot)

    # Panel d (bottom-right): Sparse CSR reference collapse (stacked Time & RAM)
    gap_d = 0.14
    h_sub = (h_pan - gap_d) / 2.0
    ax_dm = _ax_in(fig, x_cols[1], y_bot, w_pan, h_sub)
    ax_dt = _ax_in(fig, x_cols[1], y_bot + h_sub + gap_d, w_pan, h_sub)
    sp = b2["reference_collapse"]
    ms = [r["M_cells"] / 1e3 for r in sp]
    ts = [r["seconds"] for r in sp]
    mbs = [r["tracemalloc_peak_mb"] for r in sp]

    ax_dt.plot(ms, ts, "-o", ms=3.2, lw=1.35, color=C["slate_dark"])
    ax_dt.set_ylabel("Time (s)")
    ax_dt.set_ylim(0, max(ts) * 1.25)
    ax_dt.set_xticks([0, 100, 200])
    ax_dt.tick_params(axis="x", labelbottom=False)

    ax_dm.plot(ms, mbs, "-s", ms=3.2, lw=1.35, color=C["ochre"])
    ax_dm.set_ylabel("RAM (MB)")
    ax_dm.set_xlabel(r"scRNA cells $M$ ($\times 10^3$)")
    ax_dm.set_xticks([0, 100, 200])
    ax_dm.set_ylim(0, max(mbs) * 1.28)
    _label_in(fig, "d", lbl_xs[1], lbl_y_bot)

    _save(fig, out_dir, "figS2_memory_sparse")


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
    b4_rows = sorted(
        [r for r in b4["rows"] if "poisson" not in r["label"]],
        key=lambda r: r["timing"]["total"]["median_s"],
    )
    y4 = np.arange(len(b4_rows))
    e_s = np.array([r["timing"]["e_step"]["median_s"] for r in b4_rows])
    m_s = np.array([r["timing"]["m_step"]["median_s"] for r in b4_rows])
    t4 = np.array([r["timing"]["total"]["median_s"] for r in b4_rows])
    emb_labels = {
        "instaprism_cpu_1t": "Fixed-point CPU (1t)",
        "instaprism_cpu_8t": "Fixed-point CPU (8t)",
        "instaprism_cuda": "Fixed-point CUDA",
        "bayesprism_exact_cuda_triton": "Gibbs CUDA",
    }

    ax_a.barh(y4, e_s, height=0.54, color=C["slate_dark"], label="E-step")
    ax_a.barh(y4, m_s, left=e_s, height=0.54, color=C["ochre"], label="M-step")
    for i, val in enumerate(t4):
        ax_a.text(val * 1.14, i, f"{val:.2f} s", va="center", ha="left", fontsize=5.5, color=C["ink"])
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.08, 160)
    ax_a.set_xticks([0.1, 1, 10, 100])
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
    ax_b.set_xlabel(r"Gibbs CUDA $\omega$")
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
    ax_c.set_xlabel(r"Gibbs CUDA $\log(1 + 10^6 \eta)$")
    ax_c.set_ylabel(r"Fixed-point $\log(1 + 10^6 \eta)$")
    _label_in(fig, "c", 5.04, lbl_y)

    _save(fig, out_dir, "fig2_tumor_embedding")


# ---------------------------------------------------------------------------
# Main Figure 3: Hybrid fixed-point + MAP-warm-started Gibbs uncertainty
# (1-row, 3-square grid on GRID3)
# ---------------------------------------------------------------------------
def make_fig3(results_dir: Path, out_dir: Path) -> None:
    b6_path = results_dir / "b6_hybrid_cv.json"
    if not b6_path.exists():
        print(f"Skipping Fig. 3 ({b6_path} not found)")
        return
    b6 = _load_json(b6_path)
    b6_arr = np.load(results_dir / "b6_hybrid_cv_arrays.npz")
    b1 = _load_json(results_dir / "b1_gbm_deconv.json")

    s = GRID3_S
    y_top = 0.44
    lbl_y_top = y_top + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 2.34))

    dec_by = {r["label"]: r for r in b6["deconvolution"]}
    emb_by = {r["label"]: r for r in b6["embedding"]}
    b1_by = {r["label"]: r for r in b1["rows"]}

    # Panel a: Deconvolution theta_cv parity (Hybrid compute_cv=True vs. Full Exact CUDA Gibbs)
    ax_a = _ax_in(fig, GRID3_X[0], y_top, s, s)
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
        rho_v = m_act["spearman_rho"]
        rho_s = f"{rho_v:.4f}" if rho_v >= 0.9995 else f"{rho_v:.3f}"
        ax_a.scatter(
            bp_cv[mask],
            hv[mask],
            s=sz,
            alpha=0.42 if "cpu" in lbl else 0.55,
            color=col,
            marker=mk,
            edgecolors="none",
            label=f"{name} ($\\rho$={rho_s}, med={m_sub['median_ratio']:.3f})",
            rasterized=True,
        )
    ax_a.plot([3e-4, 3.0], [3e-4, 3.0], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(3e-4, 3.0)
    ax_a.set_ylim(3e-4, 3.0)
    ax_a.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_a.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_a.set_xlabel(r"Full CUDA Gibbs $\theta_{\mathrm{cv}}$")
    ax_a.set_ylabel(r"Hybrid $\theta_{\mathrm{cv}}$")
    ax_a.legend(
        loc="lower right",
        fontsize=4.6,
        markerscale=1.1,
        handletextpad=0.2,
        labelspacing=0.22,
        borderpad=0.1,
    )
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y_top)

    # Panel b: Embedding omega_cv parity (Hybrid FP + 1 Gibbs pass vs. 20-cycle Exact CUDA Gibbs)
    ax_b = _ax_in(fig, GRID3_X[1], y_top, s, s)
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
    ax_b.set_xlabel(r"20-cycle CUDA Gibbs $\omega_{\mathrm{cv}}$")
    ax_b.set_ylabel(r"Hybrid $\omega_{\mathrm{cv}}$")
    ax_b.legend(
        loc="lower right",
        fontsize=4.6,
        markerscale=1.1,
        handletextpad=0.2,
        labelspacing=0.22,
        borderpad=0.1,
    )
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y_top)

    # Panel c: Wall-time comparison (Fixed-point vs. Hybrid compute_cv=True vs. Full Gibbs)
    ax_c = _ax_in(fig, GRID3_X[2], y_top, s, s)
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
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y_top)

    _save(fig, out_dir, "fig3_hybrid_cv")


# ---------------------------------------------------------------------------
# Supplementary Figure S3: MAP warm-start burn-in & CV convergence vs 100k GT
# (1-row, 3-square grid on GRID3)
# ---------------------------------------------------------------------------
def make_figS3(results_dir: Path, out_dir: Path) -> None:
    b6_path = results_dir / "b6_hybrid_cv.json"
    if not b6_path.exists():
        print(f"Skipping Fig. S3 ({b6_path} not found)")
        return
    b6 = _load_json(b6_path)
    ws = b6.get("map_warmstart_convergence")
    if ws is None:
        print("Skipping Fig. S3 (map_warmstart_convergence missing)")
        return

    s = GRID3_S
    y_bot = 0.44
    lbl_y_bot = y_bot + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 2.34))

    # Panel a: Early burn-in trajectory max|theta_t - theta_GT| (log-log)
    ax_a = _ax_in(fig, GRID3_X[0], y_bot, s, s)
    for reg_key, reg_lbl, col in [
        ("deconvolution", "Deconv", C["cobalt"]),
        ("embedding", "Embed", C["plum"]),
    ]:
        traj = ws[reg_key]["trajectory"]
        iters = np.array([p["iter"] for p in traj], dtype=float)
        u_m = np.array([p["unif_max_mean"] for p in traj], dtype=float)
        m_m = np.array([p["map_max_mean"] for p in traj], dtype=float)
        ax_a.plot(iters, u_m, "--", lw=1.05, color=col, alpha=0.75, label=f"{reg_lbl} unif.")
        ax_a.plot(iters, m_m, "-", lw=1.35, color=col, label=f"{reg_lbl} FP")
    ax_a.axvline(50, color=C["slate_mid"], ls=":", lw=0.75, zorder=0)
    ax_a.text(
        44,
        2.5e-3,
        "burn-in\n= 50",
        fontsize=4.6,
        color=C["slate_dark"],
        va="bottom",
        ha="right",
    )
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(0.9, 550)
    ax_a.set_ylim(1.5e-4, 1.8)
    ax_a.set_xticks([1, 10, 100, 500])
    ax_a.set_xticklabels(["1", "10", "100", "500"])
    ax_a.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_a.set_xlabel("Gibbs iteration $t$")
    ax_a.set_ylabel(r"$\max|\theta_t - \theta_{\mathrm{GT}}|$")
    ax_a.legend(
        loc="upper right",
        fontsize=4.6,
        handlelength=1.25,
        labelspacing=0.18,
        borderpad=0.1,
    )
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y_bot)

    # Panels b & c: CV relative MAE (%) vs chain length L against 100k-iter GT
    for col_idx, (reg_key, p_lbl, main_col, title_txt, ymax) in enumerate(
        [
            ("deconvolution", "b", C["cobalt"], "Deconv CV", 24.0),
            ("embedding", "c", C["plum"], "Embed CV", 28.0),
        ],
        start=1,
    ):
        ax = _ax_in(fig, GRID3_X[col_idx], y_bot, s, s)
        curves = ws[reg_key]["curves"]
        m_pts = curves["map_b50_th1"]
        u_pts = curves["unif_half_th2"]
        ub_pts = curves["unif_b50_th1"]

        Ls = np.array([p["chain_length"] for p in m_pts], dtype=float)
        m_y = np.array([p["cv_rel_mae_subst_mean"] * 100.0 for p in m_pts])
        m_sd = np.array([p["cv_rel_mae_subst_std"] * 100.0 for p in m_pts])
        u_y = np.array([p["cv_rel_mae_subst_mean"] * 100.0 for p in u_pts])
        u_sd = np.array([p["cv_rel_mae_subst_std"] * 100.0 for p in u_pts])
        ub_min = min(p["cv_rel_mae_subst_mean"] * 100.0 for p in ub_pts)

        # Standard BayesPrism L=1000 uniform baseline
        base_1000 = float(u_y[Ls == 1000][0])
        ax.axhline(base_1000, color=C["slate_mid"], ls=":", lw=0.75, zorder=0)

        # Uniform (b=L/2, thin=2) curve (points within visible range)
        vis = u_y <= ymax * 1.12
        ax.fill_between(
            Ls[vis],
            u_y[vis] - u_sd[vis],
            u_y[vis] + u_sd[vis],
            color=C["slate_mid"],
            alpha=0.14,
            lw=0,
        )
        ax.plot(
            Ls[vis],
            u_y[vis],
            "--s",
            ms=2.4,
            lw=1.05,
            color=C["slate_dark"],
            label="Unif. (b=L/2, th=2)",
        )

        # MAP warm-start (b=50, thin=1) curve
        ax.fill_between(Ls, m_y - m_sd, m_y + m_sd, color=main_col, alpha=0.16, lw=0)
        ax.plot(
            Ls,
            m_y,
            "-o",
            ms=2.6,
            lw=1.35,
            color=main_col,
            label="FP (b=50, th=1)",
        )

        # Highlight Option A (L=550 default) and Option B (L=1000 tighter CV)
        y550 = float(m_y[Ls == 550][0])
        y1000 = float(m_y[Ls == 1000][0])
        pct_red = (1.0 - y1000 / base_1000) * 100.0
        ax.scatter([550], [y550], s=22, color=C["teal"], edgecolor="white", lw=0.5, zorder=5)
        ax.scatter([1000], [y1000], s=22, color=C["crimson"], edgecolor="white", lw=0.5, zorder=5)
        ax.annotate(
            "default\nL=550",
            xy=(550, y550),
            xytext=(380, 2.3 if reg_key == "deconvolution" else 2.8),
            ha="center",
            va="center",
            fontsize=4.6,
            fontweight="bold",
            color=C["teal"],
            arrowprops=dict(arrowstyle="-", color=C["teal"], lw=0.65, shrinkA=1, shrinkB=2.5),
        )
        ax.annotate(
            f"−{pct_red:.0f}%",
            xy=(1000, y1000),
            xytext=(840, 1.7 if reg_key == "deconvolution" else 2.2),
            ha="center",
            va="center",
            fontsize=4.7,
            fontweight="bold",
            color=C["crimson"],
            arrowprops=dict(arrowstyle="-", color=C["crimson"], lw=0.65, shrinkA=1, shrinkB=2.5),
        )
        ax.text(
            0.97,
            0.70,
            f"Unif. (b=50):\n>{int(np.floor(ub_min)):d}%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=4.5,
            color=C["slate_mid"],
        )
        ax.set_xlim(60, 1050)
        ax.set_ylim(0.0, ymax)
        ax.set_xticks([200, 400, 600, 800, 1000])
        ax.set_xlabel("Total chain length $L$")
        ax.set_ylabel(f"{title_txt} rel. MAE (%)")
        ax.legend(
            loc="upper right",
            fontsize=4.5,
            handlelength=1.15,
            labelspacing=0.18,
            borderpad=0.1,
        )
        _label_in(fig, p_lbl, GRID3_LBL_X[col_idx], lbl_y_bot)

    _save(fig, out_dir, "figS3_map_warmstart")


# ---------------------------------------------------------------------------
# Supplementary Table S1: Full TCGA-GBM deconvolution summary (two-column full-width)
# ---------------------------------------------------------------------------
def make_tableS1(results_dir: Path, tables_dir: Path) -> None:
    b1 = _load_json(results_dir / "b1_gbm_deconv.json")
    r_path = results_dir / "b1_r_gbm.json"
    b1_r = _load_json(r_path) if r_path.exists() else None

    lines = [
        r"\begin{table*}[t]",
        r"\caption{TCGA-GBM deconvolution benchmark summary ($N=169$, $G=16{,}145$, $K_{\mathrm{state}}=73$, $C=6$). Stage timings report median initial / reference-update / final wall times (single run for R BayesPrism and CPU Gibbs at matched \texttt{maxit=500}); Host RSS is isolated process peak RSS (CUDA rows include $\sim$1\,GB static PyTorch/CUDA runtime overhead); parity is $\max|\Delta|$ vs. R InstaPrism $\theta^{(0)}$ (R-IP) or R BayesPrism $\theta_f$ (R-BP). $^*$Parent R process RSS excluding 8 workers. $^\dagger$Fastest R InstaPrism core count (4 cores; initial / \texttt{InstaPrism\_update}).}\label{tab:S1}",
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
                f"R BayesPrism ({rr['n_cores']}c) & {tot:,.1f} & --- & {rss} & --- & Ref. \\\\"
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
        "bayesprism_exact_numpy_8t",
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
            r"\end{table*}",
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
    make_fig3(args.results_dir, args.out_dir)
    make_figS1(args.results_dir, args.out_dir)
    make_figS2(args.results_dir, args.out_dir)
    make_figS3(args.results_dir, args.out_dir)
    make_tableS1(args.results_dir, args.tables_dir)


if __name__ == "__main__":
    main()
