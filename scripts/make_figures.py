#!/usr/bin/env python3
"""Generate publication-quality figures (PDF + PNG) and Extended Data Table 1 for scprism.

Formatted on a strict 178 mm (7.008 in) Swiss grid for Nature Computational Science
Brief Communication + NeurIPS-style preprint:
  - 2 Main Figures:
      fig1_method_gbm          (architecture, TCGA-GBM speedup/parity, warm-start convergence)
      fig2_real_cohorts        (GTEx v8 N=4,288 + TCGA-BRCA N=1,095 validation & speedups)
  - 6 Extended Data Figures:
      figED1_gbm_parity            (TCGA-GBM R BayesPrism & R InstaPrism parity & calibration)
      figED2_scaling_memory        (cohort scaling, VRAM, keep_cell_state/type_z, sparse CSR)
      figED3_gbm_embedding_hybrid  (TCGA-GBM 20-cycle embedding & hybrid theta_cv/omega_cv)
      figED4_warmstart_convergence (100k-iter GT burn-in & chain-length L curves)
      figED5_real_cohort_diagnostics (GTEx + BRCA CV scatters, organ heatmap, PAM50 weights)
      figED6_synthetic_ground_truth  (B5 multi-regime synthetic ground-truth benchmark)
  - Extended Data Table 1:
      tables/tableED1_summary.tex  (unified summary across TCGA-GBM, GTEx v8, TCGA-BRCA)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# 178 mm (7.008 in) master width (close to Nature 183 mm double-column; scales cleanly to 5.5 in NeurIPS)
WIDTH_MM = 178.0
WIDTH_IN = WIDTH_MM / 25.4

GRID3_S = 1.66
GRID3_X = (0.64, 2.96, 5.28)
GRID3_LBL_X = (0.04, 2.36, 4.68)
RIGHT_EDGE = 6.94

C = {
    "ink": "#111827",
    "slate_dark": "#334155",
    "slate_mid": "#64748B",
    "slate_light": "#CBD5E1",
    "bg_tint": "#F8FAFC",
    "bg_edge": "#E2E8F0",
    "teal": "#0F766E",
    "teal_soft": "#CCFBF1",
    "cobalt": "#1D4ED8",
    "cobalt_soft": "#DBEAFE",
    "ochre": "#D97706",
    "ochre_soft": "#FEF3C7",
    "crimson": "#B91C1C",
    "crimson_soft": "#FEE2E2",
    "plum": "#7E22CE",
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

GTEX_SHORT_SITE = {
    "Muscle - Skeletal": "Skeletal muscle",
    "Esophagus - Mucosa": "Eso. mucosa",
    "Lung": "Lung",
    "Heart - Left Ventricle": "Heart (LV)",
    "Esophagus - Muscularis": "Eso. muscularis",
    "Skin - Sun Exposed (Lower leg)": "Skin",
    "Breast - Mammary Tissue": "Breast",
    "Prostate": "Prostate",
}


def _configure_style() -> None:
    font_dir = Path(__file__).resolve().parent / "fonts"
    registered_arimo = False
    if font_dir.is_dir():
        for ttf in sorted(font_dir.glob("Arimo-*.ttf")):
            fm.fontManager.addfont(str(ttf))
            registered_arimo = True

    sans_stack = (
        ["Arimo", "Arial", "Helvetica", "DejaVu Sans"]
        if registered_arimo
        else ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
    )

    rc: dict[str, Any] = {
        "font.family": "sans-serif",
        "font.sans-serif": sans_stack,
        "font.size": 7.2,
        "axes.labelsize": 7.4,
        "axes.labelcolor": C["ink"],
        "axes.labelpad": 2.8,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.color": C["slate_dark"],
        "ytick.color": C["slate_dark"],
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,
        "legend.fontsize": 6.2,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": C["slate_dark"],
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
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
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def _label_in(fig: plt.Figure, letter: str, x: float, y: float) -> None:
    fw, fh = fig.get_size_inches()
    fig.text(
        x / fw,
        y / fh,
        letter,
        fontsize=9.0,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="black",
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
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
# Visual tensor-flow architecture schematic (Main Fig. 1a)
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
        (0.04, 2.54, "Inputs & CSR collapse"),
        (2.78, 3.10, "Stage 1: Initial inference"),
        (6.08, 2.16, "Stage 2: Reference update"),
        (8.42, 2.14, "Stage 3 & embedding"),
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
            fontsize=6.6,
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

    _draw_matrix_glyph(ax, 0.22, 1.38, 0.66, 0.54, kind="sparse", color=C["slate_dark"], seed=1)
    ax.text(0.55, 1.97, "scRNA CSR", ha="center", va="bottom", fontsize=5.9, color=C["slate_mid"])
    ax.text(0.55, 1.31, r"$R_{M \times G}$", ha="center", va="top", fontsize=6.1, color=C["ink"])

    arrow(0.94, 1.65, 1.30, 1.65)

    _draw_matrix_glyph(ax, 1.36, 1.40, 0.86, 0.50, kind="bands", color=C["slate_dark"], seed=2)
    ax.text(1.79, 1.95, "States", ha="center", va="bottom", fontsize=5.9, color=C["slate_mid"])
    ax.text(1.79, 1.32, r"$\phi_{K_{\mathrm{state}} \times G}$", ha="center", va="top", fontsize=6.0, color=C["ink"])

    _draw_matrix_glyph(ax, 1.36, 0.36, 0.86, 0.52, kind="dense", color=C["slate_dark"], seed=3)
    ax.text(1.79, 0.93, "Bulk", ha="center", va="bottom", fontsize=5.9, color=C["slate_mid"])
    ax.text(1.79, 0.29, r"$X_{N \times G}$", ha="center", va="top", fontsize=6.1, color=C["ink"])

    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.22, 0.42), 0.66, 0.42,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor="white", edgecolor=C["slate_light"], lw=0.65, ls="--", zorder=3,
        )
    )
    ax.text(0.55, 0.70, "AnnData", ha="center", va="center", fontsize=5.6, fontweight="bold", color=C["slate_dark"], zorder=4)
    ax.text(0.55, 0.53, "/ array", ha="center", va="center", fontsize=5.3, color=C["slate_mid"], zorder=4)
    ax.plot([0.55, 0.55], [0.87, 1.07], color=C["slate_mid"], lw=0.65, ls=":", zorder=2)
    ax.plot([0.92, 1.32], [0.62, 0.62], color=C["slate_mid"], lw=0.65, ls=":", zorder=2)

    in_x = 2.40
    solver_mid_y = 1.32
    ax.plot([2.28, in_x, in_x, 2.28], [1.65, 1.65, 0.62, 0.62], color=C["slate_dark"], lw=0.8, zorder=3)
    arrow(in_x, solver_mid_y, 2.90, solver_mid_y)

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
    ax.text(3.67, 1.79, "Fixed-point", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C["teal"], zorder=4)
    ax.text(3.67, 1.60, "Deterministic", ha="center", va="center", fontsize=5.6, color=C["ink"], zorder=4)

    ax.plot([3.12, 3.46], [1.32, 1.32], color=C["slate_light"], lw=0.7, zorder=3)
    ax.plot([3.88, 4.22], [1.32, 1.32], color=C["slate_light"], lw=0.7, zorder=3)
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (3.52, 1.24), 0.30, 0.16,
            boxstyle="round,pad=0.01,rounding_size=0.07",
            facecolor=C["bg_tint"], edgecolor=C["slate_light"], lw=0.65, zorder=4,
        )
    )
    ax.text(3.67, 1.32, "or", ha="center", va="center", fontsize=5.5, fontweight="bold", style="italic", color=C["slate_mid"], zorder=5)

    ax.add_patch(
        mpatches.FancyBboxPatch(
            (3.04, 0.70), 1.26, 0.46,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=C["cobalt_soft"], edgecolor=C["cobalt"], lw=0.85, zorder=3,
        )
    )
    ax.text(3.67, 1.01, "Gibbs", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C["cobalt"], zorder=4)
    ax.text(3.67, 0.82, "Bayesian MCMC", ha="center", va="center", fontsize=5.6, color=C["ink"], zorder=4)

    _draw_crossed_cube(ax, 2.94, 0.24, 0.19)
    ax.text(3.26, 0.35, r"stream $Z$ (no 3D)", ha="left", va="center", fontsize=5.4, fontweight="bold", color=C["crimson"])

    out_x = 4.64
    ax.plot([4.42, out_x], [solver_mid_y, solver_mid_y], color=C["slate_dark"], lw=0.8, zorder=3)
    ax.plot([out_x, out_x], [0.64, 1.60], color=C["slate_dark"], lw=0.8, zorder=3)
    arrow(out_x, 1.60, 4.92, 1.60)
    arrow(out_x, 0.64, 4.92, 0.64)

    _draw_matrix_glyph(ax, 4.98, 1.32, 0.48, 0.56, kind="bands", color=C["ochre"], seed=4)
    ax.text(5.22, 1.24, r"$Z_{gt}$", ha="center", va="top", fontsize=6.3, color=C["ink"])

    _draw_matrix_glyph(ax, 4.98, 0.42, 0.76, 0.44, kind="dense", color=C["crimson"], seed=5)
    ax.text(5.36, 0.34, r"$Z_{ng,\mathrm{mal}}$", ha="center", va="top", fontsize=6.2, color=C["ink"])

    arrow(5.54, 1.60, 6.26, 1.60, color=C["ochre"])
    arrow(5.80, 0.64, 6.26, 0.64, color=C["crimson"])

    _draw_matrix_glyph(ax, 6.32, 1.34, 0.88, 0.48, kind="bands", color=C["slate_dark"], seed=6)
    ax.text(6.76, 1.88, "MAP", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C["ochre"])
    ax.text(6.76, 1.26, r"$\psi_{\mathrm{env}}$ (shared)", ha="center", va="top", fontsize=5.9, color=C["ink"])

    _draw_matrix_glyph(ax, 6.32, 0.42, 0.88, 0.46, kind="dense", color=C["crimson"], seed=7)
    ax.text(6.76, 0.94, "MLE", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C["crimson"])
    ax.text(6.76, 0.34, r"$\psi_{\mathrm{mal}}$ (tumor)", ha="center", va="top", fontsize=5.9, color=C["ink"])

    bx = 7.46
    ax.plot([7.28, bx, bx, 7.28], [1.58, 1.58, 0.65, 0.65], color=C["slate_dark"], lw=0.8, zorder=3)
    ax.text(bx + 0.08, 1.12, "Factored\nref", ha="left", va="center", fontsize=5.7, color=C["slate_dark"])
    arrow(bx, 1.50, 8.52, 1.50)

    _draw_matrix_glyph(ax, 8.58, 1.22, 0.90, 0.62, kind="fractions", color=C["slate_dark"], seed=8)
    ax.text(9.03, 1.90, "FP / warm Gibbs", ha="center", va="bottom", fontsize=5.6, color=C["slate_mid"])
    ax.text(9.03, 1.14, r"$\theta_f, \theta_{\mathrm{cv}}$", ha="center", va="top", fontsize=6.3, color=C["ink"])

    ax.text(10.09, 1.62, "AnnData", ha="center", va="center", fontsize=5.5, fontweight="bold", color=C["slate_dark"])
    ax.text(10.09, 1.44, r"cell-type $Z$", ha="center", va="center", fontsize=5.1, color=C["slate_mid"])
    arrow(9.52, 1.53, 9.66, 1.53, color=C["slate_mid"], ls=":")

    arrow(9.03, 0.92, 9.03, 0.74, color=C["plum"], ls="--")
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (8.54, 0.24), 1.90, 0.44,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=C["plum_soft"], edgecolor=C["plum"], lw=0.75, zorder=3,
        )
    )
    ax.text(9.49, 0.52, "Conditional EM", ha="center", va="center", fontsize=6.1, fontweight="bold", color=C["plum"], zorder=4)
    ax.text(9.49, 0.34, r"FP / warm Gibbs ($\eta, \omega, \omega_{\mathrm{cv}}$)", ha="center", va="center", fontsize=5.0, color=C["ink"], zorder=4)


# ---------------------------------------------------------------------------
# Main Figure 1: Architecture, TCGA-GBM speedup/memory/parity & warm-start (3 rows)
# ---------------------------------------------------------------------------
def make_fig1(results_dir: Path, out_dir: Path) -> None:
    b1 = _load_json(results_dir / "b1_gbm_deconv.json")
    b1_arr = np.load(results_dir / "b1_gbm_deconv_arrays.npz", allow_pickle=True)
    b1_r = _load_json(results_dir / "b1_r_gbm.json")
    b3 = _load_json(results_dir / "b3_ablations.json")
    b4 = _load_json(results_dir / "b4_embedding.json")
    b4_arr = np.load(results_dir / "b4_embedding_arrays.npz")
    b6 = _load_json(results_dir / "b6_hybrid_cv.json")
    ws = b6["map_warmstart_convergence"]

    fig = plt.figure(figsize=(WIDTH_IN, 5.92))

    # Row 0: Architecture schematic
    ax_a = _ax_in(fig, 0.14, 4.18, RIGHT_EDGE - 0.14, 1.62)
    _draw_architecture(ax_a)
    _label_in(fig, "a", 0.04, 5.72)

    # Strict unified 2x3 vertical grid for Rows 1 & 2 (panels b-d and e-g)
    h_row = 1.44
    y_r1 = 2.34
    y_r2 = 0.44
    lbl_r1 = y_r1 + h_row + 0.08
    lbl_r2 = y_r2 + h_row + 0.08
    col_x = (0.94, 3.14, 5.30)
    col_w = (1.52, 1.52, 1.52)
    col_lbl_x = (0.04, 2.60, 4.76)

    # Panel b: TCGA-GBM wall times (deconvolution vs R + 20-cycle embedding)
    ax_b = _ax_in(fig, col_x[0], y_r1, col_w[0], h_row)
    b1_by = {r["label"]: r for r in b1["rows"]}
    dec_by = {r["label"]: r for r in b6["deconvolution"]}
    emb_by = {r["label"]: r for r in b6["embedding"]}
    r_by = {rr["label"]: rr for rr in b1_r["rows"]}
    best_r_ip = min(
        [rr for rr in b1_r["rows"] if rr.get("tool") == "R_InstaPrism" and rr.get("update", True)],
        key=lambda rr: rr["timing"]["total"]["median_s"],
    )
    items = [
        ("Fixed-point (GPU)", emb_by["fp_cuda"]["timing"]["median_s"], C["teal"], False),
        ("Hybrid (GPU)", emb_by["hybrid_exact_cuda"]["timing"]["median_s"], C["plum"], False),
        ("Gibbs (GPU)", emb_by["full_gibbs_exact_cuda"]["timing"]["median_s"], C["cobalt"], False),
        ("Fixed-point (GPU)", b1_by["instaprism_cuda"]["timing"]["total"]["median_s"], C["teal"], False),
        ("Hybrid (GPU)", dec_by["hybrid_exact_cuda"]["timing"]["median_s"], C["plum"], False),
        ("Gibbs (GPU)", b1_by["bayesprism_exact_cuda_triton"]["timing"]["total"]["median_s"], C["cobalt"], False),
        ("R InstaPrism (CPU)", best_r_ip["timing"]["total"]["median_s"], "#E2E8F0", True),
        ("R BayesPrism (CPU)", r_by["r_bayesprism_maxit500_8t"]["timing"]["total"]["median_s"], "#E2E8F0", True),
    ]
    ys = np.array([0, 1, 2, 3.6, 4.6, 5.6, 6.6, 7.6], dtype=float)
    for yi, (lbl, val, col, is_r) in zip(ys, items):
        ax_b.barh(
            yi,
            val,
            height=0.64,
            color=col,
            edgecolor=C["slate_mid"] if is_r else "none",
            linewidth=0.65 if is_r else 0.0,
        )
        ax_b.text(val * 1.24, yi, _fmt_time(val), va="center", ha="left", fontsize=5.2, color=C["ink"])
    ax_b.axhline(2.8, color=C["slate_light"], lw=0.65, ls="--")
    ax_b.text(0.97, 0.44, "Deconvolution", transform=ax_b.transAxes, ha="right", va="bottom", fontsize=4.8, color=C["slate_mid"])
    ax_b.text(0.97, 0.04, "Embedding\n(20 cyc)", transform=ax_b.transAxes, ha="right", va="bottom", fontsize=4.8, color=C["slate_mid"])
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.02, 7.5e4)
    ax_b.set_xticks([0.1, 1, 10, 100, 1000])
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([it[0] for it in items], fontsize=5.2)
    ax_b.set_ylim(-0.6, 8.3)
    ax_b.set_xlabel("TCGA-GBM wall time (s)")
    _label_in(fig, "b", col_lbl_x[0], lbl_r1)

    # Panel c: Streaming Z memory savings (GBM keep_cell_state_z + GTEx keep_cell_type_z)
    ax_c = _ax_in(fig, col_x[1], y_r1, col_w[1], h_row)
    b3c = {(r["label"], int(r["keep_cell_state_z"])): r["python_tracemalloc_peak_mb"] for r in b3["keep_cell_state_z"]}
    gtex_z_mb = 4288 * 16495 * 44 * 8 / (1024**2)
    gtex_zgt_mb = 16495 * 44 * 8 / (1024**2)
    cfgs = [
        ("GBM\nFP GPU", b3c[("instaprism_cuda", 1)], b3c[("instaprism_cuda", 0)]),
        ("GBM\nGibbs GPU", b3c[("bayesprism_cuda_triton", 1)], b3c[("bayesprism_cuda_triton", 0)]),
        ("GTEx\n3D vs 2D*", gtex_z_mb, gtex_zgt_mb),
    ]
    xc = np.arange(len(cfgs))
    wc = 0.34
    ax_c.bar(xc - wc / 2, [c[1] for c in cfgs], width=wc, color=C["slate_light"], label="Full 3D Z")
    ax_c.bar(xc + wc / 2, [c[2] for c in cfgs], width=wc, color=C["teal"], label="Streaming")
    for i, (_, hi, lo) in enumerate(cfgs):
        ax_c.text(i + wc / 2, lo * 1.45, f"{hi / lo:,.0f}x", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=C["teal"])
    ax_c.set_yscale("log")
    ax_c.set_ylim(2, 1.8e5)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([c[0] for c in cfgs], fontsize=5.0)
    ax_c.set_ylabel("Memory (MB)")
    ax_c.legend(loc="upper left", fontsize=4.8, handlelength=0.9, borderpad=0.1)
    _label_in(fig, "c", col_lbl_x[1], lbl_r1)

    # Panel d: Absolute differences vs R across Fixed-point & Gibbs (CPU/GPU)
    ax_d = _ax_in(fig, col_x[2], y_r1, col_w[2], h_row)
    r_bp = b1_arr["r_bayesprism_theta_final"]
    r_bp_cols = list(b1_arr["r_bayesprism_theta_final__cols"])
    r_ip = b1_arr["r_instaprism_theta_ct"]
    r_ip_cols = list(b1_arr["r_instaprism_theta_ct__cols"])
    py_cols = list(b1_arr["cell_types"])
    idx_bp = [py_cols.index(c) for c in r_bp_cols]
    idx_ip = [py_cols.index(c) for c in r_ip_cols]
    py_bp = b1_arr["bayesprism_exact_cuda_triton__theta_final"][:, idx_bp]
    err_specs = [
        ("FP\nCPU", np.abs(b1_arr["instaprism_cpu_8t__theta_ini_ct"][:, idx_ip] - r_ip).ravel(), C["slate_dark"]),
        ("FP\nGPU", np.abs(b1_arr["instaprism_cuda__theta_ini_ct"][:, idx_ip] - r_ip).ravel(), C["teal"]),
        ("Gibbs\nCPU", np.abs(b1_arr["bayesprism_exact_numpy_8t__theta_final"][:, idx_bp] - r_bp).ravel(), C["slate_mid"]),
        ("Gibbs\nGPU", np.abs(py_bp - r_bp).ravel(), C["cobalt"]),
    ]
    for i, (_, vals, col) in enumerate(err_specs):
        pos = np.clip(vals, 1e-16, None)
        q25, q50, q75 = np.percentile(pos, [25, 50, 75])
        mx = float(pos.max())
        ax_d.bar(i, q75 - q25, bottom=q25, width=0.46, color=col, alpha=0.24, edgecolor=col, lw=0.75)
        ax_d.hlines(q50, i - 0.23, i + 0.23, color=col, lw=1.6)
        ax_d.vlines(i, q75, mx, color=col, lw=0.85)
        ax_d.scatter([i], [mx], s=13, color=col, zorder=5)
        y_txt = mx * (3.2 if i < 2 else (2.5 if i == 2 else 6.0))
        ax_d.text(i, y_txt, f"{mx:.1e}", ha="center", va="bottom", fontsize=4.5, color=C["ink"])
    ax_d.axvline(1.5, ls=":", lw=0.65, color=C["slate_light"])
    ax_d.set_yscale("log")
    ax_d.set_ylim(1e-16, 1.0e-1)
    ax_d.set_xlim(-0.55, 3.55)
    ax_d.set_xticks(range(4))
    ax_d.set_xticklabels([sp[0] for sp in err_specs], fontsize=4.9)
    ax_d.set_ylabel(r"$|\theta_{\mathrm{scprism}} - \theta_{\mathrm{R}}|$")
    _label_in(fig, "d", col_lbl_x[2], lbl_r1)

    # Panel e: 20-cycle Fixed-point vs Gibbs embedding omega parity
    ax_e = _ax_in(fig, col_x[0], y_r2, col_w[0], h_row)
    fp_row = next(r for r in b4["rows"] if r["label"] == "instaprism_cuda")
    omega_ex = b4_arr["bayesprism_exact_cuda_triton__omega"].ravel()
    omega_fp = b4_arr["instaprism_cuda__omega"].ravel()
    ax_e.scatter(omega_ex, omega_fp, s=5.0, alpha=0.55, color=C["teal"], edgecolors="none", rasterized=True)
    lim_om = max(float(omega_ex.max()), float(omega_fp.max())) * 1.04
    ax_e.plot([0, lim_om], [0, lim_om], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    acc_om = fp_row["omega_vs_ref"]
    ax_e.text(
        0.05, 0.95,
        f"$r = {acc_om['pearson_r']:.5f}$\nRMSE = {acc_om['rmse']:.1e}",
        transform=ax_e.transAxes, va="top", ha="left", fontsize=4.9, color=C["ink"],
    )
    ax_e.set_xlim(-0.02, lim_om)
    ax_e.set_ylim(-0.02, lim_om)
    ax_e.set_xlabel(r"Gibbs (GPU) $\omega$")
    ax_e.set_ylabel(r"Fixed-point (GPU) $\omega$")
    _label_in(fig, "e", col_lbl_x[0], lbl_r2)

    # Panel f: Warm-start burn-in trajectory across all 169 TCGA-GBM tumors (100k GT)
    ax_f = _ax_in(fig, col_x[1], y_r2, col_w[1], h_row)
    for reg_key, reg_lbl, col in [
        ("deconvolution", "Deconv", C["cobalt"]),
        ("embedding", "Embed", C["plum"]),
    ]:
        traj = ws[reg_key]["trajectory"]
        iters = np.array([p["iter"] for p in traj], dtype=float)
        u_m = np.array([p["unif_max_mean"] for p in traj], dtype=float)
        m_m = np.array([p["map_max_mean"] for p in traj], dtype=float)
        ax_f.plot(iters, u_m, "--", lw=1.1, color=col, alpha=0.75, label=f"{reg_lbl} unif.")
        ax_f.plot(iters, m_m, "-", lw=1.4, color=col, label=f"{reg_lbl} FP")
    ax_f.axvline(50, color=C["slate_mid"], ls=":", lw=0.75, zorder=0)
    ax_f.text(44, 2.2e-3, "burn-in\n= 50", fontsize=5.0, color=C["slate_dark"], va="bottom", ha="right")
    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    ax_f.set_xlim(0.9, 550)
    ax_f.set_ylim(1.5e-4, 1.8)
    ax_f.set_xticks([1, 10, 100, 500])
    ax_f.set_xticklabels(["1", "10", "100", "500"])
    ax_f.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_f.set_xlabel("Gibbs iteration $t$")
    ax_f.set_ylabel("Mean max dev. from ref.")
    ax_f.legend(loc="upper right", fontsize=4.9, handlelength=1.15, labelspacing=0.16, borderpad=0.1)
    _label_in(fig, "f", col_lbl_x[1], lbl_r2)

    # Panel g: CV relative MAE (%) vs chain length L (separating init vs schedule)
    ax_g = _ax_in(fig, col_x[2], y_r2, col_w[2], h_row)
    curves_d = ws["deconvolution"]["curves"]
    curves_e = ws["embedding"]["curves"]
    Ls = np.array([p["chain_length"] for p in curves_d["map_b50_th1"]], dtype=float)
    md = np.array([p["cv_rel_mae_subst_mean"] * 100.0 for p in curves_d["map_b50_th1"]])
    ud_same = np.array([p["cv_rel_mae_subst_mean"] * 100.0 for p in curves_d["unif_b50_th1"]])
    ud = np.array([p["cv_rel_mae_subst_mean"] * 100.0 for p in curves_d["unif_half_th2"]])
    me = np.array([p["cv_rel_mae_subst_mean"] * 100.0 for p in curves_e["map_b50_th1"]])
    ue_same = np.array([p["cv_rel_mae_subst_mean"] * 100.0 for p in curves_e["unif_b50_th1"]])
    ue = np.array([p["cv_rel_mae_subst_mean"] * 100.0 for p in curves_e["unif_half_th2"]])

    base_d = float(ud[Ls == 1000][0])
    ax_g.axhline(base_d, color=C["cobalt"], ls=":", lw=0.7, alpha=0.65, zorder=0)
    vis_d = ud <= 24.5
    vis_e = ue <= 24.5
    ax_g.plot(Ls[vis_d], ud[vis_d], "--s", ms=2.1, lw=1.0, color=C["cobalt"], alpha=0.65, label="Deconv unif (L/2)")
    ax_g.plot(Ls, md, "-o", ms=2.4, lw=1.35, color=C["cobalt"], label="Deconv FP (b=50)")
    ax_g.plot(Ls[vis_e], ue[vis_e], "--^", ms=2.1, lw=1.0, color=C["plum"], alpha=0.65, label="Embed unif (L/2)")
    ax_g.plot(Ls, me, "-o", ms=2.4, lw=1.35, color=C["plum"], label="Embed FP (b=50)")

    y550 = float(md[Ls == 550][0])
    y1000 = float(md[Ls == 1000][0])
    pct_red = (1.0 - y1000 / base_d) * 100.0
    ax_g.scatter([550], [y550], s=24, color=C["teal"], edgecolor="white", lw=0.5, zorder=6)
    ax_g.scatter([1000], [y1000], s=24, color=C["crimson"], edgecolor="white", lw=0.5, zorder=6)
    ax_g.annotate(
        "default\nL=550",
        xy=(550, y550),
        xytext=(350, 2.6),
        ha="center",
        va="center",
        fontsize=4.9,
        fontweight="bold",
        color=C["teal"],
        arrowprops=dict(arrowstyle="-", color=C["teal"], lw=0.65, shrinkA=1, shrinkB=2.5),
    )
    ax_g.annotate(
        f"-{pct_red:.0f}%",
        xy=(1000, y1000),
        xytext=(840, 1.8),
        ha="center",
        va="center",
        fontsize=4.9,
        fontweight="bold",
        color=C["crimson"],
        arrowprops=dict(arrowstyle="-", color=C["crimson"], lw=0.65, shrinkA=1, shrinkB=2.5),
    )
    ax_g.set_xlim(60, 1060)
    ax_g.set_ylim(0.0, 24.5)
    ax_g.set_xticks([200, 400, 600, 800, 1000])
    ax_g.set_xlabel("Total chain length $L$")
    ax_g.set_ylabel("CV rel. MAE (%)")
    ax_g.legend(loc="upper right", fontsize=4.4, handlelength=1.1, labelspacing=0.16, borderpad=0.08)
    _label_in(fig, "g", col_lbl_x[2], lbl_r2)

    _save(fig, out_dir, "fig1_method_gbm")


# ---------------------------------------------------------------------------
# Main Figure 2: GTEx v8 (N=4,288) + TCGA-BRCA (N=1,095) real-cohort validation
# ---------------------------------------------------------------------------
def make_fig2(results_dir: Path, bio_dir: Path, out_dir: Path) -> None:
    b7 = _load_json(results_dir / "b7_gtex_cohort.json")
    b7_arr = np.load(results_dir / "b7_gtex_cohort_arrays.npz", allow_pickle=True)
    b7_bio = _load_json(bio_dir / "b7_gtex_bio.json")
    b7_bio_arr = np.load(bio_dir / "b7_gtex_bio_arrays.npz", allow_pickle=True)
    b8 = _load_json(results_dir / "b8_brca_cohort.json")
    b8_bio = _load_json(bio_dir / "b8_brca_bio.json")
    b8_bio_arr = np.load(bio_dir / "b8_brca_bio_arrays.npz", allow_pickle=True)

    fig = plt.figure(figsize=(WIDTH_IN, 4.48))

    # Strict unified 2x3 vertical column grid (aligned left spines & panel letters)
    h_row = 1.48
    y_bot = 0.64
    y_top = 2.66
    lbl_y_bot = y_bot + h_row + 0.08
    lbl_y_top = y_top + h_row + 0.08

    col_x = (0.82, 2.92, 5.02)
    col_w = (1.46, 1.48, 1.48)
    col_lbl_x = (0.04, 2.40, 4.54)

    def _draw_box(ax: plt.Axes, pos: float, vals: np.ndarray, col: str, width: float = 0.46) -> float:
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax.bar(pos, q75 - q25, bottom=q25, width=width, color=col, alpha=0.28, edgecolor=col, lw=0.8)
        ax.hlines(q50, pos - width / 2, pos + width / 2, color=col, lw=1.7)
        ax.vlines(pos, q10, q25, color=col, lw=0.75)
        ax.vlines(pos, q75, q90, color=col, lw=0.75)
        return float(q90)

    def _fmt_p(p: float) -> str:
        exp = int(np.floor(np.log10(p)))
        return f"$p<10^{{{exp+1}}}$"

    # --- ROW 0: GTEx v8 ---
    # Panel a: GTEx wall times
    ax_a = _ax_in(fig, col_x[0], y_top, col_w[0], h_row)
    b7_rows = {r["label"]: r for r in b7["rows"]}
    gtex_items = [
        ("Fixed-point (GPU)", b7_rows["instaprism_cuda"]["timing"]["median_s"], C["teal"]),
        ("Hybrid (GPU)", b7_rows["hybrid_exact_cuda"]["timing"]["median_s"], C["plum"]),
        ("Fixed-point (CPU)", b7_rows["instaprism_cpu_8t"]["timing"]["median_s"], C["slate_dark"]),
        ("Gibbs (GPU)", b7_rows["bayesprism_exact_cuda"]["timing"]["median_s"], C["cobalt"]),
    ]
    ya = np.arange(len(gtex_items))
    for i, (lbl, t, col) in enumerate(gtex_items):
        ax_a.barh(i, t, height=0.56, color=col)
        ax_a.text(t * 1.18, i, _fmt_time(t), va="center", ha="left", fontsize=5.5, color=C["ink"])
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.4, 2200)
    ax_a.set_xticks([1, 10, 100, 1000])
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([x[0] for x in gtex_items], fontsize=5.5)
    ax_a.set_xlabel("Wall time (s)")
    _label_in(fig, "a", col_lbl_x[0], lbl_y_top)

    # Panel b: GTEx 4-fold leave-donor-out real-cell pseudobulk (all 16 donors, all 44 cell types)
    ax_b = _ax_in(fig, col_x[1], y_top, col_w[1], h_row)
    ldo_t = b7_bio_arr["ldo_true_rna"].ravel()
    ldo_p = b7_bio_arr["ldo_pred_hyb"].ravel()
    ax_b.scatter(ldo_t, ldo_p, s=5.0, alpha=0.40, color=C["teal"], edgecolors="none", rasterized=True)
    ax_b.plot([0, 1], [0, 1], "--", lw=0.7, color=C["slate_mid"], zorder=0)
    ldo_acc = b7_bio["ldo_pseudobulk"]["accuracy"]
    ax_b.text(
        0.05,
        0.95,
        f"$r = {ldo_acc['pearson_r']:.3f}$\n"
        f"RMSE = {ldo_acc['rmse']:.3f}",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=5.0,
        color=C["ink"],
    )
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.02, 1.02)
    ax_b.set_xticks([0, 0.5, 1.0])
    ax_b.set_yticks([0, 0.5, 1.0])
    ax_b.set_xlabel("Held-out true RNA frac.")
    ax_b.set_ylabel("Hybrid inferred RNA frac.")
    _label_in(fig, "b", col_lbl_x[1], lbl_y_top)

    # Panel c: Systematic GTEx within-tissue H&E pathology audit (all 8 frequent pairs, BH-FDR)
    ax_c = _ax_in(fig, 5.46, y_top, 1.44, h_row)
    hp_pairs = sorted(b7_bio["histopathology"]["systematic_pairs"], key=lambda r: r["rank_biserial_r"])
    yc = np.arange(len(hp_pairs))
    for i, r in enumerate(hp_pairs):
        rv = r["rank_biserial_r"]
        fdr = r["fdr"]
        col = C["teal"] if fdr < 0.05 else C["slate_light"]
        ax_c.barh(i, rv, height=0.62, color=col, alpha=0.88)
        stars = "***" if fdr < 1e-3 else ("**" if fdr < 1e-2 else ("*" if fdr < 0.05 else "ns"))
        ax_c.text(rv + 0.015, i, stars, va="center", ha="left", fontsize=4.6, color=C["ink"] if fdr < 0.05 else C["slate_mid"])
    ax_c.axvline(0.0, color=C["slate_dark"], lw=0.65)
    ax_c.set_xlim(0.0, 0.72)
    ax_c.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_c.set_yticks(yc)
    hp_lbl_map = {"Eso. muc.: inflam.": "Esophagus: inflammation"}
    ax_c.set_yticklabels([hp_lbl_map.get(r["label"], r["label"]) for r in hp_pairs], fontsize=4.4)
    ax_c.set_xlabel("Rank-biserial $r$")
    _label_in(fig, "c", col_lbl_x[2], lbl_y_top)

    # --- ROW 1: TCGA-BRCA ---
    # Panel d: BRCA key GPU deconvolution & 20-cycle embedding comparators
    ax_d = _ax_in(fig, col_x[0], y_bot, col_w[0], h_row)
    b8_dec = {r["label"]: r for r in b8["deconvolution"]["rows"]}
    b8_emb = {r["label"]: r for r in b8["embedding"]["rows"]}
    brca_items = [
        ("Fixed-point (GPU)", b8_emb["fp_cuda"]["timing"]["median_s"], C["teal"]),
        ("Hybrid (GPU)", b8_emb["hybrid_exact_cuda"]["timing"]["median_s"], C["plum"]),
        ("Gibbs (GPU)", b8_emb["full_gibbs_exact_cuda"]["timing"]["median_s"], C["cobalt"]),
        ("Fixed-point (GPU)", b8_dec["instaprism_cuda"]["timing"]["median_s"], C["teal"]),
        ("Hybrid (GPU)", b8_dec["hybrid_exact_cuda"]["timing"]["median_s"], C["plum"]),
        ("Gibbs (GPU)", b8_dec["bayesprism_exact_cuda"]["timing"]["median_s"], C["cobalt"]),
    ]
    yd = np.array([0, 1, 2, 3.6, 4.6, 5.6], dtype=float)
    for yi, (_, t, col) in zip(yd, brca_items):
        ax_d.barh(yi, t, height=0.62, color=col)
        ax_d.text(t * 1.18, yi, _fmt_time(t), va="center", ha="left", fontsize=5.3, color=C["ink"])
    ax_d.axhline(2.8, color=C["slate_light"], lw=0.65, ls="--")
    ax_d.text(0.97, 0.54, "Deconvolution", transform=ax_d.transAxes, ha="right", va="bottom", fontsize=5.0, color=C["slate_mid"])
    ax_d.text(0.97, 0.05, "Embedding\n(20 cycles)", transform=ax_d.transAxes, ha="right", va="bottom", fontsize=5.0, color=C["slate_mid"])
    ax_d.set_xscale("log")
    ax_d.set_xlim(0.15, 2200)
    ax_d.set_xticks([1, 10, 100, 1000])
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in brca_items], fontsize=5.5)
    ax_d.set_ylim(-0.55, 6.25)
    ax_d.set_xlabel("Wall time (s)")
    _label_in(fig, "d", col_lbl_x[0], lbl_y_bot)

    # Panel e: BRCA 5-fold leave-patient-out real-cell pseudobulk (all 26 patients, all 9 cell types)
    ax_e = _ax_in(fig, col_x[1], y_bot, col_w[1], h_row)
    lpo_t = b8_bio_arr["lpo_true_rna"].ravel()
    lpo_p = b8_bio_arr["lpo_pred_hyb"].ravel()
    ax_e.scatter(lpo_t, lpo_p, s=6.5, alpha=0.52, color=C["cobalt"], edgecolors="none", rasterized=True)
    ax_e.plot([0, 1], [0, 1], "--", lw=0.7, color=C["slate_mid"], zorder=0)
    lpo_acc = b8_bio["lpo_pseudobulk"]["accuracy"]
    ax_e.text(
        0.05,
        0.95,
        f"$r = {lpo_acc['pearson_r']:.3f}$\n"
        f"RMSE = {lpo_acc['rmse']:.3f}",
        transform=ax_e.transAxes,
        va="top",
        ha="left",
        fontsize=5.0,
        color=C["ink"],
    )
    ax_e.set_xlim(-0.02, 1.02)
    ax_e.set_ylim(-0.02, 1.02)
    ax_e.set_xticks([0, 0.5, 1.0])
    ax_e.set_yticks([0, 0.5, 1.0])
    ax_e.set_xlabel("Held-out true RNA frac.")
    ax_e.set_ylabel("Hybrid inferred RNA frac.")
    _label_in(fig, "e", col_lbl_x[1], lbl_y_bot)

    # Panel f: Unsupervised 5-program malignant marker heatmap (true biological states)
    ax_f = _ax_in(fig, col_x[2], y_bot, col_w[2], h_row)
    markers_map = b8_bio["program_markers_log_cpm"]
    prog_order = [0, 1, 2, 3, 4]
    prog_labels = ["P0 Luminal", "P1 Secretory/HER2", "P2 Basal", "P3 EMT/Proliferation", "P4 Neuroendocrine"]
    gene_order = [
        "ESR1", "PGR", "FOXA1",
        "SCGB2A2", "ERBB2", "GRB7",
        "KRT5", "KRT14", "FOXC1",
        "POSTN", "VCAN", "MKI67",
        "CHGA", "CHGB", "SCG2",
    ]
    mat = np.array([[markers_map[g][p] for p in prog_order] for g in gene_order], dtype=float)
    im = ax_f.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=9.5, interpolation="nearest")
    ax_f.set_xticks(np.arange(len(prog_order)))
    ax_f.set_xticklabels(prog_labels, fontsize=4.6, rotation=35, ha="right", rotation_mode="anchor")
    ax_f.set_yticks(np.arange(len(gene_order)))
    ax_f.set_yticklabels(gene_order, fontsize=4.4, style="italic")
    ax_f.tick_params(axis="both", length=1.5)
    for sp in ("top", "right"):
        ax_f.spines[sp].set_visible(True)
        ax_f.spines[sp].set_linewidth(0.4)
        ax_f.spines[sp].set_color(C["slate_light"])
    cax_f = _ax_in(fig, col_x[2] + col_w[2] + 0.06, y_bot, 0.08, h_row)
    cbar = fig.colorbar(im, cax=cax_f)
    cbar.ax.tick_params(labelsize=4.9, length=1.6)
    cbar.set_label(r"$\log(1 + \mathrm{CPM})$", fontsize=5.2, labelpad=2.0)
    _label_in(fig, "f", col_lbl_x[2], lbl_y_bot)

    _save(fig, out_dir, "fig2_real_cohorts")


# ---------------------------------------------------------------------------
# Extended Data Fig. 1: Cohort scaling, rebuild_cell_type_z & sparse CSR (5 panels)
# ---------------------------------------------------------------------------
def make_figED1(results_dir: Path, out_dir: Path) -> None:
    b2 = _load_json(results_dir / "b2_scaling.json")
    b7 = _load_json(results_dir / "b7_gtex_cohort.json")
    b8 = _load_json(results_dir / "b8_brca_cohort.json")

    s = GRID3_S
    y_bot, y_top = 0.46, 2.70
    lbl_y_bot = y_bot + s + 0.06
    lbl_y_top = y_top + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 4.62))

    tumor_sc = [r for r in b2["cohort_scaling"] if r["tumor_mode"] and r["N"] >= 50]

    # Panel a: Cohort scaling N=50..5000 wall time
    ax_a = _ax_in(fig, GRID3_X[0], y_top, s, s)
    for lbl, mk, name in [
        ("bayesprism_exact_cuda_triton", "^", "Gibbs (GPU)"),
        ("instaprism_cpu", "s", "Fixed-point (CPU)"),
        ("instaprism_cuda", "o", "Fixed-point (GPU)"),
    ]:
        pts = sorted((r for r in tumor_sc if r["label"] == lbl), key=lambda r: r["N"])
        ax_a.plot([r["N"] for r in pts], [r["timing"]["total"]["median_s"] for r in pts], marker=mk, ms=3.0, lw=1.3, color=BACKEND_COLORS[lbl], label=name)
    # Reference slope-1 O(N) guide in the open corridor between CPU and GPU fixed-point
    n_ref = np.array([350.0, 5500.0])
    ax_a.plot(n_ref, 0.00105 * n_ref, "--", lw=0.8, color=C["slate_mid"], alpha=0.8, zorder=1)
    ax_a.text(2600.0, 1.45, r"$O(N)$", fontsize=5.0, color=C["slate_mid"], ha="left", va="top")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(32, 9500)
    ax_a.set_ylim(0.03, 900)
    ax_a.set_xticks([100, 1000, 10000])
    ax_a.set_yticks([0.1, 1, 10, 100])
    ax_a.set_xlabel("Cohort size $N$")
    ax_a.set_ylabel("Wall time (s)")
    ax_a.legend(loc="upper left", fontsize=5.0, handlelength=1.1, borderpad=0.1)
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y_top)

    # Panel b: Peak GPU VRAM across N=50..5000
    ax_b = _ax_in(fig, GRID3_X[1], y_top, s, s)
    for lbl, name, col, mk in [
        ("instaprism_cuda", "Fixed-point (GPU)", C["teal"], "o"),
        ("bayesprism_exact_cuda_triton", "Gibbs (GPU)", C["cobalt"], "s"),
    ]:
        pts = sorted([r for r in tumor_sc if r["label"] == lbl and r["memory"].get("peak_vram_alloc_mb")], key=lambda r: r["N"])
        ax_b.plot([r["N"] for r in pts], [r["memory"]["peak_vram_alloc_mb"] for r in pts], marker=mk, ms=3.0, lw=1.3, color=col, label=name)
    ax_b.set_xscale("log")
    ax_b.set_xlim(32, 9500)
    ax_b.set_ylim(0, 360)
    ax_b.set_xticks([100, 1000, 10000])
    ax_b.set_xlabel("Cohort size $N$")
    ax_b.set_ylabel("Peak VRAM (MB)")
    ax_b.legend(loc="lower right", fontsize=5.0, handlelength=1.1, borderpad=0.1)
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y_top)

    # Panel c: On-demand batched rebuild_cell_type_z
    ax_c = _ax_in(fig, GRID3_X[2], y_top, s, s)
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
    ax_c.bar(np.arange(len(bvals)), bvals, width=0.54, color=bcols)
    for i, v in enumerate(bvals):
        ax_c.text(i, v + 3.0, f"{v:.0f}", ha="center", va="bottom", fontsize=5.3, color=C["ink"])
    ax_c.set_xticks(range(len(blbls)))
    ax_c.set_xticklabels(blbls, fontsize=5.2)
    ax_c.set_ylim(0, max(bvals) * 1.22)
    ax_c.set_xlabel("Cell types requested")
    ax_c.set_ylabel("Rebuild time (ms)")
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y_top)

    # Row 1 (2 symmetrically centered panels): Real-atlas sparse CSR collapse time & RAM (N=100 bulk)
    sweep = b2["reference_collapse_real_sweep"]
    gt_sw = sweep["GTEx"]
    br_sw = sweep["BRCA"]
    x_d, x_e = 1.48, 4.18
    ax_d = _ax_in(fig, x_d, y_bot, s, s)
    ax_d.plot([r["M_cells"] / 1e3 for r in gt_sw], [r["seconds"] for r in gt_sw], "-o", ms=3.2, lw=1.35, color=C["teal"], label="GTEx (4.9% nonzero, 114 states)")
    ax_d.plot([r["M_cells"] / 1e3 for r in br_sw], [r["seconds"] for r in br_sw], "-s", ms=3.0, lw=1.35, color=C["crimson"], label="BRCA (9.3% nonzero, 29 states)")
    ax_d.set_xlim(-5, 222)
    ax_d.set_ylim(0, 1.05)
    ax_d.set_xlabel(r"Reference cells/nuclei $M$ ($\times 10^3$)")
    ax_d.set_ylabel("CSR collapse time (s)")
    ax_d.legend(loc="upper left", fontsize=4.5, handlelength=1.2, labelspacing=0.22, borderpad=0.1)
    _label_in(fig, "d", x_d - 0.50, lbl_y_bot)

    ax_e = _ax_in(fig, x_e, y_bot, s, s)
    ax_e.plot([r["M_cells"] / 1e3 for r in gt_sw], [r["tracemalloc_peak_mb"] for r in gt_sw], "-o", ms=3.2, lw=1.35, color=C["teal"], label="GTEx (4.9% nonzero, 114 states)")
    ax_e.plot([r["M_cells"] / 1e3 for r in br_sw], [r["tracemalloc_peak_mb"] for r in br_sw], "-s", ms=3.0, lw=1.35, color=C["crimson"], label="BRCA (9.3% nonzero, 29 states)")
    ax_e.set_xlim(-5, 222)
    ax_e.set_ylim(0, 100)
    ax_e.set_xlabel(r"Reference cells/nuclei $M$ ($\times 10^3$)")
    ax_e.set_ylabel("Collapse RAM (MB)")
    ax_e.legend(loc="upper left", fontsize=4.5, handlelength=1.2, labelspacing=0.22, borderpad=0.1)
    _label_in(fig, "e", x_e - 0.50, lbl_y_bot)

    _save(fig, out_dir, "figED2_scaling_sparse")


# ---------------------------------------------------------------------------
# Extended Data Fig. 2: TCGA-GBM R parity, CV calibration & hybrid concordance (2x3)
# ---------------------------------------------------------------------------
def make_figED2(results_dir: Path, out_dir: Path) -> None:
    b1 = _load_json(results_dir / "b1_gbm_deconv.json")
    b1_arr = np.load(results_dir / "b1_gbm_deconv_arrays.npz", allow_pickle=True)
    b4 = _load_json(results_dir / "b4_embedding.json")
    b4_arr = np.load(results_dir / "b4_embedding_arrays.npz")
    b6 = _load_json(results_dir / "b6_hybrid_cv.json")
    b6_arr = np.load(results_dir / "b6_hybrid_cv_arrays.npz")

    s = GRID3_S
    y_bot, y_top = 0.48, 2.60
    lbl_y_bot = y_bot + s + 0.08
    lbl_y_top = y_top + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 4.52))

    r_bp = b1_arr["r_bayesprism_theta_final"]
    r_bp_cols = list(b1_arr["r_bayesprism_theta_final__cols"])
    py_cols = list(b1_arr["cell_types"])
    idx_bp = [py_cols.index(c) for c in r_bp_cols]
    py_bp = b1_arr["bayesprism_exact_cuda_triton__theta_final"][:, idx_bp]

    # Panel a: Scatter scprism Gibbs (GPU) vs R BayesPrism theta_f
    ax_a = _ax_in(fig, GRID3_X[0], y_top, s, s)
    for j, cname in enumerate(r_bp_cols):
        ax_a.scatter(r_bp[:, j], py_bp[:, j], s=5.5, alpha=0.72, color=CELL_COLORS.get(cname, C["slate_mid"]), edgecolors="none", label=cname, rasterized=True)
    ax_a.plot([0, 1], [0, 1], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    bp_row = next(r for r in b1["rows"] if r["label"] == "bayesprism_exact_cuda_triton")
    acc = bp_row["accuracy"]["vs_r_bayesprism_theta_final"]
    ax_a.text(0.04, 0.95, f"$r={acc['pearson_r']:.6f}$\n" + r"$\max|\Delta|=$" + f"{acc['max_abs_diff']:.1e}", transform=ax_a.transAxes, va="top", ha="left", fontsize=5.0, color=C["ink"])
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.set_xticks([0, 0.5, 1.0])
    ax_a.set_yticks([0, 0.5, 1.0])
    ax_a.set_xlabel(r"R BayesPrism $\theta_f$")
    ax_a.set_ylabel(r"scprism Gibbs (GPU) $\theta_f$")
    ax_a.legend(loc="lower right", fontsize=4.6, markerscale=1.1, handletextpad=0.18, labelspacing=0.16, borderpad=0.05)
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y_top)

    # Panel b: CV ratio vs R BayesPrism
    r_cv = b1_arr["r_bayesprism_theta_cv_final"]
    active = (r_bp >= 1e-4) & np.isfinite(r_cv) & (r_cv > 0.0)
    stable = (r_bp >= 0.05) & np.isfinite(r_cv) & (r_cv > 0.0)
    ax_b = _ax_in(fig, GRID3_X[1], y_top, s, s)
    ax_b.axhline(1.0, ls="--", lw=0.75, color=C["slate_mid"], zorder=0)
    for i, (_, lbl, col) in enumerate([("Gibbs\nCPU", "bayesprism_exact_numpy_8t", C["slate_dark"]), ("Gibbs\nGPU", "bayesprism_exact_cuda_triton", C["cobalt"])]):
        p_cv = b1_arr[f"{lbl}__theta_cv_final"][:, idx_bp]
        ms = stable & np.isfinite(p_cv) & (p_cv > 0.0)
        ratios = p_cv[ms] / r_cv[ms]
        q05, q25, q50, q75, q95 = np.percentile(ratios, [5, 25, 50, 75, 95])
        ax_b.bar(i, q75 - q25, bottom=q25, width=0.38, color=col, alpha=0.26, edgecolor=col, lw=0.75)
        ax_b.hlines(q50, i - 0.19, i + 0.19, color=col, lw=1.7)
        ax_b.vlines(i, q05, q25, color=col, lw=0.8)
        ax_b.vlines(i, q75, q95, color=col, lw=0.8)
        ax_b.hlines([q05, q95], i - 0.09, i + 0.09, color=col, lw=0.7)
        ax_b.text(i, q95 + 0.02, f"{q50:.3f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=col)
    ax_b.set_xlim(-0.65, 1.65)
    ax_b.set_ylim(0.76, 1.32)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Gibbs\nCPU", "Gibbs\nGPU"], fontsize=5.2)
    ax_b.set_ylabel(r"$\theta_{\mathrm{cv,scprism}} / \theta_{\mathrm{cv,R}}$")
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y_top)

    # Panel c: CV scatter vs R BayesPrism
    ax_c = _ax_in(fig, GRID3_X[2], y_top, s, s)
    for lbl, short_name, col, marker in [
        ("bayesprism_exact_numpy_8t", "CPU (8t)", C["slate_dark"], "o"),
        ("bayesprism_exact_cuda_triton", "GPU", C["cobalt"], "^"),
    ]:
        p_cv = b1_arr[f"{lbl}__theta_cv_final"][:, idx_bp]
        mm = active & np.isfinite(p_cv) & (p_cv > 0.0)
        ms = stable & np.isfinite(p_cv) & (p_cv > 0.0)
        rho = float(stats.spearmanr(p_cv[mm], r_cv[mm]).statistic)
        r_st = float(np.corrcoef(p_cv[ms], r_cv[ms])[0, 1])
        ax_c.scatter(r_cv[mm], p_cv[mm], s=5.0, alpha=0.28, color=col, marker=marker, edgecolors="none", rasterized=True, label=f"{short_name} ($\\rho$={rho:.3f}, $r$={r_st:.2f})")
    ax_c.plot([4e-4, 2.5], [4e-4, 2.5], "--", lw=0.7, color=C["slate_mid"], zorder=0)
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(4e-4, 2.5)
    ax_c.set_ylim(4e-4, 2.5)
    ax_c.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_c.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_c.set_xlabel(r"R BayesPrism $\theta_{\mathrm{cv}}$")
    ax_c.set_ylabel(r"scprism Gibbs $\theta_{\mathrm{cv}}$")
    ax_c.legend(loc="lower right", fontsize=4.4, markerscale=1.2, handletextpad=0.18, labelspacing=0.18, borderpad=0.05)
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y_top)

    # Panel d: 20-cycle embedding log_eta parity
    fp_row = next(r for r in b4["rows"] if r["label"] == "instaprism_cuda")
    dec_by = {r["label"]: r for r in b6["deconvolution"]}
    emb_by = {r["label"]: r for r in b6["embedding"]}

    ax_d = _ax_in(fig, GRID3_X[0], y_bot, s, s)
    eta_ex = np.log1p(b4_arr["bayesprism_exact_cuda_triton__eta"].ravel() * 1e6)
    eta_fp = np.log1p(b4_arr["instaprism_cuda__eta"].ravel() * 1e6)
    ax_d.scatter(eta_ex, eta_fp, s=1.8, alpha=0.22, color=C["cobalt"], edgecolors="none", rasterized=True)
    lim_et = max(float(eta_ex.max()), float(eta_fp.max())) * 1.03
    ax_d.plot([0, lim_et], [0, lim_et], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    acc_et = fp_row["log_eta_vs_ref"]
    ax_d.text(0.04, 0.95, f"$r={acc_et['pearson_r']:.5f}$\nRMSE={acc_et['rmse']:.2e}", transform=ax_d.transAxes, va="top", ha="left", fontsize=5.0, color=C["ink"])
    ax_d.set_xlim(-0.2, lim_et)
    ax_d.set_ylim(-0.2, lim_et)
    ax_d.set_xlabel(r"Gibbs $\log(1+10^6\eta)$")
    ax_d.set_ylabel(r"Fixed-point $\log(1+10^6\eta)$")
    _label_in(fig, "d", GRID3_LBL_X[0], lbl_y_bot)

    # Panel e: Hybrid theta_cv vs Full Gibbs
    ax_e = _ax_in(fig, GRID3_X[1], y_bot, s, s)
    bp_th = b6_arr["deconv__full_bp_exact_cuda__theta"]
    bp_cv = b6_arr["deconv__full_bp_exact_cuda__theta_cv"]
    for lbl, name, col, mk in [("hybrid_exact_cpu_8t", "CPU", C["slate_mid"], "s"), ("hybrid_exact_cuda", "GPU", C["plum"], "o")]:
        hv = b6_arr[f"deconv__{lbl}__theta_cv"]
        mask = (bp_th >= 1e-4) & np.isfinite(bp_cv) & np.isfinite(hv) & (bp_cv > 0) & (hv > 0)
        m_act = dec_by[lbl]["cv_vs_full_bp_cuda"]["active_1e4"]
        m_sub = dec_by[lbl]["cv_vs_full_bp_cuda"]["substantial_005"]
        ax_e.scatter(bp_cv[mask], hv[mask], s=5.5, alpha=0.45, color=col, marker=mk, edgecolors="none", rasterized=True, label=f"{name} ($\\rho$={m_act['spearman_rho']:.3f}, ratio={m_sub['median_ratio']:.2f})")
    ax_e.plot([3e-4, 3.0], [3e-4, 3.0], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    ax_e.set_xscale("log")
    ax_e.set_yscale("log")
    ax_e.set_xlim(3e-4, 3.0)
    ax_e.set_ylim(3e-4, 3.0)
    ax_e.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_e.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_e.set_xlabel(r"Full Gibbs $\theta_{\mathrm{cv}}$")
    ax_e.set_ylabel(r"Hybrid $\theta_{\mathrm{cv}}$")
    ax_e.legend(loc="lower right", fontsize=4.3, markerscale=1.0, handletextpad=0.15, labelspacing=0.18, borderpad=0.05)
    _label_in(fig, "e", GRID3_LBL_X[1], lbl_y_bot)

    # Panel f: Hybrid omega_cv vs 20-cycle Gibbs
    ax_f = _ax_in(fig, GRID3_X[2], y_bot, s, s)
    eb_om = b6_arr["embed__full_gibbs_exact_cuda__omega"]
    eb_cv = b6_arr["embed__full_gibbs_exact_cuda__omega_cv"]
    for lbl, name, col, mk in [("hybrid_exact_cpu_8t", "CPU", C["slate_mid"], "s"), ("hybrid_exact_cuda", "GPU", C["plum"], "o")]:
        hv = b6_arr[f"embed__{lbl}__omega_cv"]
        mask = (eb_om >= 1e-4) & np.isfinite(eb_cv) & np.isfinite(hv) & (eb_cv > 0) & (hv > 0)
        m_act = emb_by[lbl]["cv_vs_full_gibbs_cuda"]["active_1e4"]
        m_sub = emb_by[lbl]["cv_vs_full_gibbs_cuda"]["substantial_005"]
        ax_f.scatter(eb_cv[mask], hv[mask], s=5.5, alpha=0.45, color=col, marker=mk, edgecolors="none", rasterized=True, label=f"{name} ($\\rho$={m_act['spearman_rho']:.3f}, ratio={m_sub['median_ratio']:.2f})")
    ax_f.plot([3e-4, 3.0], [3e-4, 3.0], "--", lw=0.65, color=C["slate_mid"], zorder=0)
    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    ax_f.set_xlim(3e-4, 3.0)
    ax_f.set_ylim(3e-4, 3.0)
    ax_f.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_f.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_f.set_xlabel(r"20-cyc Gibbs $\omega_{\mathrm{cv}}$")
    ax_f.set_ylabel(r"Hybrid $\omega_{\mathrm{cv}}$")
    ax_f.legend(loc="lower right", fontsize=4.3, markerscale=1.0, handletextpad=0.15, labelspacing=0.18, borderpad=0.05)
    _label_in(fig, "f", GRID3_LBL_X[2], lbl_y_bot)

    _save(fig, out_dir, "figED1_gbm_parity_embedding")


# ---------------------------------------------------------------------------
# Extended Data Fig. 3: Real-cohort orthogonal validation & CV parity (2x3, strict a->f)
# ---------------------------------------------------------------------------
def make_figED3(results_dir: Path, bio_dir: Path, out_dir: Path) -> None:
    b7 = _load_json(results_dir / "b7_gtex_cohort.json")
    b7_arr = np.load(results_dir / "b7_gtex_cohort_arrays.npz", allow_pickle=True)
    b7_bio = _load_json(bio_dir / "b7_gtex_bio.json")
    b7_bio_arr = np.load(bio_dir / "b7_gtex_bio_arrays.npz", allow_pickle=True)
    b8 = _load_json(results_dir / "b8_brca_cohort.json")
    b8_arr = np.load(results_dir / "b8_brca_cohort_arrays.npz", allow_pickle=True)
    b8_bio = _load_json(bio_dir / "b8_brca_bio.json")
    b8_bio_arr = np.load(bio_dir / "b8_brca_bio_arrays.npz", allow_pickle=True)

    s = GRID3_S
    y_bot, y_top = 0.48, 2.60
    lbl_y_bot = y_bot + s + 0.08
    lbl_y_top = y_top + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 4.52))
    rng = np.random.default_rng(7)

    def _draw_box_ed(ax: plt.Axes, pos: float, vals: np.ndarray, col: str, width: float = 0.46) -> float:
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax.bar(pos, q75 - q25, bottom=q25, width=width, color=col, alpha=0.28, edgecolor=col, lw=0.8)
        ax.hlines(q50, pos - width / 2, pos + width / 2, color=col, lw=1.6)
        ax.vlines(pos, q10, q25, color=col, lw=0.75)
        ax.vlines(pos, q75, q90, color=col, lw=0.75)
        return float(q90)

    def _fmt_p_ed(p: float) -> str:
        exp = int(np.floor(np.log10(p)))
        return f"$p<10^{{{exp+1}}}$"

    # Panel a: GTEx full 4,288-sample Hybrid vs Full Gibbs theta_f
    ax_a = _ax_in(fig, GRID3_X[0], y_top, s, s)
    th_hyb = b7_arr["hybrid_exact_cuda__theta_final"].ravel()
    th_bp = b7_arr["bayesprism_exact_cuda__theta_final"].ravel()
    keep = np.where((th_bp > 0.02) | (th_hyb > 0.02))[0]
    rest = np.where((th_bp <= 0.02) & (th_hyb <= 0.02))[0]
    pick_a = np.concatenate([keep, rng.choice(rest, size=min(4000, len(rest)), replace=False)])
    ax_a.scatter(th_bp[pick_a], th_hyb[pick_a], s=2.8, alpha=0.22, color=C["plum"], edgecolors="none", rasterized=True)
    ax_a.plot([0, 1], [0, 1], "--", lw=0.7, color=C["slate_mid"], zorder=0)
    p7_th = b7["parity"]["hybrid_cuda_vs_full_gibbs_theta"]
    ax_a.text(
        0.04, 0.95,
        f"$r={p7_th['pearson_r']:.4f}$\nRMSE={p7_th['rmse']:.4f}",
        transform=ax_a.transAxes, va="top", ha="left", fontsize=5.1, color=C["ink"],
    )
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.set_xticks([0, 0.5, 1.0])
    ax_a.set_yticks([0, 0.5, 1.0])
    ax_a.set_xlabel(r"GTEx Gibbs (GPU) $\theta_f$")
    ax_a.set_ylabel(r"Hybrid (GPU) $\theta_f$")
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y_top)

    # Panel b: GTEx full 4,288-sample Hybrid vs Full Gibbs theta_cv
    ax_b = _ax_in(fig, GRID3_X[1], y_top, s, s)
    bp_th = b7_arr["bayesprism_exact_cuda__theta_final"]
    bp_cv = b7_arr["bayesprism_exact_cuda__theta_cv"]
    hy_cv = b7_arr["hybrid_exact_cuda__theta_cv"]
    mask = (bp_th >= 1e-4) & np.isfinite(bp_cv) & np.isfinite(hy_cv) & (bp_cv > 0) & (hy_cv > 0)
    idx = np.flatnonzero(mask)
    pick_b = rng.choice(idx, size=min(12000, len(idx)), replace=False)
    ax_b.scatter(bp_cv.ravel()[pick_b], hy_cv.ravel()[pick_b], s=2.8, alpha=0.22, color=C["plum"], edgecolors="none", rasterized=True)
    ax_b.plot([3e-4, 5.0], [3e-4, 5.0], "--", lw=0.7, color=C["slate_mid"], zorder=0)
    cv7 = b7["parity"]["hybrid_cuda_vs_full_gibbs_cv"]
    ax_b.text(
        0.04, 0.95,
        f"$\\rho={cv7['active_1e4']['spearman_rho']:.3f}$\nratio={cv7['substantial_005']['median_ratio']:.3f}",
        transform=ax_b.transAxes, va="top", ha="left", fontsize=5.1, color=C["ink"],
    )
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(3e-4, 5.0)
    ax_b.set_ylim(3e-4, 5.0)
    ax_b.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_b.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_b.set_xlabel(r"GTEx Gibbs (GPU) $\theta_{\mathrm{cv}}$")
    ax_b.set_ylabel(r"Hybrid (GPU) $\theta_{\mathrm{cv}}$")
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y_top)

    # Panel c: BRCA 20-cycle Hybrid vs Full Gibbs omega_cv
    ax_c = _ax_in(fig, GRID3_X[2], y_top, s, s)
    om8 = b8_arr["embed__full_gibbs_exact_cuda__omega"]
    om8_cv = b8_arr["embed__full_gibbs_exact_cuda__omega_cv"]
    hy8_om_cv = b8_arr["embed__hybrid_exact_cuda__omega_cv"]
    mo8 = (om8 >= 1e-4) & np.isfinite(om8_cv) & np.isfinite(hy8_om_cv) & (om8_cv > 0) & (hy8_om_cv > 0)
    ax_c.scatter(om8_cv[mo8], hy8_om_cv[mo8], s=3.8, alpha=0.35, color=C["cobalt"], edgecolors="none", rasterized=True)
    ax_c.plot([3e-4, 4.0], [3e-4, 4.0], "--", lw=0.7, color=C["slate_mid"], zorder=0)
    ecv8 = b8["embedding"]["parity"]["hybrid_cuda_vs_full_gibbs_omega_cv"]
    ax_c.text(
        0.04, 0.95,
        f"$\\rho={ecv8['active_1e4']['spearman_rho']:.3f}$\nratio={ecv8['substantial_005']['median_ratio']:.3f}",
        transform=ax_c.transAxes, va="top", ha="left", fontsize=5.1, color=C["ink"],
    )
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(3e-4, 4.0)
    ax_c.set_ylim(3e-4, 4.0)
    ax_c.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_c.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_c.set_xlabel(r"BRCA 20-cyc Gibbs $\omega_{\mathrm{cv}}$")
    ax_c.set_ylabel(r"Hybrid (GPU) $\omega_{\mathrm{cv}}$")
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y_top)

    # Panel d: BRCA PanCanAtlas DNA ABSOLUTE purity vs inferred Cancer Epithelial (n=1,046)
    ax_d = _ax_in(fig, GRID3_X[0], y_bot, s, s)
    abs_p = b8_bio_arr["abs_purity"]
    abs_m = b8_bio_arr["abs_pred_mal"]
    ax_d.scatter(abs_p, abs_m, s=3.8, alpha=0.28, color=C["crimson"], edgecolors="none", rasterized=True)
    ax_d.plot([0, 1], [0, 1], "--", lw=0.7, color=C["slate_mid"], zorder=0)
    abs_s = b8_bio["absolute_dna_purity"]
    ax_d.text(
        0.04, 0.95,
        f"$\\rho={abs_s['spearman_rho']:.3f}$\n$r={abs_s['pearson_r']:.3f}$\n$n={abs_s['n_matched']:,}$",
        transform=ax_d.transAxes, va="top", ha="left", fontsize=5.0, color=C["ink"],
    )
    ax_d.set_xlim(0.0, 1.02)
    ax_d.set_ylim(0.0, 1.02)
    ax_d.set_xticks([0, 0.5, 1.0])
    ax_d.set_yticks([0, 0.5, 1.0])
    ax_d.set_xlabel("DNA ABSOLUTE purity")
    ax_d.set_ylabel("Inferred Cancer Epithelial fraction")
    _label_in(fig, "d", GRID3_LBL_X[0], lbl_y_bot)

    # Panel e: ALL 9 BRCA cell types ILC vs IDC median shift (BH-FDR)
    ax_e = _ax_in(fig, GRID3_X[1] + 0.24, y_bot, s - 0.22, s)
    ilc_cts = b8_bio["ilc_vs_idc"]["cell_types"]
    ct_short = {
        "Cancer Epithelial": "Cancer epithelial",
        "Normal Epithelial": "Normal epithelial",
        "Endothelial": "Endothelial",
        "CAFs": "CAFs",
        "Myeloid": "Myeloid",
        "T-cells": "T cells",
        "B-cells": "B cells",
        "PVL": "PVL",
        "Plasmablasts": "Plasmablasts",
    }
    rows_e = sorted(
        [(ct_short.get(k, k), v["median_diff_ilc_minus_idc"], v["fdr"]) for k, v in ilc_cts.items()],
        key=lambda x: x[1],
    )
    ye = np.arange(len(rows_e))
    for i, (lbl, diff, fdr) in enumerate(rows_e):
        col = C["crimson"] if diff > 0 else C["cobalt"]
        ax_e.barh(i, diff, height=0.62, color=col, alpha=0.82)
        stars = "***" if fdr < 1e-3 else ("**" if fdr < 1e-2 else ("*" if fdr < 0.05 else ""))
        if stars:
            if diff >= 0:
                ax_e.text(diff + 0.005, i, stars, va="center", ha="left", fontsize=5.0, color=C["ink"])
            else:
                ax_e.text(diff - 0.005, i, stars, va="center", ha="right", fontsize=5.0, color=C["ink"])
    ax_e.axvline(0.0, color=C["slate_dark"], lw=0.65)
    ax_e.set_xlim(-0.22, 0.11)
    ax_e.set_xticks([-0.2, -0.1, 0.0, 0.1])
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([r[0] for r in rows_e], fontsize=4.8)
    ax_e.set_xlabel(r"Median $\Delta\theta$ (ILC $-$ IDC)")
    _label_in(fig, "e", GRID3_LBL_X[1], lbl_y_bot)

    # Panel f: Pre-specified median-split KM survival + Greenwood 95% CI + continuous Cox PH
    ax_f = _ax_in(fig, GRID3_X[2], y_bot, s, s)
    hi_x, hi_y = b8_bio_arr["km_lym_hi_x"], b8_bio_arr["km_lym_hi_y"]
    hi_lo, hi_hi = b8_bio_arr["km_lym_hi_lo"], b8_bio_arr["km_lym_hi_hi"]
    lo_x, lo_y = b8_bio_arr["km_lym_lo_x"], b8_bio_arr["km_lym_lo_y"]
    lo_lo, lo_hi = b8_bio_arr["km_lym_lo_lo"], b8_bio_arr["km_lym_lo_hi"]
    ax_f.fill_between(hi_x, hi_lo, hi_hi, step="post", color=C["teal"], alpha=0.18, lw=0)
    ax_f.fill_between(lo_x, lo_lo, lo_hi, step="post", color=C["slate_mid"], alpha=0.18, lw=0)
    ax_f.step(hi_x, hi_y, where="post", color=C["teal"], lw=1.35, label="> median")
    ax_f.step(lo_x, lo_y, where="post", color=C["slate_mid"], lw=1.25, ls="--", label="≤ median")
    surv = b8_bio["survival"]
    ax_f.text(
        0.04, 0.06,
        f"log-rank $p={surv['lymphocyte_median_logrank_p']:.3f}$\n"
        f"Cox HR={surv['lymphocyte_cox_age_adj_hr']:.2f} ($p={surv['lymphocyte_cox_age_adj_p']:.3f}$)",
        transform=ax_f.transAxes, va="bottom", ha="left", fontsize=4.6, color=C["ink"],
    )
    ax_f.set_xlim(0.0, 10.0)
    ax_f.set_ylim(0.35, 1.03)
    ax_f.set_xticks([0, 2, 4, 6, 8, 10])
    ax_f.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_f.set_xlabel("Overall survival (years)")
    ax_f.set_ylabel("Survival probability")
    ax_f.legend(loc="upper right", fontsize=4.6, handlelength=1.1, labelspacing=0.16, borderpad=0.08)
    _label_in(fig, "f", GRID3_LBL_X[2], lbl_y_bot)

    _save(fig, out_dir, "figED3_real_cohort_validation")


# ---------------------------------------------------------------------------
# Extended Data Fig. 4: Synthetic ground truth & real-cohort uncertainty calibration
# ---------------------------------------------------------------------------
def make_figED4(results_dir: Path, bio_dir: Path, out_dir: Path) -> None:
    b5 = _load_json(results_dir / "b5_ground_truth.json")
    b7_bio = _load_json(bio_dir / "b7_gtex_bio.json")
    b7_bio_arr = np.load(bio_dir / "b7_gtex_bio_arrays.npz", allow_pickle=True)
    b8_bio = _load_json(bio_dir / "b8_brca_bio.json")
    b8_bio_arr = np.load(bio_dir / "b8_brca_bio_arrays.npz", allow_pickle=True)

    s = GRID3_S
    y_bot, y_top = 0.48, 2.72
    lbl_y_bot = y_bot + s + 0.06
    lbl_y_top = y_top + s + 0.08
    fig = plt.figure(figsize=(WIDTH_IN, 4.64))

    scenarios = [
        ("non_tumor_balanced", "Non-tumor\n(500k)"),
        ("tumor_heterogeneous", "Tumor het.\n(500k)"),
        ("tumor_low_depth", "Tumor low\n(20k)"),
    ]
    methods = [
        ("instaprism_cuda", "Fixed-point (GPU)", C["teal"]),
        ("bayesprism_exact_cuda_triton", "Gibbs exact (GPU)", C["cobalt"]),
        ("bayesprism_poisson_cuda", "Gibbs Poisson (GPU)", C["ochre"]),
    ]
    by_sm = {(r["scenario"], r["label"]): r for r in b5["rows"]}
    x = np.arange(len(scenarios))
    w = 0.25

    ax_a = _ax_in(fig, GRID3_X[0], y_top, s, s)
    for k, (mlbl, mname, col) in enumerate(methods):
        vals = [by_sm[(sc, mlbl)]["final_vs_true"]["pearson_r"] for sc, _ in scenarios]
        ax_a.bar(x + (k - 1) * w, vals, width=w, color=col)
    ax_a.set_ylim(0.95, 1.005)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([sc[1] for sc in scenarios], fontsize=5.3)
    ax_a.set_ylabel(r"Final $\theta_f$ vs. truth ($r$)")
    _label_in(fig, "a", GRID3_LBL_X[0], lbl_y_top)

    ax_b = _ax_in(fig, GRID3_X[1], y_top, s, s)
    for k, (mlbl, mname, col) in enumerate(methods):
        vals = [by_sm[(sc, mlbl)]["final_vs_true"]["rmse"] for sc, _ in scenarios]
        ax_b.bar(x + (k - 1) * w, vals, width=w, color=col, label=mname)
    ax_b.set_ylim(0.0, 0.045)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([sc[1] for sc in scenarios], fontsize=5.3)
    ax_b.set_ylabel(r"Final $\theta_f$ RMSE")
    ax_b.legend(loc="upper left", fontsize=4.8, handlelength=0.9, borderpad=0.1)
    _label_in(fig, "b", GRID3_LBL_X[1], lbl_y_top)

    ax_c = _ax_in(fig, GRID3_X[2], y_top, s, s)
    gibbs_m = [("bayesprism_exact_cuda_triton", "Gibbs exact (GPU)", C["cobalt"]), ("bayesprism_poisson_cuda", "Gibbs Poisson (GPU)", C["ochre"])]
    wg = 0.34
    for k, (mlbl, mname, col) in enumerate(gibbs_m):
        vals = [by_sm[(sc, mlbl)]["uncertainty_calibration"]["sd_vs_abs_err_spearman"] for sc, _ in scenarios]
        bars = ax_c.bar(x + (k - 0.5) * wg, vals, width=wg, color=col, label=mname)
        for b, v in zip(bars, vals):
            ax_c.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=4.9, color=C["ink"])
    ax_c.set_ylim(0.0, 0.72)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([sc[1] for sc in scenarios], fontsize=5.3)
    ax_c.set_ylabel(r"Posterior SD vs. $|\mathrm{err}|$ ($\rho$)")
    ax_c.legend(loc="upper left", fontsize=4.8, handlelength=0.9, borderpad=0.1)
    _label_in(fig, "c", GRID3_LBL_X[2], lbl_y_top)

    # Row 1 (2 symmetrically centered panels): Real-cohort LDO & LPO Posterior SD vs |error|
    def _plot_sd_err(ax: plt.Axes, t_arr: np.ndarray, p_arr: np.ndarray, cv_arr: np.ndarray, col: str, xlbl: str, rho_val: float) -> None:
        sd = (cv_arr * p_arr).ravel()
        err = np.abs(p_arr - t_arr).ravel()
        m = (p_arr.ravel() >= 1e-4) & np.isfinite(sd) & (sd > 0) & (err > 0)
        sd_m, err_m = sd[m], err[m]
        ax.scatter(sd_m, err_m, s=5.5, alpha=0.35, color=col, edgecolors="none", rasterized=True)
        # Quartile-binned median trend
        qs = np.quantile(sd_m, [0.0, 0.25, 0.5, 0.75, 1.0])
        bx, by = [], []
        for qi in range(4):
            bm = (sd_m >= qs[qi]) & (sd_m <= qs[qi + 1] if qi == 3 else sd_m < qs[qi + 1])
            if bm.sum() >= 3:
                bx.append(float(np.median(sd_m[bm])))
                by.append(float(np.median(err_m[bm])))
        ax.plot(bx, by, "-o", ms=3.2, lw=1.35, color=C["ink"], zorder=5, label="Quartile median")
        ax.text(0.05, 0.95, f"$\\rho = {rho_val:.3f}$\n$n = {int(m.sum())}$", transform=ax.transAxes, va="top", ha="left", fontsize=5.0, color=C["ink"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlbl)
        ax.set_ylabel(r"$|\hat{\theta}_f - \theta_{\mathrm{true}}|$")
        ax.legend(loc="lower right", fontsize=4.6, handlelength=1.1, borderpad=0.08)

    x_d, x_e = 1.48, 4.18
    ax_d = _ax_in(fig, x_d, y_bot, s, s)
    _plot_sd_err(
        ax_d,
        b7_bio_arr["ldo_true_rna"],
        b7_bio_arr["ldo_pred_hyb"],
        b7_bio_arr["ldo_cv_hyb"],
        C["teal"],
        "GTEx LDO posterior SD",
        b7_bio["ldo_pseudobulk"]["uncertainty_error_spearman_rho"],
    )
    ax_d.set_xlim(1.2e-5, 2.5e-2)
    ax_d.set_ylim(8e-6, 1.5)
    _label_in(fig, "d", x_d - 0.50, lbl_y_bot)

    ax_e = _ax_in(fig, x_e, y_bot, s, s)
    _plot_sd_err(
        ax_e,
        b8_bio_arr["lpo_true_rna"],
        b8_bio_arr["lpo_pred_hyb"],
        b8_bio_arr["lpo_cv_hyb"],
        C["cobalt"],
        "BRCA LPO posterior SD",
        b8_bio["lpo_pseudobulk"]["uncertainty_error_spearman_rho"],
    )
    ax_e.set_xlim(1.2e-5, 4.0e-3)
    ax_e.set_ylim(8e-5, 0.8)
    _label_in(fig, "e", x_e - 0.50, lbl_y_bot)

    _save(fig, out_dir, "figED4_synthetic_ground_truth")


# ---------------------------------------------------------------------------
# Extended Data Table 1: Unified benchmark summary across all 3 real cohorts
# ---------------------------------------------------------------------------
def make_tableED1(results_dir: Path, tables_dir: Path) -> None:
    b1 = _load_json(results_dir / "b1_gbm_deconv.json")
    b1_r = _load_json(results_dir / "b1_r_gbm.json")
    b6 = _load_json(results_dir / "b6_hybrid_cv.json")
    b7 = _load_json(results_dir / "b7_gtex_cohort.json")
    b8 = _load_json(results_dir / "b8_brca_cohort.json")

    b1_by = {r["label"]: r for r in b1["rows"]}
    r_by = {r["label"]: r for r in b1_r["rows"]}
    best_r_ip = min(
        [rr for rr in b1_r["rows"] if rr.get("tool") == "R_InstaPrism" and rr.get("update", True)],
        key=lambda rr: rr["timing"]["total"]["median_s"],
    )
    dec6 = {r["label"]: r for r in b6["deconvolution"]}
    emb6 = {r["label"]: r for r in b6["embedding"]}
    b7_by = {r["label"]: r for r in b7["rows"]}
    b8_dec = {r["label"]: r for r in b8["deconvolution"]["rows"]}
    b8_emb = {r["label"]: r for r in b8["embedding"]["rows"]}

    def _f_s(val: float) -> str:
        if val >= 1000.0:
            return f"{val:,.1f}"
        if val >= 100.0:
            return f"{val:.1f}"
        if val >= 10.0:
            return f"{val:.2f}"
        return f"{val:.3f}"

    lines = [
        r"\begin{table}[t]",
        r"\caption{\textbf{Benchmark summary across three real bulk RNA-seq cohorts.} Median wall time ($n=3$ post-warmup repeats; R BayesPrism $n=1$), peak allocated GPU VRAM, and parity/validation metrics (Ryzen~7~9800X3D, 8 CPU threads; RTX~5080, 16\,GB VRAM). All non-R rows are scprism modes; GTEx Gibbs (GPU) uses streaming \texttt{keep\_cell\_type\_z=False}; embedding timings start from shared upstream deconvolution and exclude deconvolution and NMF initialization. $^*$Parent R RSS (4,781\,MB) excludes 8 workers; $^\dagger$fastest R InstaPrism core count (4 cores).}\label{tab:ED1}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrl@{}}",
        r"\toprule",
        r"Cohort & Method & Time (s) & VRAM (MB) & Concordance / validation \\",
        r"\midrule",
        # TCGA-GBM
        f"TCGA-GBM ($N=169$, & R BayesPrism (8c)$^*$ & {_f_s(r_by['r_bayesprism_maxit500_8t']['timing']['total']['median_s'])} & --- & Reference (R-BP) \\\\",
        f"$G=16{{,}}145$, $K=73$, & R InstaPrism (4c)$^\\dagger$ & {_f_s(best_r_ip['timing']['total']['median_s'])} & --- & Reference (R-IP) \\\\",
        f"$C=6$, tumor) & Fixed-point (CPU, 8t) & {_f_s(b1_by['instaprism_cpu_8t']['timing']['total']['median_s'])} & --- & $\\max|\\Delta|=2.7\\times 10^{{-14}}$ vs. R-IP \\\\",
        f" & Fixed-point (GPU) & {_f_s(b1_by['instaprism_cuda']['timing']['total']['median_s'])} & {b1_by['instaprism_cuda']['memory']['peak_vram_alloc_mb']:.0f} & $\\max|\\Delta|=2.8\\times 10^{{-7}}$ vs. R-IP \\\\",
        f" & Hybrid (GPU) & {_f_s(dec6['hybrid_exact_cuda']['timing']['median_s'])} & {dec6['hybrid_exact_cuda']['peak_vram_alloc_mb']:.0f} & $\\theta_f$ $r=0.999999$; CV $\\rho=0.994$ vs. R-BP \\\\",
        f" & Gibbs (CPU, 8t) & {_f_s(b1_by['bayesprism_exact_numpy_8t']['timing']['total']['median_s'])} & --- & $r=1.000000$ vs. R-BP (758\\,MB RSS) \\\\",
        f" & Gibbs (GPU) & {_f_s(b1_by['bayesprism_exact_cuda_triton']['timing']['total']['median_s'])} & {b1_by['bayesprism_exact_cuda_triton']['memory']['peak_vram_alloc_mb']:.0f} & $r=1.000000$ vs. R-BP ($564\\times$) \\\\",
        f" & Embed Fixed-point / Hybrid / Gibbs (GPU, 20 cyc) & {_f_s(emb6['fp_cuda']['timing']['median_s'])} / {_f_s(emb6['hybrid_exact_cuda']['timing']['median_s'])} / {_f_s(emb6['full_gibbs_exact_cuda']['timing']['median_s'])} & 45 / 45 / 33 & $\\omega$ $r=0.99992$; $\\omega_{{\\mathrm{{cv}}}}$ $\\rho=0.987$ \\\\",
        r"\midrule",
        # GTEx v8
        f"GTEx v8 ($N=4{{,}}288$, & Fixed-point (CPU, 8t) & {_f_s(b7_by['instaprism_cpu_8t']['timing']['median_s'])} & --- & $r=1.000000$ vs. GPU \\\\",
        f"$G=16{{,}}495$, $K=114$, & Fixed-point (GPU) & {_f_s(b7_by['instaprism_cuda']['timing']['median_s'])} & {b7_by['instaprism_cuda']['peak_vram_alloc_mb']:.0f} & $r=0.9998$ vs. Gibbs (${b7_by['bayesprism_exact_cuda']['timing']['median_s'] / b7_by['instaprism_cuda']['timing']['median_s']:.0f}\\times$) \\\\",
        f"$C=44$, non-tumor, & Hybrid (GPU) & {_f_s(b7_by['hybrid_exact_cuda']['timing']['median_s'])} & {b7_by['hybrid_exact_cuda']['peak_vram_alloc_mb']:.0f} & LDO $r=0.837$; H\\&E 7/8 $\\mathrm{{FDR}}<0.01$; CV $\\rho=0.968$ \\\\",
        f"209k nuclei CSR) & Gibbs (GPU, stream $Z$) & {_f_s(b7_by['bayesprism_exact_cuda']['timing']['median_s'])} & {b7_by['bayesprism_exact_cuda']['peak_vram_alloc_mb']:.0f} & 5.8\\,MB $Z_{{gt}}$ (vs. 24.9\\,GB 3D $Z$) \\\\",
        r"\midrule",
        # TCGA-BRCA
        f"TCGA-BRCA ($N=1{{,}}095$, & Fixed-point (CPU, 8t / GPU) & {_f_s(b8_dec['instaprism_cpu_8t']['timing']['median_s'])} / {_f_s(b8_dec['instaprism_cuda']['timing']['median_s'])} & --- / {b8_dec['instaprism_cuda']['peak_vram_alloc_mb']:.0f} & $\\theta_f$ $r=0.9977$ vs. Gibbs \\\\",
        f"$G=15{{,}}933$, $K=29$, & Hybrid (GPU) & {_f_s(b8_dec['hybrid_exact_cuda']['timing']['median_s'])} & {b8_dec['hybrid_exact_cuda']['peak_vram_alloc_mb']:.0f} & LPO $r=0.950$; ABSOLUTE $\\rho=0.484$; Cox HR $0.77$ \\\\",
        f"$C=9$, $K_{{\\mathrm{{prog}}}}=5$, & Gibbs (GPU) & {_f_s(b8_dec['bayesprism_exact_cuda']['timing']['median_s'])} & {b8_dec['bayesprism_exact_cuda']['peak_vram_alloc_mb']:.0f} & $\\theta_f$ $r=0.9978$ vs. Hybrid; CV $\\rho=0.986$ \\\\",
        f"100k cells CSR) & Embed Fixed-point CPU (8t) / GPU (20 cyc) & {_f_s(b8_emb['fp_cpu_8t']['timing']['median_s'])} / {_f_s(b8_emb['fp_cuda']['timing']['median_s'])} & --- / 196 & $\\omega$ $r=0.99996$; $\\log\\eta$ $r=0.99983$ \\\\",
        f" & Embed Hybrid / Gibbs (GPU, 20 cyc) & {_f_s(b8_emb['hybrid_exact_cuda']['timing']['median_s'])} / {_f_s(b8_emb['full_gibbs_exact_cuda']['timing']['median_s'])} & 196 / 162 & ILC P1 $\\omega_1/\\tau$ $r_{{rb}}=0.57$ ($\\mathrm{{FDR}}<10^{{-34}}$); $\\omega_{{\\mathrm{{cv}}}}$ $\\rho=0.992$ \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    tables_dir.mkdir(parents=True, exist_ok=True)
    out = tables_dir / "tableED1_summary.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scprism Brief Communication figures and Extended Data Table 1")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--bio-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "bio_validation")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "fig")
    parser.add_argument("--tables-dir", type=Path, default=Path(__file__).resolve().parent.parent / "tables")
    args = parser.parse_args()

    _configure_style()
    make_fig1(args.results_dir, args.out_dir)
    make_fig2(args.results_dir, args.bio_dir, args.out_dir)
    make_figED1(args.results_dir, args.out_dir)
    make_figED2(args.results_dir, args.out_dir)
    make_figED3(args.results_dir, args.bio_dir, args.out_dir)
    make_figED4(args.results_dir, args.bio_dir, args.out_dir)
    make_tableED1(args.results_dir, args.tables_dir)


if __name__ == "__main__":
    main()
