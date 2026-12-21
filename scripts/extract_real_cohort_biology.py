#!/usr/bin/env python3
"""Extract reproducible real-cohort biological validation arrays & statistics.

Reads the saved GTEx v8 (B7) and TCGA-BRCA (B8) deconvolution/embedding outputs
and open-access clinical/histopathology/snRNA-seq caches from scprism, computes:
  1. GTEx v8 within-tissue H&E histopathology associations (SMPTHNTS) and
     zero-leakage 4-fold leave-donor-out (LDO) real-cell pseudobulk arrays.
  2. TCGA-BRCA ILC vs. IDC microenvironment remodeling, Kaplan-Meier survival
     stratification by deconvolved lymphocyte infiltration, PanCanAtlas DNA
     ABSOLUTE purity arrays, zero-leakage 5-fold leave-patient-out (LPO)
     pseudobulk arrays, and updated 5-program marker log-CPM profiles.

Outputs JSON summaries and NPZ arrays to --out-dir for make_figures.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import optimize, stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SCPRISM_ROOT = Path("/home/adamyhe/github/scprism")
if str(SCPRISM_ROOT) not in sys.path:
    sys.path.insert(0, str(SCPRISM_ROOT))

from benchmarks.paper.bench_brca_cohort import _load_wu2021_csr, _load_tcga_brca_bulk
from benchmarks.paper.bench_gtex_cohort import _prepare_gtex_inputs
from benchmarks.paper.common import accuracy_metrics
from scprism import Prism, pp


def _logrank_test(t: np.ndarray, e: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """Two-sided Mantel-Cox log-rank test (z < 0 => g==1 has better survival)."""
    uniq = np.unique(t[e == 1])
    o1 = e1 = v = 0.0
    for u in uniq:
        n1 = float(np.sum((t >= u) & (g == 1)))
        n0 = float(np.sum((t >= u) & (g == 0)))
        n = n1 + n0
        if n <= 1:
            continue
        d1 = float(np.sum((t == u) & (e == 1) & (g == 1)))
        d0 = float(np.sum((t == u) & (e == 1) & (g == 0)))
        d = d1 + d0
        o1 += d1
        e1 += d * n1 / n
        v += d * (n - d) * n1 * n0 / (n * n * (n - 1.0))
    z = (o1 - e1) / np.sqrt(max(v, 1e-12))
    p = float(2.0 * stats.norm.sf(abs(z)))
    return float(z), p


def _km_curve_ci(t: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kaplan-Meier step survival curve with Greenwood log-log 95% CI (times in years)."""
    order = np.argsort(t)
    t_s = t[order]
    e_s = e[order]
    uniq = np.unique(t_s[e_s == 1])
    surv = 1.0
    greenwood_sum = 0.0
    xs, ys, lo, hi = [0.0], [1.0], [1.0], [1.0]
    for u in uniq:
        at_risk = float(np.sum(t_s >= u))
        events = float(np.sum((t_s == u) & (e_s == 1)))
        if at_risk > 0:
            surv *= 1.0 - events / at_risk
            if at_risk > events:
                greenwood_sum += events / (at_risk * (at_risk - events))
            se_s = surv * np.sqrt(max(greenwood_sum, 0.0))
            # Log-log transformed 95% CI (bounded strictly in [0, 1])
            if 0.0 < surv < 1.0 and se_s > 0.0:
                log_s = np.log(surv)
                se_ll = se_s / max(abs(surv * log_s), 1e-12)
                c_lo = float(np.clip(surv ** np.exp(1.96 * se_ll), 0.0, 1.0))
                c_hi = float(np.clip(surv ** np.exp(-1.96 * se_ll), 0.0, 1.0))
            else:
                c_lo, c_hi = surv, surv
            xs.append(float(u) / 365.25)
            ys.append(surv)
            lo.append(c_lo)
            hi.append(c_hi)
    return (
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        np.asarray(lo, dtype=np.float64),
        np.asarray(hi, dtype=np.float64),
    )


def _cox_ph(t: np.ndarray, e: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Breslow partial-likelihood Cox PH returning (beta, se, two-sided p)."""
    order = np.argsort(t)[::-1]
    t, e, X = t[order], e[order], X[order]
    p = X.shape[1]

    def _nll_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(X @ beta, -30.0, 30.0)
        exp_eta = np.exp(eta)
        cum_exp = np.cumsum(exp_eta)
        cum_xexp = np.cumsum(X * exp_eta[:, None], axis=0)
        ll = float(np.sum(e * (eta - np.log(cum_exp))))
        grad = np.sum(e[:, None] * (X - cum_xexp / cum_exp[:, None]), axis=0)
        return -ll, -grad

    res = optimize.minimize(_nll_grad, np.zeros(p), jac=True, method="BFGS")
    beta = res.x
    eta = np.clip(X @ beta, -30.0, 30.0)
    exp_eta = np.exp(eta)
    cum_exp = np.cumsum(exp_eta)
    cum_xexp = np.cumsum(X * exp_eta[:, None], axis=0)
    mean_x = cum_xexp / cum_exp[:, None]
    cum_xx = np.cumsum(np.einsum("ni,nj->nij", X, X) * exp_eta[:, None, None], axis=0)
    H = np.zeros((p, p), dtype=np.float64)
    for i in np.flatnonzero(e == 1):
        H += cum_xx[i] / cum_exp[i] - np.outer(mean_x[i], mean_x[i])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    pval = 2.0 * stats.norm.sf(np.abs(beta / se))
    return beta, se, pval


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    q[order] = np.minimum.accumulate((pvals[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def extract_gtex_bio(results_dir: Path, data_dir: Path, out_dir: Path, n_jobs: int = 8) -> None:
    d7 = np.load(results_dir / "b7_gtex_cohort_arrays.npz", allow_pickle=True)
    gtex_attr = pd.read_csv(
        data_dir / "GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt",
        sep="\t",
        low_memory=False,
    ).set_index("SAMPID").reindex(d7["sample_ids"])

    cts7 = list(d7["cell_types"])
    th7 = d7["hybrid_exact_cuda__theta_final"]
    sites7 = d7["sample_sites"]
    notes = gtex_attr["SMPTHNTS"].fillna("").str.lower().to_numpy()

    fib_idx = cts7.index("Fibroblast")
    adipo_idx = cts7.index("Adipocyte")
    ep_lum_idx = cts7.index("Epithelial cell (luminal)")
    mac_idx = cts7.index("Immune (alveolar macrophage)")
    imm_idx = [i for i, c in enumerate(cts7) if c.startswith("Immune")]
    imm_sum = th7[:, imm_idx].sum(axis=1)

    # Systematic audit of all frequent (n >= 20) pathology terms with direct cell-type correspondence
    # Uniform rule: keyword noted vs. all remaining samples of the same tissue; rank-biserial r + BH-FDR
    pair_specs = [
        ("breast_gynecomast_luminal", "Breast: gynecomastoid", "Luminal ep.", "Breast - Mammary Tissue", "gynecomast", th7[:, ep_lum_idx]),
        ("breast_hyperplasia_luminal", "Breast: hyperplasia", "Luminal ep.", "Breast - Mammary Tissue", "hyperplasia", th7[:, ep_lum_idx]),
        ("lung_macrophage_alvmac", "Lung: macrophage", "Alv. mac.", "Lung", "macrophage", th7[:, mac_idx]),
        ("lung_pneumonia_immune", "Lung: pneumonia", "Immune", "Lung", "pneumonia", imm_sum),
        ("lung_fibrosis_fibroblast", "Lung: fibrosis", "Fibroblast", "Lung", "fibros", th7[:, fib_idx]),
        ("heart_fibrosis_fibroblast", "Heart: fibrosis", "Fibroblast", "Heart - Left Ventricle", "fibros", th7[:, fib_idx]),
        ("eso_inflam_immune", "Eso. muc.: inflam.", "Immune", "Esophagus - Mucosa", "inflam", imm_sum),
        ("prostate_hyperplasia_luminal", "Prostate: hyperplasia", "Luminal ep.", "Prostate", "hyperplasia", th7[:, ep_lum_idx]),
    ]
    pair_rows: list[dict[str, Any]] = []
    pair_pvals: list[float] = []
    for key, short_lbl, ct_lbl, site_name, kw, vec in pair_specs:
        sm = sites7 == site_name
        pos = sm & np.array([kw in s for s in notes])
        neg = sm & ~pos
        n1, n0 = int(pos.sum()), int(neg.sum())
        u_stat, p_val = stats.mannwhitneyu(vec[pos], vec[neg], alternative="two-sided")
        r_rb = float(2.0 * u_stat / (n1 * n0) - 1.0)
        pair_pvals.append(float(p_val))
        pair_rows.append({
            "key": key,
            "label": short_lbl,
            "cell_type": ct_lbl,
            "site": site_name,
            "n_pos": n1,
            "n_neg": n0,
            "median_pos": float(np.median(vec[pos])),
            "median_neg": float(np.median(vec[neg])),
            "rank_biserial_r": r_rb,
            "p_value": float(p_val),
        })
    pair_fdrs = _bh_fdr(np.asarray(pair_pvals, dtype=np.float64))
    for row, fdr in zip(pair_rows, pair_fdrs):
        row["fdr"] = float(fdr)

    # Quantitative H&E % fat vs Adipocyte within annotated tissues
    def _parse_fat(s: str) -> float:
        m = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:-\s*(\d+(?:\.\d+)?)\s*)?%\s*(?:[a-z]+\s+){0,4}(?:fat|adipose)",
            s,
        )
        if not m:
            return np.nan
        v1 = float(m.group(1))
        v2 = float(m.group(2)) if m.group(2) else v1
        return 0.5 * (v1 + v2)

    fat_pct = np.array([_parse_fat(s) for s in notes], dtype=np.float64)
    ms_mask = (sites7 == "Muscle - Skeletal") & np.isfinite(fat_pct)
    br_fmask = (sites7 == "Breast - Mammary Tissue") & np.isfinite(fat_pct)
    rho_ms, p_ms = stats.spearmanr(fat_pct[ms_mask], th7[ms_mask, adipo_idx])
    rho_brf, p_brf = stats.spearmanr(fat_pct[br_fmask], th7[br_fmask, adipo_idx])

    # 5. Reuse existing LDO pseudobulk arrays if already extracted, else run 4-fold CV
    existing_gtex_npz = out_dir / "b7_gtex_bio_arrays.npz"
    if existing_gtex_npz.exists() and "ldo_true_rna" in np.load(existing_gtex_npz, allow_pickle=True).files:
        prev7 = np.load(existing_gtex_npz, allow_pickle=True)
        ldo_true = prev7["ldo_true_rna"]
        ldo_pred = prev7["ldo_pred_hyb"]
        ldo_cv = prev7["ldo_cv_hyb"]
        all_cts = list(prev7["ldo_cell_types"])
        ldo_labels = list(prev7["ldo_labels"])
        n_donors_ldo = len({lbl.split("|")[0] for lbl in ldo_labels})
    else:
        _, _, meta_cohort = _prepare_gtex_inputs(data_dir, max_per_tissue=10)
        ref_pc: sp.csr_matrix = meta_cohort["ref_pc"]
        pc_genes: tuple[str, ...] = meta_cohort["pc_genes"]
        ct_all: np.ndarray = meta_cohort["cell_types_all"]
        cs_all: np.ndarray = meta_cohort["cell_states_all"]
        donors_sn: np.ndarray = meta_cohort["donors_sn"]
        sites_sn: np.ndarray = meta_cohort["sites_sn"]

        all_cts = sorted(np.unique(ct_all).tolist())
        ct_to_idx = {c: i for i, c in enumerate(all_cts)}
        cell_umis = np.asarray(ref_pc.sum(axis=1), dtype=np.float64).ravel()

        uniq_donors = sorted(np.unique(donors_sn).tolist())
        n_donors_ldo = len(uniq_donors)
        rng = np.random.default_rng(42)
        shuffled = rng.permutation(uniq_donors).tolist()
        folds = [shuffled[i::4] for i in range(4)]

        ldo_true_list, ldo_pred_list, ldo_cv_list, ldo_labels = [], [], [], []
        for fold_idx, te_donors in enumerate(folds):
            tr_mask = ~np.isin(donors_sn, te_donors)
            te_mask = ~tr_mask
            te_pairs = sorted(set(zip(donors_sn[te_mask].tolist(), sites_sn[te_mask].tolist())))
            pb_rows = np.zeros((len(te_pairs), ref_pc.shape[1]), dtype=np.float64)
            fold_true = np.zeros((len(te_pairs), len(all_cts)), dtype=np.float64)
            fold_names = []
            for pi, (d_id, site) in enumerate(te_pairs):
                pmask = (donors_sn == d_id) & (sites_sn == site)
                pb_rows[pi] = np.asarray(ref_pc[pmask].sum(axis=0), dtype=np.float64).ravel()
                p_cts = ct_all[pmask]
                p_umis = cell_umis[pmask]
                tot_umi = float(p_umis.sum())
                for c_name, ci in ct_to_idx.items():
                    fold_true[pi, ci] = float(p_umis[p_cts == c_name].sum()) / max(tot_umi, 1.0)
                fold_names.append(f"{d_id}|{site}")

            prism_fold = Prism.from_counts(
                reference=ref_pc[tr_mask].tocsr(),
                cell_type_labels=ct_all[tr_mask],
                cell_state_labels=cs_all[tr_mask],
                mixture=pb_rows,
                ref_gene_names=pc_genes,
                mixture_gene_names=pc_genes,
                sample_names=fold_names,
                key=None,
                outlier_cut=0.01,
                outlier_fraction=0.1,
            )
            fold_cts = list(prism_fold.phi_cell_type.cell_names)
            fold_ct_idx = {c: i for i, c in enumerate(fold_cts)}

            def _align(mat: np.ndarray) -> np.ndarray:
                out_m = np.zeros((mat.shape[0], len(all_cts)), dtype=np.float64)
                for ci, c_name in enumerate(all_cts):
                    j = fold_ct_idx.get(c_name)
                    if j is not None:
                        out_m[:, ci] = mat[:, j]
                return out_m

            res_hyb = prism_fold.run(
                method="instaprism",
                backend="torch_cuda",
                n_jobs=n_jobs,
                update_gibbs=True,
                compute_cv=True,
                optimization_options={"max_iter": 500},
                cv_inference_options={"seed": 42 + fold_idx},
                progress=False,
            )
            ldo_true_list.append(fold_true)
            ldo_pred_list.append(_align(res_hyb.get_fraction("final").to_numpy()))
            ldo_cv_list.append(_align(np.asarray(res_hyb.posterior_theta_f.theta_cv, dtype=np.float64)))
            ldo_labels.extend(fold_names)

        ldo_true = np.vstack(ldo_true_list)
        ldo_pred = np.vstack(ldo_pred_list)
        ldo_cv = np.vstack(ldo_cv_list)

    ldo_acc = accuracy_metrics(ldo_pred, ldo_true)
    sd_ldo = ldo_cv * ldo_pred
    act_ldo = (ldo_pred >= 1e-4) & np.isfinite(sd_ldo) & (sd_ldo > 0)
    ldo_err_rho = float(stats.spearmanr(sd_ldo[act_ldo], np.abs(ldo_pred - ldo_true)[act_ldo]).statistic)

    summary = {
        "histopathology": {
            "systematic_pairs": pair_rows,
            "n_significant_fdr05": int(sum(r["fdr"] < 0.05 for r in pair_rows)),
            "n_total_pairs": len(pair_rows),
            "muscle_fat_pct_adipocyte": {
                "n": int(ms_mask.sum()),
                "spearman_rho": float(rho_ms),
                "p_value": float(p_ms),
            },
            "breast_fat_pct_adipocyte": {
                "n": int(br_fmask.sum()),
                "spearman_rho": float(rho_brf),
                "p_value": float(p_brf),
            },
        },
        "ldo_pseudobulk": {
            "n_pairs": len(ldo_labels),
            "n_donors": n_donors_ldo,
            "n_cell_types": len(all_cts),
            "accuracy": ldo_acc,
            "uncertainty_error_spearman_rho": ldo_err_rho,
        },
    }
    (out_dir / "b7_gtex_bio.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        out_dir / "b7_gtex_bio_arrays.npz",
        muscle_fat_pct=fat_pct[ms_mask],
        muscle_adipo=th7[ms_mask, adipo_idx],
        ldo_true_rna=ldo_true,
        ldo_pred_hyb=ldo_pred,
        ldo_cv_hyb=ldo_cv,
        ldo_cell_types=np.asarray(all_cts, dtype=object),
        ldo_labels=np.asarray(ldo_labels, dtype=object),
    )
    print(
        f"[GTEx bio] H&E pairs significant (FDR<0.05): {summary['histopathology']['n_significant_fdr05']}/{len(pair_rows)}; "
        f"LDO r={ldo_acc['pearson_r']:.4f}, RMSE={ldo_acc['rmse']:.4f}, unc rho={ldo_err_rho:.3f}"
    )


def extract_brca_bio(results_dir: Path, data_dir: Path, out_dir: Path, n_jobs: int = 8) -> None:
    d8 = np.load(results_dir / "b8_brca_cohort_arrays.npz", allow_pickle=True)
    clin = pd.read_csv(data_dir / "BRCA_clinicalMatrix.tsv", sep="\t", low_memory=False)
    ids15 = [s[:15] for s in d8["primary_ids"]]
    clin = clin.set_index("sampleID").reindex(ids15)

    cts = list(d8["cell_types"])
    ordered = ["Cancer Epithelial"] + [c for c in cts if c != "Cancer Epithelial"]
    th = d8["deconv__hybrid_exact_cuda__theta"]
    om = d8["embed__hybrid_exact_cuda__omega"]
    om_rel = om / np.maximum(om.sum(axis=1, keepdims=True), 1e-12)
    eta = d8["embed__hybrid_exact_cuda__eta"]
    genes = list(d8["gene_names"])

    # 1. ILC vs IDC microenvironment & malignant programs (all 9 cell types + BH-FDR)
    ht = clin["histological_type"].astype(str).to_numpy()
    idc = ht == "Infiltrating Ductal Carcinoma"
    ilc = ht == "Infiltrating Lobular Carcinoma"
    ilc_idc_stats: dict[str, Any] = {"n_ilc": int(ilc.sum()), "n_idc": int(idc.sum()), "cell_types": {}, "programs": {}}
    ct_pvals = []
    for i, c in enumerate(ordered):
        _, p = stats.mannwhitneyu(th[ilc, i], th[idc, i])
        ct_pvals.append(float(p))
        ilc_idc_stats["cell_types"][c] = {
            "median_ilc": float(np.median(th[ilc, i])),
            "median_idc": float(np.median(th[idc, i])),
            "median_diff_ilc_minus_idc": float(np.median(th[ilc, i]) - np.median(th[idc, i])),
            "p_value": float(p),
        }
    ct_fdrs = _bh_fdr(np.asarray(ct_pvals, dtype=np.float64))
    for c, fdr in zip(ordered, ct_fdrs):
        ilc_idc_stats["cell_types"][c]["fdr"] = float(fdr)
    for p_idx in range(5):
        _, p = stats.mannwhitneyu(om_rel[ilc, p_idx], om_rel[idc, p_idx])
        ilc_idc_stats["programs"][f"P{p_idx}"] = {
            "median_ilc": float(np.median(om_rel[ilc, p_idx])),
            "median_idc": float(np.median(om_rel[idc, p_idx])),
            "p_value": float(p),
        }

    # 2. Overall survival: pre-specified median split + Greenwood 95% CI + continuous Cox PH
    dtd = pd.to_numeric(clin["days_to_death"], errors="coerce").to_numpy()
    dtf = pd.to_numeric(clin["days_to_last_followup"], errors="coerce").to_numpy()
    vs = clin["vital_status"].astype(str).to_numpy()
    age = pd.to_numeric(clin["age_at_initial_pathologic_diagnosis"], errors="coerce").to_numpy()
    event = (vs == "DECEASED").astype(int)
    os_time = np.where(event == 1, dtd, dtf)
    valid = np.isfinite(os_time) & (os_time > 0) & np.isin(vs, ["LIVING", "DECEASED"])

    lym_idx = [ordered.index(c) for c in ["B-cells", "T-cells", "Plasmablasts"]]
    lym = th[:, lym_idx].sum(axis=1)
    med_lym = float(np.median(lym[valid]))
    g_lym = (lym[valid] >= med_lym).astype(int)
    z_lym, p_lym = _logrank_test(os_time[valid], event[valid], g_lym)
    km_hi_x, km_hi_y, km_hi_lo, km_hi_hi = _km_curve_ci(os_time[valid][g_lym == 1], event[valid][g_lym == 1])
    km_lo_x, km_lo_y, km_lo_lo, km_lo_hi = _km_curve_ci(os_time[valid][g_lym == 0], event[valid][g_lym == 0])

    # Continuous cutoff-free Cox PH (univariate & age-adjusted)
    lym_z = (lym[valid] - lym[valid].mean()) / lym[valid].std()
    b_u, se_u, p_u = _cox_ph(os_time[valid], event[valid], lym_z[:, None])
    va = valid & np.isfinite(age)
    lym_za = (lym[va] - lym[va].mean()) / lym[va].std()
    age_za = (age[va] - age[va].mean()) / age[va].std()
    b_a, se_a, p_a = _cox_ph(os_time[va], event[va], np.column_stack([lym_za, age_za]))

    b_idx = ordered.index("B-cells")
    g_b = (th[valid, b_idx] >= np.median(th[valid, b_idx])).astype(int)
    z_b, p_b = _logrank_test(os_time[valid], event[valid], g_b)

    # 3. Clinical IHC ER+ AUROC for P0
    er_vals = clin["breast_carcinoma_estrogen_receptor_status"].astype(str).to_numpy()
    er_m = np.isin(er_vals, ["Positive", "Negative"])
    er_y = (er_vals[er_m] == "Positive").astype(int)
    er_p0_auroc = float(roc_auc_score(er_y, om_rel[er_m, 0]))

    # 4. PanCanAtlas DNA ABSOLUTE purity matched arrays
    abs_df = pd.read_csv(
        data_dir / "TCGA_mastercalls.abs_tables_JSedit.fixed.txt", sep="\t", low_memory=False
    )
    abs_df["id15"] = abs_df["array"].astype(str).str[:15]
    abs_map = abs_df.dropna(subset=["purity"]).groupby("id15")["purity"].mean().to_dict()
    abs_p, pred_mal = [], []
    for i, sid15 in enumerate(ids15):
        if sid15 in abs_map:
            abs_p.append(float(abs_map[sid15]))
            pred_mal.append(float(th[i, 0]))
    abs_p_arr = np.asarray(abs_p, dtype=np.float64)
    pred_mal_arr = np.asarray(pred_mal, dtype=np.float64)
    abs_rho, abs_p_val = stats.spearmanr(abs_p_arr, pred_mal_arr)
    abs_r, _ = stats.pearsonr(abs_p_arr, pred_mal_arr)

    # 5. Updated 5-program canonical marker log-CPM matrix
    markers = [
        "ESR1", "PGR", "FOXA1", "GATA3",
        "SCGB2A2", "MUCL1", "ERBB2", "GRB7",
        "KRT5", "KRT14", "FOXC1",
        "POSTN", "VCAN", "MKI67", "TOP2A",
        "CHGA", "CHGB", "SCG2",
    ]
    g_map = {g: i for i, g in enumerate(genes)}
    log_cpm = np.log1p(eta * 1e6)
    marker_dict = {m: [float(log_cpm[p, g_map[m]]) for p in range(5)] for m in markers if m in g_map}

    # 6. Reuse existing LPO pseudobulk arrays if already extracted, else run 5-fold CV
    existing_npz = out_dir / "b8_brca_bio_arrays.npz"
    if existing_npz.exists() and "lpo_true_rna" in np.load(existing_npz, allow_pickle=True).files:
        prev = np.load(existing_npz, allow_pickle=True)
        lpo_true = prev["lpo_true_rna"]
        lpo_pred = prev["lpo_pred_hyb"]
        lpo_cv = prev["lpo_cv_hyb"]
        all_cts = list(prev["lpo_cell_types"])
        n_lpo_pats = int(lpo_true.shape[0])
    else:
        ref_csr, wu_genes, wu_meta = _load_wu2021_csr(data_dir)
        prim_mat, _, _, _, _ = _load_tcga_brca_bulk(data_dir, wu_genes)
        bulk_pos = prim_mat.sum(axis=0) > 0
        ref_csr = ref_csr[:, bulk_pos].tocsr()
        genes_pos = [g for g, ok in zip(wu_genes, bulk_pos) if ok]
        ref_clean, clean_genes = pp.cleanup_genes(
            ref_csr, genes_pos, input_type="count.matrix", species="hs",
            gene_group=["Rb", "Mrp", "other_Rb", "chrM", "MALAT1", "chrX", "chrY"], exp_cells=5,
        )
        ref_pc, pc_genes = pp.select_gene_type(ref_clean, clean_genes, gene_type=["protein_coding"])
        ref_pc = sp.csr_matrix(ref_pc, dtype=np.float32)

        ct_labels = wu_meta["celltype_major"].astype(str).to_numpy()
        cs_labels = wu_meta["celltype_minor"].astype(str).to_numpy()
        patients = wu_meta["orig.ident"].astype(str).to_numpy()
        subtypes = wu_meta["subtype"].astype(str).to_numpy()
        all_cts = sorted(np.unique(ct_labels).tolist())
        ct_to_idx = {c: i for i, c in enumerate(all_cts)}
        uniq_pats = sorted(np.unique(patients).tolist())
        n_lpo_pats = len(uniq_pats)
        pat_subs = [subtypes[patients == p][0] for p in uniq_pats]
        cell_umis = np.asarray(ref_pc.sum(axis=1), dtype=np.float64).ravel()

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        lpo_true_list, lpo_pred_list, lpo_cv_list = [], [], []
        for fold_idx, (_, te_idx) in enumerate(skf.split(uniq_pats, pat_subs)):
            te_pats = [uniq_pats[i] for i in te_idx]
            tr_mask = ~np.isin(patients, te_pats)
            pb_rows = np.zeros((len(te_pats), ref_pc.shape[1]), dtype=np.float64)
            fold_true = np.zeros((len(te_pats), len(all_cts)), dtype=np.float64)
            for pi, pat in enumerate(te_pats):
                pmask = patients == pat
                pb_rows[pi] = np.asarray(ref_pc[pmask].sum(axis=0), dtype=np.float64).ravel()
                p_cts = ct_labels[pmask]
                p_umis = cell_umis[pmask]
                tot_umi = float(p_umis.sum())
                for c_name, ci in ct_to_idx.items():
                    fold_true[pi, ci] = float(p_umis[p_cts == c_name].sum()) / max(tot_umi, 1.0)
            prism_fold = Prism.from_counts(
                reference=ref_pc[tr_mask].tocsr(),
                cell_type_labels=ct_labels[tr_mask],
                cell_state_labels=cs_labels[tr_mask],
                mixture=pb_rows,
                ref_gene_names=pc_genes,
                mixture_gene_names=pc_genes,
                sample_names=te_pats,
                key="Cancer Epithelial",
                outlier_cut=0.01,
                outlier_fraction=0.1,
            )
            res_hyb = prism_fold.run(
                method="instaprism",
                backend="torch_cuda",
                n_jobs=n_jobs,
                update_gibbs=True,
                compute_cv=True,
                optimization_options={"max_iter": 500},
                cv_inference_options={"seed": 42 + fold_idx},
                progress=False,
            )
            df_hyb = res_hyb.get_fraction("final")
            col_hyb = [list(df_hyb.columns).index(c) for c in all_cts]
            lpo_true_list.append(fold_true)
            lpo_pred_list.append(df_hyb.to_numpy()[:, col_hyb])
            lpo_cv_list.append(np.asarray(res_hyb.posterior_theta_f.theta_cv, dtype=np.float64)[:, col_hyb])

        lpo_true = np.vstack(lpo_true_list)
        lpo_pred = np.vstack(lpo_pred_list)
        lpo_cv = np.vstack(lpo_cv_list)

    lpo_acc = accuracy_metrics(lpo_pred, lpo_true)
    sd_lpo = lpo_cv * lpo_pred
    act_lpo = (lpo_pred >= 1e-4) & np.isfinite(sd_lpo) & (sd_lpo > 0)
    lpo_err_rho = float(stats.spearmanr(sd_lpo[act_lpo], np.abs(lpo_pred - lpo_true)[act_lpo]).statistic)

    summary = {
        "ilc_vs_idc": ilc_idc_stats,
        "survival": {
            "n_patients": int(valid.sum()),
            "n_events": int(event[valid].sum()),
            "lymphocyte_median_threshold": med_lym,
            "lymphocyte_median_n_high": int((g_lym == 1).sum()),
            "lymphocyte_median_n_low": int((g_lym == 0).sum()),
            "lymphocyte_median_logrank_z": z_lym,
            "lymphocyte_median_logrank_p": p_lym,
            "lymphocyte_cox_hr_per_sd": float(np.exp(b_u[0])),
            "lymphocyte_cox_ci95_lo": float(np.exp(b_u[0] - 1.96 * se_u[0])),
            "lymphocyte_cox_ci95_hi": float(np.exp(b_u[0] + 1.96 * se_u[0])),
            "lymphocyte_cox_p": float(p_u[0]),
            "lymphocyte_cox_age_adj_hr": float(np.exp(b_a[0])),
            "lymphocyte_cox_age_adj_ci95_lo": float(np.exp(b_a[0] - 1.96 * se_a[0])),
            "lymphocyte_cox_age_adj_ci95_hi": float(np.exp(b_a[0] + 1.96 * se_a[0])),
            "lymphocyte_cox_age_adj_p": float(p_a[0]),
            "bcell_median_logrank_z": z_b,
            "bcell_median_logrank_p": p_b,
        },
        "ihc_er_p0_auroc": er_p0_auroc,
        "absolute_dna_purity": {
            "n_matched": int(len(abs_p_arr)),
            "spearman_rho": float(abs_rho),
            "pearson_r": float(abs_r),
            "p_value": float(abs_p_val),
        },
        "program_markers_log_cpm": marker_dict,
        "lpo_pseudobulk": {
            "n_patients": n_lpo_pats,
            "n_cell_types": len(all_cts),
            "accuracy": lpo_acc,
            "uncertainty_error_spearman_rho": lpo_err_rho,
        },
    }
    (out_dir / "b8_brca_bio.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        out_dir / "b8_brca_bio_arrays.npz",
        ordered_cell_types=np.asarray(ordered, dtype=object),
        th_ilc=th[ilc],
        th_idc=th[idc],
        om_rel_ilc=om_rel[ilc],
        om_rel_idc=om_rel[idc],
        km_lym_hi_x=km_hi_x,
        km_lym_hi_y=km_hi_y,
        km_lym_hi_lo=km_hi_lo,
        km_lym_hi_hi=km_hi_hi,
        km_lym_lo_x=km_lo_x,
        km_lym_lo_y=km_lo_y,
        km_lym_lo_lo=km_lo_lo,
        km_lym_lo_hi=km_lo_hi,
        abs_purity=abs_p_arr,
        abs_pred_mal=pred_mal_arr,
        lpo_true_rna=lpo_true,
        lpo_pred_hyb=lpo_pred,
        lpo_cv_hyb=lpo_cv,
        lpo_cell_types=np.asarray(all_cts, dtype=object),
    )
    print(
        f"[BRCA bio] ILC/IDC n={ilc.sum()}/{idc.sum()}, Lym med OS p={p_lym:.4f}, "
        f"Cox HR={np.exp(b_u[0]):.2f} (p={p_u[0]:.3e}, age-adj HR={np.exp(b_a[0]):.2f} p={p_a[0]:.3e}), "
        f"ABS rho={abs_rho:.3f} (n={len(abs_p_arr)}), LPO r={lpo_acc['pearson_r']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=SCPRISM_ROOT / "benchmarks/paper/results/workstation_rtx5080_scprism_rs_ports",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=SCPRISM_ROOT / "data/real_benchmarks",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/adamyhe/github/scprism-paper/data/bio_validation"),
    )
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    extract_gtex_bio(args.results_dir, args.data_root / "gtex", args.out_dir, n_jobs=args.n_jobs)
    extract_brca_bio(args.results_dir, args.data_root / "brca", args.out_dir, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
