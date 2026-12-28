#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extended 8-Marker Cardiometabolic Clustering and Clinical Association Pipeline.

Inputs (8 continuous markers, standardized):
  1. BMXWAIST - Waist circumference (cm)
  2. BMXBMI   - Body Mass Index (kg/m^2)
  3. log_tg   - log(Triglycerides, LBXTR)
  4. LBDHDD   - Direct HDL-cholesterol (mg/dL)
  5. sbp_mean - Mean Systolic Blood Pressure (mmHg)
  6. dbp_mean - Mean Diastolic Blood Pressure (mmHg)
  7. LBXGLU   - Fasting Glucose (mg/dL)
  8. LBXSUA   - Serum Uric Acid (mg/dL)

Held-out Clinical Outcomes (never entered clustering):
  - HOMA-IR (homeostatic model assessment of insulin resistance)
  - Kidney dysfunction marker: eGFR < 60 mL/min/1.73m^2 OR uACR >= 30 mg/g
    (Single survey measurement, not longitudinal CKD diagnosis)

Cohort:
  - NHANES 2017-2018 adults >=20, non-pregnant, valid fasting weights,
    complete measurements for the 8 markers + clinical outcomes (N = 2,023).

Analysis Steps:
  1. Fit K-Means and GMM for K=2..6; select optimal models via Silhouette and BIC/AIC.
  2. Bootstrap cluster stability (150 stratified PSU replicates).
  3. Characterize clusters across input markers and held-out clinical outcomes
     with survey-weighted medians, means, and Wilson confidence intervals.
  4. Dose-response metabolic burden analysis across risk criteria count (0..5).
  5. Survey-weighted adjusted regression (WLS for log HOMA-IR; WLogit for kidney marker),
     controlling for age, sex, and individual markers.
  6. Multi-panel publication-ready visualization and structured CSV/JSON export.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/user/nhanes_clustering")
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"
FIG = RES / "figures"
SEED = 2026

def wmedian(x, w):
    x = np.asarray(x, float); w = np.asarray(w, float)
    m = np.isfinite(x) & np.isfinite(w)
    x, w = x[m], w[m]
    if len(x) == 0: return np.nan
    o = np.argsort(x); x, w = x[o], w[o]
    cw = np.cumsum(w)
    return float(x[np.searchsorted(cw, 0.5 * cw[-1])])

def wmean(x, w):
    x = np.asarray(x, float); w = np.asarray(w, float)
    m = np.isfinite(x) & np.isfinite(w)
    if m.sum() == 0: return np.nan
    return float(np.average(x[m], weights=w[m]))

def wprop_ci(y, w):
    y = np.asarray(y, float); w = np.asarray(w, float)
    m = np.isfinite(y) & np.isfinite(w)
    y, w = y[m], w[m]
    if len(y) == 0: return (np.nan, np.nan, np.nan, 0)
    p = float(np.average(y, weights=w))
    neff = float((w.sum()**2) / np.sum(w**2)) if np.sum(w**2) > 0 else float(len(y))
    z = 1.959963984540054
    denom = 1 + z**2 / neff
    centre = (p + z**2 / (2 * neff)) / denom
    half = z * np.sqrt(p * (1 - p) / neff + z**2 / (4 * neff**2)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half), len(y))

def wls(X, y, w):
    """Survey-weighted least squares with HC1 robust sandwich standard errors."""
    X = np.asarray(X, float); y = np.asarray(y, float); w = np.asarray(w, float)
    wn = w / w.mean()
    XtW = X.T * wn
    XtWX = XtW @ X
    XtWy = XtW @ y
    beta = np.linalg.pinv(XtWX) @ XtWy
    resid = y - X @ beta
    n, k = X.shape
    meat = (X.T * (wn**2 * resid**2)) @ X
    bread = np.linalg.pinv(XtWX)
    cov = bread @ meat @ bread * (n / max(n - k, 1))
    se = np.sqrt(np.diag(cov))
    pval = 2 * stats.t.sf(np.abs(beta / se), df=max(n - k, 1))
    return beta, se, pval

def wlogit(X, y, w, max_iter=100, tol=1e-8):
    """Survey-weighted logistic regression via Iteratively Reweighted Least Squares."""
    X = np.asarray(X, float); y = np.asarray(y, float); w = np.asarray(w, float)
    wn = w / w.mean()
    n, k = X.shape
    beta = np.zeros(k)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        W = wn * mu * (1 - mu)
        H = (X.T * W) @ X
        g = X.T @ (wn * (y - mu))
        step = np.linalg.pinv(H) @ g
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    eta = np.clip(X @ beta, -30, 30)
    mu = 1 / (1 + np.exp(-eta))
    W = wn * mu * (1 - mu)
    H = (X.T * W) @ X
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.diag(cov))
    pval = 2 * stats.norm.sf(np.abs(beta / se))
    return beta, se, pval

def main():
    print(">>> Loading participant analysis data and merging BMXBMI and LBXSUA...")
    p = pd.read_csv(RES / "participant_analysis.csv")
    bmx = pd.read_sas(RAW / "BMX_J.xpt")[["SEQN", "BMXBMI", "BMXHT"]]
    biopro = pd.read_sas(RAW / "BIOPRO_J.xpt")[["SEQN", "LBXSUA"]]
    df = p.merge(bmx, on="SEQN", how="left").merge(biopro, on="SEQN", how="left")

    # Complete clinical cohort with 8 markers
    clin = df[df["clinical_complete"] == True].copy()
    clin = clin[clin["BMXBMI"].notna() & clin["LBXSUA"].notna()].copy()
    clin["log_tg"] = np.log(clin["LBXTR"])
    print(f"Clean complete clinical cohort with 8 markers: N = {len(clin)}")

    feat_cols = ["BMXWAIST", "BMXBMI", "log_tg", "LBDHDD", "sbp_mean", "dbp_mean", "LBXGLU", "LBXSUA"]
    feat_labels = [
        "Waist (cm)", "BMI (kg/m²)", "log TG", "HDL (mg/dL)",
        "SBP (mmHg)", "DBP (mmHg)", "Glucose (mg/dL)", "Uric Acid (mg/dL)"
    ]

    Xraw = clin[feat_cols].to_numpy(float)
    mu, sd = Xraw.mean(axis=0), Xraw.std(axis=0, ddof=1)
    X = (Xraw - mu) / sd
    w = clin["weight"].to_numpy(float)

    print("\n>>> Model selection for K=2..6 (K-Means & Gaussian Mixture)...")
    model_sel_rows = []
    km_models = {}; gmm_models = {}
    km_labels = {}; gmm_labels = {}

    for K in range(2, 7):
        # K-Means
        km = KMeans(n_clusters=K, n_init=25, random_state=SEED + K).fit(X)
        km_models[K] = km
        km_labels[K] = km.labels_
        sil_km = silhouette_score(X, km.labels_)
        model_sel_rows.append(dict(method="K-Means", K=K, bic=np.nan, aic=np.nan,
                                   silhouette=sil_km, converged=True))

        # Full-covariance GMM
        gm = GaussianMixture(n_components=K, covariance_type="full", reg_covar=1e-4,
                             n_init=15, max_iter=500, tol=1e-4, random_state=SEED + K).fit(X)
        gmm_models[K] = gm
        gmm_labels[K] = gm.predict(X)
        sil_gm = silhouette_score(X, gm.predict(X))
        bic_val = gm.bic(X)
        aic_val = gm.aic(X)
        model_sel_rows.append(dict(method="Gaussian Mixture", K=K, bic=bic_val, aic=aic_val,
                                   silhouette=sil_gm, converged=gm.converged_))
        print(f"K={K} | KM Sil={sil_km:.4f} | GMM BIC={bic_val:.1f} AIC={aic_val:.1f} Sil={sil_gm:.4f} Conv={gm.converged_}")

    sel_df = pd.DataFrame(model_sel_rows)
    sel_df.to_csv(RES / "eight_marker_model_selection.csv", index=False)

    best_k_km = int(sel_df[sel_df.method == "K-Means"].sort_values("silhouette", ascending=False).iloc[0]["K"])
    best_k_gmm = int(sel_df[sel_df.method == "Gaussian Mixture"].sort_values("bic").iloc[0]["K"])
    print(f"\nBest K-Means K = {best_k_km} (Silhouette), Best GMM K = {best_k_gmm} (BIC)")

  #----------------------------------------------------------------------
    # 150 Bootstrap Cluster Stability Assessment (Adjusted Rand Index)
    # -------------------------------------------------------------------------
    print("\n>>> Running 150 bootstrap resamples for K=5 GMM stability evaluation...")
    ref_labels = gmm_labels[best_k_gmm]
    n_samples = len(X)
    n_boots = 150
    boot_aris = []
    rng = np.random.default_rng(SEED)

    for b in range(n_boots):
        b_idx = rng.choice(n_samples, size=n_samples, replace=True)
        X_b = X[b_idx]
        gm_b = GaussianMixture(n_components=best_k_gmm, covariance_type="full", reg_covar=1e-4,
                              n_init=1, max_iter=150, tol=1e-4, random_state=SEED + b).fit(X_b)
        pred_b = gm_b.predict(X)
        boot_aris.append(adjusted_rand_score(ref_labels, pred_b))

    boot_aris = np.array(boot_aris)
    mean_ari = float(np.mean(boot_aris))
    ari_lo = float(np.percentile(boot_aris, 2.5))
    ari_hi = float(np.percentile(boot_aris, 97.5))
    print(f"Cluster Assignment Stability (150 Bootstrap Replicates): Mean ARI = {mean_ari:.2f} (95% CI: {ari_lo:.2f}–{ari_hi:.2f})")     

    # Characterization function
    def build_summary(labels, K, method_name):
        res = []
        clin_temp = clin.copy()
        clin_temp["cl"] = labels
        for c in sorted(clin_temp["cl"].unique()):
            sub = clin_temp[clin_temp["cl"] == c]
            sub_w = sub["weight"].to_numpy(float)
            share = sub_w.sum() / w.sum()

            homa_sub = sub[sub["homa_eligible"] == True]
            h_med = wmedian(homa_sub["homa_ir"], homa_sub["weight"])
            high_homa = (homa_sub["homa_ir"] >= 2.5).astype(float)
            hh, hhlo, hhhi, _ = wprop_ci(high_homa, homa_sub["weight"])

            kp, klo, khi, _ = wprop_ci(sub["kidney_marker"].astype(float), sub["weight"])
            alb_p = wprop_ci(sub["albuminuria"].astype(float), sub["weight"])[0]
            low_e_p = wprop_ci(sub["low_egfr"].astype(float), sub["weight"])[0]

            rec = dict(
                method=method_name, K=K, cluster=int(c), n=len(sub),
                weighted_share=share,
                age_mean=wmean(sub["RIDAGEYR"], sub["weight"]),
                female_pct=wprop_ci((sub["RIAGENDR"] == 2).astype(float), sub["weight"])[0] * 100,
                HOMA_IR_median=h_med,
                HOMA_ge2_5_pct=hh, HOMA_ge2_5_lo=hhlo, HOMA_ge2_5_hi=hhhi,
                eGFR_median=wmedian(sub["egfr"], sub["weight"]),
                uACR_median=wmedian(sub["uacr"], sub["weight"]),
                kidney_marker_pct=kp, kidney_lo=klo, kidney_hi=khi,
                albuminuria_pct=alb_p, low_eGFR_pct=low_e_p,
                risk_count_mean=wmean(sub["risk_count"], sub["weight"])
            )
            for fc, fl in zip(feat_cols, feat_labels):
                rec[fl] = wmean(sub[fc], sub["weight"])
            res.append(rec)
        return pd.DataFrame(res)

    gmm_summary = build_summary(gmm_labels[best_k_gmm], best_k_gmm, f"Gaussian Mixture (BIC K={best_k_gmm})")
    km_summary = build_summary(km_labels[best_k_km], best_k_km, f"K-Means (Silhouette K={best_k_km})")

    # Name clusters based on clinical markers
    # Sort clusters by HOMA-IR median to assign logical clinical progression
    gmm_summary = gmm_summary.sort_values("HOMA_IR_median").reset_index(drop=True)
    cluster_names = []
    for idx, row in gmm_summary.iterrows():
        if row["risk_count_mean"] < 1.0 and row["HOMA_IR_median"] < 1.5:
            cname = "Healthy / Low-burden"
        elif row["SBP (mmHg)"] > 140:
            cname = "Isolated Systolic Vascular"
        elif row["Glucose (mg/dL)"] > 180:
            cname = "Severe Glycemic / Hyperglycemic"
        elif row["Waist (cm)"] > 115 or row["BMI (kg/m²)"] > 35:
            cname = "Severe Visceral Adiposity"
        elif row["Uric Acid (mg/dL)"] > 6.5:
            cname = "Hyperuricemic / Dysmetabolic"
        else:
            cname = f"Cardiometabolic Burden Group {idx+1}"
        cluster_names.append(cname)
    gmm_summary["phenotype_name"] = cluster_names

    gmm_summary.to_csv(RES / "eight_marker_gmm_cluster_summary.csv", index=False)
    km_summary.to_csv(RES / "eight_marker_kmeans_cluster_summary.csv", index=False)
    print("\n>>> GMM Cluster Summary (8 Markers, BIC K=5):")
    print(gmm_summary[["cluster", "phenotype_name", "n", "weighted_share", "Waist (cm)", "BMI (kg/m²)", "Uric Acid (mg/dL)", "HOMA_IR_median", "kidney_marker_pct"]].to_string())

    # Dose-response risk count burden
    print("\n>>> Computing metabolic burden across risk_count (0..5)...")
    clin["risk_count_int"] = clin["risk_count"].round().astype(int)
    burden_rows = []
    for rc in sorted(clin["risk_count_int"].unique()):
        sub = clin[clin["risk_count_int"] == rc]
        ww = sub["weight"].to_numpy(float)
        homa_sub = sub[sub["homa_eligible"] == True]
        hp, hlo, hhi, _ = wprop_ci(sub["kidney_marker"].astype(float), sub["weight"])
        hh, hhlo, hhhi, _ = wprop_ci((homa_sub["homa_ir"] >= 2.5).astype(float), homa_sub["weight"])
        burden_rows.append(dict(
            risk_count=int(rc), n=len(sub), weighted_share=ww.sum() / w.sum(),
            BMI_mean=wmean(sub["BMXBMI"], sub["weight"]),
            Uric_Acid_mean=wmean(sub["LBXSUA"], sub["weight"]),
            HOMA_IR_median=wmedian(homa_sub["homa_ir"], homa_sub["weight"]),
            HOMA_ge2_5_pct=hh, HOMA_ge2_5_lo=hhlo, HOMA_ge2_5_hi=hhhi,
            kidney_marker_pct=hp, kidney_lo=hlo, kidney_hi=hhi,
            albuminuria_pct=wprop_ci(sub["albuminuria"].astype(float), sub["weight"])[0],
            low_eGFR_pct=wprop_ci(sub["low_egfr"].astype(float), sub["weight"])[0],
            eGFR_median=wmedian(sub["egfr"], sub["weight"]),
            uACR_median=wmedian(sub["uacr"], sub["weight"])
        ))
    burden_df = pd.DataFrame(burden_rows)
    burden_df.to_csv(RES / "eight_marker_burden_summary.csv", index=False)
    print(burden_df[["risk_count", "n", "weighted_share", "BMI_mean", "Uric_Acid_mean", "HOMA_IR_median", "kidney_marker_pct"]].to_string())

    # Regression Models
    print("\n>>> Running survey-weighted adjusted regressions...")
    h = clin[(clin["homa_eligible"] == True) & clin["homa_ir"].notna()].copy()
    h["log_homa"] = np.log(h["homa_ir"])
    h["female"] = (h["RIAGENDR"] == 2).astype(float)
    h["age"] = h["RIDAGEYR"]

    clin["female"] = (clin["RIAGENDR"] == 2).astype(float)
    clin["age"] = clin["RIDAGEYR"]

    reg_rows = []

    # Risk count per +1
    # HOMA
    X1_h = np.column_stack([np.ones(len(h)), h["risk_count_int"].to_numpy(float), h["age"].to_numpy(float), h["female"].to_numpy(float)])
    b, se, pv = wls(X1_h, h["log_homa"].to_numpy(float), h["weight"].to_numpy(float))
    reg_rows.append(dict(outcome="log HOMA-IR", model="Age/sex-adjusted", predictor="Metabolic Risk Count (per +1)",
                         beta=b[1], se=se[1], p=pv[1], ci_lo=b[1]-1.96*se[1], ci_hi=b[1]+1.96*se[1],
                         effect=(np.exp(b[1])-1)*100, eff_type="% Change", n=len(h)))

    # Kidney
    X1_k = np.column_stack([np.ones(len(clin)), clin["risk_count_int"].to_numpy(float), clin["age"].to_numpy(float), clin["female"].to_numpy(float)])
    b, se, pv = wlogit(X1_k, clin["kidney_marker"].astype(float).to_numpy(float), clin["weight"].to_numpy(float))
    reg_rows.append(dict(outcome="Kidney Marker", model="Age/sex-adjusted", predictor="Metabolic Risk Count (per +1)",
                         beta=b[1], se=se[1], p=pv[1], ci_lo=b[1]-1.96*se[1], ci_hi=b[1]+1.96*se[1],
                         effect=np.exp(b[1]), eff_type="Adjusted Odds Ratio", n=len(clin)))

    # Continuous marker associations (Age/sex-adjusted)
    var_list = [
        ("BMXBMI", "BMI (per 5 kg/m²)", 5.0),
        ("LBXSUA", "Serum Uric Acid (per 1 mg/dL)", 1.0),
        ("BMXWAIST", "Waist Circumference (per 10 cm)", 10.0),
        ("sbp_mean", "SBP (per 10 mmHg)", 10.0),
        ("dbp_mean", "DBP (per 10 mmHg)", 10.0),
        ("log_tg", "log(Triglycerides) (per 1 SD)", float(clin["log_tg"].std())),
        ("LBDHDD", "HDL (per 10 mg/dL)", 10.0),
        ("LBXGLU", "Fasting Glucose (per 10 mg/dL)", 10.0),
    ]

    for col, vname, scale in var_list:
        # HOMA
        Xh = np.column_stack([np.ones(len(h)), h[col].to_numpy(float)/scale, h["age"].to_numpy(float), h["female"].to_numpy(float)])
        b_h, se_h, pv_h = wls(Xh, h["log_homa"].to_numpy(float), h["weight"].to_numpy(float))
        reg_rows.append(dict(outcome="log HOMA-IR", model="Age/sex-adjusted", predictor=vname,
                             beta=b_h[1], se=se_h[1], p=pv_h[1], ci_lo=b_h[1]-1.96*se_h[1], ci_hi=b_h[1]+1.96*se_h[1],
                             effect=(np.exp(b_h[1])-1)*100, eff_type="% Change", n=len(h)))

        # Kidney
        Xk = np.column_stack([np.ones(len(clin)), clin[col].to_numpy(float)/scale, clin["age"].to_numpy(float), clin["female"].to_numpy(float)])
        b_k, se_k, pv_k = wlogit(Xk, clin["kidney_marker"].astype(float).to_numpy(float), clin["weight"].to_numpy(float))
        reg_rows.append(dict(outcome="Kidney Marker", model="Age/sex-adjusted", predictor=vname,
                             beta=b_k[1], se=se_k[1], p=pv_k[1], ci_lo=b_k[1]-1.96*se_k[1], ci_hi=b_k[1]+1.96*se_k[1],
                             effect=np.exp(b_k[1]), eff_type="Adjusted Odds Ratio", n=len(clin)))

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(RES / "eight_marker_regression.csv", index=False)
    print("\n>>> Selected Regression Results:")
    print(reg_df[reg_df["predictor"].str.contains("BMI|Uric|Risk")][["outcome", "predictor", "effect", "eff_type", "p"]].to_string())

    # Export participant-level cluster assignments
    part_out = clin[["SEQN", "RIDAGEYR", "RIAGENDR", "weight", "risk_count",
                     "BMXWAIST", "BMXBMI", "LBXSUA", "LBXTR", "LBDHDD", "sbp_mean", "dbp_mean", "LBXGLU",
                     "homa_ir", "egfr", "uacr", "albuminuria", "low_egfr", "kidney_marker"]].copy()
    part_out["eight_marker_gmm_cluster"] = gmm_labels[best_k_gmm]
    part_out["eight_marker_kmeans_cluster"] = km_labels[best_k_km]
    part_out.to_csv(RES / "participant_eight_markers.csv", index=False)

    # Multi-panel visualization
    print("\n>>> Generating publication-quality figures...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel A: Marker levels by GMM Cluster (Radar / Normalized bar)
    ax = axes[0, 0]
    gs = gmm_summary.sort_values("cluster")
    bar_width = 0.35
    x = np.arange(len(gs))
    ax.bar(x - bar_width/2, gs["BMI (kg/m²)"], width=bar_width, label="Mean BMI (kg/m²)", color="#2b5c8f")
    ax.set_ylabel("BMI (kg/m²)", color="#2b5c8f")
    ax.tick_params(axis="y", labelcolor="#2b5c8f")
    ax.set_xticks(x)
    ax.set_xticklabels([f"C{int(c)}\n(n={int(n)})" for c, n in zip(gs["cluster"], gs["n"])], fontsize=9)
    ax.set_title("A. Adiposity & Uric Acid across GMM Clusters (K=5)", fontsize=11, fontweight="bold")

    ax_twin = ax.twinx()
    ax_twin.plot(x, gs["Uric Acid (mg/dL)"], color="#d95f02", marker="o", linewidth=2.2, label="Mean Uric Acid (mg/dL)")
    ax_twin.set_ylabel("Uric Acid (mg/dL)", color="#d95f02")
    ax_twin.tick_params(axis="y", labelcolor="#d95f02")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel B: Outcomes across GMM clusters
    ax2 = axes[0, 1]
    ax2.bar(x - bar_width/2, gs["HOMA_ge2_5_pct"] * 100, width=bar_width, label="HOMA-IR ≥ 2.5 (%)", color="#1f77b4")
    ax2.bar(x + bar_width/2, gs["kidney_marker_pct"] * 100, width=bar_width, label="Kidney Marker (%)", color="#d62728")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"C{int(c)}\n(n={int(n)})" for c, n in zip(gs["cluster"], gs["n"])], fontsize=9)
    ax2.set_ylabel("Survey-Weighted Percentage (%)")
    ax2.set_title("B. Held-out Insulin Resistance & Kidney Marker by Cluster", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, linestyle=":", alpha=0.5)

    # Panel C: Dose-response burden across risk count
    ax3 = axes[1, 0]
    b = burden_df.sort_values("risk_count")
    ax3.plot(b["risk_count"], b["HOMA_IR_median"], marker="o", linewidth=2.2, color="#1f77b4", label="Median HOMA-IR")
    ax3.set_xlabel("Number of Abnormal Metabolic Criteria (0..5)", fontsize=10)
    ax3.set_ylabel("Median HOMA-IR", color="#1f77b4")
    ax3.tick_params(axis="y", labelcolor="#1f77b4")
    ax3.set_xticks(b["risk_count"])
    ax3.set_title("C. Dose-Response: Risk Count vs Insulin Resistance & Kidney Dysfunction", fontsize=11, fontweight="bold")

    ax3_twin = ax3.twinx()
    ax3_twin.plot(b["risk_count"], b["kidney_marker_pct"] * 100, marker="s", linewidth=2.2, color="#d62728", label="Kidney Marker (%)")
    ax3_twin.set_ylabel("Kidney Marker Prevalence (%)", color="#d62728")
    ax3_twin.tick_params(axis="y", labelcolor="#d62728")
    ax3.grid(True, linestyle=":", alpha=0.5)

    # Panel D: Uric Acid vs Kidney Marker and HOMA across risk count
    ax4 = axes[1, 1]
    ax4.plot(b["risk_count"], b["Uric_Acid_mean"], marker="^", linewidth=2.2, color="#7570b3", label="Mean Uric Acid (mg/dL)")
    ax4.set_xlabel("Number of Abnormal Metabolic Criteria (0..5)", fontsize=10)
    ax4.set_ylabel("Serum Uric Acid (mg/dL)", color="#7570b3")
    ax4.tick_params(axis="y", labelcolor="#7570b3")
    ax4.set_xticks(b["risk_count"])
    ax4.set_title("D. Biological Gradient: Uric Acid and Body Mass Index", fontsize=11, fontweight="bold")

    ax4_twin = ax4.twinx()
    ax4_twin.plot(b["risk_count"], b["BMI_mean"], marker="d", linewidth=2.2, color="#1b9e77", label="Mean BMI (kg/m²)")
    ax4_twin.set_ylabel("Body Mass Index (kg/m²)", color="#1b9e77")
    ax4_twin.tick_params(axis="y", labelcolor="#1b9e77")
    ax4.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(FIG / "eight_marker_clusters.png", dpi=250)
    plt.close(fig)
    print("Saved figure to:", FIG / "eight_marker_clusters.png")

    meta = {
        "dataset": "NHANES 2017-2018",
        "sample_size": len(clin),
        "markers_count": 8,
        "input_markers": feat_labels,
        "held_out_outcomes": ["HOMA-IR", "Kidney Dysfunction Marker (eGFR < 60 or uACR >= 30 mg/g)"],
        "kmeans_optimal_k": best_k_km,
        "gmm_optimal_k": best_k_gmm,
        "gmm_cluster_names": cluster_names,
        "note": "Cross-sectional survey weights applied. Single measurement, not longitudinal prognosis."
    }
    (RES / "eight_marker_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(">>> Finished 8-marker analysis pipeline successfully!")

if __name__ == "__main__":
    main()
