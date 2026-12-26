#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate publication-quality, non-overlapping figures:
  - Figure 1: Methodological and Cohort Selection Flowchart (high DPI, generous padding, zero overlap)
  - Figure 2: Multimarker Phenotyping across 5 GMM Clusters (Profile Radar/Heatmap & Divergence Bar)
  - Figure 3: Dose-Response Biological Gradients (HOMA-IR, Kidney Marker, Uric Acid, BMI across 0-5 criteria)
  - Figure 4: Multivariable Adjusted Forest Plot (Odds Ratios and % Effects for HOMA & Kidney)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

RES = Path("/home/user/nhanes_clustering/results")
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10.5
plt.rcParams["xtick.labelsize"] = 9.5
plt.rcParams["ytick.labelsize"] = 9.5

# ==============================================================================
# FIGURE 1: Methodological Flowchart (Generous vertical spacing, zero text overlap)
# ==============================================================================
def make_figure1():
    fig, ax = plt.subplots(figsize=(11, 10), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def draw_rounded_box(x, y, w, h, header, subtext, bg="#f8fafd", border="#2b5c8f", header_col="#1a365d"):
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=1.2",
                                     linewidth=1.8, edgecolor=border, facecolor=bg)
        ax.add_patch(box)
        # Header
        ax.text(x + w/2, y + h - 2.8, header, ha="center", va="center",
                fontsize=11.5, fontweight="bold", color=header_col)
        # Subtext
        ax.text(x + w/2, y + (h - 2.8)/2, subtext, ha="center", va="center",
                fontsize=9.5, color="#222222", multialignment="center", linespacing=1.4)

    def draw_arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#2b5c8f", lw=2.2, mutation_scale=18))
        if label:
            ax.text((x1 + x2)/2 + 2.5, (y1 + y2)/2, label,
                    fontsize=8.5, color="#c02626", fontweight="bold", va="center")

    # Step 1: General Target Population
    draw_rounded_box(10, 86, 80, 10,
                     "1. Target General Population (NHANES 2017–2018)",
                     "Nationally representative civilian non-institutionalized US population\nTotal sampled individuals in continuous survey release (N = 9,254)")

    draw_arrow(50, 86, 50, 75, "MEC Examined Adults (Age ≥ 20)")

    # Step 2: Examined Adult Cohort
    draw_rounded_box(10, 64, 80, 11,
                     "2. Examined Adult Cohort & Eligibility Exclusions",
                     "Adult participants examined at Mobile Examination Center (n = 5,265)\nExclusions: Confirmed / indeterminable pregnancy status (n = 91)\nNon-fasting (< 8h or ≥ 24h) or zero fasting survey weights (n = 2,905)")

    draw_arrow(50, 64, 50, 52, "Fasting Subsample Complete Profile")

    # Step 3: Clean Complete Multimarker Analytic Cohort
    draw_rounded_box(10, 41, 80, 11,
                     "3. Final Analytic Multimarker Cohort (N = 2,023)",
                     "Complete laboratory & physical measurements for all 8 continuous markers\nand held-out clinical outcomes (Weighted representation: ~116 million US adults)")

    draw_arrow(28, 41, 28, 28)
    draw_arrow(72, 41, 72, 28)

    # Step 4 Left: 8 Continuous Input Markers
    draw_rounded_box(4, 4, 44, 24,
                     "Clustering Input Matrix (8 Markers)",
                     "Standardized (Z-score) continuous clinical inputs:\n• Waist Circumference (BMXWAIST, cm)\n• Body Mass Index (BMXBMI, kg/m²)\n• log-Triglycerides (LBXTR, mg/dL)\n• Direct HDL-Cholesterol (LBDHDD, mg/dL)\n• Mean Systolic Blood Pressure (mmHg)\n• Mean Diastolic Blood Pressure (mmHg)\n• Fasting Plasma Glucose (LBXGLU, mg/dL)\n• Serum Uric Acid (LBXSUA, mg/dL)",
                     bg="#edf4fb", border="#1f77b4", header_col="#0f4c81")

    # Step 4 Right: Strictly Held-out Outcomes
    draw_rounded_box(52, 4, 44, 24,
                     "Held-Out Downstream Targets",
                     "Excluded from clustering algorithm:\n• Insulin Resistance Target:\n  HOMA-IR (Fasting Glucose × Insulin / 405)\n• Renal Function Target (eGFR):\n  2021 Race-Free CKD-EPI Creatinine Equation\n• Microvascular Damage Target:\n  Urinary Albumin-to-Creatinine (uACR ≥ 30 mg/g)\n• Composite Kidney Dysfunction Marker:\n  eGFR < 60 mL/min/1.73m² or uACR ≥ 30 mg/g",
                     bg="#fcf1f1", border="#d62728", header_col="#8a1c1c")

    fig.tight_layout()
    p_out = FIG / "methodological_flowchart.png"
    fig.savefig(p_out, dpi=300)
    plt.close(fig)
    print("Saved Figure 1:", p_out)

# ==============================================================================
# FIGURE 2: Distinct Cardiometabolic Phenotypes across 5 GMM Clusters
# Panel A: Normalized Z-scores across 8 markers (clean profile lines)
# Panel B: Divergence in Held-out HOMA-IR & Kidney Marker Prevalence
# ==============================================================================
def make_figure2():
    df_part = pd.read_csv(RES / "participant_eight_markers.csv")
    gmm_sum = pd.read_csv(RES / "eight_marker_gmm_cluster_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    # Panel A: Z-score profile by cluster
    feat_cols = ["BMXWAIST", "BMXBMI", "LBXTR", "LBDHDD", "sbp_mean", "dbp_mean", "LBXGLU", "LBXSUA"]
    feat_labels = ["Waist", "BMI", "log TG", "HDL", "SBP", "DBP", "Glucose", "Uric Acid"]
    
    # Calculate weighted means and standard deviations of the entire cohort for z-score normalization
    mu = df_part[feat_cols].mean()
    sd = df_part[feat_cols].std()

    # Sort clusters in clinical order: C1 (Healthy), C4 (Vascular), C2 (Adiposity), C0 (Hyperuricemic), C3 (Severe Glycemic)
    ordered_c = [1, 4, 2, 0, 3]
    cluster_names = {
        1: "C1: Healthy / Low-Burden (38.3%)",
        4: "C4: Isolated Systolic Vascular (15.5%)",
        2: "C2: Severe Visceral Adiposity (27.9%)",
        0: "C0: Hyperuricemic / Dysmetabolic (12.9%)",
        3: "C3: Severe Glycemic / Mixed (5.5%)"
    }
    colors = {1: "#2ca02c", 4: "#ff7f0e", 2: "#1f77b4", 0: "#9467bd", 3: "#d62728"}

    ax = axes[0]
    x = np.arange(len(feat_labels))
    for c in ordered_c:
        sub = df_part[df_part["eight_marker_gmm_cluster"] == c]
        sub_z = (sub[feat_cols].mean() - mu) / sd
        ax.plot(x, sub_z, marker="o", linewidth=2.2, label=cluster_names[c], color=colors[c])

    ax.axhline(0, color="gray", linestyle="--", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(feat_labels, rotation=30, ha="right")
    ax.set_ylabel("Standardized Z-Score (Deviation from Mean)")
    ax.set_title("A. Continuous Marker Profiles across Discovered Clusters", fontweight="bold", pad=12)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel B: Held-out Outcomes (Grouped bar chart)
    ax2 = axes[1]
    g_sorted = gmm_sum.set_index("cluster").loc[ordered_c].reset_index()
    x_pos = np.arange(len(ordered_c))
    width = 0.35

    bars1 = ax2.bar(x_pos - width/2, g_sorted["HOMA_ge2_5_pct"] * 100, width=width,
                    label="HOMA-IR ≥ 2.5 (%) [Insulin Resistance]", color="#2b5c8f", edgecolor="#1a365d")
    bars2 = ax2.bar(x_pos + width/2, g_sorted["kidney_marker_pct"] * 100, width=width,
                    label="Kidney Dysfunction Marker (%) [eGFR<60 or uACR≥30]", color="#d62728", edgecolor="#8a1c1c")

    # Add data labels
    for bar in bars1:
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"C{c}\n(n={n})" for c, n in zip(g_sorted["cluster"], g_sorted["n"])])
    ax2.set_ylabel("Survey-Weighted Prevalence (%)")
    ax2.set_title("B. Held-Out Pathophysiological Burden by Cluster", fontweight="bold", pad=12)
    ax2.set_ylim(0, 110)
    ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax2.grid(True, linestyle=":", alpha=0.6, axis="y")

    fig.tight_layout()
    p_out = FIG / "phenotype_divergence.png"
    fig.savefig(p_out, dpi=300)
    plt.close(fig)
    print("Saved Figure 2:", p_out)

# ==============================================================================
# FIGURE 3: Biological Dose-Response Gradients (0 to 5 Criteria)
# Two distinct non-twin subplots to avoid overlapping twin-axis labels
# ==============================================================================
def make_figure3():
    b_df = pd.read_csv(RES / "eight_marker_burden_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    x = b_df["risk_count"]

    # Panel A: Insulin Resistance vs Kidney Marker
    ax1 = axes[0]
    l1 = ax1.plot(x, b_df["HOMA_IR_median"], marker="o", markersize=7, linewidth=2.4, color="#1f77b4", label="Median HOMA-IR")
    ax1.set_xlabel("Cumulative Abnormal Metabolic Criteria Count (0 to 5)")
    ax1.set_ylabel("Median HOMA-IR (Insulin Resistance)", color="#1f77b4", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_xticks(x)
    ax1.set_title("A. Cumulative Risk Score vs. Insulin Resistance & Kidney Marker", fontweight="bold", pad=12)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax1_twin = ax1.twinx()
    l2 = ax1_twin.plot(x, b_df["kidney_marker_pct"] * 100, marker="s", markersize=7, linewidth=2.4, color="#d62728", label="Kidney Marker (%)")
    ax1_twin.set_ylabel("Kidney Dysfunction Prevalence (%)", color="#d62728", fontweight="bold")
    ax1_twin.tick_params(axis="y", labelcolor="#d62728")
    ax1_twin.set_ylim(0, 35)

    # Combined Legend with clean spacing
    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=9, framealpha=0.9)

    # Panel B: Biological Gradient of Adiposity and Uric Acid
    ax2 = axes[1]
    l3 = ax2.plot(x, b_df["BMI_mean"], marker="^", markersize=7, linewidth=2.4, color="#2ca02c", label="Mean BMI (kg/m²)")
    ax2.set_xlabel("Cumulative Abnormal Metabolic Criteria Count (0 to 5)")
    ax2.set_ylabel("Mean Body Mass Index (kg/m²)", color="#2ca02c", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax2.set_xticks(x)
    ax2.set_title("B. Biological Escalation of BMI and Serum Uric Acid", fontweight="bold", pad=12)
    ax2.grid(True, linestyle=":", alpha=0.6)

    ax2_twin = ax2.twinx()
    l4 = ax2_twin.plot(x, b_df["Uric_Acid_mean"], marker="D", markersize=7, linewidth=2.4, color="#9467bd", label="Mean Uric Acid (mg/dL)")
    ax2_twin.set_ylabel("Serum Uric Acid (mg/dL)", color="#9467bd", fontweight="bold")
    ax2_twin.tick_params(axis="y", labelcolor="#9467bd")
    ax2_twin.set_ylim(4.5, 6.5)

    lines2 = l3 + l4
    labels2 = [line.get_label() for line in lines2]
    ax2.legend(lines2, labels2, loc="upper left", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    p_out = FIG / "dose_response_gradients.png"
    fig.savefig(p_out, dpi=300)
    plt.close(fig)
    print("Saved Figure 3:", p_out)

# ==============================================================================
# FIGURE 4: Multivariable-Adjusted Forest Plot (Odds Ratios and Effects)
# ==============================================================================
def make_figure4():
    r_df = pd.read_csv(RES / "eight_marker_regression.csv")

    # Filter out individual markers for kidney dysfunction
    kidney_df = r_df[r_df["outcome"] == "Kidney Marker"].copy()
    
    # Calculate Odds Ratios and 95% CIs
    kidney_df["or"] = kidney_df["effect"]
    kidney_df["or_lo"] = np.exp(kidney_df["ci_lo"])
    kidney_df["or_hi"] = np.exp(kidney_df["ci_hi"])

    # Exclude Risk Count for clear marker comparison, or place it at the top
    order = [
        "Metabolic Risk Count (per +1)",
        "Serum Uric Acid (per 1 mg/dL)",
        "Systolic BP (per 10 mmHg)",
        "log(Triglycerides) (per 1 SD)",
        "BMI (per 5 kg/m²)",
        "Waist Circumference (per 10 cm)",
        "Fasting Glucose (per 10 mg/dL)",
        "HDL (per 10 mg/dL)"
    ]
    kidney_df = kidney_df.set_index("predictor").reindex(order).dropna().reset_index()

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    y_pos = np.arange(len(kidney_df))[::-1]

    # Plot vertical reference line at OR = 1.0
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2, alpha=0.7)

    for y, (_, row) in zip(y_pos, kidney_df.iterrows()):
        col = "#1f77b4" if row["or"] >= 1.0 else "#2ca02c"
        ax.errorbar(row["or"], y, xerr=[[row["or"] - row["or_lo"]], [row["or_hi"] - row["or"]]],
                    fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=7)
        # Value label
        ax.text(row["or_hi"] + 0.03, y, f"AOR = {row['or']:.2f} ({row['or_lo']:.2f}–{row['or_hi']:.2f})",
                va="center", fontsize=8.5, color="#222222")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(kidney_df["predictor"], fontsize=10)
    ax.set_xlabel("Adjusted Odds Ratio (AOR) for Composite Kidney Dysfunction Marker (95% CI)")
    ax.set_title("Adjusted Odds of Subclinical Kidney Dysfunction across Cardiometabolic Predictors\n(Survey-Weighted Multivariable Logistic Regression, Age- & Sex-Adjusted)",
                 fontweight="bold", pad=14, fontsize=11.5)
    ax.set_xlim(0.6, 1.8)
    ax.grid(True, linestyle=":", alpha=0.5, axis="x")

    fig.tight_layout()
    p_out = FIG / "regression_forest_plot.png"
    fig.savefig(p_out, dpi=300)
    plt.close(fig)
    print("Saved Figure 4:", p_out)

if __name__ == "__main__":
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()
    print("All four figures generated successfully with pristine spacing.")
