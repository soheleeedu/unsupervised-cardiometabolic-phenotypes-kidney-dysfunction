# Unsupervised Machine Learning on Continuous Clinical Markers Identifies High-Risk Cardiometabolic Phenotypes and Kidney Dysfunction: An NHANES Population Study

![Python](https://shields.io)
![License: MIT](https://shields.io)
![Data: CDC NHANES](https://shields.io)

This repository contains the complete, fully reproducible Python 3 analytical pipeline and curated master analytic dataset for our epidemiological investigation submitted to *PLOS Global Public Health*. The study applies unsupervised finite mixture modeling to continuous multidimensional markers to discover latent cardiometabolic subphenotypes and evaluate their associations with held-out markers of insulin resistance and kidney dysfunction.

## Key Methodological Highlights
- **Nationally Representative Cohort:** N = 2,023 complete fasting non-pregnant US adults aged ≥ 20 years from the NHANES 2017–2018 cycle, representing an estimated 214.9 million non-institutionalized US adults.
- **Eight Continuous Clustering Markers:** Standardized continuous profiles including waist circumference, body mass index (BMI), log-transformed triglycerides, direct HDL cholesterol, systolic and diastolic blood pressure, fasting plasma glucose, and serum uric acid.
- **Unsupervised Machine Learning:** Full-covariance Gaussian Mixture Modeling (GMM) evaluated across K = 2 to 6 components with Bayesian Information Criterion (BIC) penalization, benchmarked against geometric K-means.
- **Strictly Held-Out Downstream Targets:**
  - **Insulin resistance:** HOMA-IR ≥ 2.5 in non-insulin users (n = 1,933).
  - **Composite kidney dysfunction:** Estimated GFR < 60 mL/min/1.73 m² (2021 race-free CKD-EPI equation) or urinary albumin-to-creatinine ratio (uACR) ≥ 30 mg/g (N = 2,023).
- **Survey-Weighted Statistics:** Full complex survey design accounting for Taylor series linearization (`SDMVSTRA`, `SDMVPSU`), fasting weights (`WTSAF2YR`), multivariable mutually adjusted logistic regression models, and medication-adjusted sensitivity analyses.

## Repository Structure
```text
├── nhanes_master_analytic_dataset_N2023.csv  # Complete curated master analytic cohort (N = 2,023, 42 variables)
├── nhanes_master_analytic_dataset_N2023.xlsx # Excel version of the master analytic dataset
├── DATA_DICTIONARY_MASTER.md                # Comprehensive variable definitions and codebook
├── eight_marker_analysis.py                  # End-to-end data curation, GMM clustering, and regression pipeline
├── make_clean_figures.py                     # Publication-grade figures generator (Figures 1 to 4, 300 DPI)
├── requirements.txt                          # Exact Python library dependencies
└── results/
    ├── figures/                              # High-resolution publication figures (Fig 1–4)
    │   ├── methodological_flowchart.png
    │   ├── phenotype_divergence.png
    │   ├── dose_response_gradients.png
    │   └── regression_forest_plot.png
    └── tables/                               # Summary cluster tables and regression outputs (CSV/JSON)
```

## Installation and Environment Setup
Clone the repository and install the verified dependencies:

```bash
git clone https://github.com
cd your-repository-name
pip install -r requirements.txt
```

### Core Dependencies
- Python 3.9+
- `pandas >= 2.0.0`
- `numpy >= 1.24.0`
- `scikit-learn >= 1.4.0`
- `statsmodels >= 0.14.0`
- `scipy >= 1.10.0`
- `matplotlib >= 3.7.0`
- `seaborn >= 0.12.0`

## Quickstart: Reproducing the Complete Analysis
To reproduce all figures, model selection outputs, cluster summaries, and survey-weighted logistic regressions:

```bash
# 1. Run the primary clustering and regression pipeline
python eight_marker_analysis.py

# 2. Generate publication-grade figures (300 DPI)
python make_clean_figures.py
```
The scripts will automatically load the curated master dataset and generate all tabular metrics and figures in the `results/` folder.

## Master Dataset and Data Availability
For transparency and immediate replication, the complete analytic dataset is provided directly in this repository:
- `nhanes_master_analytic_dataset_N2023.csv` (CSV format)
- `nhanes_master_analytic_dataset_N2023.xlsx` (Excel format)

Raw underlying files (`DEMO_J`, `BMX_J`, `BPX_J`, `BIOPRO_J`, `GLU_J`, `INS_J`, `HDL_J`, `TRIGLY_J`, `ALB_CR_J`, `BPQ_J`, `DIQ_J`, `FASTQX_J`, and `RXQ_RX_J`) are publicly available from the [CDC/NCHS NHANES 2017–2018 Repository](https://cdc.gov).

## Authors & Citation
**Md. Sohel Miah** (Corresponding Author)  
Department of Computer Science and Technology, Moulvibazar Govt. Polytechnic Institute, Sylhet, Bangladesh  
Department of Electrical and Electronic Engineering, University of Dhaka, Dhaka, Bangladesh  
Email: soheleee02@gmail.com

### Citation
If you use this codebase or dataset in your research, please cite:
> Miah MS, et al. Unsupervised Machine Learning on Continuous Clinical Markers Identifies High-Risk Cardiometabolic Phenotypes and Kidney Dysfunction: An NHANES Population Study. *PLOS Global Public Health* (Submitted, 2026).

## License
This project is licensed under the MIT License - see the `LICENSE` file for details.
