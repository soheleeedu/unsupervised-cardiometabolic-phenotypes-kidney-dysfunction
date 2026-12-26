# NHANES Master Analytic Dataset (N = 2,023)
## Title: Unsupervised Clustering of Continuous Cardiometabolic Markers and Kidney Dysfunction
**Target Population**: Non-institutionalized US civilian adults aged ≥20 years (Weighted N ≈ 214.9 Million)  
**Primary Source**: CDC/NCHS NHANES 2017–2018 Public-Release Files  
**Files Generated**: 
- `nhanes_master_analytic_dataset_N2023.csv` (CSV format)
- `nhanes_master_analytic_dataset_N2023.xlsx` (Excel format)

---

### Variable Dictionary

| Variable Name | Description | Source NHANES File | Notes / Measurement Units |
| :--- | :--- | :--- | :--- |
| **SEQN** | Respondent sequence number | DEMO_J | Unique participant identifier |
| **RIDAGEYR** | Age at screening | DEMO_J | Years (range: 20–80) |
| **RIAGENDR** | Gender code | DEMO_J | 1 = Male, 2 = Female |
| **gender_label** | Gender string | Derived | 'Male' or 'Female' |
| **weight** | Fasting subsample survey weight | GLU_J / TRIGLY_J | WTSAF2YR (sum ≈ 214.9 Million) |
| **SDMVSTRA** | Masked variance pseudo-stratum | DEMO_J | Complex survey Taylor linearization |
| **SDMVPSU** | Masked variance pseudo-PSU | DEMO_J | Complex survey primary sampling unit |
| **RIDRETH1** | Race / Hispanic origin | DEMO_J | 1=Mex, 2=Other Hisp, 3=White, 4=Black, 5=Other |
| **BMXWAIST** | Waist circumference | BMX_J | Continuous (cm) |
| **BMXBMI** | Body mass index | BMX_J | Continuous (kg/m²) |
| **LBXSUA** | Serum uric acid | BIOPRO_J | Continuous (mg/dL) |
| **LBXTR** | Serum triglycerides | TRIGLY_J | Continuous (mg/dL) |
| **LBDHDD** | Direct HDL cholesterol | HDL_J | Continuous (mg/dL) |
| **sbp_mean** | Mean systolic blood pressure | BPX_J | Average of up to 3 MEC readings (mmHg) |
| **dbp_mean** | Mean diastolic blood pressure | BPX_J | Average of up to 3 MEC readings (mmHg) |
| **LBXGLU** | Fasting plasma glucose | GLU_J | Continuous (mg/dL) |
| **LBXIN** | Fasting serum insulin | INS_J | Continuous (μU/mL) |
| **LBXSCR** | Serum creatinine | BIOPRO_J | Continuous (mg/dL) |
| **URXUMA** | Urine albumin | ALB_CR_J | Continuous (mg/L) |
| **URXUCR** | Urine creatinine | ALB_CR_J | Continuous (mg/dL) |
| **homa_ir** | Homeostasis Model Assessment | Derived | (Glucose × Insulin) / 405 (n = 1,933) |
| **egfr** | Estimated GFR (2021 CKD-EPI) | Derived | mL/min/1.73 m² (race-free creatinine) |
| **uacr** | Urine Albumin-to-Creatinine Ratio | Derived | mg/g |
| **albuminuria** | Micro/macroalbuminuria indicator | Derived | True if uACR ≥ 30 mg/g |
| **low_egfr** | Impaired filtration indicator | Derived | True if eGFR < 60 mL/min/1.73 m² |
| **kidney_marker** | Composite kidney dysfunction | Derived | True if eGFR < 60 or uACR ≥ 30 mg/g |
| **risk_count** | Harmonized MetS criteria count | Derived | Sum of 5 standard binary criteria (0 to 5) |
| **eight_marker_gmm_cluster** | Primary GMM cluster ID | Model Output | 0, 1, 2, 3, 4 |
| **cluster_label** | Phenotype clinical label | Model Output | C0 (Hyperuricemic), C1 (Healthy), C2 (Adiposity), C3 (Dysglycemic), C4 (Vascular) |
| **eight_marker_kmeans_cluster** | K-means baseline cluster ID | Model Output | Benchmark K-means component |
| **diabetes_diagnosed** | Self-reported doctor diabetes | DIQ_J | DIQ010 == 1 |
| **taking_bp_medication** | Taking antihypertensive drugs | BPQ_J | BPQ050A == 1 |
| **taking_lipid_medication** | Taking cholesterol-lowering drugs | BPQ_J | BPQ100D == 1 |

---

### Integrity Verification
- **Total Analytic Rows**: 2,023 rows with 100% complete data on all 8 continuous input markers and held-out targets.
- **Reproducibility**: Matches all figures, tables, and multivariable models reported in the publication manuscript.
