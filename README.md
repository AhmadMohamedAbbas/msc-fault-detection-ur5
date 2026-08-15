# msc-fault-detection-ur5

**Real-Time Fault Detection and Predictive Maintenance for UR5 Collaborative Robots**

University of Sunderland, 2026
Supervisor: Dr Barnali Das
Author: Ahmad Mohamed Abbas

---

## 📋 Overview

This repository contains the code and documentation for my MSc dissertation:

> *"Sim-to-Real Fault Detection and Predictive Maintenance for Collaborative Robots: Controller-Residual Feature Fusion and Domain-Scale Correction on the Universal Robots UR5e"*

The project develops a real-time fault detection and predictive maintenance system for the Universal Robots UR5e collaborative robot, introducing a novel controller-residual tracking error feature and diagnosing/correcting a critical domain-scale artifact between simulated torque and real motor current.

---

## 📁 Repository Structure

```
msc-fault-detection-ur5/
├── 03_notebooks/                                   # All Python scripts (core code)
│   ├── train_xgboost.py                            # XGBoost training
│   ├── train_cnn_lstm.py                           # CNN-LSTM training
│   ├── extract_features_combined.py                # 144-feature extraction
│   ├── full_statistical_comparison_stabilized.py   # 7-model benchmark
│   └── ...                                         # (all other scripts)
├── 04_models/
│   └── onnx/
│       └── cnn_flagship.onnx                       # Deployed flagship ONNX model
├── 05_results/                                     # Results (CSVs, figures, logs)
│   ├── table_4_*.csv                               # Dissertation tables
│   ├── fig_*.png                                   # Figures
│   └── *.txt                                       # Log files
├── requirements.txt                                # Python dependencies
├── README.md                                       # This file
└── .gitignore                                      # Git ignore rules
```

---

## 💻 Setting Up the Environment

This project uses system Python with packages installed via pip. No virtual environment or conda is required.

```bash
# Clone the repository
git clone https://github.com/AhmadMohamedAbbas/msc-fault-detection-ur5.git
cd msc-fault-detection-ur5

# Install dependencies
pip install -r requirements.txt

# On Ubuntu 24.04+ (with the --break-system-packages flag):
pip install -r requirements.txt --break-system-packages
```

**Key dependencies** (full list in `requirements.txt`):

| Package | Version |
|---|---|
| PyTorch | 2.13.0+cu132 |
| XGBoost | 1.7.6 |
| scikit-learn | 1.9.0 |
| SHAP | 0.46.0 |
| NumPy, Pandas, Matplotlib, SciPy, Joblib | see `requirements.txt` |

---

## 📊 Data and Model Availability

### Large Artifacts (Zenodo)

The following artifacts are too large for GitHub and are archived on Zenodo with a permanent DOI:

| Artifact | Description | Size |
|---|---|---|
| Combined feature matrix | 144-feature combined dataset (simulation + real) | 212 MB |
| Trained XGBoost model | `xgboost_corrected.joblib` | 2.9 MB |
| Trained Random Forest model | `rf_baseline_fixed.joblib` | 192 MB |
| Raw HDF5 data files | Simulation and real robot recordings (this project's own data) | 4.1 GB |

**Zenodo DOI:** [10.5281/zenodo.21940526](https://doi.org/10.5281/zenodo.21940526)

**Note on AURSAD:** The AURSAD benchmark dataset (UR3e recordings) used for qualitative comparison in Section 4.8 is **not** included in this repository or in the Zenodo archive above — it is a third-party dataset and should be obtained and cited from its original source:

> B. Leporowski, D. Tola, C. Hansen, and A. Iosifidis, "AURSAD: Universal Robot Screwdriving Anomaly Detection Dataset," 2021. Available: https://zenodo.org/records/4487073 (DOI: 10.5281/zenodo.4487073)

### Small Artifacts (GitHub)

The following are included directly in this repository:

- All Python scripts (`03_notebooks/`)
- The deployed flagship ONNX model (`04_models/onnx/cnn_flagship.onnx`)
- All result tables, figures, and logs (`05_results/`)

---

## 🚀 Reproducing Results

1. Download the required data artifacts from Zenodo (link above).
2. Place them in the appropriate `02_data/` subdirectories.
3. Run the scripts in `03_notebooks/` in the order below:

| Script | Description |
|---|---|
| `extract_features_combined.py` | Extract 144 features from raw data |
| `train_xgboost.py` | Train XGBoost baseline |
| `train_cnn_lstm.py` | Train CNN-LSTM model |
| `full_statistical_comparison_stabilized.py` | Run all models and statistical tests |
| `health_index.py` | Compute Health Index |
| `rul_regression_synthetic.py` | Train RUL regressor |

---

## 📌 Verified Result Files

This repository preserves the full iterative development history of results (e.g., multiple SHAP/ANOVA CSV versions reflecting successive corrections documented in the dissertation, Section 3.9 and Chapter 4). The following files have been independently cross-checked against the dissertation's reported numbers:

| Result | Canonical File | How Verified |
|---|---|---|
| Global SHAP (XGBoost) | `05_results/shap_analysis/shap_top20_xgboost.csv` | Regenerated with raw features (no scaler); model accuracy sanity check passed (0.9334) before computation |
| ANOVA (144 simulation features) | `05_results/anova_simulation_144_features_final.csv` | Cross-checked against Table 4.5 |
| Pairwise Bonferroni (7 models) | `05_results/pairwise_bonferroni_7models.csv` | Cross-checked against Section 4.6a (18/21 significant, all matching) |
| Ensemble (10 seeds) | `05_results/ensemble_10seeds_results.csv` | Mean of all 10 seeds reproduces XGBoost 0.8444, CNN-LSTM 0.7978, Ensemble 0.8480, and improvement +0.0037 exactly |
| Health Index | `05_results/health_index/health_index_summary.csv` | All 5 rows of Table 4.12 reproduced exactly (Min = min-of-severities, Mean/Final = average-of-severities) |
| CD Diagram (7 models) | `05_results/fig_cd_diagram_final_7models.png` | Confirmed generated during this verification pass; matches Table 4.10 exactly |
| RUL regression | `05_results/rul_synthetic/rul_synthetic_results_final.csv` | RMSE = 0.2451 rounds to the dissertation's reported 0.246; correctly identifies drift as the held-out test fault type |
| Master Table | `05_results/master_table_final_verified.xlsx` | Regenerated from the correct RUL source above; all other sheets (In-Domain, Cross-Domain, Calibration, Health Index, Feature Importance) confirmed identical to prior versions |

**Note on superseded files:** `master_table_final.xlsx` and `master_table_final_corrected.xlsx` contain stale RUL values (0.2561 and 0.291 respectively, both superseded) and are retained only for provenance — use `master_table_final_verified.xlsx` for any citation of this work.

---

## 📝 Citation

If you use this work, please cite:

```
Ahmad Mohamed Abbas (2026). Sim-to-Real Fault Detection and Predictive Maintenance
for Collaborative Robots: Controller-Residual Feature Fusion and Domain-Scale
Correction on the Universal Robots UR5e. MSc Dissertation, University of Sunderland.

Zenodo DOI: 10.5281/zenodo.21940526
```

---

## 📧 Contact

**Author:** Ahmad Mohamed Abbas — [a.abbas2811@gmail.com](mailto:a.abbas2811@gmail.com)
**Supervisor:** Dr Barnali Das
**Institution:** University of Sunderland

---

## 📄 License

This project is for academic research purposes. Please contact the author for permission to use or reproduce any part of this work.

---

*Last updated: August 2026*
