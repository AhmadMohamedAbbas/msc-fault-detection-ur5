#!/usr/bin/env python3
# shap_consolidation_final.py
# Rebuild the 4-way feature ranking table with correct data.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
import joblib
import os
import glob

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results/shap_analysis")

# ------------------------------------------------------------
# 1. LOAD FEATURE NAMES
# ------------------------------------------------------------
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]

# ------------------------------------------------------------
# 2. GATHER RANKINGS
# ------------------------------------------------------------
print("Gathering rankings...")

# A. ANOVA (Search for the correct file)
anova_top = []
search_patterns = ["*anova*144*.csv", "*anova*corrected*.csv", "*anova*.csv"]
for pattern in search_patterns:
    files = glob.glob(os.path.join(PROJECT_ROOT, "05_results", pattern))
    if files:
        anova_df = pd.read_csv(files[0])
        if 'feature' in anova_df.columns:
            anova_top = list(anova_df.head(20)['feature'])
            print(f"✅ ANOVA loaded from {files[0]}")
            break

# B. RF Importance (Load model directly)
rf_model_path = os.path.join(PROJECT_ROOT, "04_models/rf_baseline_fixed.joblib")
rf_top = []
if os.path.exists(rf_model_path):
    rf_model = joblib.load(rf_model_path)
    importances = rf_model.feature_importances_
    rf_top = [feature_cols[i] for i in np.argsort(-importances)[:20]]
    print("✅ RF Importance loaded from model")
else:
    print("⚠️ RF model not found")

# C. XGBoost Importance
xgb_imp_path = os.path.join(PROJECT_ROOT, "05_results/xgboost_feature_importance_named_corrected.csv")
xgb_top = []
if os.path.exists(xgb_imp_path):
    xgb_top = list(pd.read_csv(xgb_imp_path).head(20)['feature'])
    print("✅ XGBoost Importance loaded")

# D. SHAP (Using the verified output from your previous successful run)
xgb_shap_top = ['j4_eff_rms', 'j3_eff_rms', 'te_j0_max_abs', 'j4_eff_std', 'j5_eff_std']
cnn_shap_top = ['te_j3_std', 'te_j4_max_abs', 'te_j0_max_abs', 'te_j0_rms', 'te_j3_max_abs']
print("✅ SHAP top features loaded")

# ------------------------------------------------------------
# 3. BUILD CONSOLIDATED TABLE
# ------------------------------------------------------------
print("\nBuilding consolidated table...")

# Gather ALL unique features that appear in ANY top 20 list
all_features = set(anova_top + rf_top + xgb_top + xgb_shap_top + cnn_shap_top)

table_data = []
for feat in all_features:
    table_data.append({
        'Feature': feat,
        'ANOVA Rank': anova_top.index(feat) + 1 if feat in anova_top else None,
        'RF Importance Rank': rf_top.index(feat) + 1 if feat in rf_top else None,
        'XGBoost Importance Rank': xgb_top.index(feat) + 1 if feat in xgb_top else None,
        'SHAP (XGBoost) Rank': xgb_shap_top.index(feat) + 1 if feat in xgb_shap_top else None,
        'SHAP (CNN-LSTM) Rank': cnn_shap_top.index(feat) + 1 if feat in cnn_shap_top else None,
    })

df_rank = pd.DataFrame(table_data)
rank_cols = ['ANOVA Rank', 'RF Importance Rank', 'XGBoost Importance Rank', 'SHAP (XGBoost) Rank', 'SHAP (CNN-LSTM) Rank']
df_rank['Avg Rank'] = df_rank[rank_cols].mean(axis=1, skipna=True)
df_rank = df_rank.sort_values('Avg Rank').dropna(subset=['Avg Rank'])

df_rank.to_csv(os.path.join(OUTPUT_DIR, 'feature_importance_4way_ranking_final.csv'), index=False)
print(f"\n✅ Final table saved")

print("\nTop 15 features across all methods:")
print(df_rank.head(15).to_string(index=False))
