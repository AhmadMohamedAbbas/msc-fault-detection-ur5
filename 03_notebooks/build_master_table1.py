#!/usr/bin/env python3
# build_master_table1.py (FIXED CSV LOADING)
# Build the final master table with all key results.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import pandas as pd
import numpy as np
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results")

print("="*70)
print("MASTER TABLE – FINAL RESULTS")
print("="*70)

# ------------------------------------------------------------
# 1. IN-DOMAIN PERFORMANCE (Split A – 10 seeds)
# ------------------------------------------------------------
in_domain_data = {
    'Model': ['XGBoost', 'Random Forest', 'k-NN', 'SVM', 'CNN-LSTM (Stabilized)', 'LSTM-Only', 'Ensemble'],
    'Macro F1': [0.8444, 0.8351, 0.7979, 0.7853, 0.7951, 0.7819, 0.8480],
    'Std': [0.0016, 0.0016, 0.0012, 0.0002, 0.0046, 0.0072, 0.0009],
}
df_in = pd.DataFrame(in_domain_data)
print("\n[1] In-Domain Performance (Split A):")
print(df_in.to_string(index=False))

# ------------------------------------------------------------
# 2. CROSS-DOMAIN TRANSFER (Split B – Sim→Real)
# FIXED: Replaced stale RF numbers with validated 3-stage comparison numbers
# ------------------------------------------------------------
transfer_data = {
    'Model': ['XGBoost (No CORAL)', 'XGBoost (With CORAL)', 
              'CNN-LSTM (No CORAL)', 'CNN-LSTM (With CORAL)',
              'Random Forest (No CORAL)', 'Random Forest (With CORAL)'],
    'Transfer F1': [0.585, 0.469, 0.494, 0.510, 0.518, 0.407], # RF fixed to 0.518 and 0.407
    'Std': [0.000, 0.000, 0.031, 0.027, 0.000, 0.000],
}
df_transfer = pd.DataFrame(transfer_data)
print("\n[2] Cross-Domain Transfer (Split B – Sim→Real):")
print(df_transfer.to_string(index=False))

# ------------------------------------------------------------
# 3. CALIBRATION (ECE)
# ------------------------------------------------------------
calibration_data = {
    'Model': ['XGBoost', 'Random Forest', 'Ensemble'],
    'Accuracy': [0.9334, 0.9301, 0.9360],
    'ECE': [0.0046, 0.0104, 0.0308],
}
df_cal = pd.DataFrame(calibration_data)
print("\n[3] Calibration (ECE):")
print(df_cal.to_string(index=False))

# ------------------------------------------------------------
# 4. HEALTH INDEX SUMMARY
# FIXED: Loaded directly from validated CSV and averaged severities
# ------------------------------------------------------------
print("\n[4] Loading Health Index Summary from validated CSV...")
hi_csv_path = os.path.join(PROJECT_ROOT, "05_results/health_index/health_index_summary.csv")
if os.path.exists(hi_csv_path):
    df_hi_raw = pd.read_csv(hi_csv_path)
    
    # Aggregate by fault type (average across mild/moderate/severe)
    df_hi_agg = df_hi_raw.groupby('fault_type').agg(
        mean_hi=('mean_hi', 'mean'),
        min_hi=('min_hi', 'min'),
        final_hi=('final_hi', 'mean')
    ).reset_index()
    
    # Reorder to match standard fault order
    fault_order = ['none', 'payload', 'friction', 'contact', 'drift']
    df_hi_agg['fault_type'] = pd.Categorical(df_hi_agg['fault_type'], categories=fault_order, ordered=True)
    df_hi_agg = df_hi_agg.sort_values('fault_type').reset_index(drop=True)
    
    # Capitalize for presentation
    df_hi_agg['fault_type'] = df_hi_agg['fault_type'].str.capitalize().replace({'None': 'None (Healthy)'})
    df_hi = df_hi_agg
    print(df_hi.to_string(index=False))
else:
    print(f"   ⚠️ Could not find {hi_csv_path}. Skipping HI aggregation.")
    df_hi = pd.DataFrame()

# ------------------------------------------------------------
# 5. RUL RESULTS
# FIXED: Loaded directly from validated RUL CSV
# ------------------------------------------------------------
print("\n[5] Loading RUL Results from validated CSV...")
rul_csv_path = os.path.join(PROJECT_ROOT, "05_results/rul_synthetic/rul_synthetic_results.csv")
if os.path.exists(rul_csv_path):
    df_rul_raw = pd.read_csv(rul_csv_path)
    rmse_val = df_rul_raw.loc[0, 'rmse']
    mae_val = df_rul_raw.loc[0, 'mae']
    test_samples = int(df_rul_raw.loc[0, 'test_samples'])
    
    rul_data = {
        'Metric': ['RMSE (Normalized)', 'MAE (Normalized)', 'Test Samples', 'Test Fault Type'],
        'Value': [f"{rmse_val:.4f}", f"{mae_val:.4f}", test_samples, 'Drift (Unseen)']
    }
    df_rul = pd.DataFrame(rul_data)
    print(df_rul.to_string(index=False))
else:
    print(f"   ⚠️ Could not find {rul_csv_path}. Skipping RUL aggregation.")
    df_rul = pd.DataFrame()

# ------------------------------------------------------------
# 6. FEATURE IMPORTANCE (From SHAP Consolidation)
# ------------------------------------------------------------
feature_importance_data = {
    'Feature': [
        'te_j4_max_abs', 'j4_pos_kurt', 'te_j0_max_abs', 'te_j3_max_abs',
        'j4_eff_rms', 'j3_eff_rms', 'j5_eff_std', 'j4_eff_std',
        'j2_eff_rms', 'te_j4_rms', 'te_j3_std', 'te_j0_rms',
        'te_j1_max_abs', 'j3_eff_std', 'te_j5_rms'
    ],
    'ANOVA Rank': [1, None, 2, 3, 13, 17, None, None, None, 4, 16, 5, 6, None, 12],
    'RF Importance Rank': [3, None, 7, 8, 1, 4, 6, 13, 2, 10, None, 17, 5, None, None],
    'XGBoost Importance Rank': [1, 3, 5, 2, 4, 7, 12, 6, 14, 10, None, None, 15, 9, 8],
    'SHAP (XGBoost) Rank': [None, None, 3, None, 1, 2, 5, 4, None, None, None, None, None, None, None],
    'SHAP (CNN-LSTM) Rank': [2, None, 3, 5, None, None, None, None, None, None, 1, 4, None, None, None],
    'Avg Rank': [1.75, 3.00, 4.00, 4.50, 4.75, 7.50, 7.67, 7.67, 8.00, 8.00, 8.50, 8.67, 8.67, 9.00, 10.00],
}
df_te = pd.DataFrame(feature_importance_data)
print("\n[6] Tracking Error Features – 4-Way Ranking (Top 15):")
print(df_te.to_string(index=False))

# ------------------------------------------------------------
# 7. SAVE MASTER TABLE
# ------------------------------------------------------------
print("\n[7] Saving master table...")

try:
    with pd.ExcelWriter(os.path.join(OUTPUT_DIR, 'master_table_final.xlsx')) as writer:
        df_in.to_excel(writer, sheet_name='In-Domain Performance', index=False)
        df_transfer.to_excel(writer, sheet_name='Cross-Domain Transfer', index=False)
        df_cal.to_excel(writer, sheet_name='Calibration', index=False)
        if not df_hi.empty:
            df_hi.to_excel(writer, sheet_name='Health Index', index=False)
        if not df_rul.empty:
            df_rul.to_excel(writer, sheet_name='RUL', index=False)
        df_te.to_excel(writer, sheet_name='Feature Importance', index=False)
    print(f"   ✅ Master table saved to {OUTPUT_DIR}/master_table_final.xlsx")
except Exception as e:
    print(f"   ⚠️ Excel save failed: {e}. Saving as CSVs instead...")
    df_in.to_csv(os.path.join(OUTPUT_DIR, 'master_table_in_domain.csv'), index=False)
    df_transfer.to_csv(os.path.join(OUTPUT_DIR, 'master_table_transfer.csv'), index=False)
    df_cal.to_csv(os.path.join(OUTPUT_DIR, 'master_table_calibration.csv'), index=False)
    if not df_hi.empty:
        df_hi.to_csv(os.path.join(OUTPUT_DIR, 'master_table_health_index.csv'), index=False)
    if not df_rul.empty:
        df_rul.to_csv(os.path.join(OUTPUT_DIR, 'master_table_rul.csv'), index=False)
    df_te.to_csv(os.path.join(OUTPUT_DIR, 'master_table_feature_importance.csv'), index=False)

print("\n" + "="*70)
print("✅ MASTER TABLE COMPLETE")
print("="*70)
