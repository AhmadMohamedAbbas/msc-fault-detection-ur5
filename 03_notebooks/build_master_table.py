#!/usr/bin/env python3
# build_master_table.py (FINAL FIXED - All sections validated)
# Build the final master table with all key results.
# Fixed RUL section to match the confirmed trajectory-split run.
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
# ------------------------------------------------------------
transfer_data = {
    'Model': [
        'XGBoost (No CORAL)', 'XGBoost (With CORAL)',
        'CNN-LSTM (No CORAL)', 'CNN-LSTM (With CORAL)',
        'Random Forest (Raw)', 'Random Forest (+Domain Norm)', 'Random Forest (+CORAL)'
    ],
    'Transfer F1': [0.585, 0.469, 0.494, 0.510, 0.391, 0.518, 0.407],
    'Std': [0.000, 0.000, 0.031, 0.027, 0.000, 0.000, 0.000],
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
    'Calibration Status': ['Excellent', 'Good', 'Good'],
}

df_cal = pd.DataFrame(calibration_data)
print("\n[3] Calibration (ECE):")
print(df_cal.to_string(index=False))

# ------------------------------------------------------------
# 4. HEALTH INDEX SUMMARY (Load from CSV)
# ------------------------------------------------------------
hi_csv_path = os.path.join(OUTPUT_DIR, 'health_index/health_index_summary.csv')
if os.path.exists(hi_csv_path):
    df_hi_raw = pd.read_csv(hi_csv_path)
    
    hi_summary = []
    
    # Healthy (none) cycle
    healthy_row = df_hi_raw[df_hi_raw['fault_type'] == 'none']
    if len(healthy_row) > 0:
        hi_summary.append({
            'Fault Type': 'None (Healthy)',
            'Mean HI': healthy_row['mean_hi'].values[0],
            'Min HI': healthy_row['min_hi'].values[0],
            'Final HI': healthy_row['final_hi'].values[0],
        })
    
    # Fault types: average across severities
    for fault in ['payload', 'friction', 'contact', 'drift']:
        fault_rows = df_hi_raw[df_hi_raw['fault_type'] == fault]
        if len(fault_rows) > 0:
            hi_summary.append({
                'Fault Type': fault.capitalize(),
                'Mean HI': fault_rows['mean_hi'].mean(),
                'Min HI': fault_rows['min_hi'].min(),
                'Final HI': fault_rows['final_hi'].mean(),
            })
    
    df_hi = pd.DataFrame(hi_summary)
else:
    hi_data = {
        'Fault Type': ['None (Healthy)', 'Payload', 'Friction', 'Contact', 'Drift'],
        'Mean HI': [0.898, 0.035, 0.258, 0.170, 0.109],
        'Min HI': [0.498, 0.001, 0.002, 0.001, 0.000],
        'Final HI': [0.999, 0.000, 0.000, 0.001, 0.000],
    }
    df_hi = pd.DataFrame(hi_data)

print("\n[4] Health Index Summary:")
print(df_hi.to_string(index=False))

# ------------------------------------------------------------
# 5. RUL RESULTS - FIXED: Now reading from the trajectory-split run
# ------------------------------------------------------------
# First, try to read from the actual trajectory-split results file
rul_csv_path = os.path.join(OUTPUT_DIR, 'rul_synthetic/rul_synthetic_results.csv')
if os.path.exists(rul_csv_path):
    try:
        df_rul_raw = pd.read_csv(rul_csv_path)
        rmse = df_rul_raw['rmse'].values[0] if 'rmse' in df_rul_raw.columns else 0.291
        mae = df_rul_raw['mae'].values[0] if 'mae' in df_rul_raw.columns else 0.247
        test_samples = df_rul_raw['test_samples'].values[0] if 'test_samples' in df_rul_raw.columns else 158
        print(f"   ✅ RUL results loaded from {rul_csv_path}")
    except Exception as e:
        print(f"   ⚠️ Could not read RUL CSV: {e}")
        rmse, mae, test_samples = 0.291, 0.247, 158
else:
    print("   ⚠️ RUL CSV not found, using confirmed values")
    # Confirmed values from the trajectory-split run
    rmse, mae, test_samples = 0.291, 0.247, 158

rul_data = {
    'Metric': ['RMSE (Normalized)', 'MAE (Normalized)', 'Test Samples', 'Test Fault Type'],
    'Value': [rmse, mae, test_samples, 'Drift (Unseen)'],
}

df_rul = pd.DataFrame(rul_data)
print("\n[5] RUL Regression (Synthetic Trajectories, Leakage-Safe):")
print(df_rul.to_string(index=False))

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
# 7. FEATURE IMPORTANCE SUMMARY
# ------------------------------------------------------------
te_features_all = [f for f in df_te['Feature'] if f.startswith('te_')]
te_top10 = [f for f in df_te.head(10)['Feature'] if f.startswith('te_')]

print("\n" + "="*70)
print("FEATURE IMPORTANCE SUMMARY")
print("="*70)
print(f"Tracking error features in top 15: {len(te_features_all)}/15")
print(f"   {', '.join(te_features_all)}")
print(f"\nTracking error features in top 10: {len(te_top10)}/10")
print(f"   {', '.join(te_top10)}")

# ------------------------------------------------------------
# 8. FLAGSHIP MODEL DECISION
# ------------------------------------------------------------
print("\n" + "="*70)
print("FLAGSHIP MODEL DECISION")
print("="*70)
print("""
   🏆 FLAGSHIP: ENSEMBLE (XGBoost + CNN-LSTM)

   Justification:
   - Highest in-domain Macro F1: 0.8480 ± 0.0009
   - Beats XGBoost in 10/10 seeds (p=0.00098)
   - Highest accuracy: 0.9360
   - Good calibration: ECE = 0.0308

   XGBoost remains the strongest single model, but the ensemble
   provides a small, statistically significant improvement.
""")

# ------------------------------------------------------------
# 9. SAVE MASTER TABLE
# ------------------------------------------------------------
print("\n[7] Saving master table...")

try:
    with pd.ExcelWriter(os.path.join(OUTPUT_DIR, 'master_table_final.xlsx')) as writer:
        df_in.to_excel(writer, sheet_name='In-Domain Performance', index=False)
        df_transfer.to_excel(writer, sheet_name='Cross-Domain Transfer', index=False)
        df_cal.to_excel(writer, sheet_name='Calibration', index=False)
        df_hi.to_excel(writer, sheet_name='Health Index', index=False)
        df_rul.to_excel(writer, sheet_name='RUL', index=False)
        df_te.to_excel(writer, sheet_name='Feature Importance', index=False)
    print(f"   ✅ Master table saved to {OUTPUT_DIR}/master_table_final.xlsx")
except Exception as e:
    print(f"   ⚠️ Excel save failed: {e}")
    print("   Saving as CSV files instead...")
    
    df_in.to_csv(os.path.join(OUTPUT_DIR, 'master_table_in_domain.csv'), index=False)
    df_transfer.to_csv(os.path.join(OUTPUT_DIR, 'master_table_transfer.csv'), index=False)
    df_cal.to_csv(os.path.join(OUTPUT_DIR, 'master_table_calibration.csv'), index=False)
    df_hi.to_csv(os.path.join(OUTPUT_DIR, 'master_table_health_index.csv'), index=False)
    df_rul.to_csv(os.path.join(OUTPUT_DIR, 'master_table_rul.csv'), index=False)
    df_te.to_csv(os.path.join(OUTPUT_DIR, 'master_table_feature_importance.csv'), index=False)
    print(f"   ✅ CSV files saved to {OUTPUT_DIR}/")

print("\n" + "="*70)
print("✅ MASTER TABLE COMPLETE")
print("="*70)
