#!/usr/bin/env python3
# shap_consolidation_consensus_csv.py
# Rebuild the 5-way feature ranking table loading ALL rankings from CSV files.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import joblib
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results/shap_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*70)
print("SHAP CONSOLIDATION – 5-WAY (LOADING FROM CSV FILES)")
print("="*70)

# ------------------------------------------------------------
# 1. LOAD FEATURE NAMES
# ------------------------------------------------------------
print("\n[1] Loading feature names...")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
print(f"   Features: {len(feature_cols)}")

# ------------------------------------------------------------
# 2. LOAD ANOVA (TOP 20)
# ------------------------------------------------------------
print("\n[2] Loading ANOVA...")
anova_path = os.path.join(PROJECT_ROOT, "05_results/anova_simulation_144_features_final.csv")
if os.path.exists(anova_path):
    anova_df = pd.read_csv(anova_path)
    anova_top = list(anova_df.head(20)['feature'])
    print(f"   ✅ ANOVA loaded ({len(anova_top)} features)")
else:
    anova_top = []
    print("   ⚠️ ANOVA not found")

# ------------------------------------------------------------
# 3. LOAD RF IMPORTANCE (TOP 20)
# ------------------------------------------------------------
print("\n[3] Loading Random Forest importance...")
rf_model_path = os.path.join(PROJECT_ROOT, "04_models/rf_baseline_fixed.joblib")
if os.path.exists(rf_model_path):
    rf_model = joblib.load(rf_model_path)
    rf_importance = rf_model.feature_importances_
    rf_importance_dict = {feature_cols[i]: rf_importance[i] for i in range(len(feature_cols))}
    rf_top = sorted(rf_importance_dict.items(), key=lambda x: -x[1])[:20]
    rf_top_features = [f for f, _ in rf_top]
    print(f"   ✅ RF loaded ({len(rf_top_features)} features)")
else:
    rf_top_features = []
    print("   ⚠️ RF model not found")

# ------------------------------------------------------------
# 4. LOAD XGBoost IMPORTANCE (TOP 20)
# ------------------------------------------------------------
print("\n[4] Loading XGBoost importance...")
xgb_imp_path = os.path.join(PROJECT_ROOT, "05_results/xgboost_feature_importance_named_corrected.csv")
if os.path.exists(xgb_imp_path):
    xgb_imp_df = pd.read_csv(xgb_imp_path)
    xgb_top = list(xgb_imp_df.head(20)['feature'])
    print(f"   ✅ XGBoost loaded ({len(xgb_top)} features)")
else:
    xgb_top = []
    print("   ⚠️ XGBoost importance not found")

# ------------------------------------------------------------
# 5. LOAD XGBoost SHAP (TOP 20) FROM CSV
# ------------------------------------------------------------
print("\n[5] Loading XGBoost SHAP from CSV...")
xgb_shap_path = os.path.join(OUTPUT_DIR, 'shap_top20_xgboost.csv')
if os.path.exists(xgb_shap_path):
    xgb_shap_df = pd.read_csv(xgb_shap_path)
    xgb_shap_top = list(xgb_shap_df['feature'])
    print(f"   ✅ XGBoost SHAP loaded ({len(xgb_shap_top)} features)")
else:
    print("   ⚠️ XGBoost SHAP CSV not found. Running export script first.")
    # Fallback to hardcoded list (but warn)
    xgb_shap_top = ['te_j4_max_abs', 'te_j3_max_abs', 'te_j0_max_abs', 'te_j5_rms', 
                    'te_j4_rms', 'j4_pos_kurt', 'j4_eff_rms', 'j4_eff_std', 
                    'j3_eff_rms', 'te_j2_rms']
    print("   ⚠️ Using fallback hardcoded list")

# ------------------------------------------------------------
# 6. LOAD CNN-LSTM SHAP (TOP 20) FROM CSV
# ------------------------------------------------------------
print("\n[6] Loading CNN-LSTM SHAP from CSV...")
cnn_shap_path = os.path.join(OUTPUT_DIR, 'shap_top20_cnn_lstm.csv')
if os.path.exists(cnn_shap_path):
    cnn_shap_df = pd.read_csv(cnn_shap_path)
    cnn_shap_top = list(cnn_shap_df['feature'])
    print(f"   ✅ CNN-LSTM SHAP loaded ({len(cnn_shap_top)} features)")
else:
    print("   ⚠️ CNN-LSTM SHAP CSV not found. Running export script first.")
    cnn_shap_top = ['te_j3_std', 'te_j4_max_abs', 'te_j0_max_abs', 'te_j2_std', 
                    'te_j1_std', 'te_j5_rms', 'te_j4_rms', 'te_j0_rms', 
                    'te_j3_max_abs', 'te_j2_rms']
    print("   ⚠️ Using fallback hardcoded list")

# ------------------------------------------------------------
# 7. BUILD CONSOLIDATED TABLE WITH CONSENSUS COUNT
# ------------------------------------------------------------
print("\n[7] Building consolidated 5-way ranking with consensus counts...")

N_METHODS = 5  # ANOVA, RF, XGBoost importance, SHAP-XGBoost, SHAP-CNN-LSTM

all_features = set()
all_features.update(anova_top)
all_features.update(rf_top_features)
all_features.update(xgb_top)
all_features.update(xgb_shap_top)
all_features.update(cnn_shap_top)

consolidated = []
for feat in all_features:
    in_anova = feat in anova_top
    in_rf = feat in rf_top_features
    in_xgb = feat in xgb_top
    in_xgb_shap = feat in xgb_shap_top
    in_cnn_shap = feat in cnn_shap_top
    
    consensus_count = sum([in_anova, in_rf, in_xgb, in_xgb_shap, in_cnn_shap])
    
    ranks = []
    if in_anova:
        ranks.append(anova_top.index(feat) + 1)
    if in_rf:
        ranks.append(rf_top_features.index(feat) + 1)
    if in_xgb:
        ranks.append(xgb_top.index(feat) + 1)
    if in_xgb_shap:
        ranks.append(xgb_shap_top.index(feat) + 1)
    if in_cnn_shap:
        ranks.append(cnn_shap_top.index(feat) + 1)
    
    avg_rank = np.mean(ranks) if ranks else None
    
    consolidated.append({
        'Feature': feat,
        'Is_TE': '✅' if feat.startswith('te_') else '',
        'ANOVA Rank': anova_top.index(feat) + 1 if in_anova else None,
        'RF Rank': rf_top_features.index(feat) + 1 if in_rf else None,
        'XGBoost Rank': xgb_top.index(feat) + 1 if in_xgb else None,
        'SHAP (XGBoost) Rank': xgb_shap_top.index(feat) + 1 if in_xgb_shap else None,
        'SHAP (CNN-LSTM) Rank': cnn_shap_top.index(feat) + 1 if in_cnn_shap else None,
        'Consensus (out of 5)': consensus_count,
        'Avg Rank': avg_rank,
    })

df_rank = pd.DataFrame(consolidated)
df_rank = df_rank.sort_values(['Consensus (out of 5)', 'Avg Rank'], ascending=[False, True])

# ------------------------------------------------------------
# 8. SAVE
# ------------------------------------------------------------
df_rank.to_csv(os.path.join(OUTPUT_DIR, 'feature_importance_5way_consensus_final.csv'), index=False)
print(f"\n   ✅ Consolidated table saved to {OUTPUT_DIR}/feature_importance_5way_consensus_final.csv")

print("\n" + "="*70)
print("TOP 20 FEATURES (BY CONSENSUS)")
print("="*70)
print(df_rank.head(20).to_string(index=False))

# ------------------------------------------------------------
# 9. SUMMARY: TRACKING ERROR FEATURES
# ------------------------------------------------------------
print("\n" + "="*70)
print("SUMMARY: TRACKING ERROR FEATURES")
print("="*70)

top20_features = df_rank.head(20)['Feature'].tolist()
te_in_top20 = [f for f in top20_features if f.startswith('te_')]

top10_features = df_rank.head(10)['Feature'].tolist()
te_in_top10 = [f for f in top10_features if f.startswith('te_')]

print(f"\nTracking error features in top 20: {len(te_in_top20)}/20 ({len(te_in_top20)/20*100:.0f}%)")
if te_in_top20:
    print("   " + ", ".join(te_in_top20[:10]))

print(f"\nTracking error features in top 10: {len(te_in_top10)}/10 ({len(te_in_top10)/10*100:.0f}%)")
if te_in_top10:
    print("   " + ", ".join(te_in_top10))

print("\nFeatures with consensus ≥ 4 (appearing in 4+ methods):")
high_consensus = df_rank[df_rank['Consensus (out of 5)'] >= 4]
for _, row in high_consensus.iterrows():
    te_marker = "✅" if row['Is_TE'] else ""
    print(f"   {te_marker} {row['Feature']}: {row['Consensus (out of 5)']}/5")

print("\n✅ SHAP CONSOLIDATION COMPLETE")
