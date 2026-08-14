#!/usr/bin/env python3
# shap_analysis.py (ULTIMATE FIX)
# SHAP analysis for XGBoost, Random Forest, and CNN-LSTM.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

import shap
from cnn_lstm_fusion import CNNLSTMFusion

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")
SCALER_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/scaler_splitA_corrected.joblib")

XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
RF_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/rf_baseline_fixed.joblib")
CNN_MODEL_DIR = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_seeds")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results/shap_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("\n[1] Loading test data...")
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test = split_a['X_test']
y_test = split_a['y_test']

df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]

label_map = joblib.load(LABEL_MAP_PATH)
class_names = list(label_map.keys())

scaler = joblib.load(SCALER_PATH)
X_test_scaled = scaler.transform(X_test)

seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']
X_seq_test = X_seq_all[split_a['idx_test']]

te_start, te_end = 96, 126
X_fus_test = X_test[:, te_start:te_end]

y_test_int = np.array([label_map[l] for l in y_test])
print(f"   Test size: {len(X_test)}, Features: {len(feature_cols)}")

# ------------------------------------------------------------
# 3. LOAD MODELS
# ------------------------------------------------------------
print("\n[2] Loading models...")
xgb_model = joblib.load(XGB_MODEL_PATH)
print("   ✅ XGBoost loaded")

rf_model = joblib.load(RF_MODEL_PATH) if os.path.exists(RF_MODEL_PATH) else None
if rf_model: print("   ✅ Random Forest loaded")

cnn_model = None
for seed in range(10):
    model_path = os.path.join(CNN_MODEL_DIR, f"cnn_lstm_seed_{seed}.pt")
    if os.path.exists(model_path):
        cnn_model = CNNLSTMFusion(n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)
        cnn_model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        cnn_model.eval()
        print(f"   ✅ CNN-LSTM loaded (seed {seed})")
        break

# ------------------------------------------------------------
# 4. XGBoost SHAP (TreeExplainer)
# ------------------------------------------------------------
print("\n[3] Computing XGBoost SHAP values...")
n_samples_shap = 500
X_test_subset = X_test_scaled[:n_samples_shap]

xgb_explainer = shap.TreeExplainer(xgb_model)
xgb_shap_values = xgb_explainer.shap_values(X_test_subset)

# FIX: Handle 3D array (samples, features, classes) properly
if isinstance(xgb_shap_values, list):
    xgb_shap_array = np.stack(xgb_shap_values, axis=-1)
else:
    xgb_shap_array = xgb_shap_values

if xgb_shap_array.ndim == 3:
    xgb_shap_abs = np.abs(xgb_shap_array).mean(axis=(0, 2)) # Average over samples and classes
else:
    xgb_shap_abs = np.abs(xgb_shap_array).mean(axis=0)

xgb_shap_rank = np.argsort(-xgb_shap_abs)

print("   Top 5 XGBoost SHAP features:")
for i in range(5):
    idx = xgb_shap_rank[i]
    print(f"      {i+1}. {feature_cols[idx]}: {xgb_shap_abs[idx]:.4f}")

# ------------------------------------------------------------
# 5. Random Forest SHAP (KernelExplainer)
# ------------------------------------------------------------
print("\n[4] Computing Random Forest SHAP values...")
rf_shap_rank = None
if rf_model is not None:
    try:
        background_rf = X_test_subset[:100]
        rf_explainer = shap.KernelExplainer(rf_model.predict_proba, background_rf)
        rf_shap_values = rf_explainer.shap_values(X_test_subset, nsamples=100)
        
        if isinstance(rf_shap_values, list):
            rf_shap_array = np.stack(rf_shap_values, axis=-1)
        else:
            rf_shap_array = rf_shap_values
            
        if rf_shap_array.ndim == 3:
            rf_shap_abs = np.abs(rf_shap_array).mean(axis=(0, 2))
        else:
            rf_shap_abs = np.abs(rf_shap_array).mean(axis=0)
            
        rf_shap_rank = np.argsort(-rf_shap_abs)
        print("   Top 5 RF SHAP features:")
        for i in range(5):
            idx = rf_shap_rank[i]
            print(f"      {i+1}. {feature_cols[idx]}: {rf_shap_abs[idx]:.4f}")
    except Exception as e:
        print(f"   ⚠️ RF SHAP failed: {e}")

# ------------------------------------------------------------
# 6. CNN-LSTM SHAP (KernelExplainer - Avoids TF dependency)
# ------------------------------------------------------------
print("\n[5] Computing CNN-LSTM SHAP values...")
cnn_shap_rank = None
if cnn_model is not None:
    try:
        def fusion_predict(fusion_inputs):
            dummy_seq = torch.zeros((len(fusion_inputs), 125, 30)).to(DEVICE)
            fusion_tensor = torch.tensor(fusion_inputs, dtype=torch.float32).to(DEVICE)
            with torch.no_grad():
                out = cnn_model(dummy_seq, fusion_tensor)
            return torch.softmax(out, dim=1).cpu().numpy()
        
        background_fusion = X_fus_test[:100]
        test_fusion_subset = X_fus_test[:n_samples_shap]
        
        print("   Using KernelExplainer for CNN-LSTM fusion branch...")
        cnn_explainer = shap.KernelExplainer(fusion_predict, background_fusion)
        cnn_shap_values = cnn_explainer.shap_values(test_fusion_subset, nsamples=100)
        
        if isinstance(cnn_shap_values, list):
            cnn_shap_array = np.stack(cnn_shap_values, axis=-1)
        else:
            cnn_shap_array = cnn_shap_values
            
        if cnn_shap_array.ndim == 3:
            cnn_shap_abs = np.abs(cnn_shap_array).mean(axis=(0, 2))
        else:
            cnn_shap_abs = np.abs(cnn_shap_array).mean(axis=0)
            
        cnn_shap_rank = np.argsort(-cnn_shap_abs)
        
        fusion_feature_names = feature_cols[te_start:te_end]
        print("   Top 5 CNN-LSTM SHAP features (fusion branch):")
        for i in range(5):
            idx = cnn_shap_rank[i]
            if idx < len(fusion_feature_names):
                print(f"      {i+1}. {fusion_feature_names[idx]}: {cnn_shap_abs[idx]:.4f}")
    except Exception as e:
        print(f"   ⚠️ CNN-LSTM SHAP failed: {e}")

# ------------------------------------------------------------
# 7. CONSOLIDATED RANKING TABLE (Fixed to gather all top features)
# ------------------------------------------------------------
print("\n[6] Building consolidated 4-way feature ranking table...")

anova_path = os.path.join(PROJECT_ROOT, "05_results/W5_anova_results.csv")
anova_top = list(pd.read_csv(anova_path).head(20)['feature']) if os.path.exists(anova_path) else []

rf_imp_path = os.path.join(PROJECT_ROOT, "05_results/rf_feature_importance_corrected.csv")
rf_top = list(pd.read_csv(rf_imp_path).head(20)['feature']) if os.path.exists(rf_imp_path) else []

xgb_imp_path = os.path.join(PROJECT_ROOT, "05_results/xgboost_feature_importance_named_corrected.csv")
xgb_top = list(pd.read_csv(xgb_imp_path).head(20)['feature']) if os.path.exists(xgb_imp_path) else []

shap_top_features = [feature_cols[i] for i in xgb_shap_rank[:20]]
cnn_shap_top_features = []
if cnn_shap_rank is not None:
    fusion_feature_names = feature_cols[te_start:te_end]
    cnn_shap_top_features = [fusion_feature_names[i] for i in cnn_shap_rank[:20]]

# Gather ALL unique features that appear in any top 20 list
all_top_feats = set(anova_top + rf_top + xgb_top + shap_top_features + cnn_shap_top_features)

table_data = []
for feat in all_top_feats:
    anova_rank = anova_top.index(feat) + 1 if feat in anova_top else None
    rf_rank = rf_top.index(feat) + 1 if feat in rf_top else None
    xgb_rank = xgb_top.index(feat) + 1 if feat in xgb_top else None
    shap_rank = shap_top_features.index(feat) + 1 if feat in shap_top_features else None
    
    # Only add if at least one method ranked it
    if any([anova_rank, rf_rank, xgb_rank, shap_rank]):
        table_data.append({
            'Feature': feat,
            'ANOVA Rank': anova_rank,
            'RF Importance Rank': rf_rank,
            'XGBoost Importance Rank': xgb_rank,
            'XGBoost SHAP Rank': shap_rank
        })

df_importance = pd.DataFrame(table_data)
rank_cols = ['ANOVA Rank', 'RF Importance Rank', 'XGBoost Importance Rank', 'XGBoost SHAP Rank']
df_importance['Avg Rank'] = df_importance[rank_cols].mean(axis=1, skipna=True)
df_importance = df_importance.sort_values('Avg Rank').dropna(subset=['Avg Rank'])

df_importance.to_csv(os.path.join(OUTPUT_DIR, 'feature_importance_4way_ranking.csv'), index=False)
print("   ✅ Consolidated ranking saved")

print("\n   Top 15 features across all methods:")
print(df_importance.head(15).to_string(index=False))

print("\n" + "="*70)
print("✅ SHAP ANALYSIS COMPLETE")
