#!/usr/bin/env python3
# ensemble_validation_10seed.py (FIXED - Uses split data directly)
# Loads test data EXACTLY as the training script did.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os
from scipy.stats import wilcoxon
import warnings
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")
SCALER_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/scaler_splitA_corrected.joblib")

CNN_MODEL_DIR = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_seeds")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")

SEEDS = list(range(10))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ------------------------------------------------------------
# 2. LOAD DATA EXACTLY AS IN TRAINING
# ------------------------------------------------------------
print("\n[1] Loading test data (EXACTLY as in training)...")

# Load split first
split_a = np.load(SPLIT_PATH, allow_pickle=True)
print(f"   Split keys: {list(split_a.keys())}")

# --- Use the SAME test data as training ---
# In the training script, test data came from:
#   X_test = split_a['X_test']  (scaled features)
#   X_seq_test = X_seq_all[split_a['idx_test']]
#   y_test = split_a['y_test']

# Load sequences
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']

# Get test data from split (ALREADY SCALED)
X_test = split_a['X_test']      # Already scaled! (from the training script)
y_test = split_a['y_test']      # String labels
X_seq_test = X_seq_all[split_a['idx_test']]

print(f"   Features shape: {X_test.shape}")
print(f"   Sequences shape: {X_seq_test.shape}")
print(f"   Labels: {len(y_test)}")

# Fusion features (from the already-scaled X_test)
te_start, te_end = 96, 126
X_fus_test = X_test[:, te_start:te_end]

# Load label map
label_map = joblib.load(LABEL_MAP_PATH)
class_names = list(label_map.keys())
print(f"   Classes: {class_names}")

# Label encoding for F1 computation
label_encoder = LabelEncoder()
label_encoder.fit(y_test)  # Fit on test labels
y_test_enc = label_encoder.transform(y_test)
print(f"   Label encoding: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")

# ------------------------------------------------------------
# 3. LOAD SCALER (for XGBoost only - CNN-LSTM features are already scaled)
# ------------------------------------------------------------
print("\n[2] Loading scaler...")
assert os.path.exists(SCALER_PATH), f"❌ Scaler not found at {SCALER_PATH}"
scaler = joblib.load(SCALER_PATH)
print(f"   ✅ Loaded scaler from {SCALER_PATH}")

# XGBoost needs scaled data (but our X_test is already scaled from training)
# We'll use X_test directly since it's already scaled
X_test_scaled = X_test  # Already scaled!

# ------------------------------------------------------------
# 4. LOAD XGBOOST MODEL
# ------------------------------------------------------------
print("\n[3] Loading XGBoost model...")
assert os.path.exists(XGB_MODEL_PATH), f"❌ XGBoost model not found"
xgb_model = joblib.load(XGB_MODEL_PATH)
print(f"   ✅ Loaded XGBoost model")

xgb_proba = xgb_model.predict_proba(X_test_scaled)
xgb_pred_enc = xgb_proba.argmax(axis=1)
xgb_f1 = f1_score(y_test_enc, xgb_pred_enc, average='macro')
print(f"   XGBoost F1: {xgb_f1:.4f}")

# ------------------------------------------------------------
# 5. LOAD CNN-LSTM MODELS (10 seeds)
# ------------------------------------------------------------
print("\n[4] Loading CNN-LSTM models...")
cnn_models = {}
for seed in SEEDS:
    model_path = os.path.join(CNN_MODEL_DIR, f"cnn_lstm_seed_{seed}.pt")
    if os.path.exists(model_path):
        model = CNNLSTMFusion(n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        cnn_models[seed] = model
        print(f"   Seed {seed}: loaded")
    else:
        print(f"   ⚠️ Seed {seed}: model not found")
        cnn_models[seed] = None

available_seeds = [s for s in SEEDS if cnn_models[s] is not None]
if len(available_seeds) == 0:
    print("❌ No CNN-LSTM models found.")
    exit(1)

# ------------------------------------------------------------
# 6. GET CNN-LSTM PROBABILITIES
# ------------------------------------------------------------
def get_cnn_probs(model, X_seq, X_fus, batch_size=128):
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(X_seq), batch_size):
            batch_seq = torch.tensor(X_seq[i:i+batch_size], dtype=torch.float32).to(DEVICE)
            batch_fus = torch.tensor(X_fus[i:i+batch_size], dtype=torch.float32).to(DEVICE)
            out = model(batch_seq, batch_fus)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs)

# Class order alignment
xgb_classes = label_encoder.classes_
cnn_class_to_idx = {cls: i for i, cls in enumerate(class_names)}
cnn_order = [cnn_class_to_idx[cls] for cls in xgb_classes]

# ------------------------------------------------------------
# 7. COMPUTE ENSEMBLE FOR EACH SEED
# ------------------------------------------------------------
print("\n[5] Computing ensemble predictions...")
results = []
xgb_scores, cnn_scores, ensemble_scores = [], [], []

for seed in available_seeds:
    print(f"\nSeed {seed}:")
    
    # CNN-LSTM
    cnn_proba = get_cnn_probs(cnn_models[seed], X_seq_test, X_fus_test)
    cnn_proba_reordered = cnn_proba[:, cnn_order]
    cnn_pred_enc = cnn_proba_reordered.argmax(axis=1)
    cnn_f1 = f1_score(y_test_enc, cnn_pred_enc, average='macro')
    
    # Ensemble
    ensemble_proba = 0.5 * xgb_proba + 0.5 * cnn_proba_reordered
    ensemble_pred_enc = ensemble_proba.argmax(axis=1)
    ensemble_f1 = f1_score(y_test_enc, ensemble_pred_enc, average='macro')
    
    improvement = ensemble_f1 - xgb_f1
    
    print(f"   XGBoost:    {xgb_f1:.4f}")
    print(f"   CNN-LSTM:   {cnn_f1:.4f}")
    print(f"   Ensemble:   {ensemble_f1:.4f} (improvement: {improvement:+.4f})")
    
    xgb_scores.append(xgb_f1)
    cnn_scores.append(cnn_f1)
    ensemble_scores.append(ensemble_f1)
    results.append({'seed': seed, 'xgb_f1': xgb_f1, 'cnn_f1': cnn_f1, 'ensemble_f1': ensemble_f1, 'improvement': improvement})

# ------------------------------------------------------------
# 8. SUMMARY
# ------------------------------------------------------------
print("\n" + "="*70)
print("ENSEMBLE VALIDATION SUMMARY")
print("="*70)

xgb_mean, xgb_std = np.mean(xgb_scores), np.std(xgb_scores)
cnn_mean, cnn_std = np.mean(cnn_scores), np.std(cnn_scores)
ensemble_mean, ensemble_std = np.mean(ensemble_scores), np.std(ensemble_scores)

print(f"\nXGBoost mean:      {xgb_mean:.4f} ± {xgb_std:.4f}")
print(f"CNN-LSTM mean:     {cnn_mean:.4f} ± {cnn_std:.4f}")
print(f"Ensemble mean:     {ensemble_mean:.4f} ± {ensemble_std:.4f}")
print(f"Mean improvement:  {ensemble_mean - xgb_mean:+.4f}")

beats_count = sum(1 for e, x in zip(ensemble_scores, xgb_scores) if e > x)
print(f"\nEnsemble beats XGBoost in {beats_count}/{len(xgb_scores)} seeds")

if len(ensemble_scores) >= 2:
    W, p = wilcoxon(ensemble_scores, xgb_scores, alternative='greater')
    print(f"Wilcoxon test: W={W:.1f}, p={p:.5f}")

# ------------------------------------------------------------
# 9. DECISION
# ------------------------------------------------------------
print("\n" + "="*70)
print("FLAGSHIP MODEL DECISION")
print("="*70)

if ensemble_mean > xgb_mean and beats_count >= 8:
    print("✅ ENSEMBLE is the flagship model!")
    flagship = "Ensemble"
elif ensemble_mean > xgb_mean and beats_count >= 5:
    print("⚠️ Ensemble beats on average but inconsistently.")
    flagship = "XGBoost"
else:
    print("❌ Ensemble does NOT reliably beat XGBoost.")
    flagship = "XGBoost"

print(f"\n   → FLAGSHIP: {flagship}")

# ------------------------------------------------------------
# 10. SAVE
# ------------------------------------------------------------
pd.DataFrame(results).to_csv(os.path.join(PROJECT_ROOT, "05_results/ensemble_10seeds_results.csv"), index=False)
print("\n✅ Results saved.")
