#!/usr/bin/env python3
# ensemble_check.py
# Quick ensemble of XGBoost + stabilized CNN-LSTM.
# Checks complementarity first; if complementary, averages probabilities.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import TensorDataset, DataLoader
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion
from cnn_lstm_train_stabilized import train_cnn_lstm_stabilized

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# Data paths (corrected)
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Model paths
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("\n[1] Loading data...")
split_a = np.load(SPLIT_PATH, allow_pickle=True)
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']

# Features for XGBoost (144 features)
df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
X_all = df[feature_cols].values
y_all = df['fault_type'].values

# Split indices
idx_train = split_a['idx_train']
idx_val = split_a['idx_val']
idx_test = split_a['idx_test']

X_train = X_all[idx_train]
y_train = y_all[idx_train]
X_val = X_all[idx_val]
y_val = y_all[idx_val]
X_test = X_all[idx_test]
y_test = y_all[idx_test]

# Sequences for CNN-LSTM
X_seq_train = X_seq_all[idx_train]
X_seq_val = X_seq_all[idx_val]
X_seq_test = X_seq_all[idx_test]

# Fusion features (tracking_error columns 96-126)
te_start, te_end = 96, 126
X_fus_train = X_train[:, te_start:te_end]
X_fus_val = X_val[:, te_start:te_end]
X_fus_test = X_test[:, te_start:te_end]

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
print(f"Features: {X_train.shape[1]}, Sequence shape: {X_seq_train.shape}")

# Load label map
label_map = joblib.load(LABEL_MAP_PATH)
inv_map = {v: k for k, v in label_map.items()}
class_names = list(label_map.keys())
print(f"Classes: {class_names}")

# ------------------------------------------------------------
# 3. LOAD XGBOOST MODEL AND SCALE DATA
# ------------------------------------------------------------
print("\n[2] Loading XGBoost model...")
xgb_model = joblib.load(XGB_MODEL_PATH)
print("   XGBoost model loaded.")

# --- FIX: Fit LabelEncoder for XGBoost predictions ---
label_encoder = LabelEncoder()
label_encoder.fit(y_train)  # y_train contains string labels

# Fit scaler on training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Get XGBoost predictions (integers) and convert to strings
xgb_pred_encoded = xgb_model.predict(X_test_scaled)
xgb_pred = label_encoder.inverse_transform(xgb_pred_encoded)  # convert to strings
xgb_proba = xgb_model.predict_proba(X_test_scaled)
xgb_f1 = f1_score(y_test, xgb_pred, average='macro')
print(f"   XGBoost Test Macro F1: {xgb_f1:.4f}")

# ------------------------------------------------------------
# 4. TRAIN CNN-LSTM (stabilized, single seed)
# ------------------------------------------------------------
print("\n[3] Training CNN-LSTM with stabilization (single seed)...")
torch.manual_seed(42)
np.random.seed(42)

# DataLoaders
def make_loader(X_seq, X_fus, y, batch_size=64, shuffle=True):
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

train_loader = make_loader(X_seq_train, X_fus_train, y_train, shuffle=True)
val_loader = make_loader(X_seq_val, X_fus_val, y_val, shuffle=False)
test_loader = make_loader(X_seq_test, X_fus_test, y_test, batch_size=128, shuffle=False)

model = CNNLSTMFusion(n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)

# Stabilized training
model, best_val_f1, best_val_loss = train_cnn_lstm_stabilized(
    model, train_loader, val_loader, DEVICE,
    epochs=60, patience=10, lr=5e-4, weight_decay=1e-4, clip_norm=1.0,
    verbose=True
)

# Get CNN-LSTM predictions and probabilities
model.eval()
cnn_probs = []
with torch.no_grad():
    for x_seq, x_fus, _ in test_loader:
        x_seq, x_fus = x_seq.to(DEVICE), x_fus.to(DEVICE)
        out = model(x_seq, x_fus)
        probs = torch.softmax(out, dim=1).cpu().numpy()
        cnn_probs.append(probs)
cnn_proba = np.vstack(cnn_probs)
cnn_pred_encoded = np.argmax(cnn_proba, axis=1)
cnn_pred = [inv_map[i] for i in cnn_pred_encoded]
cnn_f1 = f1_score(y_test, cnn_pred, average='macro')
print(f"   CNN-LSTM Test Macro F1: {cnn_f1:.4f}")

# ------------------------------------------------------------
# 5. PER-CLASS COMPLEMENTARITY CHECK
# ------------------------------------------------------------
print("\n[4] Checking complementarity (per-class F1)...")
def per_class_f1(y_true, y_pred, class_names):
    f1s = {}
    for cls in class_names:
        y_true_bin = [1 if l == cls else 0 for l in y_true]
        y_pred_bin = [1 if l == cls else 0 for l in y_pred]
        f1 = f1_score(y_true_bin, y_pred_bin)
        f1s[cls] = f1
    return f1s

xgb_per_class = per_class_f1(y_test, xgb_pred, class_names)
cnn_per_class = per_class_f1(y_test, cnn_pred, class_names)

print("\n   Per-class F1:")
print(f"   {'Class':<12} {'XGBoost':>10} {'CNN-LSTM':>10} {'Better':>10}")
better_count = 0
for cls in class_names:
    x = xgb_per_class[cls]
    c = cnn_per_class[cls]
    better = "XGB" if x > c else ("CNN" if c > x else "tie")
    if x != c:
        better_count += 1
    print(f"   {cls:<12} {x:>10.4f} {c:>10.4f} {better:>10}")

print(f"\n   Number of classes where one model beats the other: {better_count} / {len(class_names)}")

# ------------------------------------------------------------
# 6. ENSEMBLE (probability averaging)
# ------------------------------------------------------------
print("\n[5] Building ensemble (average probabilities)...")

# XGBoost probabilities are in the order of label_encoder.classes_
# CNN probabilities are in label_map order (which is sorted)
# We need to reorder CNN to match XGBoost's order
xgb_classes = label_encoder.classes_
# Create mapping from class name to CNN index
cnn_class_to_idx = {cls: i for i, cls in enumerate(class_names)}
cnn_order = [cnn_class_to_idx[cls] for cls in xgb_classes]
cnn_proba_reordered = cnn_proba[:, cnn_order]

# Ensemble: average probabilities
ensemble_proba = 0.5 * xgb_proba + 0.5 * cnn_proba_reordered
ensemble_pred_encoded = np.argmax(ensemble_proba, axis=1)
ensemble_pred = [xgb_classes[i] for i in ensemble_pred_encoded]
ensemble_f1 = f1_score(y_test, ensemble_pred, average='macro')
print(f"   Ensemble Macro F1: {ensemble_f1:.4f}")

print("\n   Comparison:")
print(f"   XGBoost            : {xgb_f1:.4f}")
print(f"   CNN-LSTM           : {cnn_f1:.4f}")
print(f"   Ensemble (avg prob): {ensemble_f1:.4f}")

if ensemble_f1 > max(xgb_f1, cnn_f1):
    print("   ✅ Ensemble beats both individual models!")
elif ensemble_f1 > min(xgb_f1, cnn_f1):
    print("   ⚠️ Ensemble beats the worse model but not the best.")
else:
    print("   ❌ Ensemble underperforms both individual models.")

# Save results
results_df = pd.DataFrame({
    'Model': ['XGBoost', 'CNN-LSTM', 'Ensemble'],
    'Macro_F1': [xgb_f1, cnn_f1, ensemble_f1]
})
results_df.to_csv(os.path.join(PROJECT_ROOT, "05_results/ensemble_results.csv"), index=False)
print("\n   Results saved to 05_results/ensemble_results.csv")
