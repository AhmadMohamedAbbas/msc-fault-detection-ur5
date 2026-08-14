#!/usr/bin/env python3
# run_ablation_study_stabilized.py
# Factorial ablation: 6 variants, with stabilization (LR=5e-4, clip, cosine annealing)
# Uses shared training function from cnn_lstm_train_stabilized.py
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import TensorDataset, DataLoader
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion
from cnn_lstm_train_stabilized import train_cnn_lstm_stabilized

# ------------------------------------------------------------
# CONFIGURATION (corrected data paths)
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "table_4_9_ablation_study_stabilized.csv")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# Load data
print("\n[1] Loading corrected data...")
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']
split_a = np.load(SPLIT_PATH, allow_pickle=True)
label_map = joblib.load(LABEL_MAP_PATH)
inv_map = {v: k for k, v in label_map.items()}

print(f"   Sequences: {X_seq_all.shape}")
print(f"   Split A: train={len(split_a['idx_train'])}, val={len(split_a['idx_val'])}, test={len(split_a['idx_test'])}")

# Helper to create DataLoader (no sampler)
def make_loader(X_seq, X_fus, y, batch_size=64, shuffle=True):
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# ----- Variant definitions (same as before) -----
def raw_all(X):
    return X
def raw_no_te(X):
    return np.concatenate([X[:, :, 0:18], X[:, :, 24:30]], axis=2)
def raw_no_eepose(X):
    return X[:, :, 0:24]
def raw_js_only(X):
    return X[:, :, 0:18]
def fus_all(X):
    return X[:, 0:144]
def fus_no_te(X):
    return np.hstack([X[:, 0:96], X[:, 126:144]])
def fus_no_eepose(X):
    return X[:, 0:126]
def fus_time_freq(X):
    return X[:, 0:96]

VARIANTS = {
    'full_model': (raw_all, fus_all),
    'no_te_anywhere': (raw_no_te, fus_no_te),
    'te_raw_only': (raw_all, fus_no_te),
    'te_fusion_only': (raw_no_te, fus_all),
    'no_eepose_anywhere': (raw_no_eepose, fus_no_eepose),
    'no_te_no_eepose': (raw_js_only, fus_time_freq),
}

# ---------- Run ablation ----------
print("\n[2] Running 6 ablation variants with stabilization...")
results = []

# Use validation from Split A for early stopping
X_seq_val = X_seq_all[split_a['idx_val']]
X_fus_val = split_a['X_val']
y_val = split_a['y_val']

for name, (raw_fn, fus_fn) in VARIANTS.items():
    print(f"\n--- Variant: {name} ---")
    
    X_seq_train = raw_fn(X_seq_all[split_a['idx_train']])
    X_seq_val_variant = raw_fn(X_seq_val)
    X_seq_test  = raw_fn(X_seq_all[split_a['idx_test']])
    n_channels  = X_seq_train.shape[2]
    
    X_fus_train = fus_fn(split_a['X_train'])
    X_fus_val_variant = fus_fn(X_fus_val)
    X_fus_test  = fus_fn(split_a['X_test'])
    n_features  = X_fus_train.shape[1]
    
    train_loader = make_loader(X_seq_train, X_fus_train, split_a['y_train'], batch_size=64, shuffle=True)
    val_loader   = make_loader(X_seq_val_variant, X_fus_val_variant, y_val, batch_size=64, shuffle=False)
    test_loader  = make_loader(X_seq_test, X_fus_test, split_a['y_test'], batch_size=128, shuffle=False)
    
    model = CNNLSTMFusion(n_channels=n_channels, n_fusion_features=n_features, n_classes=5).to(DEVICE)
    
    # Use shared stabilized training function
    model, best_val_f1, best_val_loss = train_cnn_lstm_stabilized(
        model, train_loader, val_loader, DEVICE,
        epochs=60, patience=10, lr=5e-4, weight_decay=1e-4, clip_norm=1.0,
        verbose=True
    )
    
    # Evaluate on test set (batched)
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x_seq, x_fus, _ in test_loader:
            x_seq, x_fus = x_seq.to(DEVICE), x_fus.to(DEVICE)
            preds = model(x_seq, x_fus).argmax(1).cpu().numpy()
            all_preds.extend(preds)
    
    y_pred = np.array([inv_map[i] for i in all_preds])
    macro_f1 = f1_score(split_a['y_test'], y_pred, average='macro')
    print(f"   Macro F1 = {macro_f1:.4f} ({n_channels} raw, {n_features} fusion)")
    results.append({
        'variant': name,
        'n_channels': n_channels,
        'n_fusion_features': n_features,
        'macro_f1': macro_f1
    })

# Save
df = pd.DataFrame(results)
df['delta_vs_full'] = df['macro_f1'] - df.loc[df['variant']=='full_model', 'macro_f1'].values[0]
df.to_csv(OUTPUT_CSV, index=False)
print("\n[3] Results saved to", OUTPUT_CSV)
print(df.to_string(index=False))
