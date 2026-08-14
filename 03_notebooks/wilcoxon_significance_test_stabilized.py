#!/usr/bin/env python3
# wilcoxon_significance_test_stabilized.py
# Two 10-seed Wilcoxon tests with stabilization.
# Test A: full model vs TE-raw-only
# Test B: full model vs no-TE-anywhere
# Uses corrected data and stabilized training (LR=5e-4, clip, cosine annealing).
# Uses shared training function from cnn_lstm_train_stabilized.py
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import numpy as np
import torch.nn as nn
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score
from torch.utils.data import TensorDataset, DataLoader
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion
from cnn_lstm_train_stabilized import train_cnn_lstm_stabilized

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "05_results/wilcoxon_stabilized.txt")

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

def make_loader(X_seq, X_fus, y, batch_size=64, shuffle=True):
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# ----- Variant selectors -----
def raw_all(X):
    return X
def raw_no_te(X):
    return np.concatenate([X[:, :, 0:18], X[:, :, 24:30]], axis=2)
def fus_all(X):
    return X[:, 0:144]
def fus_no_te(X):
    return np.hstack([X[:, 0:96], X[:, 126:144]])

# ----- Use validation from Split A -----
X_seq_val = X_seq_all[split_a['idx_val']]
X_fus_val = split_a['X_val']
y_val = split_a['y_val']

# ---------- Stabilized training for a given configuration ----------
def train_and_score(raw_fn, fus_fn, seed, batch_size_eval=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    X_seq_train = raw_fn(X_seq_all[split_a['idx_train']])
    X_seq_val_variant = raw_fn(X_seq_val)
    X_seq_test  = raw_fn(X_seq_all[split_a['idx_test']])
    
    X_fus_train = fus_fn(split_a['X_train'])
    X_fus_val_variant = fus_fn(X_fus_val)
    X_fus_test  = fus_fn(split_a['X_test'])
    
    n_channels = X_seq_train.shape[2]
    n_features = X_fus_train.shape[1]
    
    train_loader = make_loader(X_seq_train, X_fus_train, split_a['y_train'], batch_size=64, shuffle=True)
    val_loader   = make_loader(X_seq_val_variant, X_fus_val_variant, y_val, batch_size=64, shuffle=False)
    test_loader  = make_loader(X_seq_test, X_fus_test, split_a['y_test'], batch_size=128, shuffle=False)
    
    model = CNNLSTMFusion(n_channels=n_channels, n_fusion_features=n_features, n_classes=5).to(DEVICE)
    
    # Use shared stabilized training function
    model, best_val_f1, best_val_loss = train_cnn_lstm_stabilized(
        model, train_loader, val_loader, DEVICE,
        epochs=60, patience=10, lr=5e-4, weight_decay=1e-4, clip_norm=1.0,
        verbose=False
    )
    
    # Evaluate on test set (batched)
    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_seq_test), batch_size_eval):
            seq_batch = torch.tensor(X_seq_test[i:i+batch_size_eval], dtype=torch.float32).to(DEVICE)
            fus_batch = torch.tensor(X_fus_test[i:i+batch_size_eval], dtype=torch.float32).to(DEVICE)
            preds = model(seq_batch, fus_batch).argmax(1).cpu().numpy()
            all_preds.extend(preds)
    
    y_pred = np.array([inv_map[i] for i in all_preds])
    return f1_score(split_a['y_test'], y_pred, average='macro')

# ---------- Run 10 seeds ----------
print("\n[2] Running 10 seeds for each variant...")
N_SEEDS = 10
full_scores, te_raw_only_scores, no_te_scores = [], [], []

for seed in range(N_SEEDS):
    print(f"Seed {seed}...")
    full_scores.append(train_and_score(raw_all, fus_all, seed))
    te_raw_only_scores.append(train_and_score(raw_all, fus_no_te, seed))
    no_te_scores.append(train_and_score(raw_no_te, fus_no_te, seed))

# ---------- Wilcoxon tests ----------
W_a, p_a = wilcoxon(full_scores, te_raw_only_scores, alternative='greater')
W_b, p_b = wilcoxon(full_scores, no_te_scores, alternative='greater')

# ---------- Print and save ----------
print("\n[3] Wilcoxon results:")
print(f"Test A (Fusion): Full={np.mean(full_scores):.4f}±{np.std(full_scores):.4f}, TE-raw-only={np.mean(te_raw_only_scores):.4f}±{np.std(te_raw_only_scores):.4f}, W={W_a:.1f}, p={p_a:.5f} -> {'SIGNIFICANT' if p_a<0.05 else 'NOT SIGNIFICANT'}")
print(f"Test B (TE contribution): Full={np.mean(full_scores):.4f}±{np.std(full_scores):.4f}, No-TE={np.mean(no_te_scores):.4f}±{np.std(no_te_scores):.4f}, W={W_b:.1f}, p={p_b:.5f} -> {'SIGNIFICANT' if p_b<0.05 else 'NOT SIGNIFICANT'}")

with open(OUTPUT_PATH, 'w') as f:
    f.write("Wilcoxon tests (stabilized)\n")
    f.write(f"Test A (Fusion): W={W_a:.1f}, p={p_a:.5f}\n")
    f.write(f"Test B (TE contribution): W={W_b:.1f}, p={p_b:.5f}\n")
    f.write(f"Full mean: {np.mean(full_scores):.4f} ± {np.std(full_scores):.4f}\n")
    f.write(f"TE-raw-only mean: {np.mean(te_raw_only_scores):.4f} ± {np.std(te_raw_only_scores):.4f}\n")
    f.write(f"No-TE mean: {np.mean(no_te_scores):.4f} ± {np.std(no_te_scores):.4f}\n")

print(f"Results saved to {OUTPUT_PATH}")
