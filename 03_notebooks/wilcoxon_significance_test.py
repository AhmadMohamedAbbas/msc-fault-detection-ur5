#!/usr/bin/env python3
# wilcoxon_significance_test.py -- Two 10-seed Wilcoxon tests on CORRECTED DATA:
#   Test A: full model vs "TE in raw only"   (validates the FUSION architecture)
#   Test B: full model vs "no TE anywhere"   (validates TE's TOTAL contribution)
#
# CHANGES:
# 1. Loads corrected sequences and grouped split
# 2. Loads label_map from corrected training
# 3. Proper early stopping implemented
# 4. Outputs with _corrected suffix
#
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

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# --- CORRECTED DATA PATHS ---
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Output path
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "05_results/wilcoxon_corrected.txt")

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("="*70)
print("WILCOXON SIGNIFICANCE TESTS (CORRECTED DATA)")
print("="*70)

# Load sequences
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']
print(f"✅ Loaded sequences: {X_seq_all.shape}")

# Load split
split_a = np.load(SPLIT_PATH, allow_pickle=True)
print(f"✅ Loaded Split A: train={len(split_a['idx_train'])}, "
      f"val={len(split_a['idx_val'])}, test={len(split_a['idx_test'])}")

# Load label map
label_map = joblib.load(LABEL_MAP_PATH)
print(f"✅ Loaded label map: {label_map}")

inv_map = {v: k for k, v in label_map.items()}

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Using device: {device}")

# ------------------------------------------------------------
# 3. HELPER: Make DataLoader
# ------------------------------------------------------------
def make_loader(X_seq, X_fusion, y, batch_size, shuffle):
    """Create a DataLoader from sequences, fusion features, and labels."""
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fusion, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# ------------------------------------------------------------
# 4. DEFINITIONS (same as ablation study)
# ------------------------------------------------------------
def raw_all(X):
    return X

def raw_no_te(X):
    return np.concatenate([X[:, :, 0:18], X[:, :, 24:30]], axis=2)

def fus_all(X):
    return X[:, 0:144]

def fus_no_te(X):
    return np.hstack([X[:, 0:96], X[:, 126:144]])

# ------------------------------------------------------------
# 5. TRAINING FUNCTION
# ------------------------------------------------------------
def train_and_score(raw_fn, fus_fn, seed, batch_size_eval=64):
    """Train one variant with a specific random seed and return test macro F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Prepare data
    X_seq_train = raw_fn(X_seq_all[split_a['idx_train']])
    X_seq_val = raw_fn(X_seq_all[split_a['idx_val']])
    X_seq_test = raw_fn(X_seq_all[split_a['idx_test']])
    
    X_fus_train = fus_fn(split_a['X_train'])
    X_fus_val = fus_fn(split_a['X_val'])
    X_fus_test = fus_fn(split_a['X_test'])
    
    n_channels = X_seq_train.shape[2]
    n_features = X_fus_train.shape[1]
    
    # Create loaders
    train_loader = make_loader(X_seq_train, X_fus_train, split_a['y_train'], 64, True)
    val_loader = make_loader(X_seq_val, X_fus_val, split_a['y_val'], 64, False)
    
    # Initialize model
    model = CNNLSTMFusion(
        n_channels=n_channels,
        n_fusion_features=n_features,
        n_classes=5
    ).to(device)
    
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    # Train with early stopping
    best_val_loss = float('inf')
    patience = 10
    counter = 0
    
    for epoch in range(60):
        # Training
        model.train()
        for x_seq, x_fus, y in train_loader:
            x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
            optimiser.zero_grad()
            loss = criterion(model(x_seq, x_fus), y)
            loss.backward()
            optimiser.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_seq, x_fus, y in val_loader:
                x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
                val_loss += criterion(model(x_seq, x_fus), y).item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break
    
    # Evaluate on test set
    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_seq_test), batch_size_eval):
            bs = torch.tensor(X_seq_test[i:i+batch_size_eval], dtype=torch.float32).to(device)
            bf = torch.tensor(X_fus_test[i:i+batch_size_eval], dtype=torch.float32).to(device)
            all_preds.extend(model(bs, bf).argmax(1).cpu().numpy())
    
    y_pred = np.array([inv_map[i] for i in all_preds])
    return f1_score(split_a['y_test'], y_pred, average='macro')

# ------------------------------------------------------------
# 6. RUN 10 SEEDS FOR EACH VARIANT
# ------------------------------------------------------------
print("\n" + "="*70)
print("RUNNING 10 SEEDS FOR EACH VARIANT")
print("="*70)
print("⏱️ This will take ~2-3 hours on GPU, longer on CPU.\n")

full_scores = []
te_raw_only_scores = []
no_te_scores = []

for seed in range(10):
    print(f"Seed {seed}...")
    full_scores.append(train_and_score(raw_all, fus_all, seed))
    te_raw_only_scores.append(train_and_score(raw_all, fus_no_te, seed))
    no_te_scores.append(train_and_score(raw_no_te, fus_no_te, seed))
    print(f"   Full: {full_scores[-1]:.4f}, TE-Raw-Only: {te_raw_only_scores[-1]:.4f}, No-TE: {no_te_scores[-1]:.4f}")

# ------------------------------------------------------------
# 7. WILCOXON TESTS
# ------------------------------------------------------------
print("\n" + "="*70)
print("WILCOXON TEST RESULTS")
print("="*70)

# Test A: Full vs TE-raw-only (fusion architecture)
W_a, p_a = wilcoxon(full_scores, te_raw_only_scores, alternative='greater')
print(f"\n[Test A -- Fusion Architecture]")
print(f"   Full model:         mean={np.mean(full_scores):.4f}, std={np.std(full_scores):.4f}")
print(f"   TE-raw-only:        mean={np.mean(te_raw_only_scores):.4f}, std={np.std(te_raw_only_scores):.4f}")
print(f"   Difference:         {np.mean(full_scores) - np.mean(te_raw_only_scores):.4f}")
print(f"   Wilcoxon W = {W_a:.1f}, p = {p_a:.5f}")
print(f"   → {'SIGNIFICANT (p<0.05)' if p_a < 0.05 else 'NOT SIGNIFICANT (p>=0.05)'}")

# Test B: Full vs No-TE-anywhere (TE total contribution)
W_b, p_b = wilcoxon(full_scores, no_te_scores, alternative='greater')
print(f"\n[Test B -- TE Total Contribution]")
print(f"   Full model:         mean={np.mean(full_scores):.4f}, std={np.std(full_scores):.4f}")
print(f"   No-TE-anywhere:     mean={np.mean(no_te_scores):.4f}, std={np.std(no_te_scores):.4f}")
print(f"   Difference:         {np.mean(full_scores) - np.mean(no_te_scores):.4f}")
print(f"   Wilcoxon W = {W_b:.1f}, p = {p_b:.5f}")
print(f"   → {'SIGNIFICANT (p<0.05)' if p_b < 0.05 else 'NOT SIGNIFICANT (p>=0.05)'}")

# ------------------------------------------------------------
# 8. SAVE RESULTS
# ------------------------------------------------------------
with open(OUTPUT_PATH, 'w') as f:
    f.write("="*70 + "\n")
    f.write("WILCOXON SIGNIFICANCE TESTS (CORRECTED DATA)\n")
    f.write("="*70 + "\n\n")
    
    f.write("Full model scores: " + ", ".join([f"{s:.4f}" for s in full_scores]) + "\n")
    f.write(f"Full mean: {np.mean(full_scores):.4f}, std: {np.std(full_scores):.4f}\n\n")
    
    f.write("TE-raw-only scores: " + ", ".join([f"{s:.4f}" for s in te_raw_only_scores]) + "\n")
    f.write(f"TE-raw-only mean: {np.mean(te_raw_only_scores):.4f}, std: {np.std(te_raw_only_scores):.4f}\n\n")
    
    f.write("No-TE-anywhere scores: " + ", ".join([f"{s:.4f}" for s in no_te_scores]) + "\n")
    f.write(f"No-TE mean: {np.mean(no_te_scores):.4f}, std: {np.std(no_te_scores):.4f}\n\n")
    
    f.write("="*70 + "\n")
    f.write(f"Test A (Fusion): W={W_a:.1f}, p={p_a:.5f} → {'SIGNIFICANT' if p_a < 0.05 else 'NOT SIGNIFICANT'}\n")
    f.write(f"Test B (TE contribution): W={W_b:.1f}, p={p_b:.5f} → {'SIGNIFICANT' if p_b < 0.05 else 'NOT SIGNIFICANT'}\n")

print(f"\n✅ Results saved to: {OUTPUT_PATH}")
