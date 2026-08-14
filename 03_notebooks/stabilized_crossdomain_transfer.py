#!/usr/bin/env python3
# stabilized_crossdomain_transfer.py (FIXED)
# Cross-domain transfer for stabilized CNN-LSTM.
# Uses indices from feature matrix to filter to shared classes.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import f1_score, classification_report
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion
from cnn_lstm_train_stabilized import train_cnn_lstm_stabilized

# Try importing CORAL
try:
    from coral import coral_transform
    HAS_CORAL = True
except ImportError:
    HAS_CORAL = False
    print("⚠️ CORAL not found. Running without CORAL only.")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# Use the feature matrix to get indices
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Output path
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "05_results/stabilized_crossdomain_transfer.csv")
OUTPUT_TXT = os.path.join(PROJECT_ROOT, "05_results/stabilized_crossdomain_transfer_summary.txt")

# Shared classes (only these exist in real robot data)
SHARED_CLASSES = ['drift', 'none', 'payload']

# Number of seeds
N_SEEDS = 5
SEEDS = list(range(N_SEEDS))

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ------------------------------------------------------------
# 2. LOAD DATA AND FILTER TO SHARED CLASSES
# ------------------------------------------------------------
print("\n[1] Loading data and filtering to shared classes...")

# Load feature matrix
df = pd.read_parquet(FEATURES_PATH)
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]
X_all = df[feature_cols].values
y_all = df['fault_type'].values

# Get indices for sim and real for shared classes
sim_mask = (df['source'] == 'simulation_downsampled') & (df['fault_type'].isin(SHARED_CLASSES))
real_mask = (df['source'] == 'real_ur5_rtde') & (df['fault_type'].isin(SHARED_CLASSES))

sim_indices = df[sim_mask].index.values
real_indices = df[real_mask].index.values

X_sim = X_all[sim_indices]
y_sim = y_all[sim_indices]
X_real = X_all[real_indices]
y_real = y_all[real_indices]

print(f"   Simulation (train): {len(X_sim)} windows")
print(f"   Real (test):        {len(X_real)} windows")
print(f"   Classes: {SHARED_CLASSES}")

# Load sequences
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']
X_seq_sim = X_seq_all[sim_indices]
X_seq_real = X_seq_all[real_indices]
print(f"   X_seq_sim shape: {X_seq_sim.shape}")
print(f"   X_seq_real shape: {X_seq_real.shape}")

# Fusion features: tracking_error columns (96-126)
te_start, te_end = 96, 126
X_fus_sim = X_sim[:, te_start:te_end]
X_fus_real = X_real[:, te_start:te_end]
print(f"   Fusion features: {X_fus_sim.shape[1]}")

# Label encoding for training (map class names to indices)
class_to_idx = {cls: i for i, cls in enumerate(SHARED_CLASSES)}
y_sim_idx = np.array([class_to_idx[l] for l in y_sim])
y_real_idx = np.array([class_to_idx[l] for l in y_real])

# ------------------------------------------------------------
# 3. HELPER: DataLoaders
# ------------------------------------------------------------
def make_loader(X_seq, X_fus, y, batch_size=64, shuffle=True):
    """Create DataLoader with integer labels."""
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# ------------------------------------------------------------
# 4. HELPER: Train CNN-LSTM on Simulation Data
# ------------------------------------------------------------
def train_cnn_lstm_transfer(X_seq_train, X_fus_train, y_train, seed):
    """Train CNN-LSTM on simulation data with stabilization."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Split training data into train/val (85/15)
    from sklearn.model_selection import train_test_split
    X_seq_tr, X_seq_val, y_tr, y_val = train_test_split(
        X_seq_train, y_train, test_size=0.15, random_state=seed, stratify=y_train
    )
    X_fus_tr, X_fus_val = train_test_split(
        X_fus_train, test_size=0.15, random_state=seed, stratify=y_train
    )
    
    train_loader = make_loader(X_seq_tr, X_fus_tr, y_tr, batch_size=64, shuffle=True)
    val_loader = make_loader(X_seq_val, X_fus_val, y_val, batch_size=64, shuffle=False)
    
    model = CNNLSTMFusion(n_channels=30, n_fusion_features=30, n_classes=len(SHARED_CLASSES)).to(DEVICE)
    
    # Use shared stabilized training function
    model, best_val_f1, best_val_loss = train_cnn_lstm_stabilized(
        model, train_loader, val_loader, DEVICE,
        epochs=60, patience=10, lr=5e-4, weight_decay=1e-4, clip_norm=1.0,
        verbose=False
    )
    
    return model

# ------------------------------------------------------------
# 5. HELPER: Evaluate on Real Robot
# ------------------------------------------------------------
def evaluate_transfer(model, X_seq_test, X_fus_test, y_test_idx, y_test_names):
    """
    Evaluate model on real robot data.
    y_test_idx: integer labels for DataLoader
    y_test_names: string labels for classification report
    """
    test_loader = make_loader(X_seq_test, X_fus_test, y_test_idx, batch_size=128, shuffle=False)
    
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x_seq, x_fus, _ in test_loader:
            x_seq, x_fus = x_seq.to(DEVICE), x_fus.to(DEVICE)
            out = model(x_seq, x_fus)
            preds = out.argmax(1).cpu().numpy()
            all_preds.extend(preds)
    
    # Convert predictions back to class names
    pred_names = [SHARED_CLASSES[p] for p in all_preds]
    
    macro_f1 = f1_score(y_test_names, pred_names, average='macro')
    return macro_f1, pred_names

# ------------------------------------------------------------
# 6. RUN EXPERIMENT: WITHOUT CORAL
# ------------------------------------------------------------
print("\n" + "="*70)
print("[2] Running without CORAL...")
print("="*70)

results = []

# Scale features for CNN-LSTM (fit on simulation only)
scaler = StandardScaler()
X_fus_sim_scaled = scaler.fit_transform(X_fus_sim)
X_fus_real_scaled = scaler.transform(X_fus_real)

for seed in SEEDS:
    print(f"\nSeed {seed}:")
    
    # Train on simulation
    model = train_cnn_lstm_transfer(X_seq_sim, X_fus_sim_scaled, y_sim_idx, seed)
    
    # Evaluate on real robot
    f1, preds = evaluate_transfer(model, X_seq_real, X_fus_real_scaled, y_real_idx, y_real)
    
    results.append({
        'condition': 'No CORAL',
        'seed': seed,
        'transfer_f1': f1
    })
    
    print(f"   Transfer F1: {f1:.4f}")

# ------------------------------------------------------------
# 7. RUN EXPERIMENT: WITH CORAL
# ------------------------------------------------------------
print("\n" + "="*70)
print("[3] Running with CORAL...")
print("="*70)

if HAS_CORAL:
    print("   Applying CORAL to simulation features...")
    
    # Apply CORAL on the scaled features
    X_fus_sim_aligned = coral_transform(X_fus_sim_scaled, X_fus_real_scaled)
    
    for seed in SEEDS:
        print(f"\nSeed {seed}:")
        
        # Train on simulation with aligned features
        model = train_cnn_lstm_transfer(X_seq_sim, X_fus_sim_aligned, y_sim_idx, seed)
        
        # Evaluate on real robot (using real features)
        f1, preds = evaluate_transfer(model, X_seq_real, X_fus_real_scaled, y_real_idx, y_real)
        
        results.append({
            'condition': 'With CORAL',
            'seed': seed,
            'transfer_f1': f1
        })
        
        print(f"   Transfer F1: {f1:.4f}")
else:
    print("   ⚠️ Skipping CORAL (module not found)")

# ------------------------------------------------------------
# 8. SUMMARY
# ------------------------------------------------------------
print("\n" + "="*70)
print("CROSS-DOMAIN TRANSFER SUMMARY")
print("="*70)

df_results = pd.DataFrame(results)
summary = df_results.groupby('condition')['transfer_f1'].agg(['mean', 'std', 'min', 'max', 'count'])
print("\nSummary by condition:")
print(summary)

print("\nPer-seed results:")
print(df_results.pivot(index='seed', columns='condition', values='transfer_f1'))

# ------------------------------------------------------------
# 9. COMPARE AGAINST XGBoost
# ------------------------------------------------------------
print("\n" + "="*70)
print("COMPARISON AGAINST XGBoost (Cross-Domain)")
print("="*70)

XGB_NO_CORAL = 0.585
XGB_WITH_CORAL = 0.469

cnn_no_coral_mean = df_results[df_results['condition'] == 'No CORAL']['transfer_f1'].mean()
cnn_no_coral_std = df_results[df_results['condition'] == 'No CORAL']['transfer_f1'].std()
cnn_with_coral_mean = df_results[df_results['condition'] == 'With CORAL']['transfer_f1'].mean() if HAS_CORAL else None
cnn_with_coral_std = df_results[df_results['condition'] == 'With CORAL']['transfer_f1'].std() if HAS_CORAL else None

print(f"\nXGBoost (No CORAL):  {XGB_NO_CORAL:.4f}")
print(f"CNN-LSTM (No CORAL): {cnn_no_coral_mean:.4f} ± {cnn_no_coral_std:.4f}")
print(f"Difference:          {cnn_no_coral_mean - XGB_NO_CORAL:+.4f}")

if HAS_CORAL:
    print(f"\nXGBoost (With CORAL): {XGB_WITH_CORAL:.4f}")
    print(f"CNN-LSTM (With CORAL): {cnn_with_coral_mean:.4f} ± {cnn_with_coral_std:.4f}")
    print(f"Difference:            {cnn_with_coral_mean - XGB_WITH_CORAL:+.4f}")

best_condition = 'No CORAL'
best_mean = cnn_no_coral_mean
if HAS_CORAL and cnn_with_coral_mean > cnn_no_coral_mean:
    best_condition = 'With CORAL'
    best_mean = cnn_with_coral_mean

print(f"\nBest CNN-LSTM condition: {best_condition}")
print(f"Best CNN-LSTM mean:       {best_mean:.4f}")

if best_mean > XGB_NO_CORAL:
    print(f"\n✅ CNN-LSTM beats XGBoost on cross-domain transfer!")
    print(f"   CNN-LSTM: {best_mean:.4f} vs XGBoost: {XGB_NO_CORAL:.4f}")
    print(f"   Improvement: {best_mean - XGB_NO_CORAL:+.4f}")
else:
    print(f"\n⚠️ CNN-LSTM does NOT beat XGBoost on cross-domain transfer.")
    print(f"   CNN-LSTM: {best_mean:.4f} vs XGBoost: {XGB_NO_CORAL:.4f}")
    print(f"   Gap: {XGB_NO_CORAL - best_mean:.4f}")

# ------------------------------------------------------------
# 10. SAVE RESULTS
# ------------------------------------------------------------
print("\n[4] Saving results...")

df_results.to_csv(OUTPUT_CSV, index=False)
print(f"   ✅ Results saved to {OUTPUT_CSV}")

with open(OUTPUT_TXT, 'w') as f:
    f.write("="*70 + "\n")
    f.write("STABILIZED CNN-LSTM CROSS-DOMAIN TRANSFER\n")
    f.write("="*70 + "\n\n")
    f.write(f"Seeds: {N_SEEDS}\n\n")
    f.write("Summary by condition:\n")
    f.write(summary.to_string() + "\n\n")
    f.write("Comparison with XGBoost:\n")
    f.write(f"  XGBoost (No CORAL):  {XGB_NO_CORAL:.4f}\n")
    f.write(f"  CNN-LSTM (No CORAL): {cnn_no_coral_mean:.4f} ± {cnn_no_coral_std:.4f}\n")
    f.write(f"  Difference:          {cnn_no_coral_mean - XGB_NO_CORAL:+.4f}\n\n")
    if HAS_CORAL:
        f.write(f"  XGBoost (With CORAL): {XGB_WITH_CORAL:.4f}\n")
        f.write(f"  CNN-LSTM (With CORAL): {cnn_with_coral_mean:.4f} ± {cnn_with_coral_std:.4f}\n")
        f.write(f"  Difference:            {cnn_with_coral_mean - XGB_WITH_CORAL:+.4f}\n\n")
    f.write(f"Best CNN-LSTM condition: {best_condition}\n")
    f.write(f"Best CNN-LSTM mean:       {best_mean:.4f}\n")
    if best_mean > XGB_NO_CORAL:
        f.write(f"\n✅ CNN-LSTM beats XGBoost on cross-domain transfer!\n")
        f.write(f"   Improvement: {best_mean - XGB_NO_CORAL:+.4f}\n")
    else:
        f.write(f"\n⚠️ CNN-LSTM does NOT beat XGBoost on cross-domain transfer.\n")
        f.write(f"   Gap: {XGB_NO_CORAL - best_mean:.4f}\n")

print(f"   ✅ Summary saved to {OUTPUT_TXT}")

print("\n" + "="*70)
print("✅ CROSS-DOMAIN TRANSFER COMPLETE")
print("="*70)
