#!/usr/bin/env python3
# cnn_lstm_crossdomain_transfer.py -- CNN-LSTM cross-domain transfer on CORRECTED DATA
# Filters to 3 shared classes (drift, none, payload), trains on simulation, tests on real.
#
# FIX: Uses the feature matrix to get row indices, then slices sequences.
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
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

# Paths to corrected data
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

MODEL_OUT_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_crossdomain_corrected.pt")

# Shared classes (only these exist in real robot data)
SHARED_CLASSES = ['drift', 'none', 'payload']

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("="*70)
print("CNN-LSTM CROSS-DOMAIN TRANSFER (CORRECTED DATA)")
print("="*70)

# Load feature matrix (corrected)
print("\n[1] Loading feature matrix...")
df = pd.read_parquet(FEATURES_PATH)
print(f"   Feature matrix shape: {df.shape}")

# Load sequences
print("\n[2] Loading sequences...")
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']  # shape: (n_windows, 125, 30)
print(f"   Sequences shape: {X_seq_all.shape}")

# Verify alignment: sequence count must equal feature matrix rows
assert X_seq_all.shape[0] == len(df), "Sequence count doesn't match feature matrix!"

# Load label map
label_map = joblib.load(LABEL_MAP_PATH)
print(f"✅ Loaded label map: {label_map}")

# ------------------------------------------------------------
# 3. FILTER TO SHARED CLASSES AND SPLIT BY SOURCE
# ------------------------------------------------------------
print("\n" + "="*70)
print("FILTERING TO SHARED CLASSES")
print("="*70)

# Get masks
sim_mask = (df['source'] == 'simulation_downsampled') & (df['fault_type'].isin(SHARED_CLASSES))
real_mask = (df['source'] == 'real_ur5_rtde') & (df['fault_type'].isin(SHARED_CLASSES))

# Get indices
sim_indices = df[sim_mask].index.values
real_indices = df[real_mask].index.values

# Features
feature_cols = [c for c in df.columns if c not in ['label', 'fault_type', 'severity', 'source', 'source_file']]

X_sim = df.loc[sim_indices, feature_cols].values
y_sim = df.loc[sim_indices, 'fault_type'].values
X_real = df.loc[real_indices, feature_cols].values
y_real = df.loc[real_indices, 'fault_type'].values

# Sequences
X_seq_sim = X_seq_all[sim_indices]
X_seq_real = X_seq_all[real_indices]

print(f"   Simulation (train): {len(X_sim)} windows")
print(f"   Real (test):        {len(X_real)} windows")
print(f"   Classes: {SHARED_CLASSES}")

# Map labels to indices for shared classes
label_to_idx = {name: i for i, name in enumerate(SHARED_CLASSES)}
y_sim_idx = np.array([label_to_idx[l] for l in y_sim])
y_real_idx = np.array([label_to_idx[l] for l in y_real])

# ------------------------------------------------------------
# 4. CREATE TRAIN/VAL SPLIT FROM SIMULATION DATA
# ------------------------------------------------------------
print("\n" + "="*70)
print("CREATING TRAIN/VAL SPLIT")
print("="*70)

X_seq_train, X_seq_val, y_train, y_val = train_test_split(
    X_seq_sim, y_sim_idx, test_size=0.15, random_state=42, stratify=y_sim_idx
)

# Fusion features: tracking_error columns (96-126)
te_start, te_end = 96, 126
X_fus_sim = X_sim[:, te_start:te_end]
X_fus_train, X_fus_val = train_test_split(
    X_fus_sim, test_size=0.15, random_state=42, stratify=y_sim_idx
)
X_fus_real = X_real[:, te_start:te_end]

print(f"   Train: {len(X_seq_train)}")
print(f"   Val:   {len(X_seq_val)}")

# ------------------------------------------------------------
# 5. CREATE DATA LOADERS
# ------------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Using device: {device}")

def make_loader(X_seq, X_fusion, y, batch_size, shuffle):
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fusion, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

batch_size = 64
train_loader = make_loader(X_seq_train, X_fus_train, y_train, batch_size, True)
val_loader = make_loader(X_seq_val, X_fus_val, y_val, batch_size, False)
test_loader = make_loader(X_seq_real, X_fus_real, y_real_idx, batch_size, False)

print(f"   Train batches: {len(train_loader)}")
print(f"   Val batches:   {len(val_loader)}")
print(f"   Test batches:  {len(test_loader)}")

# ------------------------------------------------------------
# 6. TRAIN MODEL ON SIMULATION ONLY
# ------------------------------------------------------------
print("\n" + "="*70)
print("TRAINING CNN-LSTM ON SIMULATION ONLY")
print("="*70)

model = CNNLSTMFusion(
    n_channels=30,
    n_fusion_features=30,
    n_classes=len(SHARED_CLASSES)
).to(device)

print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")

optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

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
        torch.save(model.state_dict(), MODEL_OUT_PATH)
    else:
        counter += 1
        if counter >= patience:
            print(f"   Early stopping at epoch {epoch}")
            break
    
    if epoch % 10 == 0:
        print(f"   Epoch {epoch}: val_loss={avg_val_loss:.4f}")

print(f"✅ Best model saved to: {MODEL_OUT_PATH}")

# ------------------------------------------------------------
# 7. EVALUATE ON REAL ROBOT
# ------------------------------------------------------------
print("\n" + "="*70)
print("EVALUATING ON REAL ROBOT (CROSS-DOMAIN)")
print("="*70)

# Load best model
model.load_state_dict(torch.load(MODEL_OUT_PATH))
model.eval()

all_preds = []
with torch.no_grad():
    for x_seq, x_fus, y in test_loader:
        x_seq, x_fus = x_seq.to(device), x_fus.to(device)
        preds = model(x_seq, x_fus).argmax(1).cpu().numpy()
        all_preds.extend(preds)

# Convert predictions back to class names
pred_labels = [SHARED_CLASSES[p] for p in all_preds]
true_labels = [SHARED_CLASSES[l] for l in y_real_idx]

macro_f1 = f1_score(true_labels, pred_labels, average='macro')
acc = accuracy_score(true_labels, pred_labels)

print(f"\n✅ Transfer Results:")
print(f"   Macro F1: {macro_f1:.4f}")
print(f"   Accuracy: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(true_labels, pred_labels))

# ------------------------------------------------------------
# 8. SAVE RESULTS
# ------------------------------------------------------------
results_path = os.path.join(PROJECT_ROOT, "05_results/cnn_lstm_transfer_corrected.csv")
results_df = pd.DataFrame([{
    'model': 'CNN-LSTM',
    'transfer_macro_f1': macro_f1,
    'transfer_accuracy': acc,
    'classes': str(SHARED_CLASSES)
}])
results_df.to_csv(results_path, index=False)
print(f"\n✅ Results saved to: {results_path}")

print("\n" + "="*70)
print("✅ CROSS-DOMAIN TRANSFER COMPLETE")
