#!/usr/bin/env python3
# train_cnn_lstm_weighted.py
# Train CNN-LSTM with WeightedRandomSampler (sequence-data equivalent of SMOTE)
# This addresses the class imbalance issue identified by supervisor.
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score, classification_report
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

MODEL_OUT_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_weighted_corrected.pt")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "05_results/cnn_lstm_weighted_results.csv")

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("="*70)
print("CNN-LSTM TRAINING WITH WEIGHTED SAMPLER")
print("="*70)

seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']
print(f"✅ Loaded sequences: {X_seq_all.shape}")

split_a = np.load(SPLIT_PATH, allow_pickle=True)
print(f"✅ Loaded Split A: train={len(split_a['idx_train'])}, "
      f"val={len(split_a['idx_val'])}, test={len(split_a['idx_test'])}")

label_map = joblib.load(LABEL_MAP_PATH)
print(f"✅ Loaded label map: {label_map}")
inv_map = {v: k for k, v in label_map.items()}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Using device: {device}")

# ------------------------------------------------------------
# 3. CREATE DATA WITH WEIGHTED SAMPLER
# ------------------------------------------------------------
# Get sequences for train/val/test
X_seq_train = X_seq_all[split_a['idx_train']]
X_seq_val = X_seq_all[split_a['idx_val']]
X_seq_test = X_seq_all[split_a['idx_test']]

# Fusion features: tracking_error columns (96-126)
te_start, te_end = 96, 126
X_fus_train = split_a['X_train'][:, te_start:te_end]
X_fus_val = split_a['X_val'][:, te_start:te_end]
X_fus_test = split_a['X_test'][:, te_start:te_end]

y_train = split_a['y_train']
y_val = split_a['y_val']
y_test = split_a['y_test']

print(f"\n[1] Creating data loaders with WeightedRandomSampler...")

# Convert labels to indices for sampling
y_train_idx = np.array([label_map[l] for l in y_train])

# --- KEY FIX: Compute weights for each training sample ---
# Each sample gets weight = 1 / class_frequency
class_counts = np.bincount(y_train_idx)
class_weights = 1.0 / class_counts
sample_weights = class_weights[y_train_idx]

# Create sampler
sampler = WeightedRandomSampler(
    weights=torch.tensor(sample_weights, dtype=torch.float32),
    num_samples=len(sample_weights),
    replacement=True
)

print(f"   Class counts (train): {dict(zip(label_map.keys(), class_counts))}")
print(f"   Class weights: {dict(zip(label_map.keys(), class_weights))}")

# Create dataset and loaders
train_dataset = TensorDataset(
    torch.tensor(X_seq_train, dtype=torch.float32),
    torch.tensor(X_fus_train, dtype=torch.float32),
    torch.tensor(y_train_idx, dtype=torch.long)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    sampler=sampler,
    shuffle=False  # sampler handles shuffling
)

# Validation and test use standard loaders (no sampling)
def make_loader(X_seq, X_fus, y, batch_size):
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False)

val_loader = make_loader(X_seq_val, X_fus_val, y_val, 64)
test_loader = make_loader(X_seq_test, X_fus_test, y_test, 128)

print(f"   Train batches: {len(train_loader)}")
print(f"   Val batches:   {len(val_loader)}")
print(f"   Test batches:  {len(test_loader)}")

# ------------------------------------------------------------
# 4. TRAIN MODEL
# ------------------------------------------------------------
print("\n[2] Training CNN-LSTM with Weighted Sampler...")

model = CNNLSTMFusion(
    n_channels=30,
    n_fusion_features=30,
    n_classes=len(label_map)
).to(device)

print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")

optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()  # No class_weight needed - sampler handles it

best_val_loss = float('inf')
patience = 10
counter = 0

for epoch in range(60):
    # Training
    model.train()
    train_loss = 0.0
    for x_seq, x_fus, y in train_loader:
        x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
        optimiser.zero_grad()
        loss = criterion(model(x_seq, x_fus), y)
        loss.backward()
        optimiser.step()
        train_loss += loss.item()
    
    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for x_seq, x_fus, y in val_loader:
            x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
            val_loss += criterion(model(x_seq, x_fus), y).item()
    
    avg_train_loss = train_loss / len(train_loader)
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
        print(f"   Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}")

print(f"✅ Best model saved to: {MODEL_OUT_PATH}")

# ------------------------------------------------------------
# 5. EVALUATE
# ------------------------------------------------------------
print("\n[3] Evaluating on test set...")

model.load_state_dict(torch.load(MODEL_OUT_PATH))
model.eval()

all_preds = []
with torch.no_grad():
    for x_seq, x_fus, y in test_loader:
        x_seq, x_fus = x_seq.to(device), x_fus.to(device)
        preds = model(x_seq, x_fus).argmax(1).cpu().numpy()
        all_preds.extend(preds)

y_pred = np.array([inv_map[i] for i in all_preds])
macro_f1 = f1_score(y_test, y_pred, average='macro')
acc = accuracy_score(y_test, y_pred)

print(f"\n✅ Results:")
print(f"   Macro F1: {macro_f1:.4f}")
print(f"   Accuracy: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ------------------------------------------------------------
# 6. SAVE RESULTS
# ------------------------------------------------------------
results_df = pd.DataFrame([{
    'model': 'CNN-LSTM (Weighted Sampler)',
    'macro_f1': macro_f1,
    'accuracy': acc
}])
results_df.to_csv(RESULTS_PATH, index=False)
print(f"✅ Results saved to: {RESULTS_PATH}")

print("\n" + "="*70)
print("✅ TRAINING COMPLETE")
print("   - WeightedRandomSampler applied (sequence-data equivalent of SMOTE)")
print("   - Compare with original CNN-LSTM: 0.775")
