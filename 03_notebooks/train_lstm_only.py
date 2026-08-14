#!/usr/bin/env python3
# train_lstm_only.py -- Train LSTM-only architecture on corrected data
# This is the same as CNN-LSTM but WITHOUT the CNN front-end.
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score, classification_report
from torch.utils.data import TensorDataset, DataLoader
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. LSTM-ONLY ARCHITECTURE
# ------------------------------------------------------------
class LSTMOnly(nn.Module):
    """
    LSTM-only architecture for ablation.
    Same as CNN-LSTM but WITHOUT the CNN front-end.
    Raw sequences go directly into LSTM.
    """
    def __init__(self, n_channels=30, n_fusion_features=30, n_classes=5,
                 lstm_hidden=128, lstm_dropout=0.3):
        super().__init__()

        # --- Stream 1: LSTM on raw signal (no CNN) ---
        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=lstm_hidden,
            batch_first=True,
            dropout=lstm_dropout,
            num_layers=1
        )

        # --- Stream 2: fusion branch ---
        self.fusion_proj = nn.Linear(n_fusion_features, 32)
        self.relu = nn.ReLU()

        # --- Classification head ---
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )

    def forward(self, x_seq, x_fusion):
        # x_seq: (batch, 125, 30)
        # LSTM
        _, (h_n, _) = self.lstm(x_seq)
        lstm_out = h_n[-1]  # (batch, lstm_hidden)

        # Fusion
        fusion_out = self.relu(self.fusion_proj(x_fusion))  # (batch, 32)

        # Combine
        combined = torch.cat([lstm_out, fusion_out], dim=1)
        return self.classifier(combined)

# ------------------------------------------------------------
# 2. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# --- CORRECTED DATA PATHS ---
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Output paths
MODEL_OUT_PATH = os.path.join(PROJECT_ROOT, "04_models/lstm_only_corrected.pt")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "05_results/lstm_only_corrected_results.csv")

# ------------------------------------------------------------
# 3. LOAD DATA
# ------------------------------------------------------------
print("="*70)
print("LSTM-ONLY TRAINING (CORRECTED DATA)")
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
# 4. CREATE DATA LOADERS
# ------------------------------------------------------------
print("\n[1] Creating data loaders...")

# Get sequences for train/val/test
X_seq_train = X_seq_all[split_a['idx_train']]
X_seq_val = X_seq_all[split_a['idx_val']]
X_seq_test = X_seq_all[split_a['idx_test']]

# Fusion features: tracking_error columns (96-126)
te_start, te_end = 96, 126
X_fus_train = split_a['X_train'][:, te_start:te_end]
X_fus_val = split_a['X_val'][:, te_start:te_end]
X_fus_test = split_a['X_test'][:, te_start:te_end]

print(f"   Train: {len(X_seq_train)}")
print(f"   Val:   {len(X_seq_val)}")
print(f"   Test:  {len(X_seq_test)}")

def make_loader(X_seq, X_fusion, y, batch_size, shuffle):
    """Create a DataLoader from sequences, fusion features, and labels."""
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fusion, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

batch_size = 64
train_loader = make_loader(X_seq_train, X_fus_train, split_a['y_train'], batch_size, True)
val_loader = make_loader(X_seq_val, X_fus_val, split_a['y_val'], batch_size, False)
test_loader = make_loader(X_seq_test, X_fus_test, split_a['y_test'], batch_size, False)

print(f"   Train batches: {len(train_loader)}")
print(f"   Val batches:   {len(val_loader)}")
print(f"   Test batches:  {len(test_loader)}")

# ------------------------------------------------------------
# 5. TRAIN MODEL
# ------------------------------------------------------------
print("\n[2] Training LSTM-Only model...")

model = LSTMOnly(
    n_channels=30,
    n_fusion_features=30,
    n_classes=len(label_map)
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
    
    avg_val_loss = val_loss / len(val_loader)
    avg_train_loss = train_loss / len(train_loader)
    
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
# 6. EVALUATE ON TEST SET
# ------------------------------------------------------------
print("\n[3] Evaluating on test set...")

# Load best model
model.load_state_dict(torch.load(MODEL_OUT_PATH))
model.eval()

all_preds = []
with torch.no_grad():
    for x_seq, x_fus, y in test_loader:
        x_seq, x_fus = x_seq.to(device), x_fus.to(device)
        preds = model(x_seq, x_fus).argmax(1).cpu().numpy()
        all_preds.extend(preds)

y_pred = np.array([inv_map[i] for i in all_preds])
y_true = split_a['y_test']

macro_f1 = f1_score(y_true, y_pred, average='macro')
acc = accuracy_score(y_true, y_pred)

print(f"\n✅ Results:")
print(f"   Macro F1: {macro_f1:.4f}")
print(f"   Accuracy: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# ------------------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------------------
print("\n[4] Saving results...")
results_df = pd.DataFrame([{
    'model': 'LSTM-Only',
    'macro_f1': macro_f1,
    'accuracy': acc,
}])
results_df.to_csv(RESULTS_PATH, index=False)
print(f"✅ Results saved to: {RESULTS_PATH}")

print("\n" + "="*70)
print("✅ LSTM-ONLY TRAINING COMPLETE")
