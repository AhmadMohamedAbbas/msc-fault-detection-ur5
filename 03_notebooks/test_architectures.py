#!/usr/bin/env python3
"""
test_architectures.py
Quick test of expert's proposed modifications:
1. Statistical Pooling layer (explicitly computing mean/std/max/RMS)
2. Replace LSTM with TCN (Temporal Convolutional Network)
3. Optional Focal Loss for class imbalance

Runs a single seed for fast feedback.
Ahmad Mohamed Abbas – MSc Fault Detection Project 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import joblib
import os
import time
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ------------------------------------------------------------
# 2. DATA LOADING
# ------------------------------------------------------------
print("Loading data...")
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']  # (n_windows, 125, 30)
split_a = np.load(SPLIT_PATH, allow_pickle=True)
label_map = joblib.load(LABEL_MAP_PATH)
inv_map = {v: k for k, v in label_map.items()}

X_seq_train = X_seq_all[split_a['idx_train']]
X_seq_val   = X_seq_all[split_a['idx_val']]
X_seq_test  = X_seq_all[split_a['idx_test']]

te_start, te_end = 96, 126
X_fus_train = split_a['X_train'][:, te_start:te_end]
X_fus_val   = split_a['X_val'][:, te_start:te_end]
X_fus_test  = split_a['X_test'][:, te_start:te_end]

y_train = split_a['y_train']
y_val   = split_a['y_val']
y_test  = split_a['y_test']

print(f"Train: {len(X_seq_train)}, Val: {len(X_seq_val)}, Test: {len(X_seq_test)}")

# ------------------------------------------------------------
# 3. MODEL DEFINITIONS
# ------------------------------------------------------------

# ---------- 3a. Statistical Pooling Layer ----------
class StatisticalPooling(nn.Module):
    """Compute mean, std, max, RMS over time dimension."""
    def __init__(self):
        super().__init__()
    def forward(self, x):
        # x: (B, C, T)
        mean = torch.mean(x, dim=2)
        std = torch.std(x, dim=2)
        max_val = torch.max(x, dim=2)[0]
        rms = torch.sqrt(torch.mean(x**2, dim=2) + 1e-8)
        return torch.cat([mean, std, max_val, rms], dim=1)  # (B, C*4)

# ---------- 3b. Baseline CNN-LSTM (original) ----------
class CNNLSTMFusion(nn.Module):
    """Original fusion model (no statistical pooling)."""
    def __init__(self, n_channels=30, n_fusion_features=30, n_classes=5,
                 lstm_hidden=128, lstm_dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(64, lstm_hidden, batch_first=True, dropout=lstm_dropout, num_layers=1)
        self.fusion_proj = nn.Linear(n_fusion_features, 32)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )
    def forward(self, x_seq, x_fusion):
        x = x_seq.permute(0, 2, 1)  # (B, C, T)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        x = x.permute(0, 2, 1)  # (B, T', 64)
        _, (h_n, _) = self.lstm(x)
        lstm_out = h_n[-1]
        fusion_out = self.relu(self.fusion_proj(x_fusion))
        combined = torch.cat([lstm_out, fusion_out], dim=1)
        return self.classifier(combined)

# ---------- 3c. CNN-LSTM + Statistical Pooling ----------
class CNNLSTMStatPool(nn.Module):
    """Baseline + explicit statistical pooling on CNN features."""
    def __init__(self, n_channels=30, n_fusion_features=30, n_classes=5,
                 lstm_hidden=128, lstm_dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(64, lstm_hidden, batch_first=True, dropout=lstm_dropout, num_layers=1)
        self.fusion_proj = nn.Linear(n_fusion_features, 32)
        # Statistical pooling projection
        self.stat_proj = nn.Linear(64 * 4, 32)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden + 32 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )
        self.stat_pool = StatisticalPooling()

    def forward(self, x_seq, x_fusion):
        x = x_seq.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)  # (B, 64, T')
        # LSTM path
        x_lstm = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x_lstm)
        lstm_out = h_n[-1]  # (B, 128)

        # Statistical pooling path
        stat_feats = self.stat_pool(x)  # (B, 64*4=256)
        stat_proj = self.relu(self.stat_proj(stat_feats))  # (B, 32)

        fusion_out = self.relu(self.fusion_proj(x_fusion))  # (B, 32)

        combined = torch.cat([lstm_out, fusion_out, stat_proj], dim=1)
        return self.classifier(combined)

# ---------- 3d. TCN + Statistical Pooling + Fusion ----------
class TemporalConvNet(nn.Module):
    def __init__(self, input_size=30, num_channels=[32, 64, 128], kernel_size=3, dilation=2):
        super().__init__()
        layers = []
        in_ch = input_size
        for out_ch in num_channels:
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=dilation))
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU())
            in_ch = out_ch
        self.tcn = nn.Sequential(*layers)
    def forward(self, x):
        return self.tcn(x)

class TCNStatPool(nn.Module):
    """TCN backbone + statistical pooling + fusion."""
    def __init__(self, n_channels=30, n_fusion_features=30, n_classes=5):
        super().__init__()
        self.tcn = TemporalConvNet(input_size=n_channels, num_channels=[32, 64, 128])
        self.stat_pool = StatisticalPooling()
        self.fusion_proj = nn.Linear(n_fusion_features, 32)
        # Project stat pool features (128*4=512) to 128
        self.stat_proj = nn.Linear(128 * 4, 128)
        self.classifier = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )
        self.relu = nn.ReLU()

    def forward(self, x_seq, x_fusion):
        x = x_seq.permute(0, 2, 1)  # (B, C, T)
        tcn_out = self.tcn(x)  # (B, 128, T)
        stat_feats = self.stat_pool(tcn_out)  # (B, 512)
        stat_proj = self.relu(self.stat_proj(stat_feats))  # (B, 128)
        fusion_out = self.relu(self.fusion_proj(x_fusion))  # (B, 32)
        combined = torch.cat([stat_proj, fusion_out], dim=1)
        return self.classifier(combined)

# ---------- 3e. Focal Loss ----------
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        loss = ((1 - pt) ** self.gamma) * ce_loss
        return loss.mean()

# ------------------------------------------------------------
# 4. TRAINING FUNCTION
# ------------------------------------------------------------
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=30, patience=10):
    best_val_f1 = 0.0
    best_state = None
    counter = 0
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for seq, fus, y in train_loader:
            seq, fus, y = seq.to(DEVICE), fus.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(seq, fus)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for seq, fus, y in val_loader:
                seq, fus, y = seq.to(DEVICE), fus.to(DEVICE), y.to(DEVICE)
                out = model(seq, fus)
                loss = criterion(out, y)
                val_loss += loss.item()
                preds = out.argmax(1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y.cpu().numpy())

        val_f1 = f1_score(all_labels, all_preds, average='macro')
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = model.state_dict().copy()
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}: train_loss={train_loss/len(train_loader):.4f}, val_loss={val_loss/len(val_loader):.4f}, val_f1={val_f1:.4f}")

    model.load_state_dict(best_state)
    return model, best_val_f1

# ------------------------------------------------------------
# 5. DATA LOADERS
# ------------------------------------------------------------
def make_loaders(X_seq, X_fus, y, batch_size=64, shuffle=True):
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

train_loader = make_loaders(X_seq_train, X_fus_train, y_train, batch_size=64, shuffle=True)
val_loader   = make_loaders(X_seq_val, X_fus_val, y_val, batch_size=64, shuffle=False)
test_loader  = make_loaders(X_seq_test, X_fus_test, y_test, batch_size=128, shuffle=False)

# ------------------------------------------------------------
# 6. EVALUATION FUNCTION
# ------------------------------------------------------------
def evaluate(model, test_loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for seq, fus, y in test_loader:
            seq, fus = seq.to(DEVICE), fus.to(DEVICE)
            out = model(seq, fus)
            preds = out.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())
    pred_labels = [inv_map[p] for p in all_preds]
    true_labels = [inv_map[l] for l in all_labels]
    macro_f1 = f1_score(true_labels, pred_labels, average='macro')
    acc = accuracy_score(true_labels, pred_labels)
    return macro_f1, acc

# ------------------------------------------------------------
# 7. RUN EXPERIMENT
# ------------------------------------------------------------
print("\n" + "="*70)
print("QUICK TEST: ARCHITECTURAL COMPARISON")
print("="*70)

# Configurations to test
configs = [
    {"name": "Baseline (LSTM+Fusion)", "model_class": CNNLSTMFusion, "use_stat": False},
    {"name": "+ Stat Pooling", "model_class": CNNLSTMStatPool, "use_stat": True},
    {"name": "+ Stat Pool + TCN", "model_class": TCNStatPool, "use_stat": True},
]

# Compute class weights for Focal Loss (optional)
classes = np.unique(y_train)
class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
alpha = torch.FloatTensor(class_weights).to(DEVICE)

results = []

for cfg in configs:
    print(f"\n{'='*50}")
    print(f"Testing: {cfg['name']}")
    print('='*50)

    # Initialize model
    if cfg['model_class'] == CNNLSTMFusion:
        model = cfg['model_class'](n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)
    elif cfg['model_class'] == CNNLSTMStatPool:
        model = cfg['model_class'](n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)
    else:  # TCNStatPool
        model = cfg['model_class'](n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)

    # Use Focal Loss with class weights (expert's suggestion)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Train (single seed)
    model, best_val_f1 = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=30)

    # Evaluate on test
    test_f1, test_acc = evaluate(model, test_loader)
    print(f"Test Macro F1: {test_f1:.4f}, Test Accuracy: {test_acc:.4f}")

    # Also evaluate baseline with standard CrossEntropy + sampler? Not needed here, but we can note.

    results.append({
        "Model": cfg['name'],
        "Val F1": best_val_f1,
        "Test F1": test_f1,
        "Test Acc": test_acc
    })

# ------------------------------------------------------------
# 8. SUMMARY TABLE
# ------------------------------------------------------------
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
df = pd.DataFrame(results)
print(df.to_string(index=False))

# Save results
out_path = os.path.join(PROJECT_ROOT, "05_results/architectural_test_results.csv")
df.to_csv(out_path, index=False)
print(f"\nResults saved to: {out_path}")

print("\n" + "="*70)
print("TEST COMPLETE")
print("="*70)
