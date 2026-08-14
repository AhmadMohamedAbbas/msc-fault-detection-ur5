#!/usr/bin/env python3
"""
test_v5_film.py
FiLM (Feature-wise Linear Modulation) Architecture.
Uses 144 features to modulate temporal CNN feature maps.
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
X_seq_all = seq_data['X_seq']
split_a = np.load(SPLIT_PATH, allow_pickle=True)
label_map = joblib.load(LABEL_MAP_PATH)
inv_map = {v: k for k, v in label_map.items()}

X_seq_train = X_seq_all[split_a['idx_train']]
X_seq_val   = X_seq_all[split_a['idx_val']]
X_seq_test  = X_seq_all[split_a['idx_test']]

# --- Use ALL 144 features ---
X_fus_train_full = split_a['X_train']
X_fus_val_full   = split_a['X_val']
X_fus_test_full  = split_a['X_test']

te_start, te_end = 96, 126

y_train = split_a['y_train']
y_val   = split_a['y_val']
y_test  = split_a['y_test']

print(f"Train: {len(X_seq_train)}, Val: {len(X_seq_val)}, Test: {len(X_seq_test)}")
print(f"Full features: {X_fus_train_full.shape[1]}, TE features: {te_end - te_start}")

# ------------------------------------------------------------
# 3. MODEL DEFINITIONS
# ------------------------------------------------------------

# ---------- 3a. Statistical Pooling ----------
class StatisticalPooling(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        # x: (B, C, T)
        mean = torch.mean(x, dim=2)
        std = torch.std(x, dim=2)
        max_val = torch.max(x, dim=2)[0]
        rms = torch.sqrt(torch.mean(x**2, dim=2) + 1e-8)
        return torch.cat([mean, std, max_val, rms], dim=1)  # (B, C*4)

# ---------- 3b. Baseline ----------
class BaselineLSTM(nn.Module):
    """Original baseline for comparison."""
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
        x = x_seq.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        lstm_out = h_n[-1]
        fusion_out = self.relu(self.fusion_proj(x_fusion))
        combined = torch.cat([lstm_out, fusion_out], dim=1)
        return self.classifier(combined)

# ---------- 3c. v4 (For comparison) ----------
class CNN_LSTM_StatPool_FullFusion(nn.Module):
    """v4 model - for comparison with FiLM."""
    def __init__(self, n_channels=30, n_fusion_features=144, n_classes=5, lstm_hidden=128):
        super().__init__()
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(64, lstm_hidden, batch_first=True, dropout=0.3, num_layers=1)
        self.stat_pool = StatisticalPooling()
        self.stat_proj = nn.Sequential(
            nn.Linear(64 * 4, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.3)
        )
        self.tabular = nn.Sequential(
            nn.Linear(n_fusion_features, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Dropout(0.4), nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden + 64 + 64, 64),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_classes)
        )
    def forward(self, x_seq, x_fusion):
        x = x_seq.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        cnn_out = self.pool2(x)
        x_lstm = cnn_out.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x_lstm)
        lstm_out = h_n[-1]
        stat_feats = self.stat_pool(cnn_out)
        stat_proj = self.stat_proj(stat_feats)
        tab_proj = self.tabular(x_fusion)
        combined = torch.cat([lstm_out, stat_proj, tab_proj], dim=1)
        return self.classifier(combined)

# ---------- 3d. FiLM Model (v5) ----------
class CNN_LSTM_FiLM(nn.Module):
    """
    FiLM (Feature-wise Linear Modulation) Architecture.
    Uses 144 features to modulate the temporal CNN feature maps.
    """
    def __init__(self, n_channels=30, n_fusion_features=144, n_classes=5, lstm_hidden=128):
        super().__init__()
        # 1. Temporal Stream
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        
        # 2. FiLM Generator (Tabular features -> gamma & beta for 64 channels)
        self.film_gen = nn.Sequential(
            nn.Linear(n_fusion_features, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 128)  # 64 for gamma, 64 for beta
        )
        
        self.lstm = nn.LSTM(64, lstm_hidden, batch_first=True, dropout=0.3, num_layers=1)
        self.stat_pool = StatisticalPooling()
        self.stat_proj = nn.Sequential(
            nn.Linear(64 * 4, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.3)
        )
        
        # 3. Tabular Final Projection
        self.tabular_final = nn.Sequential(
            nn.Linear(n_fusion_features, 64), nn.LayerNorm(64), nn.ReLU()
        )
        
        # 4. Classifier (128 + 64 + 64 = 256)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden + 64 + 64, 64),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_classes)
        )

    def forward(self, x_seq, x_fusion):
        # CNN Path
        x = x_seq.permute(0, 2, 1)  # (B, C, T)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        cnn_out = self.pool2(x)  # (B, 64, T')
        
        # --- FiLM Modulation ---
        film_params = self.film_gen(x_fusion)  # (B, 128)
        gamma, beta = torch.chunk(film_params, 2, dim=1)  # each (B, 64)
        # Apply modulation across the time dimension
        cnn_out = cnn_out * gamma.unsqueeze(2) + beta.unsqueeze(2)
        # ------------------------
        
        # LSTM Path
        x_lstm = cnn_out.permute(0, 2, 1)  # (B, T', 64)
        _, (h_n, _) = self.lstm(x_lstm)
        lstm_out = h_n[-1]  # (B, 128)
        
        # Stat Pool Path
        stat_feats = self.stat_pool(cnn_out)  # (B, 256)
        stat_proj = self.stat_proj(stat_feats)  # (B, 64)
        
        # Tabular Final Path
        tab_proj = self.tabular_final(x_fusion)  # (B, 64)
        
        # Fusion & Classification
        combined = torch.cat([lstm_out, stat_proj, tab_proj], dim=1)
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
# 4. TRAINING FUNCTIONS
# ------------------------------------------------------------
def make_loaders(X_seq, X_fus, y, batch_size=64, shuffle=True):
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def train_stabilized(model, train_loader, val_loader, criterion, epochs=50, patience=15):
    """Stabilized training with LR=5e-4, gradient clipping, cosine annealing."""
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
        scheduler.step()
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = model.state_dict().copy()
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break

        if (epoch+1) % 10 == 0 or epoch == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}: train_loss={train_loss/len(train_loader):.4f}, val_loss={val_loss/len(val_loader):.4f}, val_f1={val_f1:.4f}, lr={current_lr:.6f}")

    model.load_state_dict(best_state)
    return model, best_val_f1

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
# 5. RUN EXPERIMENT
# ------------------------------------------------------------
print("\n" + "="*70)
print("FiLM (v5) ARCHITECTURE TEST")
print("Feature-wise Linear Modulation + Stabilized Training")
print("="*70)

# Class weights for Focal Loss
classes = np.unique(y_train)
class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
alpha = torch.FloatTensor(class_weights).to(DEVICE)

# --- Configurations ---
configs = [
    {
        "name": "Baseline (LSTM + 30 TE)",
        "model_class": BaselineLSTM,
        "fusion_dim": 30,
        "feature_slice": slice(te_start, te_end)
    },
    {
        "name": "v4 (CNN-LSTM + StatPool + Full 144)",
        "model_class": CNN_LSTM_StatPool_FullFusion,
        "fusion_dim": 144,
        "feature_slice": slice(0, 144)
    },
    {
        "name": "v5 FiLM (CNN-LSTM + FiLM + Full 144)",
        "model_class": CNN_LSTM_FiLM,
        "fusion_dim": 144,
        "feature_slice": slice(0, 144)
    },
]

results = []

for cfg in configs:
    print(f"\n{'='*50}")
    print(f"Testing: {cfg['name']}")
    print('='*50)

    # Slice features
    X_fus_train = X_fus_train_full[:, cfg['feature_slice']]
    X_fus_val   = X_fus_val_full[:, cfg['feature_slice']]
    X_fus_test  = X_fus_test_full[:, cfg['feature_slice']]

    print(f"   Fusion features: {X_fus_train.shape[1]}")

    # Loaders
    train_loader = make_loaders(X_seq_train, X_fus_train, y_train, batch_size=64, shuffle=True)
    val_loader   = make_loaders(X_seq_val, X_fus_val, y_val, batch_size=64, shuffle=False)
    test_loader  = make_loaders(X_seq_test, X_fus_test, y_test, batch_size=128, shuffle=False)

    # Model
    if cfg['model_class'] == BaselineLSTM:
        model = cfg['model_class'](
            n_channels=30,
            n_fusion_features=cfg['fusion_dim'],
            n_classes=5
        ).to(DEVICE)
    else:
        model = cfg['model_class'](
            n_channels=30,
            n_fusion_features=cfg['fusion_dim'],
            n_classes=5
        ).to(DEVICE)

    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and train
    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    model, best_val_f1 = train_stabilized(model, train_loader, val_loader, criterion, epochs=50)

    # Evaluate
    test_f1, test_acc = evaluate(model, test_loader)
    print(f"Test Macro F1: {test_f1:.4f}, Test Accuracy: {test_acc:.4f}")

    results.append({
        "Model": cfg['name'],
        "Fusion Dim": cfg['fusion_dim'],
        "Val F1": best_val_f1,
        "Test F1": test_f1,
        "Test Acc": test_acc
    })

# ------------------------------------------------------------
# 6. SUMMARY
# ------------------------------------------------------------
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
df = pd.DataFrame(results)
print(df.to_string(index=False))

out_path = os.path.join(PROJECT_ROOT, "05_results/v5_film_results.csv")
df.to_csv(out_path, index=False)
print(f"\nResults saved to: {out_path}")

# ------------------------------------------------------------
# 7. COMPARISON WITH XGBoost
# ------------------------------------------------------------
print("\n" + "="*70)
print("COMPARISON WITH XGBoost")
print("="*70)
print(f"XGBoost (reference): 0.844")
for _, row in df.iterrows():
    gap = 0.844 - row['Test F1']
    if gap < 0:
        status = "✅ BEATS XGBoost!"
    else:
        status = f"Gap: {gap:.4f}"
    print(f"{row['Model']:<40}: {row['Test F1']:.4f} ({status})")

print("\n" + "="*70)
print("TEST COMPLETE")
print("="*70)
