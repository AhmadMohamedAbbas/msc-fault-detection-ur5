#!/usr/bin/env python3
"""
test_st_se_gtf_v3.py
ST-SE-GTF v3 with:
1. Temporal Self-Attention (transient spike detection)
2. Gated Residual Networks (GRN) for tabular data
3. Gated Linear Units (GLU) for dynamic feature suppression
4. Cosine Annealing learning rate scheduler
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
# 3. MODEL DEFINITIONS (v3)
# ------------------------------------------------------------

# ---------- 3a. Squeeze-Excitation Block ----------
class SEBlock1D(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

# ---------- 3b. Statistical Pooling ----------
class StatisticalPooling(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        mean = torch.mean(x, dim=2)
        std = torch.std(x, dim=2)
        max_val = torch.max(x, dim=2)[0]
        rms = torch.sqrt(torch.mean(x**2, dim=2) + 1e-8)
        return torch.cat([mean, std, max_val, rms], dim=1)

# ---------- 3c. Residual TCN Block ----------
class ResidualTCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU()
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.crop = padding // 2

    def forward(self, x):
        res = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out[:, :, self.crop:res.size(2) + self.crop]
        return self.relu(out + res)

# ---------- 3d. Temporal Attention (NEW) ----------
class TemporalAttention(nn.Module):
    """Captures transient faults by attending to specific timesteps."""
    def __init__(self, channels, n_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(channels, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(channels)
        
    def forward(self, x):
        # x shape: (B, C, T) -> (B, T, C)
        x = x.transpose(1, 2)
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)
        return x.transpose(1, 2)  # Back to (B, C, T)

# ---------- 3e. Gated Linear Unit (NEW) ----------
class GLU(nn.Module):
    """Gated Linear Unit for dynamic feature suppression."""
    def __init__(self, d_in):
        super().__init__()
        self.fc = nn.Linear(d_in, d_in * 2)
    def forward(self, x):
        out = self.fc(x)
        return out[:, :self.fc.out_features // 2] * torch.sigmoid(out[:, self.fc.out_features // 2:])

# ---------- 3f. Gated Residual Network (NEW) ----------
class GRN(nn.Module):
    """Gated Residual Network (from Temporal Fusion Transformer)."""
    def __init__(self, d_in, d_out=None):
        super().__init__()
        d_out = d_out or d_in
        self.fc1 = nn.Linear(d_in, d_out)
        self.fc2 = nn.Linear(d_out, d_out)
        self.glu = GLU(d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.ln = nn.LayerNorm(d_out)
        
    def forward(self, x):
        out = F.elu(self.fc1(x))
        out = self.fc2(out)
        out = self.glu(out)
        return self.ln(self.skip(x) + out)

# ---------- 3g. ST-SE-GTF v3 (Full Architecture) ----------
class ST_SE_GTF_v3(nn.Module):
    """Spatio-Temporal Squeeze-Excitation Network with Gated Tabular Fusion (v3)."""
    def __init__(self, n_channels=30, n_fusion_features=144, n_classes=5):
        super().__init__()
        # 1. Temporal Stream (TCN -> Attention -> SE -> StatPool)
        self.tcn = nn.Sequential(
            ResidualTCNBlock(n_channels, 64, kernel_size=7, dilation=1),
            ResidualTCNBlock(64, 128, kernel_size=5, dilation=2),
            ResidualTCNBlock(128, 128, kernel_size=3, dilation=4)
        )
        self.temp_attn = TemporalAttention(128, n_heads=4)
        self.se_block = SEBlock1D(128, reduction=8)
        self.stat_pool = StatisticalPooling()
        self.temp_grn = GRN(128 * 4, 256)
        
        # 2. Tabular Stream (GRN replaces Linear)
        self.tabular = nn.Sequential(
            GRN(n_fusion_features, 128),
            GRN(128, 256)
        )
        
        # 3. Gated Fusion
        self.gate = nn.Sequential(
            nn.Linear(256 + 256, 256),
            nn.Sigmoid()
        )
        
        # 4. Classifier (GRN)
        self.classifier = nn.Sequential(
            GRN(256, 64),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )

    def forward(self, x_seq, x_fusion):
        x = x_seq.permute(0, 2, 1)  # (B, 30, 125)
        
        # Temporal path
        tcn_out = self.tcn(x)
        attn_out = self.temp_attn(tcn_out)
        se_out = self.se_block(attn_out)
        stat_feats = self.stat_pool(se_out)   # (B, 512)
        temp_proj = self.temp_grn(stat_feats) # (B, 256)
        
        # Tabular path
        tab_proj = self.tabular(x_fusion)     # (B, 256)
        
        # Gated Fusion
        concat = torch.cat([temp_proj, tab_proj], dim=1)
        g = self.gate(concat)
        fused = g * temp_proj + (1 - g) * tab_proj
        
        return self.classifier(fused)

# ---------- 3h. Baseline (for comparison) ----------
class CNNLSTMFusion(nn.Module):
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

# ---------- 3i. Focal Loss ----------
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
# 4. TRAINING AND EVALUATION FUNCTIONS
# ------------------------------------------------------------
def make_loaders(X_seq, X_fus, y, batch_size=64, shuffle=True):
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs=50, patience=15):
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
        
        # --- NEW: Step the scheduler ---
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
print("ST-SE-GTF v3 FULL ARCHITECTURE TEST")
print("(GRN + Temporal Attention + Cosine Annealing)")
print("="*70)

# Class weights for Focal Loss
classes = np.unique(y_train)
class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
alpha = torch.FloatTensor(class_weights).to(DEVICE)

# --- Configurations ---
configs = [
    {
        "name": "Baseline (LSTM+Fusion, 30 TE features)",
        "model_class": CNNLSTMFusion,
        "fusion_dim": 30,
        "feature_slice": slice(te_start, te_end)
    },
    {
        "name": "ST-SE-GTF v3 (TCN+Attn+GRN, 144 features)",
        "model_class": ST_SE_GTF_v3,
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
    if cfg['model_class'] == CNNLSTMFusion:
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

    # Loss and optimizer
    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    # --- NEW: Cosine Annealing Scheduler ---
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    # Train
    model, best_val_f1 = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs=50)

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

out_path = os.path.join(PROJECT_ROOT, "05_results/st_se_gtf_v3_test_results.csv")
df.to_csv(out_path, index=False)
print(f"\nResults saved to: {out_path}")

print("\n" + "="*70)
print("TEST COMPLETE")
print("="*70)
