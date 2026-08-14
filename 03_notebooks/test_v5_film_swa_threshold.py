#!/usr/bin/env python3
"""
test_v5_film_swa_threshold.py
FiLM v5 + Stochastic Weight Averaging (SWA) + Threshold Optimization
Final step to close the gap to XGBoost.
Ahmad Mohamed Abbas – MSc Fault Detection Project 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, SWALR
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report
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

y_train = split_a['y_train']  # string labels
y_val   = split_a['y_val']    # string labels
y_test  = split_a['y_test']   # string labels

print(f"Train: {len(X_seq_train)}, Val: {len(X_seq_val)}, Test: {len(X_seq_test)}")
print(f"Features: {X_fus_train_full.shape[1]}")

# Class names for reporting
class_names = ['contact', 'drift', 'friction', 'none', 'payload']

# ------------------------------------------------------------
# 3. MODEL DEFINITIONS (v5 FiLM)
# ------------------------------------------------------------
class StatisticalPooling(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        mean = torch.mean(x, dim=2)
        std = torch.std(x, dim=2)
        max_val = torch.max(x, dim=2)[0]
        rms = torch.sqrt(torch.mean(x**2, dim=2) + 1e-8)
        return torch.cat([mean, std, max_val, rms], dim=1)

class CNN_LSTM_FiLM(nn.Module):
    """FiLM Architecture with Statistical Pooling."""
    def __init__(self, n_channels=30, n_fusion_features=144, n_classes=5, lstm_hidden=128):
        super().__init__()
        # 1. Temporal Stream
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        
        # 2. FiLM Generator
        self.film_gen = nn.Sequential(
            nn.Linear(n_fusion_features, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 128)
        )
        
        self.lstm = nn.LSTM(64, lstm_hidden, batch_first=True, dropout=0.3, num_layers=1)
        self.stat_pool = StatisticalPooling()
        self.stat_proj = nn.Sequential(
            nn.Linear(64 * 4, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.3)
        )
        self.tabular_final = nn.Sequential(
            nn.Linear(n_fusion_features, 64), nn.LayerNorm(64), nn.ReLU()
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
        
        # FiLM Modulation
        film_params = self.film_gen(x_fusion)
        gamma, beta = torch.chunk(film_params, 2, dim=1)
        cnn_out = cnn_out * gamma.unsqueeze(2) + beta.unsqueeze(2)
        
        # LSTM
        x_lstm = cnn_out.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x_lstm)
        lstm_out = h_n[-1]
        
        # Stat Pool
        stat_feats = self.stat_pool(cnn_out)
        stat_proj = self.stat_proj(stat_feats)
        
        # Tabular
        tab_proj = self.tabular_final(x_fusion)
        
        combined = torch.cat([lstm_out, stat_proj, tab_proj], dim=1)
        return self.classifier(combined)

# ------------------------------------------------------------
# 4. FOCAL LOSS
# ------------------------------------------------------------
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
# 5. DATA LOADERS
# ------------------------------------------------------------
def make_loaders(X_seq, X_fus, y, batch_size=64, shuffle=True):
    """Convert string labels to indices using label_map."""
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# Use ALL 144 features
X_fus_train = X_fus_train_full
X_fus_val = X_fus_val_full
X_fus_test = X_fus_test_full

train_loader = make_loaders(X_seq_train, X_fus_train, y_train, batch_size=64, shuffle=True)
val_loader = make_loaders(X_seq_val, X_fus_val, y_val, batch_size=64, shuffle=False)
test_loader = make_loaders(X_seq_test, X_fus_test, y_test, batch_size=128, shuffle=False)

print(f"   Train batches: {len(train_loader)}")
print(f"   Val batches: {len(val_loader)}")
print(f"   Test batches: {len(test_loader)}")

# ------------------------------------------------------------
# 6. TRAINING WITH SWA
# ------------------------------------------------------------
print("\n[1] Training with Stochastic Weight Averaging (SWA)...")

# Class weights for Focal Loss
classes = np.unique(y_train)
class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
alpha = torch.FloatTensor(class_weights).to(DEVICE)

model = CNN_LSTM_FiLM(n_channels=30, n_fusion_features=144, n_classes=5).to(DEVICE)
print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
criterion = FocalLoss(alpha=alpha, gamma=2.0)

# SWA Setup
swa_model = AveragedModel(model)
swa_start = 30
swa_scheduler = SWALR(optimizer, swa_lr=5e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

best_val_f1 = 0.0
best_state = None
best_swa_state = None

for epoch in range(50):
    # Training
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
    
    # Update schedulers
    if epoch >= swa_start:
        swa_model.update_parameters(model)
        swa_scheduler.step()
    else:
        scheduler.step()
    
    # Save best model (non-SWA)
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_state = model.state_dict().copy()
        best_swa_state = swa_model.state_dict().copy()

    if (epoch+1) % 10 == 0 or epoch == 0:
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}: train_loss={train_loss/len(train_loader):.4f}, val_loss={val_loss/len(val_loader):.4f}, val_f1={val_f1:.4f}, lr={current_lr:.6f}")

# Load SWA model for evaluation
swa_model.load_state_dict(best_swa_state)
print(f"\n✅ Best SWA model val F1: {best_val_f1:.4f}")

# ------------------------------------------------------------
# 7. THRESHOLD OPTIMIZATION
# ------------------------------------------------------------
print("\n[2] Optimizing decision thresholds on validation set...")

def optimize_thresholds(model, val_loader, num_classes=5):
    """Find optimal thresholds per class on validation set."""
    model.eval()
    all_probs, all_labels_idx = [], []
    
    with torch.no_grad():
        for seq, fus, y_idx in val_loader:
            seq, fus = seq.to(DEVICE), fus.to(DEVICE)
            out = model(seq, fus)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_labels_idx.extend(y_idx.numpy())
    
    all_probs = np.array(all_probs)
    all_labels_idx = np.array(all_labels_idx)
    
    best_thresholds = []
    best_f1s = []
    for i in range(num_classes):
        y_true = (all_labels_idx == i).astype(int)
        y_scores = all_probs[:, i]
        
        if len(np.unique(y_true)) > 1:
            from sklearn.metrics import precision_recall_curve
            precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            best_idx = np.argmax(f1_scores)
            best_thresholds.append(thresholds[best_idx] if best_idx < len(thresholds) else 0.5)
            best_f1s.append(f1_scores[best_idx])
        else:
            best_thresholds.append(0.5)
            best_f1s.append(0.0)
    
    class_names_local = ['contact', 'drift', 'friction', 'none', 'payload']
    print("\n   Optimal thresholds by class:")
    for i, (name, th, f1) in enumerate(zip(class_names_local, best_thresholds, best_f1s)):
        print(f"      {name:>10s}: {th:.4f} (F1: {f1:.4f})")
    
    return best_thresholds

thresholds = optimize_thresholds(swa_model, val_loader, num_classes=5)

# ------------------------------------------------------------
# 8. EVALUATION FUNCTIONS
# ------------------------------------------------------------
def evaluate_with_thresholds(model, test_loader, thresholds):
    """Evaluate using optimized thresholds."""
    model.eval()
    all_probs, all_labels_idx = [], []
    
    with torch.no_grad():
        for seq, fus, y_idx in test_loader:
            seq, fus = seq.to(DEVICE), fus.to(DEVICE)
            out = model(seq, fus)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_labels_idx.extend(y_idx.numpy())
    
    all_probs = np.array(all_probs)
    all_labels_idx = np.array(all_labels_idx)
    
    # Scaled probabilities by thresholds
    scaled_probs = all_probs / np.array(thresholds)
    preds = np.argmax(scaled_probs, axis=1)
    
    macro_f1 = f1_score(all_labels_idx, preds, average='macro')
    acc = accuracy_score(all_labels_idx, preds)
    
    return macro_f1, acc, preds, all_labels_idx

def evaluate_standard(model, test_loader):
    """Standard evaluation using argmax."""
    model.eval()
    all_preds, all_labels_idx = [], []
    with torch.no_grad():
        for seq, fus, y_idx in test_loader:
            seq, fus = seq.to(DEVICE), fus.to(DEVICE)
            out = model(seq, fus)
            preds = out.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels_idx.extend(y_idx.numpy())
    macro_f1 = f1_score(all_labels_idx, all_preds, average='macro')
    acc = accuracy_score(all_labels_idx, all_preds)
    return macro_f1, acc, all_preds, all_labels_idx

# ------------------------------------------------------------
# 9. TEST EVALUATION
# ------------------------------------------------------------
print("\n[3] Test Results with SWA + Threshold Optimization:")
test_f1, test_acc, test_preds, test_labels = evaluate_with_thresholds(swa_model, test_loader, thresholds)
print(f"   Macro F1: {test_f1:.4f}")
print(f"   Accuracy: {test_acc:.4f}")

print("\n[4] Standard Evaluation (argmax) for comparison:")
std_f1, std_acc, std_preds, std_labels = evaluate_standard(swa_model, test_loader)
print(f"   Macro F1: {std_f1:.4f}")
print(f"   Accuracy: {std_acc:.4f}")

# ------------------------------------------------------------
# 10. PER-CLASS BREAKDOWN
# ------------------------------------------------------------
print("\n[5] Per-class breakdown with thresholds:")

# Convert integer labels and predictions to class names
class_names_list = ['contact', 'drift', 'friction', 'none', 'payload']
y_true_names = [class_names_list[l] for l in test_labels]
y_pred_names = [class_names_list[p] for p in test_preds]

print("\nClassification Report:")
print(classification_report(y_true_names, y_pred_names))

# Also standard eval report
print("\n[6] Standard Evaluation (argmax) Classification Report:")
y_true_names_std = [class_names_list[l] for l in std_labels]
y_pred_names_std = [class_names_list[p] for p in std_preds]
print(classification_report(y_true_names_std, y_pred_names_std))

# ------------------------------------------------------------
# 11. COMPARE WITH XGBoost
# ------------------------------------------------------------
print("\n" + "="*70)
print("FINAL COMPARISON WITH XGBoost")
print("="*70)
print(f"XGBoost (reference): 0.844")

gap = 0.844 - test_f1
if gap < 0:
    print(f"✅ v5 FiLM + SWA + Threshold: {test_f1:.4f} BEATS XGBoost!")
else:
    print(f"v5 FiLM + SWA + Threshold: {test_f1:.4f} (Gap: {gap:.4f})")

gap_std = 0.844 - std_f1
print(f"v5 FiLM + SWA (standard argmax): {std_f1:.4f} (Gap: {gap_std:.4f})")

# Original v5 for comparison
original_v5 = 0.8083
improvement = test_f1 - original_v5
print(f"\nImprovement over original v5: +{improvement:.4f}")

# ------------------------------------------------------------
# 12. SAVE RESULTS
# ------------------------------------------------------------
print("\n[7] Saving results...")

# Results summary
results_df = pd.DataFrame([
    {
        'Model': 'v5 FiLM + SWA + Threshold Optimization',
        'Macro_F1': test_f1,
        'Accuracy': test_acc,
        'Standard_F1': std_f1,
        'Gap_to_XGBoost': 0.844 - test_f1
    },
    {
        'Model': 'v5 FiLM + SWA (Standard argmax)',
        'Macro_F1': std_f1,
        'Accuracy': std_acc,
        'Standard_F1': std_f1,
        'Gap_to_XGBoost': 0.844 - std_f1
    }
])

out_path = os.path.join(PROJECT_ROOT, "05_results/final_film_swa_threshold_results.csv")
results_df.to_csv(out_path, index=False)
print(f"✅ Results saved to: {out_path}")

# Save model
model_path = os.path.join(PROJECT_ROOT, "04_models/film_swa_final.pt")
torch.save(swa_model.state_dict(), model_path)
print(f"✅ Model saved to: {model_path}")

# Save thresholds
thresholds_path = os.path.join(PROJECT_ROOT, "05_results/film_thresholds.txt")
with open(thresholds_path, 'w') as f:
    f.write("Optimal thresholds per class:\n")
    for name, th in zip(class_names_list, thresholds):
        f.write(f"   {name}: {th:.4f}\n")
print(f"✅ Thresholds saved to: {thresholds_path}")

print("\n" + "="*70)
print("✅ TEST COMPLETE")
print("="*70)
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"Best Model: v5 FiLM + SWA + Threshold Optimization")
print(f"Macro F1: {test_f1:.4f}")
print(f"Accuracy: {test_acc:.4f}")
print(f"Gap to XGBoost: {0.844 - test_f1:.4f}")
print("="*70)
