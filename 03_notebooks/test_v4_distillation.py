#!/usr/bin/env python3
"""
test_v4_distillation.py
Knowledge Distillation from XGBoost to v4 model.
Uses XGBoost's soft probabilities as teacher targets.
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

# Teacher probabilities (from XGBoost)
TEACHER_TRAIN_PATH = os.path.join(PROJECT_ROOT, "05_results/knowledge_distillation/xgb_train_probs.pt")
TEACHER_VAL_PATH = os.path.join(PROJECT_ROOT, "05_results/knowledge_distillation/xgb_val_probs.pt")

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
print(f"Full features: {X_fus_train_full.shape[1]}")

# ------------------------------------------------------------
# 3. LOAD TEACHER PROBABILITIES
# ------------------------------------------------------------
print("\n[1] Loading XGBoost teacher probabilities...")
teacher_train_probs = torch.load(TEACHER_TRAIN_PATH, map_location=DEVICE)
teacher_val_probs = torch.load(TEACHER_VAL_PATH, map_location=DEVICE)
print(f"   Teacher train probs: {teacher_train_probs.shape}")
print(f"   Teacher val probs: {teacher_val_probs.shape}")

# ------------------------------------------------------------
# 4. MODEL DEFINITIONS (v4)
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

class CNN_LSTM_StatPool_FullFusion(nn.Module):
    def __init__(self, n_channels=30, n_fusion_features=144, n_classes=5, lstm_hidden=128):
        super().__init__()
        # 1. Temporal Stream (CNN -> LSTM)
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(64, lstm_hidden, batch_first=True, dropout=0.3, num_layers=1)
        
        # 2. Statistical Pooling on CNN features
        self.stat_pool = StatisticalPooling()
        self.stat_proj = nn.Sequential(
            nn.Linear(64 * 4, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # 3. Tabular Stream (Simple, high-dropout MLP for 144 features)
        self.tabular = nn.Sequential(
            nn.Linear(n_fusion_features, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU()
        )
        
        # 4. Classifier
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden + 64 + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )

    def forward(self, x_seq, x_fusion):
        x = x_seq.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        cnn_out = self.pool2(x)
        
        # LSTM Path
        x_lstm = cnn_out.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x_lstm)
        lstm_out = h_n[-1]
        
        # Stat Pool Path
        stat_feats = self.stat_pool(cnn_out)
        stat_proj = self.stat_proj(stat_feats)
        
        # Tabular Path
        tab_proj = self.tabular(x_fusion)
        
        # Fusion & Classification
        combined = torch.cat([lstm_out, stat_proj, tab_proj], dim=1)
        return self.classifier(combined)

# ------------------------------------------------------------
# 5. DISTILLATION LOSS
# ------------------------------------------------------------
def distillation_loss(student_logits, teacher_probs, true_labels, alpha=0.7, temperature=2.0):
    """
    Combines standard CrossEntropy with KL Divergence from the teacher.
    alpha = weight for true labels, (1-alpha) = weight for teacher.
    """
    # Standard hard label loss
    hard_loss = F.cross_entropy(student_logits, true_labels)
    
    # Soft label loss (KL Divergence)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    soft_loss = F.kl_div(student_log_probs, teacher_probs / temperature, reduction='batchmean') * (temperature ** 2)
    
    return alpha * hard_loss + (1.0 - alpha) * soft_loss

# ------------------------------------------------------------
# 6. DATA LOADERS
# ------------------------------------------------------------
def make_loaders(X_seq, X_fus, y, batch_size=64, shuffle=True):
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
# 7. TRAINING FUNCTION WITH DISTILLATION
# ------------------------------------------------------------
def train_distillation(model, train_loader, val_loader, teacher_train_probs, 
                       epochs=50, patience=15, alpha=0.7, temperature=2.0):
    """Train with Knowledge Distillation from XGBoost."""
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_f1 = 0.0
    best_state = None
    counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        global_idx = 0
        
        for seq, fus, y in train_loader:
            seq, fus, y = seq.to(DEVICE), fus.to(DEVICE), y.to(DEVICE)
            
            # Get teacher probabilities for this batch
            batch_size = y.size(0)
            teacher_probs = teacher_train_probs[global_idx : global_idx + batch_size].to(DEVICE)
            global_idx += batch_size
            
            optimizer.zero_grad()
            out = model(seq, fus)
            
            # Distillation loss
            loss = distillation_loss(out, teacher_probs, y, alpha=alpha, temperature=temperature)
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
                loss = F.cross_entropy(out, y)  # Hard loss for monitoring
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

# ------------------------------------------------------------
# 8. EVALUATION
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
# 9. RUN EXPERIMENT
# ------------------------------------------------------------
print("\n" + "="*70)
print("KNOWLEDGE DISTILLATION TEST")
print("XGBoost Teacher → v4 Student")
print("="*70)

# Configurations to test
configs = [
    {
        "name": "v4 (No Distillation)",
        "alpha": None,  # No distillation
        "temperature": None
    },
    {
        "name": "v4 + Distillation (alpha=0.7, T=2.0)",
        "alpha": 0.7,
        "temperature": 2.0
    },
    {
        "name": "v4 + Distillation (alpha=0.5, T=1.5)",
        "alpha": 0.5,
        "temperature": 1.5
    },
]

results = []

for cfg in configs:
    print(f"\n{'='*50}")
    print(f"Testing: {cfg['name']}")
    print('='*50)

    # Initialize model
    model = CNN_LSTM_StatPool_FullFusion(
        n_channels=30,
        n_fusion_features=144,
        n_classes=5
    ).to(DEVICE)
    
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    if cfg['alpha'] is None:
        # Standard training (no distillation)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
        criterion = nn.CrossEntropyLoss()
        
        def train_standard(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs=50):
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
                    if counter >= 15:
                        break
                
                if (epoch+1) % 10 == 0:
                    print(f"Epoch {epoch+1}: train_loss={train_loss/len(train_loader):.4f}, val_loss={val_loss/len(val_loader):.4f}, val_f1={val_f1:.4f}")
            
            model.load_state_dict(best_state)
            return model, best_val_f1
        
        model, best_val_f1 = train_standard(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs=50)
        
    else:
        # Distillation training
        model, best_val_f1 = train_distillation(
            model, train_loader, val_loader, teacher_train_probs,
            epochs=50, patience=15, alpha=cfg['alpha'], temperature=cfg['temperature']
        )

    # Evaluate
    test_f1, test_acc = evaluate(model, test_loader)
    print(f"Test Macro F1: {test_f1:.4f}, Test Accuracy: {test_acc:.4f}")

    results.append({
        "Model": cfg['name'],
        "Alpha": cfg['alpha'] if cfg['alpha'] is not None else "N/A",
        "Temperature": cfg['temperature'] if cfg['temperature'] is not None else "N/A",
        "Val F1": best_val_f1,
        "Test F1": test_f1,
        "Test Acc": test_acc
    })

# ------------------------------------------------------------
# 10. SUMMARY
# ------------------------------------------------------------
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
df = pd.DataFrame(results)
print(df.to_string(index=False))

out_path = os.path.join(PROJECT_ROOT, "05_results/distillation_results.csv")
df.to_csv(out_path, index=False)
print(f"\nResults saved to: {out_path}")

# ------------------------------------------------------------
# 11. COMPARISON WITH XGBoost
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
