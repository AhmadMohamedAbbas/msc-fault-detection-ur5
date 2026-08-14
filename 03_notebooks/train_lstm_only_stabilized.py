#!/usr/bin/env python3
# train_lstm_only_stabilized.py
# LSTM-only with stabilization (LR=5e-4, clip, cosine annealing)
# No sampler, matching the winning CNN-LSTM protocol.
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
# 1. LSTM-ONLY ARCHITECTURE (same as before)
# ------------------------------------------------------------
class LSTMOnly(nn.Module):
    def __init__(self, n_channels=30, n_fusion_features=30, n_classes=5,
                 lstm_hidden=128, lstm_dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_channels, lstm_hidden, batch_first=True, dropout=lstm_dropout, num_layers=1)
        self.fusion_proj = nn.Linear(n_fusion_features, 32)
        self.relu = nn.ReLU()
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )
    def forward(self, x_seq, x_fusion):
        _, (h_n, _) = self.lstm(x_seq)
        lstm_out = h_n[-1]
        fusion_out = self.relu(self.fusion_proj(x_fusion))
        combined = torch.cat([lstm_out, fusion_out], dim=1)
        return self.classifier(combined)

# ------------------------------------------------------------
# 2. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results/stabilized_lstm_only")
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_SEEDS = 5  # or 10 if you want; supervisor said 5 is enough for now
SEEDS = [42, 123, 456, 789, 1012]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ------------------------------------------------------------
# 3. LOAD DATA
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

te_start, te_end = 96, 126
X_fus_train = split_a['X_train'][:, te_start:te_end]
X_fus_val   = split_a['X_val'][:, te_start:te_end]
X_fus_test  = split_a['X_test'][:, te_start:te_end]

y_train = split_a['y_train']
y_val   = split_a['y_val']
y_test  = split_a['y_test']

print(f"Train: {len(X_seq_train)}, Val: {len(X_seq_val)}, Test: {len(X_seq_test)}")

# ------------------------------------------------------------
# 4. DATA LOADERS (no sampler)
# ------------------------------------------------------------
def make_loader(X_seq, X_fus, y, batch_size, shuffle=True):
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

train_loader = make_loader(X_seq_train, X_fus_train, y_train, 64, shuffle=True)
val_loader   = make_loader(X_seq_val, X_fus_val, y_val, 64, shuffle=False)
test_loader  = make_loader(X_seq_test, X_fus_test, y_test, 128, shuffle=False)

# ------------------------------------------------------------
# 5. TRAINING FUNCTION (stabilized)
# ------------------------------------------------------------
def train_model_stabilized(model, train_loader, val_loader, criterion, epochs=60, patience=15):
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_f1 = 0.0
    best_state = None
    counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x_seq, x_fus, y in train_loader:
            x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x_seq, x_fus)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x_seq, x_fus, y in val_loader:
                x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
                out = model(x_seq, x_fus)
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
        
        if (epoch+1) % 20 == 0 or epoch == 0:
            print(f"   Epoch {epoch+1}: train_loss={train_loss/len(train_loader):.4f}, val_loss={val_loss/len(val_loader):.4f}, val_f1={val_f1:.4f}")
    
    model.load_state_dict(best_state)
    return model, best_val_f1

def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x_seq, x_fus, y in loader:
            x_seq, x_fus = x_seq.to(device), x_fus.to(device)
            out = model(x_seq, x_fus)
            preds = out.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())
    y_pred = np.array([inv_map[i] for i in all_preds])
    y_true = np.array([inv_map[l] for l in all_labels])
    return f1_score(y_true, y_pred, average='macro'), accuracy_score(y_true, y_pred)

# ------------------------------------------------------------
# 6. RUN EXPERIMENTS (5 seeds)
# ------------------------------------------------------------
print("\n" + "="*70)
print("LSTM-Only with Stabilization (5 seeds)")
print("="*70)

results = []
for seed in SEEDS:
    print(f"\nSeed {seed}...")
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = LSTMOnly(n_channels=30, n_fusion_features=30, n_classes=5).to(device)
    criterion = nn.CrossEntropyLoss()  # no class_weight needed (stabilization handles it)
    
    model, best_val_f1 = train_model_stabilized(model, train_loader, val_loader, criterion)
    test_f1, test_acc = evaluate(model, test_loader)
    print(f"Test F1: {test_f1:.4f}, Acc: {test_acc:.4f}")
    results.append({'seed': seed, 'val_f1': best_val_f1, 'test_f1': test_f1, 'test_acc': test_acc})

# Save results
import pandas as pd
df = pd.DataFrame(results)
df.to_csv(os.path.join(OUTPUT_DIR, 'lstm_only_stabilized_results.csv'), index=False)
print("\nSummary:")
print(df[['test_f1', 'test_acc']].describe())
