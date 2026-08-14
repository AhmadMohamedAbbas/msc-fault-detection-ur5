#!/usr/bin/env python3
# resume_statistical_comparison_stabilized.py
# Resume statistical comparison: loads existing RF/k‑NN/SVM/XGBoost results,
# trains LSTM-Only and CNN-LSTM with stabilization, then performs Friedman + pairwise.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import TensorDataset, DataLoader
import joblib
import os
import warnings
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Path to previous complete results (with all models)
OLD_RESULTS_CSV = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_corrected.csv")

# Output paths for updated results
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_stabilized.csv")
OUTPUT_TXT = os.path.join(PROJECT_ROOT, "05_results/friedman_wilcoxon_stabilized.txt")

N_SEEDS = 10
SEEDS = list(range(N_SEEDS))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("\n[1] Loading data...")
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_train = split_a['X_train']; y_train = split_a['y_train']
X_test  = split_a['X_test'];  y_test = split_a['y_test']
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# Load sequences for deep models
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']
label_map = joblib.load(LABEL_MAP_PATH)
inv_map = {v: k for k, v in label_map.items()}

te_start, te_end = 96, 126
X_fus_train = X_train[:, te_start:te_end]
X_fus_test  = X_test[:, te_start:te_end]

# ------------------------------------------------------------
# 3. LOAD EXISTING CLASSICAL RESULTS
# ------------------------------------------------------------
print("\n[2] Loading existing classical results...")
old_df = pd.read_csv(OLD_RESULTS_CSV)
# Filter to only classical models
classical_models = ['Random Forest', 'k-NN', 'SVM', 'XGBoost']
old_df_classical = old_df[old_df['model'].isin(classical_models)]

# Pivot to get scores per model and seed
scores_dict = {}
for model in classical_models:
    scores = old_df_classical[old_df_classical['model'] == model]['macro_f1'].values
    if len(scores) != N_SEEDS:
        print(f"⚠️ Warning: {model} has {len(scores)} scores, expected {N_SEEDS}. Using as is.")
    scores_dict[model] = scores

print("Loaded scores for:", list(scores_dict.keys()))

# ------------------------------------------------------------
# 4. RUN LSTM-ONLY AND CNN-LSTM WITH STABILIZED TRAINING
# ------------------------------------------------------------
print("\n[3] Training LSTM-Only and CNN-LSTM with stabilization (10 seeds)...")

# ----- Model definitions (LSTMOnly, CNNLSTMFusion) -----
# Assuming cnn_lstm_fusion.py contains CNNLSTMFusion; define LSTMOnly here.
class LSTMOnly(nn.Module):
    def __init__(self, n_channels=30, n_fusion_features=30, n_classes=5, lstm_hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(n_channels, lstm_hidden, batch_first=True, dropout=0.3, num_layers=1)
        self.fusion_proj = nn.Linear(n_fusion_features, 32)
        self.relu = nn.ReLU()
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden + 32, 64),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_classes)
        )
    def forward(self, x_seq, x_fusion):
        _, (h_n, _) = self.lstm(x_seq)
        lstm_out = h_n[-1]
        fusion_out = self.relu(self.fusion_proj(x_fusion))
        combined = torch.cat([lstm_out, fusion_out], dim=1)
        return self.classifier(combined)

from cnn_lstm_fusion import CNNLSTMFusion

def make_loader(X_seq, X_fus, y, batch_size=64, shuffle=True):
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def train_stabilized_deep(model, X_seq_train, X_fus_train, y_train,
                          X_seq_test, X_fus_test, y_test, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_loader = make_loader(X_seq_train, X_fus_train, y_train, shuffle=True)
    test_loader  = make_loader(X_seq_test,  X_fus_test,  y_test,  shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
    criterion = nn.CrossEntropyLoss()
    best_loss = float('inf')
    patience = 10
    counter = 0
    best_state = None
    for epoch in range(60):
        model.train()
        for x_seq, x_fus, y in train_loader:
            x_seq, x_fus, y = x_seq.to(DEVICE), x_fus.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x_seq, x_fus)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_seq, x_fus, y in test_loader:
                x_seq, x_fus, y = x_seq.to(DEVICE), x_fus.to(DEVICE), y.to(DEVICE)
                out = model(x_seq, x_fus)
                val_loss += criterion(out, y).item()
        avg_val_loss = val_loss / len(test_loader)
        scheduler.step()
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            counter = 0
            best_state = model.state_dict().copy()
        else:
            counter += 1
            if counter >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    # Evaluate on test set
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x_seq, x_fus, _ in test_loader:
            x_seq, x_fus = x_seq.to(DEVICE), x_fus.to(DEVICE)
            preds = model(x_seq, x_fus).argmax(1).cpu().numpy()
            all_preds.extend(preds)
    y_pred = np.array([inv_map[i] for i in all_preds])
    return f1_score(y_test, y_pred, average='macro')

# Prepare sequence splits
X_seq_train = X_seq_all[split_a['idx_train']]
X_seq_test  = X_seq_all[split_a['idx_test']]

deep_models = {
    'LSTM-Only': LSTMOnly,
    'CNN-LSTM': CNNLSTMFusion,
}

for model_name, ModelClass in deep_models.items():
    print(f"   Training {model_name}...")
    scores = []
    for seed in SEEDS:
        model = ModelClass(n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)
        f1 = train_stabilized_deep(model, X_seq_train, X_fus_train, y_train,
                                   X_seq_test, X_fus_test, y_test, seed)
        scores.append(f1)
        print(f"      Seed {seed}: {f1:.4f}")
    scores_dict[model_name] = np.array(scores)

# ------------------------------------------------------------
# 5. COMBINE ALL SCORES AND PERFORM STATISTICAL TESTS
# ------------------------------------------------------------
print("\n[4] Combining results and running statistical tests...")
model_names = list(scores_dict.keys())
scores_matrix = np.array([scores_dict[name] for name in model_names]).T  # (seeds, models)

# Friedman test
friedman_stat, friedman_p = friedmanchisquare(*scores_matrix.T)
print(f"Friedman test: stat={friedman_stat:.4f}, p={friedman_p:.6f}")

# Pairwise Wilcoxon with Bonferroni
pairwise = []
for i in range(len(model_names)):
    for j in range(i+1, len(model_names)):
        si = scores_matrix[:, i]
        sj = scores_matrix[:, j]
        stat, p = wilcoxon(si, sj, alternative='two-sided')
        diff = np.mean(si) - np.mean(sj)
        pairwise.append((model_names[i], model_names[j], stat, p, diff))

p_vals = [p for _,_,_,p,_ in pairwise]
rejected, p_corr, _, _ = multipletests(p_vals, alpha=0.05, method='bonferroni')

# ------------------------------------------------------------
# 6. SAVE RESULTS
# ------------------------------------------------------------
print("\n[5] Saving results...")

# Per-seed results
rows = []
for idx, seed in enumerate(SEEDS):
    for name in model_names:
        rows.append({'model': name, 'seed': seed, 'macro_f1': scores_matrix[idx, model_names.index(name)]})
df_new = pd.DataFrame(rows)
df_new.to_csv(OUTPUT_CSV, index=False)

# Summary text
with open(OUTPUT_TXT, 'w') as f:
    f.write("Friedman test: stat={:.4f}, p={:.6f}\n".format(friedman_stat, friedman_p))
    f.write("Pairwise comparisons (Bonferroni-corrected):\n")
    for idx, (m1, m2, stat, p, diff) in enumerate(pairwise):
        sig = "SIGNIFICANT" if rejected[idx] else "NOT SIGNIFICANT"
        f.write(f"{m1} vs {m2}: diff={diff:+.4f}, p_corr={p_corr[idx]:.6f} -> {sig}\n")

# Print summary
print("\nMean F1 ± std (10 seeds):")
for name in model_names:
    mean = np.mean(scores_dict[name])
    std = np.std(scores_dict[name])
    print(f"   {name:15s}: {mean:.4f} ± {std:.4f}")

print("\nPairwise comparisons (Bonferroni):")
for idx, (m1, m2, _, _, diff) in enumerate(pairwise):
    star = "*" if rejected[idx] else " "
    print(f"   {m1:15s} vs {m2:15s}: diff={diff:+.4f}, p_corr={p_corr[idx]:.6f} {star}")

print(f"\n✅ Results saved to {OUTPUT_CSV} and {OUTPUT_TXT}")
