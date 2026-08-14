#!/usr/bin/env python3
# full_statistical_comparison_stabilized.py (with model saving – FIXED)
# Uses shared training function from cnn_lstm_train_stabilized.py
# Saves each CNN-LSTM model per seed for ensemble validation.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
from torch.utils.data import TensorDataset, DataLoader
import joblib
import os
import warnings
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# Import shared training function
from cnn_lstm_train_stabilized import train_cnn_lstm_stabilized

# Try importing XGBoost
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("⚠️ XGBoost not installed, skipping.")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

OUTPUT_CSV = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_stabilized_fixed.csv")
OUTPUT_TXT = os.path.join(PROJECT_ROOT, "05_results/friedman_wilcoxon_stabilized_fixed.txt")
MODEL_DIR = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_seeds")
os.makedirs(MODEL_DIR, exist_ok=True)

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
X_val = split_a['X_val']; y_val = split_a['y_val']
X_test = split_a['X_test']; y_test = split_a['y_test']
print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
print(f"Features: {X_train.shape[1]}")

# Encode labels for classical models
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_val_encoded = label_encoder.transform(y_val)
y_test_encoded = label_encoder.transform(y_test)
class_names = label_encoder.classes_
print(f"Label encoding: {dict(zip(class_names, range(len(class_names))))}")

# Load sequences for deep models
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']
label_map = joblib.load(LABEL_MAP_PATH)
inv_map = {v: k for k, v in label_map.items()}

te_start, te_end = 96, 126
X_fus_train = X_train[:, te_start:te_end]
X_fus_val = X_val[:, te_start:te_end]
X_fus_test = X_test[:, te_start:te_end]

# ------------------------------------------------------------
# 3. CLASSICAL MODELS
# ------------------------------------------------------------
def train_classical(X_train, y_train, X_test, y_test, model, seed):
    np.random.seed(seed)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    smote = SMOTE(random_state=seed)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    model.fit(X_res, y_res)
    y_pred = model.predict(X_test_scaled)
    return f1_score(y_test, y_pred, average='macro')

# ------------------------------------------------------------
# 4. LOAD EXISTING CLASSICAL RESULTS
# ------------------------------------------------------------
print("\n[2] Loading existing classical results...")
OLD_RESULTS_CSV = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_corrected.csv")
old_df = pd.read_csv(OLD_RESULTS_CSV)
classical_models = ['Random Forest', 'k-NN', 'SVM', 'XGBoost']

scores_dict = {}
for model in classical_models:
    scores = old_df[old_df['model'] == model]['macro_f1'].values
    if len(scores) != N_SEEDS:
        print(f"⚠️ Warning: {model} has {len(scores)} scores, expected {N_SEEDS}. Using available.")
    else:
        scores_dict[model] = scores
print("Loaded classical scores for:", list(scores_dict.keys()))

# If XGBoost not in dict, train it fresh
if 'XGBoost' not in scores_dict and HAS_XGBOOST:
    print("\n[2b] Training XGBoost fresh (10 seeds)...")
    xgb_scores = []
    for seed in SEEDS:
        model = xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=6,
            objective='multi:softmax', num_class=len(class_names),
            subsample=0.8, colsample_bytree=0.8, random_state=seed
        )
        f1 = train_classical(X_train, y_train_encoded, X_test, y_test_encoded, model, seed)
        xgb_scores.append(f1)
        print(f"   Seed {seed}: {f1:.4f}")
    scores_dict['XGBoost'] = np.array(xgb_scores)

# ------------------------------------------------------------
# 5. DEEP MODELS WITH SHARED STABILIZED TRAINING
# ------------------------------------------------------------
from cnn_lstm_fusion import CNNLSTMFusion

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

def make_loader(X_seq, X_fus, y, batch_size=64, shuffle=True):
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fus, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def train_and_save_deep(model_class, seed, save_path):
    """Train a deep model and save it if save_path is provided."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    X_seq_train = X_seq_all[split_a['idx_train']]
    X_seq_val = X_seq_all[split_a['idx_val']]
    X_seq_test = X_seq_all[split_a['idx_test']]
    
    train_loader = make_loader(X_seq_train, X_fus_train, y_train, batch_size=64, shuffle=True)
    val_loader = make_loader(X_seq_val, X_fus_val, y_val, batch_size=64, shuffle=False)
    test_loader = make_loader(X_seq_test, X_fus_test, y_test, batch_size=128, shuffle=False)
    
    model = model_class(n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)
    
    # Stabilized training
    model, best_val_f1, best_val_loss = train_cnn_lstm_stabilized(
        model, train_loader, val_loader, DEVICE,
        epochs=60, patience=10, lr=5e-4, weight_decay=1e-4, clip_norm=1.0,
        verbose=False
    )
    
    # Save the model only if save_path is not None
    if save_path is not None:
        torch.save(model.state_dict(), save_path)
    
    # Evaluate on test set
    model.eval()
    all_preds = []
    all_probs = []
    with torch.no_grad():
        for x_seq, x_fus, _ in test_loader:
            x_seq, x_fus = x_seq.to(DEVICE), x_fus.to(DEVICE)
            out = model(x_seq, x_fus)
            preds = out.argmax(1).cpu().numpy()
            probs = torch.softmax(out, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_probs.extend(probs)
    
    y_pred = np.array([inv_map[i] for i in all_preds])
    f1 = f1_score(y_test, y_pred, average='macro')
    return f1, np.vstack(all_probs)

# LSTM-Only (no saving)
print("\n[3] Training LSTM-Only with stabilization (shared function)...")
lstm_scores = []
for seed in SEEDS:
    f1, _ = train_and_save_deep(LSTMOnly, seed, None)  # save_path = None
    lstm_scores.append(f1)
    print(f"   Seed {seed}: {f1:.4f}")
scores_dict['LSTM-Only'] = np.array(lstm_scores)

# CNN-LSTM (SAVE each model)
print("\n[4] Training CNN-LSTM with stabilization (shared function)...")
cnn_scores = []
cnn_probs_dict = {}
for seed in SEEDS:
    save_path = os.path.join(MODEL_DIR, f"cnn_lstm_seed_{seed}.pt")
    f1, probs = train_and_save_deep(CNNLSTMFusion, seed, save_path)
    cnn_scores.append(f1)
    cnn_probs_dict[seed] = probs
    print(f"   Seed {seed}: {f1:.4f} (saved to {save_path})")
scores_dict['CNN-LSTM'] = np.array(cnn_scores)

# Save the CNN probabilities for ensemble validation
np.savez(os.path.join(PROJECT_ROOT, "05_results/cnn_probs_all_seeds.npz"), **{f"seed{s}": cnn_probs_dict[s] for s in SEEDS})

# ------------------------------------------------------------
# 6. STATISTICAL TESTS
# ------------------------------------------------------------
print("\n[5] Running statistical tests...")
model_names = list(scores_dict.keys())
scores_matrix = np.array([scores_dict[name] for name in model_names]).T

friedman_stat, friedman_p = friedmanchisquare(*scores_matrix.T)
print(f"Friedman test: stat={friedman_stat:.4f}, p={friedman_p:.6f}")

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
# 7. SAVE RESULTS
# ------------------------------------------------------------
print("\n[6] Saving results...")
rows = []
for idx, seed in enumerate(SEEDS):
    for name in model_names:
        rows.append({'model': name, 'seed': seed, 'macro_f1': scores_matrix[idx, model_names.index(name)]})
df_new = pd.DataFrame(rows)
df_new.to_csv(OUTPUT_CSV, index=False)

with open(OUTPUT_TXT, 'w') as f:
    f.write("Friedman test: stat={:.4f}, p={:.6f}\n".format(friedman_stat, friedman_p))
    for idx, (m1, m2, stat, p, diff) in enumerate(pairwise):
        sig = "SIGNIFICANT" if rejected[idx] else "NOT SIGNIFICANT"
        f.write(f"{m1} vs {m2}: diff={diff:+.4f}, p_corr={p_corr[idx]:.6f} -> {sig}\n")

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
print(f"✅ CNN-LSTM models saved to {MODEL_DIR}/")
