#!/usr/bin/env python3
# resume_statistical_comparison.py
# Resume statistical comparison - only run models that haven't been run yet.
# UPDATED: Fixed rank calculation direction (higher F1 = rank 1)
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.metrics import f1_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from statsmodels.stats.multitest import multipletests
import warnings
warnings.filterwarnings("ignore")

# Try to import XGBoost
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("⚠️ XGBoost not installed. Will skip XGBoost.")

# Try to import torch (for CNN-LSTM)
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from cnn_lstm_fusion import CNNLSTMFusion
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("⚠️ PyTorch not installed. Will skip CNN-LSTM and LSTM-Only.")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

OUTPUT_CSV = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_corrected.csv")
OUTPUT_TXT = os.path.join(PROJECT_ROOT, "05_results/friedman_wilcoxon_corrected_results.txt")

N_SEEDS = 10
SEEDS = list(range(N_SEEDS))

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("="*70)
print("RESUME STATISTICAL COMPARISON (CORRECTED DATA)")
print("="*70)

# Load split
split_a = np.load(SPLIT_PATH, allow_pickle=True)
print(f"✅ Loaded Split A: train={len(split_a['idx_train'])}, "
      f"val={len(split_a['idx_val'])}, test={len(split_a['idx_test'])}")

X_train = split_a['X_train']
y_train = split_a['y_train']
X_val = split_a['X_val']
y_val = split_a['y_val']
X_test = split_a['X_test']
y_test = split_a['y_test']

print(f"   Features: {X_train.shape[1]}")
print(f"   Test samples: {len(X_test)}")
print(f"   Classes: {sorted(set(y_train))}")

# Encode labels for classical models
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)
label_classes = label_encoder.classes_
print(f"   Label mapping: {dict(zip(label_classes, range(len(label_classes))))}")

# Load sequences for deep learning models
if HAS_TORCH:
    seq_data = np.load(SEQ_PATH, allow_pickle=True)
    X_seq_all = seq_data['X_seq']
    print(f"✅ Loaded sequences: {X_seq_all.shape}")
    label_map = joblib.load(LABEL_MAP_PATH)
    print(f"✅ Loaded label map: {label_map}")
    inv_map = {v: k for k, v in label_map.items()}

# Device for deep learning
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if HAS_TORCH else None
if HAS_TORCH:
    print(f"   Using device: {device}")

# ------------------------------------------------------------
# 3. LOAD EXISTING RESULTS (from your previous run)
# ------------------------------------------------------------
print("\n" + "="*70)
print("LOADING EXISTING RESULTS")
print("="*70)

# Your completed results from the previous run
existing_results = {
    'Random Forest': {
        'macro_f1': [0.8371, 0.8383, 0.8354, 0.8349, 0.8335, 0.8352, 0.8329, 0.8335, 0.8357, 0.8350],
        'accuracy': [0.0] * N_SEEDS
    },
    'k-NN': {
        'macro_f1': [0.7966, 0.7982, 0.7994, 0.7993, 0.7986, 0.7968, 0.7990, 0.7984, 0.7956, 0.7971],
        'accuracy': [0.0] * N_SEEDS
    },
    'SVM': {
        'macro_f1': [0.7857, 0.7851, 0.7855, 0.7852, 0.7855, 0.7853, 0.7850, 0.7853, 0.7852, 0.7853],
        'accuracy': [0.0] * N_SEEDS
    }
}

print("   ✅ Loaded existing results:")
for name in existing_results:
    mean_f1 = np.mean(existing_results[name]['macro_f1'])
    print(f"      {name:>15s} : {mean_f1:.4f}")

# ------------------------------------------------------------
# 4. HELPER FUNCTIONS
# ------------------------------------------------------------
def train_classical_model(X_train, y_train, X_test, y_test, model, model_name, seed):
    """Train a classical ML model with a given seed."""
    np.random.seed(seed)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    smote = SMOTE(random_state=seed)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    
    model.fit(X_train_resampled, y_train_resampled)
    y_pred = model.predict(X_test_scaled)
    
    return {
        'macro_f1': f1_score(y_test, y_pred, average='macro'),
        'accuracy': accuracy_score(y_test, y_pred)
    }

def train_cnn_lstm(X_seq_train, X_seq_test, X_fus_train, X_fus_test, 
                   y_train, y_test, n_channels, n_features, seed, is_lstm_only=False):
    """Train CNN-LSTM or LSTM-Only with a given seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    from torch.utils.data import TensorDataset, DataLoader
    
    def make_loader(X_seq, X_fus, y, batch_size, shuffle):
        y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
        ds = TensorDataset(
            torch.tensor(X_seq, dtype=torch.float32),
            torch.tensor(X_fus, dtype=torch.float32),
            y_idx
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
    
    train_loader = make_loader(X_seq_train, X_fus_train, y_train, 64, True)
    test_loader = make_loader(X_seq_test, X_fus_test, y_test, 128, False)
    
    if is_lstm_only:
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
        
        model = LSTMOnly(n_channels=n_channels, n_fusion_features=n_features, n_classes=5).to(device)
    else:
        model = CNNLSTMFusion(n_channels=n_channels, n_fusion_features=n_features, n_classes=5).to(device)
    
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    best_val_loss = float('inf')
    patience = 10
    counter = 0
    
    for epoch in range(60):
        model.train()
        for x_seq, x_fus, y in train_loader:
            x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
            optimiser.zero_grad()
            loss = criterion(model(x_seq, x_fus), y)
            loss.backward()
            optimiser.step()
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_seq, x_fus, y in test_loader:
                x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
                val_loss += criterion(model(x_seq, x_fus), y).item()
        
        avg_val_loss = val_loss / len(test_loader)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break
    
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x_seq, x_fus, y in test_loader:
            x_seq, x_fus = x_seq.to(device), x_fus.to(device)
            preds = model(x_seq, x_fus).argmax(1).cpu().numpy()
            all_preds.extend(preds)
    
    y_pred = np.array([inv_map[i] for i in all_preds])
    return {
        'macro_f1': f1_score(y_test, y_pred, average='macro'),
        'accuracy': accuracy_score(y_test, y_pred)
    }

# ------------------------------------------------------------
# 5. RUN REMAINING MODELS
# ------------------------------------------------------------
print("\n" + "="*70)
print("RUNNING REMAINING MODELS")
print("="*70)

all_results = dict(existing_results)
te_start, te_end = 96, 126
X_fus_train = X_train[:, te_start:te_end]
X_fus_test = X_test[:, te_start:te_end]

# --- XGBoost ---
if HAS_XGBOOST:
    print(f"\n{'='*50}")
    print("Evaluating: XGBoost")
    print('='*50)
    
    results = {'macro_f1': [], 'accuracy': []}
    for seed in SEEDS:
        print(f"   Seed {seed}...", end='', flush=True)
        
        model = xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=6,
            objective='multi:softmax', num_class=len(label_classes),
            subsample=0.8, colsample_bytree=0.8, random_state=seed
        )
        result = train_classical_model(
            X_train, y_train_encoded, X_test, y_test_encoded,
            model, 'XGBoost', seed
        )
        results['macro_f1'].append(result['macro_f1'])
        results['accuracy'].append(result['accuracy'])
        print(f" F1={result['macro_f1']:.4f}")
    
    all_results['XGBoost'] = results
    print(f"\n   Mean F1: {np.mean(results['macro_f1']):.4f} ± {np.std(results['macro_f1']):.4f}")

# --- Deep Learning Models ---
if HAS_TORCH:
    X_seq_train = X_seq_all[split_a['idx_train']]
    X_seq_test = X_seq_all[split_a['idx_test']]
    n_channels = X_seq_train.shape[2]
    n_features = X_fus_train.shape[1]
    
    # LSTM-Only
    print(f"\n{'='*50}")
    print("Evaluating: LSTM-Only")
    print('='*50)
    
    results = {'macro_f1': [], 'accuracy': []}
    for seed in SEEDS:
        print(f"   Seed {seed}...", end='', flush=True)
        result = train_cnn_lstm(
            X_seq_train, X_seq_test, X_fus_train, X_fus_test,
            y_train, y_test, n_channels, n_features, seed, is_lstm_only=True
        )
        results['macro_f1'].append(result['macro_f1'])
        results['accuracy'].append(result['accuracy'])
        print(f" F1={result['macro_f1']:.4f}")
    
    all_results['LSTM-Only'] = results
    print(f"\n   Mean F1: {np.mean(results['macro_f1']):.4f} ± {np.std(results['macro_f1']):.4f}")
    
    # CNN-LSTM
    print(f"\n{'='*50}")
    print("Evaluating: CNN-LSTM")
    print('='*50)
    
    results = {'macro_f1': [], 'accuracy': []}
    for seed in SEEDS:
        print(f"   Seed {seed}...", end='', flush=True)
        result = train_cnn_lstm(
            X_seq_train, X_seq_test, X_fus_train, X_fus_test,
            y_train, y_test, n_channels, n_features, seed, is_lstm_only=False
        )
        results['macro_f1'].append(result['macro_f1'])
        results['accuracy'].append(result['accuracy'])
        print(f" F1={result['macro_f1']:.4f}")
    
    all_results['CNN-LSTM'] = results
    print(f"\n   Mean F1: {np.mean(results['macro_f1']):.4f} ± {np.std(results['macro_f1']):.4f}")

# ------------------------------------------------------------
# 6. STATISTICAL TESTS (WITH FIXED RANK CALCULATION)
# ------------------------------------------------------------
print("\n" + "="*70)
print("FRIEDMAN TEST (Omnibus)")
print("="*70)

model_names = list(all_results.keys())
scores_matrix = np.array([[all_results[name]['macro_f1'][s] for name in model_names] 
                          for s in range(N_SEEDS)])

friedman_stat, friedman_p = friedmanchisquare(*scores_matrix.T)

print(f"\n   Friedman statistic: {friedman_stat:.4f}")
print(f"   p-value: {friedman_p:.6f}")
print(f"   → {'SIGNIFICANT (p<0.05)' if friedman_p < 0.05 else 'NOT SIGNIFICANT (p>=0.05)'}")

print("\n" + "="*70)
print("AVERAGE RANKS (FIXED: HIGHER F1 = RANK 1)")
print("="*70)

if friedman_p < 0.05:
    # --- FIXED: Rank descending (higher F1 = rank 1) ---
    # rankdata ascending gives lowest score rank 1, so we negate scores
    ranks_per_seed = []
    for s in range(N_SEEDS):
        scores = scores_matrix[s, :]
        ranks = rankdata(-scores, method='average')  # NEGATE to make higher F1 -> rank 1
        ranks_per_seed.append(ranks)
    
    ranks_per_seed = np.array(ranks_per_seed)
    avg_ranks = np.mean(ranks_per_seed, axis=0)
    rank_df = pd.DataFrame({'model': model_names, 'avg_rank': avg_ranks}).sort_values('avg_rank')
    
    # --- SANITY CHECK: XGBoost MUST have the lowest (best) rank ---
    xgboost_idx = model_names.index('XGBoost') if 'XGBoost' in model_names else -1
    if xgboost_idx >= 0:
        xgboost_rank = avg_ranks[xgboost_idx]
        min_rank = avg_ranks.min()
        # There should be NO model with a lower (better) rank than XGBoost
        # Since XGBoost has the highest mean F1, it should be rank 1
        # We check that XGBoost's rank equals the minimum rank (or is very close)
        if abs(xgboost_rank - min_rank) > 0.01:
            print(f"   ⚠️ WARNING: XGBoost rank ({xgboost_rank:.2f}) != best rank ({min_rank:.2f})")
            print("   → The rank calculation may still be backwards!")
        else:
            print("   ✅ Sanity check passed: XGBoost has best rank.")
    
    print("\n   Average ranks (lower = better):")
    for _, row in rank_df.iterrows():
        print(f"      {row['model']:>15s} : {row['avg_rank']:.2f}")
    
    # ------------------------------------------------------------
    # 7. PAIRWISE WILCOXON TESTS
    # ------------------------------------------------------------
    print("\n" + "="*70)
    print("PAIRWISE WILCOXON TESTS (Bonferroni-corrected)")
    print("="*70)
    
    pairwise_results = []
    for i, name_i in enumerate(model_names):
        for j, name_j in enumerate(model_names):
            if i < j:
                scores_i = all_results[name_i]['macro_f1']
                scores_j = all_results[name_j]['macro_f1']
                stat, p = wilcoxon(scores_i, scores_j, alternative='two-sided')
                pairwise_results.append({
                    'model1': name_i, 'model2': name_j,
                    'stat': stat, 'p_value': p,
                    'diff': np.mean(scores_i) - np.mean(scores_j)
                })
    
    p_values = [r['p_value'] for r in pairwise_results]
    rejected, p_corrected, _, _ = multipletests(p_values, alpha=0.05, method='bonferroni')
    
    for i, r in enumerate(pairwise_results):
        r['p_corrected'] = p_corrected[i]
        r['significant'] = rejected[i]
    
    print("\n   Pairwise comparisons:")
    for r in pairwise_results:
        sig_str = "✅ SIGNIFICANT" if r['significant'] else "❌ NOT significant"
        print(f"      {r['model1']:>15s} vs {r['model2']:<15s} : "
              f"diff={r['diff']:+.4f}, p_corrected={r['p_corrected']:.6f} → {sig_str}")
    
    best_model = rank_df.iloc[0]['model']
    print(f"\n   🏆 Best model (lowest average rank): {best_model}")

# ------------------------------------------------------------
# 8. SAVE RESULTS
# ------------------------------------------------------------
print("\n" + "="*70)
print("SAVING RESULTS")
print("="*70)

results_df = pd.DataFrame([
    {'model': name, 'seed': s, 
     'macro_f1': all_results[name]['macro_f1'][s],
     'accuracy': all_results[name]['accuracy'][s]}
    for name in model_names for s in range(N_SEEDS)
])
results_df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Full results saved to: {OUTPUT_CSV}")

with open(OUTPUT_TXT, 'w') as f:
    f.write("="*70 + "\n")
    f.write("FULL STATISTICAL COMPARISON (CORRECTED DATA)\n")
    f.write("="*70 + "\n\n")
    f.write(f"Models: {', '.join(model_names)}\n\n")
    f.write("Mean ± Std Macro F1:\n")
    for name in model_names:
        mean = np.mean(all_results[name]['macro_f1'])
        std = np.std(all_results[name]['macro_f1'])
        f.write(f"   {name:>15s} : {mean:.4f} ± {std:.4f}\n")
    f.write(f"\nFriedman: χ²={friedman_stat:.4f}, p={friedman_p:.6f}\n")
    if friedman_p < 0.05:
        f.write(f"Best model: {best_model}\n")

print(f"✅ Summary saved to: {OUTPUT_TXT}")

print("\n" + "="*70)
print("✅ STATISTICAL COMPARISON COMPLETE")
print(f"   - Friedman p-value: {friedman_p:.6f}")
if friedman_p < 0.05:
    print(f"   - Best model: {best_model}")
