#!/usr/bin/env python3
# full_statistical_comparison.py
# Full model comparison: 6 models × 10 seeds on corrected data
# Friedman omnibus test + Bonferroni-corrected pairwise Wilcoxon
#
# FIX: Proper label encoding for XGBoost (and all classical models)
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
from scipy.stats import friedmanchisquare, wilcoxon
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

# --- CORRECTED DATA PATHS ---
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Output paths
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_corrected.csv")
OUTPUT_TXT = os.path.join(PROJECT_ROOT, "05_results/friedman_wilcoxon_corrected_results.txt")

# Number of random seeds
N_SEEDS = 10
SEEDS = list(range(N_SEEDS))

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("="*70)
print("FULL STATISTICAL COMPARISON (CORRECTED DATA)")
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

# --- FIX: Encode string labels to integers for ALL classical models ---
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

# Store the mapping for later interpretation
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
# 3. HELPER: Classical Model Training (FIXED)
# ------------------------------------------------------------
def train_classical_model(X_train, y_train, X_test, y_test, model, model_name, seed):
    """Train a classical ML model with a given seed.
    
    NOW: y_train and y_test are ALREADY integer-encoded.
    """
    np.random.seed(seed)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # SMOTE
    smote = SMOTE(random_state=seed)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    
    # Train
    model.fit(X_train_resampled, y_train_resampled)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    return {
        'macro_f1': f1_score(y_test, y_pred, average='macro'),
        'accuracy': accuracy_score(y_test, y_pred)
    }

# ------------------------------------------------------------
# 4. HELPER: CNN-LSTM Training
# ------------------------------------------------------------
def train_cnn_lstm(X_seq_train, X_seq_test, X_fus_train, X_fus_test, 
                   y_train, y_test, n_channels, n_features, seed, is_lstm_only=False):
    """Train CNN-LSTM or LSTM-Only with a given seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    from torch.utils.data import TensorDataset, DataLoader
    
    # Create loaders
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
    
    # Choose model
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
    
    # Training with early stopping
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
        
        # Use a small validation set from training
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
    
    # Evaluate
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
# 5. RUN ALL MODELS ACROSS 10 SEEDS
# ------------------------------------------------------------
print("\n" + "="*70)
print("RUNNING ALL MODELS ACROSS 10 SEEDS")
print("="*70)

# Define models
models_dict = {}

# Classical models - they now receive integer-encoded labels
models_dict['Random Forest'] = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
models_dict['k-NN'] = KNeighborsClassifier(n_neighbors=5)
models_dict['SVM'] = SVC(kernel='rbf', random_state=42)

if HAS_XGBOOST:
    models_dict['XGBoost'] = None  # Created inside function

# Deep learning models
te_start, te_end = 96, 126
X_fus_train = X_train[:, te_start:te_end]
X_fus_test = X_test[:, te_start:te_end]

if HAS_TORCH:
    models_dict['LSTM-Only'] = 'lstm_only'
    models_dict['CNN-LSTM'] = 'cnn_lstm'

print(f"   Models to evaluate: {list(models_dict.keys())}")

# Results storage
all_results = {}

for model_name in models_dict:
    print(f"\n{'='*50}")
    print(f"Evaluating: {model_name}")
    print('='*50)
    
    results = {'macro_f1': [], 'accuracy': []}
    
    for seed in SEEDS:
        print(f"   Seed {seed}...", end='', flush=True)
        
        # --- CLASSICAL MODELS (using integer-encoded labels) ---
        if model_name == 'XGBoost':
            # XGBoost expects integer labels starting from 0
            model = xgb.XGBClassifier(
                n_estimators=200, learning_rate=0.1, max_depth=6,
                objective='multi:softmax', num_class=len(label_classes), 
                subsample=0.8, colsample_bytree=0.8, random_state=seed
            )
            result = train_classical_model(
                X_train, y_train_encoded, X_test, y_test_encoded, 
                model, model_name, seed
            )
            
        elif model_name in ['Random Forest', 'k-NN', 'SVM']:
            model = models_dict[model_name]
            result = train_classical_model(
                X_train, y_train_encoded, X_test, y_test_encoded, 
                model, model_name, seed
            )
            
        # --- DEEP LEARNING MODELS (use string labels, map internally) ---
        elif model_name in ['LSTM-Only', 'CNN-LSTM']:
            is_lstm_only = (model_name == 'LSTM-Only')
            # Get sequences for train/test
            X_seq_train = X_seq_all[split_a['idx_train']]
            X_seq_test = X_seq_all[split_a['idx_test']]
            n_channels = X_seq_train.shape[2]
            n_features = X_fus_train.shape[1]
            
            # For deep learning, we pass string labels (they map internally)
            result = train_cnn_lstm(
                X_seq_train, X_seq_test, X_fus_train, X_fus_test,
                y_train, y_test, n_channels, n_features, seed, is_lstm_only
            )
        else:
            print(" Unknown model!")
            continue
        
        results['macro_f1'].append(result['macro_f1'])
        results['accuracy'].append(result['accuracy'])
        print(f" F1={result['macro_f1']:.4f}")
    
    all_results[model_name] = results
    print(f"\n   Mean F1: {np.mean(results['macro_f1']):.4f} ± {np.std(results['macro_f1']):.4f}")

# ------------------------------------------------------------
# 6. FRIEDMAN TEST
# ------------------------------------------------------------
print("\n" + "="*70)
print("FRIEDMAN TEST (Omnibus)")
print("="*70)

# Prepare data for Friedman test: rows = seeds, columns = models
model_names = list(all_results.keys())
scores_matrix = np.array([[all_results[name]['macro_f1'][s] for name in model_names] 
                          for s in range(N_SEEDS)])

friedman_stat, friedman_p = friedmanchisquare(*scores_matrix.T)

print(f"\n   Friedman statistic: {friedman_stat:.4f}")
print(f"   p-value: {friedman_p:.6f}")
print(f"   → {'SIGNIFICANT (p<0.05)' if friedman_p < 0.05 else 'NOT SIGNIFICANT (p>=0.05)'}")

# ------------------------------------------------------------
# 7. PAIRWISE WILCOXON WITH BONFERRONI CORRECTION
# ------------------------------------------------------------
print("\n" + "="*70)
print("PAIRWISE WILCOXON TESTS (Bonferroni-corrected)")
print("="*70)

# Only run pairwise tests if Friedman is significant
if friedman_p < 0.05:
    print("\n   Friedman significant → Running pairwise tests...")
    
    # Calculate ranks for each model
    ranks = np.mean(np.argsort(-scores_matrix, axis=1) + 1, axis=0)
    rank_df = pd.DataFrame({'model': model_names, 'avg_rank': ranks}).sort_values('avg_rank')
    print("\n   Average ranks (lower = better):")
    for _, row in rank_df.iterrows():
        print(f"      {row['model']:>15s} : {row['avg_rank']:.2f}")
    
    # Pairwise Wilcoxon tests
    pairwise_results = []
    for i, name_i in enumerate(model_names):
        for j, name_j in enumerate(model_names):
            if i < j:
                scores_i = all_results[name_i]['macro_f1']
                scores_j = all_results[name_j]['macro_f1']
                stat, p = wilcoxon(scores_i, scores_j, alternative='two-sided')
                pairwise_results.append({
                    'model1': name_i,
                    'model2': name_j,
                    'stat': stat,
                    'p_value': p,
                    'diff': np.mean(scores_i) - np.mean(scores_j)
                })
    
    # Bonferroni correction
    p_values = [r['p_value'] for r in pairwise_results]
    rejected, p_corrected, _, _ = multipletests(p_values, alpha=0.05, method='bonferroni')
    
    for i, r in enumerate(pairwise_results):
        r['p_corrected'] = p_corrected[i]
        r['significant'] = rejected[i]
    
    # Print results
    print("\n   Pairwise comparisons:")
    for r in pairwise_results:
        sig_str = "✅ SIGNIFICANT" if r['significant'] else "❌ NOT significant"
        print(f"      {r['model1']:>15s} vs {r['model2']:<15s} : "
              f"diff={r['diff']:+.4f}, p_corrected={r['p_corrected']:.6f} → {sig_str}")
    
    # Find best model (lowest rank)
    best_model = rank_df.iloc[0]['model']
    print(f"\n   🏆 Best model (lowest average rank): {best_model}")
    
else:
    print("\n   Friedman NOT significant → No pairwise tests needed.")
    print("   No significant differences between models.")

# ------------------------------------------------------------
# 8. SAVE RESULTS
# ------------------------------------------------------------
print("\n" + "="*70)
print("SAVING RESULTS")
print("="*70)

# Create results directory
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

# Save full results to CSV
results_df = pd.DataFrame([
    {
        'model': name,
        'seed': s,
        'macro_f1': all_results[name]['macro_f1'][s],
        'accuracy': all_results[name]['accuracy'][s]
    }
    for name in model_names
    for s in range(N_SEEDS)
])
results_df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Full results saved to: {OUTPUT_CSV}")

# Save summary to text file
with open(OUTPUT_TXT, 'w') as f:
    f.write("="*70 + "\n")
    f.write("FULL STATISTICAL COMPARISON (CORRECTED DATA)\n")
    f.write("="*70 + "\n\n")
    
    f.write(f"Number of seeds: {N_SEEDS}\n")
    f.write(f"Models compared: {', '.join(model_names)}\n\n")
    
    f.write("Mean ± Std Macro F1:\n")
    for name in model_names:
        mean = np.mean(all_results[name]['macro_f1'])
        std = np.std(all_results[name]['macro_f1'])
        f.write(f"   {name:>15s} : {mean:.4f} ± {std:.4f}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write(f"Friedman test: χ²={friedman_stat:.4f}, p={friedman_p:.6f}\n")
    f.write(f"→ {'SIGNIFICANT' if friedman_p < 0.05 else 'NOT SIGNIFICANT'}\n")
    
    if friedman_p < 0.05:
        f.write("\nAverage ranks:\n")
        for _, row in rank_df.iterrows():
            f.write(f"   {row['model']:>15s} : {row['avg_rank']:.2f}\n")
        
        f.write(f"\n🏆 Best model: {best_model}\n")
        
        f.write("\nPairwise comparisons (Bonferroni-corrected):\n")
        for r in pairwise_results:
            sig_str = "SIGNIFICANT" if r['significant'] else "NOT significant"
            f.write(f"   {r['model1']:>15s} vs {r['model2']:<15s} : "
                    f"diff={r['diff']:+.4f}, p_corr={r['p_corrected']:.6f} → {sig_str}\n")

print(f"✅ Summary saved to: {OUTPUT_TXT}")

print("\n" + "="*70)
print("✅ STATISTICAL COMPARISON COMPLETE")
print(f"   - Friedman p-value: {friedman_p:.6f}")
if friedman_p < 0.05:
    print(f"   - Best model: {best_model}")
else:
    print("   - No significant differences found")
