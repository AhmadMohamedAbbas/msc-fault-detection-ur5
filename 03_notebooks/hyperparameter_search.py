#!/usr/bin/env python3
# hyperparameter_search.py
# Small hyperparameter search for CNN-LSTM with WeightedRandomSampler.
# 3x2x2 = 12 configurations, single run each.
# Winner selected on VALIDATION macro F1.
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
import joblib
import os
import warnings
import itertools
import time
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Output directory for search results
SEARCH_DIR = os.path.join(PROJECT_ROOT, "05_results/hyperparameter_search")
os.makedirs(SEARCH_DIR, exist_ok=True)

# ------------------------------------------------------------
# 2. HYPERPARAMETER GRID
# ------------------------------------------------------------
# Small, deliberately bounded grid
lstm_hidden_values = [64, 128, 256]
dropout_values = [0.3, 0.5]
learning_rate_values = [1e-3, 5e-4]

configs = []
for lstm_hidden, dropout, lr in itertools.product(lstm_hidden_values, dropout_values, learning_rate_values):
    configs.append({
        'lstm_hidden': lstm_hidden,
        'dropout': dropout,
        'learning_rate': lr,
        'config_id': f"h{lstm_hidden}_d{dropout}_lr{lr:.0e}".replace('.', '').replace('e-', 'e')
    })

print("="*70)
print("HYPERPARAMETER SEARCH (SMALL GRID)")
print("="*70)
print(f"Total configurations: {len(configs)}")
print("\nConfigurations:")
for i, c in enumerate(configs):
    print(f"   {i+1:2d}. LSTM={c['lstm_hidden']}, Dropout={c['dropout']}, LR={c['learning_rate']:.1e}")

# ------------------------------------------------------------
# 3. LOAD DATA (once, reused for all configs)
# ------------------------------------------------------------
print("\n[1] Loading data...")

seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']
print(f"   Sequences: {X_seq_all.shape}")

split_a = np.load(SPLIT_PATH, allow_pickle=True)
print(f"   Split A: train={len(split_a['idx_train'])}, "
      f"val={len(split_a['idx_val'])}, test={len(split_a['idx_test'])}")

label_map = joblib.load(LABEL_MAP_PATH)
print(f"   Label map: {label_map}")
inv_map = {v: k for k, v in label_map.items()}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Device: {device}")

# ------------------------------------------------------------
# 4. PREPARE DATA LOADERS (reused for all configs)
# ------------------------------------------------------------
print("\n[2] Preparing data loaders...")

# Get sequences
X_seq_train = X_seq_all[split_a['idx_train']]
X_seq_val = X_seq_all[split_a['idx_val']]
X_seq_test = X_seq_all[split_a['idx_test']]

# Fusion features
te_start, te_end = 96, 126
X_fus_train = split_a['X_train'][:, te_start:te_end]
X_fus_val = split_a['X_val'][:, te_start:te_end]
X_fus_test = split_a['X_test'][:, te_start:te_end]

y_train = split_a['y_train']
y_val = split_a['y_val']
y_test = split_a['y_test']

# Convert labels to indices
y_train_idx = np.array([label_map[l] for l in y_train])

# Compute weights for WeightedRandomSampler
class_counts = np.bincount(y_train_idx)
class_weights_for_sampling = 1.0 / class_counts
sample_weights = class_weights_for_sampling[y_train_idx]

sampler = WeightedRandomSampler(
    weights=torch.tensor(sample_weights, dtype=torch.float32),
    num_samples=len(sample_weights),
    replacement=True
)

# Create datasets
train_dataset = TensorDataset(
    torch.tensor(X_seq_train, dtype=torch.float32),
    torch.tensor(X_fus_train, dtype=torch.float32),
    torch.tensor(y_train_idx, dtype=torch.long)
)

val_dataset = TensorDataset(
    torch.tensor(X_seq_val, dtype=torch.float32),
    torch.tensor(X_fus_val, dtype=torch.float32),
    torch.tensor([label_map[l] for l in y_val], dtype=torch.long)
)

test_dataset = TensorDataset(
    torch.tensor(X_seq_test, dtype=torch.float32),
    torch.tensor(X_fus_test, dtype=torch.float32),
    torch.tensor([label_map[l] for l in y_test], dtype=torch.long)
)

# ------------------------------------------------------------
# 5. TRAINING FUNCTION
# ------------------------------------------------------------
def train_and_validate(config, seed=42):
    """Train CNN-LSTM with given config, return validation macro F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create loaders
    train_loader = DataLoader(train_dataset, batch_size=64, sampler=sampler, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    # Create model with config
    model = CNNLSTMFusion(
        n_channels=30,
        n_fusion_features=30,
        n_classes=len(label_map),
        lstm_hidden=config['lstm_hidden'],
        lstm_dropout=config['dropout']
    ).to(device)
    
    # Optimiser with config's learning rate
    optimiser = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    criterion = nn.CrossEntropyLoss()  # Sampler handles class balance
    
    # Training with early stopping
    best_val_loss = float('inf')
    best_val_f1 = 0.0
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
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for x_seq, x_fus, y in val_loader:
                x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
                out = model(x_seq, x_fus)
                val_loss += criterion(out, y).item()
                preds = out.argmax(1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y.cpu().numpy())
        
        avg_val_loss = val_loss / len(val_loader)
        val_f1 = f1_score(all_labels, all_preds, average='macro')
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_val_f1 = val_f1
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break
    
    return best_val_f1, best_val_loss

# ------------------------------------------------------------
# 6. RUN SEARCH
# ------------------------------------------------------------
print("\n" + "="*70)
print("RUNNING SEARCH")
print("="*70)

results = []
start_time = time.time()

for i, config in enumerate(configs):
    print(f"\n[{i+1}/{len(configs)}] Config: LSTM={config['lstm_hidden']}, Dropout={config['dropout']}, LR={config['learning_rate']:.1e}")
    print("   Training...", end='', flush=True)
    
    val_f1, val_loss = train_and_validate(config, seed=42 + i)
    
    results.append({
        'config_id': config['config_id'],
        'lstm_hidden': config['lstm_hidden'],
        'dropout': config['dropout'],
        'learning_rate': config['learning_rate'],
        'val_macro_f1': val_f1,
        'val_loss': val_loss
    })
    
    print(f" Val F1={val_f1:.4f}, Loss={val_loss:.4f}")

elapsed = time.time() - start_time
print(f"\nSearch completed in {elapsed/60:.1f} minutes")

# ------------------------------------------------------------
# 7. FIND WINNER
# ------------------------------------------------------------
print("\n" + "="*70)
print("SEARCH RESULTS")
print("="*70)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('val_macro_f1', ascending=False)

print(results_df.to_string(index=False))

# Best configuration
winner = results_df.iloc[0]
print("\n" + "="*70)
print(f"🏆 WINNER: {winner['config_id']}")
print(f"   LSTM Hidden: {winner['lstm_hidden']}")
print(f"   Dropout: {winner['dropout']}")
print(f"   Learning Rate: {winner['learning_rate']:.1e}")
print(f"   Validation Macro F1: {winner['val_macro_f1']:.4f}")
print(f"   Validation Loss: {winner['val_loss']:.4f}")

# ------------------------------------------------------------
# 8. SAVE RESULTS
# ------------------------------------------------------------
search_summary_path = os.path.join(SEARCH_DIR, 'hyperparameter_search_summary.csv')
results_df.to_csv(search_summary_path, index=False)
print(f"\n✅ Full results saved to: {search_summary_path}")

# Save winner info
winner_path = os.path.join(SEARCH_DIR, 'winner_config.txt')
with open(winner_path, 'w') as f:
    f.write("="*70 + "\n")
    f.write("HYPERPARAMETER SEARCH WINNER\n")
    f.write("="*70 + "\n\n")
    f.write(f"Config ID: {winner['config_id']}\n")
    f.write(f"LSTM Hidden: {winner['lstm_hidden']}\n")
    f.write(f"Dropout: {winner['dropout']}\n")
    f.write(f"Learning Rate: {winner['learning_rate']:.1e}\n")
    f.write(f"Validation Macro F1: {winner['val_macro_f1']:.4f}\n")
    f.write(f"Validation Loss: {winner['val_loss']:.4f}\n")

print(f"✅ Winner config saved to: {winner_path}")

# ------------------------------------------------------------
# 9. SUMMARY TABLE FOR DISSERTATION
# ------------------------------------------------------------
print("\n" + "="*70)
print("SUMMARY TABLE (for documentation)")
print("="*70)
print("\nAll configurations tested (sorted by validation F1):\n")
summary_table = results_df[['config_id', 'lstm_hidden', 'dropout', 'learning_rate', 'val_macro_f1', 'val_loss']].copy()
summary_table['learning_rate'] = summary_table['learning_rate'].apply(lambda x: f"{x:.1e}")
print(summary_table.to_string(index=False))

# Save nicely formatted table
table_path = os.path.join(SEARCH_DIR, 'hyperparameter_search_table.csv')
summary_table.to_csv(table_path, index=False)
print(f"\n✅ Table saved to: {table_path}")

print("\n" + "="*70)
print("✅ HYPERPARAMETER SEARCH COMPLETE")
print("   Winner: " + winner['config_id'])
print("   Next step: Re-run winner with 10 seeds in Week 2")
