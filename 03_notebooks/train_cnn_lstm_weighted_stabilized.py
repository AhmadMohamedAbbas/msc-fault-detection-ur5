#!/usr/bin/env python3
# train_cnn_lstm_weighted_stabilized.py
# Combines WeightedRandomSampler + Training Stabilization
# (LR=5e-4, Gradient Clipping, Cosine Annealing)
#
# Tests three conditions across multiple seeds:
#   (a) Original training (LR=1e-3, no clipping) – baseline
#   (b) + Stabilization only (LR=5e-4, clipping, cosine annealing)
#   (c) + Stabilization + WeightedRandomSampler
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score, classification_report
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Output paths
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results/stabilization_test")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Number of seeds for validation
N_SEEDS = 5  # Start with 5 (supervisor said "start with 3-5 seeds")
SEEDS = [42, 123, 456, 789, 1012]

# ------------------------------------------------------------
# 2. LOAD DATA (once, reused for all conditions and seeds)
# ------------------------------------------------------------
print("="*70)
print("WEIGHTED SAMPLER + STABILIZATION TEST")
print("="*70)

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

# Get sequences
X_seq_train = X_seq_all[split_a['idx_train']]
X_seq_val = X_seq_all[split_a['idx_val']]
X_seq_test = X_seq_all[split_a['idx_test']]

# Fusion features: tracking_error columns (96-126)
te_start, te_end = 96, 126
X_fus_train = split_a['X_train'][:, te_start:te_end]
X_fus_val = split_a['X_val'][:, te_start:te_end]
X_fus_test = split_a['X_test'][:, te_start:te_end]

y_train = split_a['y_train']
y_val = split_a['y_val']
y_test = split_a['y_test']

print(f"   Train: {len(X_seq_train)}, Val: {len(X_seq_val)}, Test: {len(X_seq_test)}")

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Device: {device}")

# ------------------------------------------------------------
# 3. PREPARE DATA WITH WEIGHTED SAMPLER
# ------------------------------------------------------------
print("\n[2] Preparing data with WeightedRandomSampler...")

# Convert labels to indices
y_train_idx = np.array([label_map[l] for l in y_train])

# Compute class weights for sampler
class_counts = np.bincount(y_train_idx)
class_weights_for_sampling = 1.0 / class_counts
sample_weights = class_weights_for_sampling[y_train_idx]

print(f"   Class counts (train): {dict(zip(label_map.keys(), class_counts))}")
print(f"   Sample weights: {dict(zip(label_map.keys(), class_weights_for_sampling))}")

# Create sampler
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
# 4. TRAINING FUNCTIONS
# ------------------------------------------------------------
def train_model(model, train_loader, val_loader, criterion, optimizer, 
                scheduler=None, clip_grad=False, epochs=60, patience=15):
    """Generic training function with optional stabilization."""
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
            
            # Gradient clipping (stabilization)
            if clip_grad:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item()

        # Validation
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
        
        # Step scheduler (if provided)
        if scheduler is not None:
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

def evaluate_model(model, test_loader):
    """Evaluate model on test set."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x_seq, x_fus, y in test_loader:
            x_seq, x_fus = x_seq.to(device), x_fus.to(device)
            out = model(x_seq, x_fus)
            preds = out.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())
    
    y_pred = np.array([inv_map[i] for i in all_preds])
    y_true = np.array([inv_map[l] for l in all_labels])
    
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    acc = accuracy_score(y_true, y_pred)
    return macro_f1, acc

# ------------------------------------------------------------
# 5. CREATE LOADERS FOR EACH CONDITION
# ------------------------------------------------------------
def create_loaders(use_sampler=False, batch_size=64):
    """Create train loader with or without sampler."""
    if use_sampler:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, shuffle=False)
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    return train_loader, val_loader, test_loader

# ------------------------------------------------------------
# 6. RUN EXPERIMENTS
# ------------------------------------------------------------
print("\n" + "="*70)
print("RUNNING EXPERIMENTS (5 seeds per condition)")
print("="*70)

# Three conditions to test
conditions = [
    {
        "name": "Original (LR=1e-3, no clipping)",
        "lr": 1e-3,
        "use_sampler": False,
        "clip_grad": False,
        "use_scheduler": False,
    },
    {
        "name": "+ Stabilization (LR=5e-4, clipping, cosine annealing)",
        "lr": 5e-4,
        "use_sampler": False,
        "clip_grad": True,
        "use_scheduler": True,
    },
    {
        "name": "+ Stabilization + WeightedSampler",
        "lr": 5e-4,
        "use_sampler": True,
        "clip_grad": True,
        "use_scheduler": True,
    },
]

results = []

for cond in conditions:
    print(f"\n{'='*50}")
    print(f"Testing: {cond['name']}")
    print('='*50)
    
    cond_results = []
    
    for seed_idx, seed in enumerate(SEEDS):
        print(f"\n   Seed {seed}...", end='', flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Create loaders
        train_loader, val_loader, test_loader = create_loaders(
            use_sampler=cond['use_sampler']
        )
        
        # Initialize model
        model = CNNLSTMFusion(
            n_channels=30,
            n_fusion_features=30,
            n_classes=5
        ).to(device)
        
        # Optimizer with condition-specific LR
        optimizer = torch.optim.Adam(model.parameters(), lr=cond['lr'])
        
        # Scheduler (if stabilization)
        if cond['use_scheduler']:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
        else:
            scheduler = None
        
        # Loss (with class weights)
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y_train)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
        weights_t = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights_t)
        
        # Train
        model, best_val_f1 = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            scheduler=scheduler, clip_grad=cond['clip_grad'],
            epochs=60, patience=15
        )
        
        # Evaluate
        test_f1, test_acc = evaluate_model(model, test_loader)
        cond_results.append({
            'seed': seed,
            'val_f1': best_val_f1,
            'test_f1': test_f1,
            'test_acc': test_acc
        })
        print(f" F1={test_f1:.4f}, Acc={test_acc:.4f}")
    
    # Summarise this condition
    f1_scores = [r['test_f1'] for r in cond_results]
    acc_scores = [r['test_acc'] for r in cond_results]
    
    print(f"\n   Summary for {cond['name']}:")
    print(f"      Mean F1: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"      Mean Acc: {np.mean(acc_scores):.4f} ± {np.std(acc_scores):.4f}")
    
    results.append({
        'condition': cond['name'],
        'mean_f1': np.mean(f1_scores),
        'std_f1': np.std(f1_scores),
        'mean_acc': np.mean(acc_scores),
        'std_acc': np.std(acc_scores),
        'all_f1': f1_scores,
        'all_acc': acc_scores,
        'per_seed': cond_results
    })

# ------------------------------------------------------------
# 7. COMPARISON TABLE
# ------------------------------------------------------------
print("\n" + "="*70)
print("SUMMARY COMPARISON (5 seeds each)")
print("="*70)

comparison_data = []
for r in results:
    comparison_data.append({
        'Condition': r['condition'],
        'Mean F1': f"{r['mean_f1']:.4f}",
        'Std F1': f"±{r['std_f1']:.4f}",
        'Mean Acc': f"{r['mean_acc']:.4f}",
        'Std Acc': f"±{r['std_acc']:.4f}"
    })

comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))

# ------------------------------------------------------------
# 8. FIND WINNER
# ------------------------------------------------------------
# Compare to original baseline (0.775 from earlier)
ORIGINAL_BASELINE_F1 = 0.775

best = max(results, key=lambda x: x['mean_f1'])
print(f"\n🏆 Winner: {best['condition']}")
print(f"   Mean Macro F1: {best['mean_f1']:.4f} ± {best['std_f1']:.4f}")
print(f"   Improvement over original (0.775): +{best['mean_f1'] - ORIGINAL_BASELINE_F1:.4f}")

# ------------------------------------------------------------
# 9. SAVE RESULTS
# ------------------------------------------------------------
print("\n[5] Saving results...")

# Save per-seed results
all_seed_results = []
for r in results:
    for sr in r['per_seed']:
        all_seed_results.append({
            'condition': r['condition'],
            'seed': sr['seed'],
            'val_f1': sr['val_f1'],
            'test_f1': sr['test_f1'],
            'test_acc': sr['test_acc']
        })

seed_df = pd.DataFrame(all_seed_results)
seed_path = os.path.join(OUTPUT_DIR, 'per_seed_results.csv')
seed_df.to_csv(seed_path, index=False)
print(f"   ✅ Per-seed results: {seed_path}")

# Save summary
summary_path = os.path.join(OUTPUT_DIR, 'summary_results.csv')
comparison_df.to_csv(summary_path, index=False)
print(f"   ✅ Summary results: {summary_path}")

# Save winner config
winner_path = os.path.join(OUTPUT_DIR, 'winner_config.txt')
with open(winner_path, 'w') as f:
    f.write("="*70 + "\n")
    f.write("WINNER CONFIGURATION\n")
    f.write("="*70 + "\n\n")
    f.write(f"Condition: {best['condition']}\n")
    f.write(f"Mean Macro F1: {best['mean_f1']:.4f} ± {best['std_f1']:.4f}\n")
    f.write(f"Improvement over baseline: +{best['mean_f1'] - ORIGINAL_BASELINE_F1:.4f}\n")

print(f"   ✅ Winner config: {winner_path}")

print("\n" + "="*70)
print("✅ TEST COMPLETE")
print("="*70)
