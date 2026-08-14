#!/usr/bin/env python3
# run_ablation_study.py -- Factorial ablation: 6 variants on CORRECTED DATA
# 
# CHANGES:
# 1. Loads sequences_30ch_125t_corrected.npz
# 2. Loads split_A_grouped_corrected.npz
# 3. Loads label_map from corrected training
# 4. Uses the same architecture as the corrected training script
# 5. Saves results with _corrected suffix
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import numpy as np
import pandas as pd
import joblib
import os
from cnn_lstm_fusion import CNNLSTMFusion
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import TensorDataset, DataLoader
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# --- CORRECTED DATA PATHS ---
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Output path for results
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "05_results/table_4_9_ablation_study_corrected.csv")

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("="*70)
print("ABLATION STUDY (CORRECTED DATA)")
print("="*70)

# Load sequences
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']  # Shape: (n_windows, 125, 30)
print(f"✅ Loaded sequences: {X_seq_all.shape}")

# Load split A (grouped)
split_a = np.load(SPLIT_PATH, allow_pickle=True)
print(f"✅ Loaded Split A: train={len(split_a['idx_train'])}, "
      f"val={len(split_a['idx_val'])}, test={len(split_a['idx_test'])}")

# Load label map from corrected training
label_map = joblib.load(LABEL_MAP_PATH)
print(f"✅ Loaded label map: {label_map}")

# Device detection
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Using device: {device}")

# ------------------------------------------------------------
# 3. HELPER: Make DataLoader (reused from train_cnn_lstm.py)
# ------------------------------------------------------------
def make_loader(X_seq, X_fusion, y, batch_size, shuffle):
    """Create a DataLoader from sequences, fusion features, and labels."""
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fusion, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# Compute class weights (same as training)
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight(
    'balanced', 
    classes=np.array(list(label_map.keys())),
    y=split_a['y_train']
)
weights_t = torch.tensor(class_weights, dtype=torch.float32).to(device)
print(f"   Class weights: {weights_t}")

# ------------------------------------------------------------
# 4. DEFINE VARIANTS (SAME AS ORIGINAL)
# ------------------------------------------------------------
# Each variant is a (raw_channel_select, fusion_feature_select) pair
# applied together to keep the experiment controlled.

def raw_all(X):
    """All 30 channels: 18 joint_states + 6 te + 6 ee_pose"""
    return X

def raw_no_te(X):
    """Remove tracking error (channels 18-23) from raw stream"""
    return np.concatenate([X[:, :, 0:18], X[:, :, 24:30]], axis=2)

def raw_no_eepose(X):
    """Remove ee_pose (channels 24-29) from raw stream"""
    return X[:, :, 0:24]

def raw_js_only(X):
    """Only joint states (channels 0-17), no te, no ee_pose"""
    return X[:, :, 0:18]

def fus_all(X):
    """All 144 features"""
    return X[:, 0:144]

def fus_no_te(X):
    """Remove tracking_error features (columns 96-126)"""
    return np.hstack([X[:, 0:96], X[:, 126:144]])

def fus_no_eepose(X):
    """Remove ee_pose features (columns 126-143)"""
    return X[:, 0:126]

def fus_time_freq(X):
    """Only time-domain and frequency-domain features (columns 0-95)"""
    return X[:, 0:96]

# The 6 variants
VARIANTS = {
    'full_model': (raw_all, fus_all),
    'no_te_anywhere': (raw_no_te, fus_no_te),
    'te_raw_only': (raw_all, fus_no_te),
    'te_fusion_only': (raw_no_te, fus_all),
    'no_eepose_anywhere': (raw_no_eepose, fus_no_eepose),
    'no_te_no_eepose': (raw_js_only, fus_time_freq),
}

# ------------------------------------------------------------
# 5. RUN ABLATION
# ------------------------------------------------------------
print("\n" + "="*70)
print("RUNNING 6 ABLATION VARIANTS")
print("="*70)
print("⏱️ This will take several hours. Let it run.")
print("   Each variant trains up to 60 epochs with early stopping.\n")

results = []
variant_counter = 0
total_variants = len(VARIANTS)

for name, (raw_fn, fus_fn) in VARIANTS.items():
    variant_counter += 1
    print(f"\n{'='*60}")
    print(f"[{variant_counter}/{total_variants}] Variant: {name}")
    print('='*60)
    
    # ---- Prepare data ----
    X_seq_train = raw_fn(X_seq_all[split_a['idx_train']])
    X_seq_val = raw_fn(X_seq_all[split_a['idx_val']])
    X_seq_test = raw_fn(X_seq_all[split_a['idx_test']])
    n_channels = X_seq_train.shape[2]
    
    X_fus_train = fus_fn(split_a['X_train'])
    X_fus_val = fus_fn(split_a['X_val'])
    X_fus_test = fus_fn(split_a['X_test'])
    n_features = X_fus_train.shape[1]
    
    print(f"   Raw channels: {n_channels}")
    print(f"   Fusion features: {n_features}")
    
    # ---- Create loaders ----
    train_loader = make_loader(X_seq_train, X_fus_train, split_a['y_train'], 64, True)
    val_loader = make_loader(X_seq_val, X_fus_val, split_a['y_val'], 64, False)
    
    # ---- Initialize model ----
    model = CNNLSTMFusion(
        n_channels=n_channels,
        n_fusion_features=n_features,
        n_classes=5
    ).to(device)
    
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(weight=weights_t)
    
    # ---- Train ----
    best_val_loss = float('inf')
    patience = 10
    counter = 0
    
    for epoch in range(60):
        # Training
        model.train()
        train_loss = 0.0
        for x_seq, x_fus, y in train_loader:
            x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
            optimiser.zero_grad()
            loss = criterion(model(x_seq, x_fus), y)
            loss.backward()
            optimiser.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_seq, x_fus, y in val_loader:
                x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
                val_loss += criterion(model(x_seq, x_fus), y).item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            counter = 0
            torch.save(model.state_dict(), f'04_models/ablation_{name}_corrected.pt')
            if epoch % 10 == 0 or epoch < 5:
                print(f"   Epoch {epoch:2d}: val_loss={avg_val_loss:.4f} (best)")
        else:
            counter += 1
            if counter >= patience:
                print(f"   ⏹️ Early stopping at epoch {epoch}")
                break
        
        # Progress update every 10 epochs
        if epoch > 0 and epoch % 10 == 0:
            print(f"   Epoch {epoch:2d}: val_loss={avg_val_loss:.4f} (best={best_val_loss:.4f})")
    
    # ---- Evaluate on test set ----
    print("   Evaluating on test set...")
    model.load_state_dict(torch.load(f'04_models/ablation_{name}_corrected.pt'))
    model.eval()
    
    BATCH_SIZE = 64
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_seq_test), BATCH_SIZE):
            batch_seq = torch.tensor(X_seq_test[i:i+BATCH_SIZE], dtype=torch.float32).to(device)
            batch_fus = torch.tensor(X_fus_test[i:i+BATCH_SIZE], dtype=torch.float32).to(device)
            preds = model(batch_seq, batch_fus).argmax(1).cpu().numpy()
            all_preds.extend(preds)
    
    y_pred_idx = np.array(all_preds)
    inv_map = {v: k for k, v in label_map.items()}
    y_pred = np.array([inv_map[i] for i in y_pred_idx])
    
    macro_f1 = f1_score(split_a['y_test'], y_pred, average='macro')
    print(f"   ✅ {name}: macro F1 = {macro_f1:.4f}")
    
    results.append({
        'variant': name,
        'n_channels': n_channels,
        'n_fusion_features': n_features,
        'macro_f1': macro_f1
    })

# ------------------------------------------------------------
# 6. SAVE RESULTS
# ------------------------------------------------------------
print("\n" + "="*70)
print("SAVING RESULTS")
print("="*70)

df = pd.DataFrame(results)

# Calculate delta vs full model
full_f1 = df.loc[df['variant'] == 'full_model', 'macro_f1'].values[0]
df['delta_vs_full'] = df['macro_f1'] - full_f1

# Save
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)
print(f"✅ Results saved to: {OUTPUT_PATH}")

# ------------------------------------------------------------
# 7. PRINT SUMMARY TABLE
# ------------------------------------------------------------
print("\n" + "="*70)
print("ABLATION STUDY SUMMARY")
print("="*70)
print(df.to_string(index=False))

print("\n" + "="*70)
print("COMPARISON WITH ORIGINAL (PRE-CORRECTION)")
print("="*70)

# Original results from Week 9 (for comparison)
# These are the reported values from your dissertation
ORIGINAL_RESULTS = {
    'full_model': 0.795,
    'no_te_anywhere': 0.766,  # From original ablation
    'te_raw_only': 0.787,
    'te_fusion_only': 0.789,
    'no_eepose_anywhere': 0.801,
    'no_te_no_eepose': 0.758,
}

print("\nVariant                    Original  Corrected  Change")
print("-"*60)
for variant in df['variant']:
    orig = ORIGINAL_RESULTS.get(variant, 'N/A')
    corr = df[df['variant'] == variant]['macro_f1'].values[0]
    if orig != 'N/A':
        change = corr - orig
        print(f"{variant:<25} {orig:>8.3f}  {corr:>9.3f}  {change:>+8.3f}")
    else:
        print(f"{variant:<25} {orig:>8}  {corr:>9.3f}  {'N/A':>8}")

print("\n" + "="*70)
print("✅ ABLATION STUDY COMPLETE")
print("   - 6 variants trained on corrected data")
print("   - Results saved to 05_results/table_4_9_ablation_study_corrected.csv")
print("   - Compare with original to see if correction changed TE contribution")
