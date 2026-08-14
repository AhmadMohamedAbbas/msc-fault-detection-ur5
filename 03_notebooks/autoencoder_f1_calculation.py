#!/usr/bin/env python3
# autoencoder_f1_calculation.py (FIXED - Robust Scaling)
# Compute binary F1 for Autoencoder anomaly detection at Youden threshold.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, roc_curve
from sklearn.preprocessing import RobustScaler
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "05_results/autoencoder_binary_f1.csv")

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------
print("\n[1] Loading data...")
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_train = split_a['X_train']
X_val = split_a['X_val']
X_test = split_a['X_test']
y_train = split_a['y_train']
y_val = split_a['y_val']
y_test = split_a['y_test']

label_map = joblib.load(LABEL_MAP_PATH)
print(f"   Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
print(f"   Classes: {label_map}")

# Binary labels: 1 = normal (none), 0 = fault
y_train_binary = np.array([1 if l == 'none' else 0 for l in y_train])
y_val_binary = np.array([1 if l == 'none' else 0 for l in y_val])
y_test_binary = np.array([1 if l == 'none' else 0 for l in y_test])

print(f"   Train normal: {sum(y_train_binary)}, fault: {len(y_train_binary)-sum(y_train_binary)}")
print(f"   Test normal:  {sum(y_test_binary)}, fault: {len(y_test_binary)-sum(y_test_binary)}")

# ------------------------------------------------------------
# 2. AUTOENCODER MODEL
# ------------------------------------------------------------
class Autoencoder(nn.Module):
    def __init__(self, input_dim=144, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )
    
    def forward(self, x):
        return self.decoder(self.encoder(x))

# ------------------------------------------------------------
# 3. TRAIN AUTOENCODER (Robust Scaling)
# ------------------------------------------------------------
def train_autoencoder(X_train, y_train_binary, X_val, epochs=100, batch_size=64, patience=15):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n   Training on normal data only...")
    
    X_train_normal = X_train[y_train_binary == 1]
    print(f"   Training samples (normal only): {len(X_train_normal)}")
    
    # --- FIX: Use RobustScaler (handles outliers better) ---
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_normal)
    X_val_scaled = scaler.transform(X_val)
    
    # Clip extreme values to prevent blow-up
    X_train_scaled = np.clip(X_train_scaled, -10, 10)
    X_val_scaled = np.clip(X_val_scaled, -10, 10)
    
    train_dataset = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    model = Autoencoder(input_dim=X_train.shape[1], latent_dim=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x in train_loader:
            x = x[0].to(device)
            optimizer.zero_grad()
            x_hat = model(x)
            loss = criterion(x_hat, x)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x in val_loader:
                x = x[0].to(device)
                x_hat = model(x)
                loss = criterion(x_hat, x)
                val_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
        
        if epoch % 20 == 0:
            print(f"      Epoch {epoch}: train_loss={avg_train_loss:.6f}, val_loss={avg_val_loss:.6f}")
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, scaler

# ------------------------------------------------------------
# 4. COMPUTE RECONSTRUCTION ERRORS (using MAE for robustness)
# ------------------------------------------------------------
def get_reconstruction_error(model, X, scaler, device, batch_size=128):
    X_scaled = scaler.transform(X)
    X_scaled = np.clip(X_scaled, -10, 10)  # Clip to prevent blow-up
    
    model.eval()
    errors = []
    with torch.no_grad():
        for i in range(0, len(X_scaled), batch_size):
            batch = torch.tensor(X_scaled[i:i+batch_size], dtype=torch.float32).to(device)
            x_hat = model(batch)
            # Use MAE (Mean Absolute Error) instead of MSE to reduce outlier sensitivity
            loss = torch.abs(batch - x_hat).mean(dim=1).cpu().numpy()
            errors.extend(loss)
    return np.array(errors)

# ------------------------------------------------------------
# 5. RUN
# ------------------------------------------------------------
print("\n[2] Training Autoencoder...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model, scaler = train_autoencoder(X_train, y_train_binary, X_val)

print("\n[3] Computing reconstruction errors...")
val_errors = get_reconstruction_error(model, X_val, scaler, device)
test_errors = get_reconstruction_error(model, X_test, scaler, device)

print(f"   Val errors: {len(val_errors)}, Test errors: {len(test_errors)}")
print(f"   Val error stats: min={val_errors.min():.6f}, max={val_errors.max():.6f}, mean={val_errors.mean():.6f}")

# --- Check if errors are reasonable ---
if val_errors.max() > 100:
    print(f"   ⚠️ Errors are too large! Check scaling. Max error: {val_errors.max():.2f}")

# --- Use actual error values (higher = more anomalous) ---
val_error_scores = val_errors
test_error_scores = test_errors

# --- Find optimal threshold ---
if len(np.unique(y_val_binary)) < 2:
    print("   ⚠️ Validation set has only one class! Using 0.5 threshold.")
    optimal_threshold = 0.5
    auc_roc = 0.5
else:
    fpr, tpr, thresholds = roc_curve(y_val_binary, val_error_scores)
    youden_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[youden_idx] if youden_idx < len(thresholds) else 0.5
    auc_roc = roc_auc_score(y_val_binary, val_error_scores)

print(f"\n   Optimal threshold: {optimal_threshold:.6f}")
print(f"   AUC-ROC: {auc_roc:.4f}")

# Predictions using threshold
test_pred = (test_error_scores > optimal_threshold).astype(int)
f1 = f1_score(y_test_binary, test_pred)

# Best F1 from PR curve
precision, recall, pr_thresholds = precision_recall_curve(y_test_binary, test_error_scores)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
best_pr_idx = np.argmax(f1_scores[:-1])  # Last element is nan
best_pr_f1 = f1_scores[best_pr_idx] if best_pr_idx < len(f1_scores) else 0.0

print(f"\n   Binary F1 (Youden threshold): {f1:.4f}")
print(f"   Best F1 (PR curve): {best_pr_f1:.4f}")

# Error distributions
normal_errors = test_errors[y_test_binary == 1]
fault_errors = test_errors[y_test_binary == 0]

print(f"\n   Normal errors: mean={normal_errors.mean():.6f}, std={normal_errors.std():.6f}")
print(f"   Fault errors:  mean={fault_errors.mean():.6f}, std={fault_errors.std():.6f}")

# ------------------------------------------------------------
# 6. SAVE RESULTS
# ------------------------------------------------------------
print("\n[4] Saving results...")
results = {
    'Metric': ['AUC-ROC', 'Binary F1 (Youden threshold)', 'Best F1 (PR curve)', 'Optimal threshold'],
    'Value': [auc_roc, f1, best_pr_f1, optimal_threshold]
}
df_results = pd.DataFrame(results)
df_results.to_csv(OUTPUT_PATH, index=False)
print(f"   ✅ Results saved to {OUTPUT_PATH}")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"   AUC-ROC:                     {auc_roc:.4f}")
print(f"   Binary F1 (Youden threshold): {f1:.4f}")
print(f"   Best F1 (PR curve):          {best_pr_f1:.4f}")
print(f"   Optimal threshold:           {optimal_threshold:.6f}")

print("\n" + "="*70)
print("INTERPRETATION")
print("="*70)

status = "Good" if auc_roc > 0.8 else "Moderate" if auc_roc > 0.6 else "Poor"
print(f"""
The Autoencoder achieves:
- AUC-ROC: {auc_roc:.4f} → {status} discriminative ability
- Binary F1 at Youden threshold: {f1:.4f}
- This means when the threshold is optimised to balance precision and recall,
  the Autoencoder achieves an F1 score of {f1:.4f} for binary fault detection.

Reconstruction error distributions:
- Normal windows: mean={normal_errors.mean():.6f}, std={normal_errors.std():.6f}
- Fault windows:  mean={fault_errors.mean():.6f}, std={fault_errors.std():.6f}

{'✅ Reasonable error scales' if fault_errors.mean() < 10 else '⚠️ Fault errors may still be too large'}
""")

print("\n✅ AUTOENCODER F1 CALCULATION COMPLETE")
