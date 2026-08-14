#!/usr/bin/env python3
# rul_regression.py (FIXED)
# LSTM-based RUL (Remaining Useful Life) regressor using HI sequences.
# Ahmad Mohamed Abbas – MSc Fault Detection Project 2026

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
import os
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
HI_DIR = os.path.join(PROJECT_ROOT, "05_results/health_index")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results/rul")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ------------------------------------------------------------
# 2. LOAD HI DATA
# ------------------------------------------------------------
print("\n[1] Loading Health Index data...")

hi_files = [f for f in os.listdir(HI_DIR) if f.startswith('hi_') and f.endswith('.npy')]

hi_data = []
for f in hi_files:
    parts = f.replace('hi_', '').replace('.npy', '').split('_')
    if len(parts) == 2:
        fault, severity = parts[0], parts[1]
    else:
        fault, severity = 'none', 'healthy'
    
    hi = np.load(os.path.join(HI_DIR, f))
    hi_data.append({
        'fault_type': fault,
        'severity': severity,
        'hi': hi,
        'length': len(hi)
    })

print(f"   Loaded {len(hi_data)} HI sequences")

# ------------------------------------------------------------
# 3. CREATE RUL LABELS
# ------------------------------------------------------------
print("\n[2] Creating RUL labels...")

for data in hi_data:
    hi = data['hi']
    failure_threshold = 0.1
    failure_indices = np.where(hi < failure_threshold)[0]
    
    if len(failure_indices) > 0:
        failure_time = failure_indices[0]
    else:
        failure_time = len(hi)
    
    rul = np.zeros(len(hi))
    for t in range(len(hi)):
        rul[t] = max(0, failure_time - t)
    
    max_rul = np.max(rul) if np.max(rul) > 0 else 1
    rul_normalized = rul / max_rul
    
    data['rul'] = rul
    data['rul_normalized'] = rul_normalized
    data['failure_time'] = failure_time
    data['max_rul'] = max_rul
    
    print(f"   {data['fault_type']}_{data['severity']}: failure at {failure_time}/{len(hi)}")

# ------------------------------------------------------------
# 4. CREATE SEQUENCE DATASET FOR LSTM
# ------------------------------------------------------------
print("\n[3] Creating sequence dataset for LSTM...")

def create_sequences(hi_data, seq_length=20):
    X = []
    y = []
    cycle_ids = []
    
    for idx, data in enumerate(hi_data):
        hi = data['hi']
        rul = data['rul_normalized']
        
        for t in range(seq_length, len(hi)):
            X.append(hi[t-seq_length:t])
            y.append(rul[t])
            cycle_ids.append(idx)
    
    return np.array(X), np.array(y), np.array(cycle_ids)

SEQ_LENGTH = 20
X, y, cycle_ids = create_sequences(hi_data, seq_length=SEQ_LENGTH)

print(f"   Total sequences: {len(X)}")
print(f"   Input shape: {X.shape}")
print(f"   Output shape: {y.shape}")

# ------------------------------------------------------------
# 5. TRAIN/VALIDATION/TEST SPLIT (by cycle)
# ------------------------------------------------------------
print("\n[4] Splitting by cycle (leakage-safe)...")

unique_cycles = np.unique(cycle_ids)
n_cycles = len(unique_cycles)

np.random.seed(42)
shuffled_cycles = np.random.permutation(unique_cycles)
train_cycles = shuffled_cycles[:int(0.7 * n_cycles)]
val_cycles = shuffled_cycles[int(0.7 * n_cycles):int(0.85 * n_cycles)]
test_cycles = shuffled_cycles[int(0.85 * n_cycles):]

print(f"   Train cycles: {len(train_cycles)}")
print(f"   Val cycles:   {len(val_cycles)}")
print(f"   Test cycles:  {len(test_cycles)}")

train_mask = np.isin(cycle_ids, train_cycles)
val_mask = np.isin(cycle_ids, val_cycles)
test_mask = np.isin(cycle_ids, test_cycles)

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print(f"   Train samples: {len(X_train)}")
print(f"   Val samples:   {len(X_val)}")
print(f"   Test samples:  {len(X_test)}")

# ------------------------------------------------------------
# 6. LSTM MODEL
# ------------------------------------------------------------
print("\n[5] Building LSTM RUL regressor...")

class RUL_LSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        return self.fc(last_out)

model = RUL_LSTM(input_size=1, hidden_size=64, num_layers=2, dropout=0.2).to(DEVICE)
print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")

def make_loader(X, y, batch_size=64, shuffle=True):
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32).unsqueeze(-1),
        torch.tensor(y, dtype=torch.float32)
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

train_loader = make_loader(X_train, y_train, shuffle=True)
val_loader = make_loader(X_val, y_val, shuffle=False)
test_loader = make_loader(X_test, y_test, shuffle=False)

# ------------------------------------------------------------
# 7. TRAIN
# ------------------------------------------------------------
print("\n[6] Training RUL LSTM...")

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

best_val_loss = float('inf')
patience = 20
counter = 0

for epoch in range(100):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out.squeeze(), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = criterion(out.squeeze(), y)
            val_loss += loss.item()
    
    avg_train_loss = train_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)
    
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        counter = 0
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'rul_lstm_best.pt'))
    else:
        counter += 1
        if counter >= patience:
            break
    
    if epoch % 20 == 0:
        print(f"   Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}")

print(f"   Best validation loss: {best_val_loss:.4f}")

# ------------------------------------------------------------
# 8. EVALUATE ON TEST SET
# ------------------------------------------------------------
print("\n[7] Evaluating on test set...")

model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'rul_lstm_best.pt')))
model.eval()

all_preds = []
all_targets = []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(DEVICE)
        out = model(x)
        all_preds.extend(out.squeeze().cpu().numpy())
        all_targets.extend(y.numpy())

all_preds = np.array(all_preds)
all_targets = np.array(all_targets)

# Denormalize using training max RUL
train_rul_max = max([d['max_rul'] for d in hi_data if d['fault_type'] != 'none'])
all_preds_actual = all_preds * train_rul_max
all_targets_actual = all_targets * train_rul_max

rmse = np.sqrt(mean_squared_error(all_targets_actual, all_preds_actual))
mae = mean_absolute_error(all_targets_actual, all_preds_actual)

print(f"\n   RMSE: {rmse:.2f} timesteps")
print(f"   MAE:  {mae:.2f} timesteps")

# ------------------------------------------------------------
# 9. PLOT RESULTS
# ------------------------------------------------------------
print("\n[8] Generating RUL prediction plots...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Scatter
ax = axes[0]
ax.scatter(all_targets_actual, all_preds_actual, alpha=0.5, s=10)
ax.plot([0, max(all_targets_actual)], [0, max(all_targets_actual)], 'k--', alpha=0.5)
ax.set_xlabel('True RUL (timesteps)', fontsize=11)
ax.set_ylabel('Predicted RUL (timesteps)', fontsize=11)
ax.set_title(f'RUL Predictions\nRMSE={rmse:.2f}, MAE={mae:.2f}', fontsize=11)

# Residual
ax = axes[1]
residuals = all_targets_actual - all_preds_actual
ax.scatter(all_preds_actual, residuals, alpha=0.5, s=10)
ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
ax.set_xlabel('Predicted RUL (timesteps)', fontsize=11)
ax.set_ylabel('Residual (True - Predicted)', fontsize=11)
ax.set_title('Residual Plot', fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig_rul_results.png'), dpi=200)
print(f"   ✅ RUL plot saved to {OUTPUT_DIR}/fig_rul_results.png")

# ------------------------------------------------------------
# 10. SAVE RESULTS (FIXED)
# ------------------------------------------------------------
print("\n[9] Saving RUL results...")

results = {
    'rmse': rmse,
    'mae': mae,
    'test_samples': len(all_targets),
    'best_val_loss': best_val_loss
}

results_df = pd.DataFrame([results])
results_df.to_csv(os.path.join(OUTPUT_DIR, 'rul_results.csv'), index=False)

# --- FIX: Correctly map predictions to test cycles ---
# Get cycle IDs for test samples
test_cycle_ids = cycle_ids[test_mask]
test_cycle_predictions = []

for cycle_id in test_cycles:
    # Mask for this cycle within the test set
    cycle_mask = (test_cycle_ids == cycle_id)
    if cycle_mask.sum() == 0:
        continue
    
    cycle_preds = all_preds[cycle_mask]
    cycle_targets = all_targets[cycle_mask]
    
    # Denormalize with the cycle's own max_rul (if available)
    cycle_max_rul = hi_data[cycle_id]['max_rul']
    cycle_preds_actual = cycle_preds * cycle_max_rul
    cycle_targets_actual = cycle_targets * cycle_max_rul
    
    test_cycle_predictions.append({
        'cycle_id': cycle_id,
        'fault_type': hi_data[cycle_id]['fault_type'],
        'severity': hi_data[cycle_id]['severity'],
        'n_samples': len(cycle_preds),
        'rmse': np.sqrt(mean_squared_error(cycle_targets_actual, cycle_preds_actual)),
        'mae': mean_absolute_error(cycle_targets_actual, cycle_preds_actual)
    })

cycle_df = pd.DataFrame(test_cycle_predictions)
cycle_df.to_csv(os.path.join(OUTPUT_DIR, 'rul_per_cycle_results.csv'), index=False)

print(f"   ✅ Results saved to {OUTPUT_DIR}")

print("\n" + "="*70)
print("✅ RUL REGRESSION COMPLETE")
print("="*70)
