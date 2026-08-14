#!/usr/bin/env python3
# train_cnn_lstm.py -- Train the full CNN-LSTM fusion model on Split A (train/val)
# USING CORRECTED DATA WITH GROUPED SPLIT
# 
# CHANGES:
# 1. Loads sequences_30ch_125t_corrected.npz
# 2. Loads split_A_grouped_corrected.npz
# 3. Loads scaler_splitA_corrected.joblib
# 4. Saves model with _corrected suffix
#
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import joblib
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.utils.class_weight import compute_class_weight
import os
import warnings
warnings.filterwarnings("ignore")

# Import the fusion model architecture
from cnn_lstm_fusion import CNNLSTMFusion

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# --- CHANGED: Load CORRECTED files ---
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SCALER_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/scaler_splitA_corrected.joblib")

# --- CHANGED: Output filenames with _corrected suffix ---
MODEL_OUT_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_full_fusion_corrected.pt")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Create output directory
os.makedirs(os.path.dirname(MODEL_OUT_PATH), exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
print("="*70)
print("CNN-LSTM TRAINING (CORRECTED DATA)")
print("="*70)

# Load sequences
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']  # Shape: (n_windows, 125, 30)
print(f"✅ Loaded sequences: {X_seq_all.shape}")

# Load split A (grouped)
split_a = np.load(SPLIT_PATH, allow_pickle=True)
print(f"✅ Loaded Split A: train={len(split_a['idx_train'])}, "
      f"val={len(split_a['idx_val'])}, test={len(split_a['idx_test'])}")

# ------------------------------------------------------------
# 3. CREATE TRAIN/VAL LOADERS
# ------------------------------------------------------------
# Slice sequences using the grouped indices
X_seq_train = X_seq_all[split_a['idx_train']]
X_seq_val = X_seq_all[split_a['idx_val']]

# Load the scaler and transform fusion features
scaler = joblib.load(SCALER_PATH)

# Fusion branch: tracking_error features (columns 96-126 of the 144 features)
# This matches the original feature ordering
te_start, te_end = 96, 126  # tracking_error family occupies columns 96:126

# Get fusion features from the split
X_fusion_train = split_a['X_train'][:, te_start:te_end]
X_fusion_val = split_a['X_val'][:, te_start:te_end]

print(f"   Fusion features shape: {X_fusion_train.shape[1]} (tracking_error only)")

# Create label map
label_map = {name: i for i, name in enumerate(sorted(set(split_a['y_train'])))}
print(f"   Classes: {label_map}")

# Device detection
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Using device: {device}")

def make_loader(X_seq, X_fusion, y, batch_size, shuffle):
    """Create a DataLoader from sequences, fusion features, and labels."""
    y_idx = torch.tensor([label_map[l] for l in y], dtype=torch.long)
    ds = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(X_fusion, dtype=torch.float32),
        y_idx
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

batch_size = 64
train_loader = make_loader(X_seq_train, X_fusion_train, split_a['y_train'], 
                           batch_size, shuffle=True)
val_loader = make_loader(X_seq_val, X_fusion_val, split_a['y_val'], 
                         batch_size, shuffle=False)

print(f"   Train batches: {len(train_loader)}")
print(f"   Val batches:   {len(val_loader)}")

# ------------------------------------------------------------
# 4. MODEL SETUP
# ------------------------------------------------------------
# Compute class weights for balanced loss
class_weights = compute_class_weight(
    'balanced', 
    classes=np.array(list(label_map.keys())),
    y=split_a['y_train']
)
weights_t = torch.tensor(class_weights, dtype=torch.float32).to(device)
print(f"   Class weights: {weights_t}")

# Initialize model
model = CNNLSTMFusion(
    n_channels=30,          # 30 input channels (18 joint_states + 6 te + 6 ee_pose)
    n_fusion_features=30,   # tracking_error features only (columns 96-126)
    n_classes=5
).to(device)

print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Optimizer and loss
optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss(weight=weights_t)

# TensorBoard logging
writer = SummaryWriter(os.path.join(PROJECT_ROOT, '05_results/tensorboard/cnn_lstm_corrected'))

# ------------------------------------------------------------
# 5. TRAINING LOOP
# ------------------------------------------------------------
print("\n" + "="*70)
print("TRAINING")
print("="*70)

best_val_loss = float('inf')
patience = 10
patience_counter = 0

for epoch in range(100):
    # Training
    model.train()
    train_loss = 0.0
    for x_seq, x_fus, y in train_loader:
        x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
        
        optimiser.zero_grad()
        out = model(x_seq, x_fus)
        loss = criterion(out, y)
        loss.backward()
        optimiser.step()
        train_loss += loss.item()

    # Validation
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x_seq, x_fus, y in val_loader:
            x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
            out = model(x_seq, x_fus)
            val_loss += criterion(out, y).item()
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)

    val_acc = correct / total
    avg_train_loss = train_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)

    # Log to TensorBoard
    writer.add_scalar('Loss/train', avg_train_loss, epoch)
    writer.add_scalar('Loss/val', avg_val_loss, epoch)
    writer.add_scalar('Accuracy/val', val_acc, epoch)

    print(f"Epoch {epoch:3d}  train_loss={avg_train_loss:.4f}  "
          f"val_loss={avg_val_loss:.4f}  val_acc={val_acc:.3f}")

    # Early stopping
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        # --- CHANGED: Save with _corrected suffix ---
        torch.save(model.state_dict(), MODEL_OUT_PATH)
        print(f"   ✅ Best model saved (val_loss={best_val_loss:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\n⏹️ Early stopping at epoch {epoch}")
            break

# ------------------------------------------------------------
# 6. SAVE LABEL MAP
# ------------------------------------------------------------
joblib.dump(label_map, LABEL_MAP_PATH)
print(f"\n✅ Label map saved to: {LABEL_MAP_PATH}")

# ------------------------------------------------------------
# 7. LOAD BEST MODEL AND EVALUATE ON TEST SET
# ------------------------------------------------------------
print("\n" + "="*70)
print("TEST SET EVALUATION")
print("="*70)

# Load best model
model.load_state_dict(torch.load(MODEL_OUT_PATH))
model.eval()

# Get test data
X_seq_test = X_seq_all[split_a['idx_test']]
X_fusion_test = split_a['X_test'][:, te_start:te_end]
y_test = split_a['y_test']

# Create test loader
test_loader = make_loader(X_seq_test, X_fusion_test, y_test, 
                          batch_size=128, shuffle=False)

# Evaluate
correct = 0
total = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for x_seq, x_fus, y in test_loader:
        x_seq, x_fus, y = x_seq.to(device), x_fus.to(device), y.to(device)
        out = model(x_seq, x_fus)
        preds = out.argmax(1)
        correct += (preds == y).sum().item()
        total += len(y)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

test_acc = correct / total
print(f"✅ Test accuracy: {test_acc:.4f} ({correct}/{total})")

# Compute per-class metrics
from sklearn.metrics import classification_report
inv_label_map = {v: k for k, v in label_map.items()}
pred_labels = [inv_label_map[p] for p in all_preds]
true_labels = [inv_label_map[l] for l in all_labels]

print("\nClassification Report:")
print(classification_report(true_labels, pred_labels))

# ------------------------------------------------------------
# 8. SUMMARY
# ------------------------------------------------------------
print("\n" + "="*70)
print("✅ TRAINING COMPLETE")
print("="*70)
print(f"""
Files saved:
  - Model:     {MODEL_OUT_PATH}
  - Label map: {LABEL_MAP_PATH}
  - TensorBoard logs: 05_results/tensorboard/cnn_lstm_corrected/

Best validation loss: {best_val_loss:.4f}
Test accuracy:        {test_acc:.4f}

Next steps:
  1. Run ablation study on corrected data (run_ablation_study.py)
  2. Compare results with original (0.779 macro F1)
""")
