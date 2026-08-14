#!/usr/bin/env python3
# evaluate_cnn_lstm.py -- Test-set evaluation of the trained CNN-LSTM fusion model
# Fixed: processes test set in smaller batches to avoid CUDA OOM
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import torch
import joblib
import time
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from torch.utils.data import TensorDataset, DataLoader
from cnn_lstm_fusion import CNNLSTMFusion

# ─── Load data ──────────────────────────────────────────────────────────────
seq_data = np.load('02_data/combined/ml_ready/sequences_30ch_125t.npz', allow_pickle=True)
split_a = np.load('02_data/combined/ml_ready/split_A.npz', allow_pickle=True)
label_map = joblib.load('04_models/cnn_lstm_label_map.joblib')
inv_label_map = {v: k for k, v in label_map.items()}
te_start, te_end = 96, 126

# ─── Prepare test tensors (CPU only for now) ──────────────────────────────
X_seq_test = torch.tensor(seq_data['X_seq'][split_a['idx_test']], dtype=torch.float32)
X_fus_test = torch.tensor(split_a['X_test'][:, te_start:te_end], dtype=torch.float32)
y_test = split_a['y_test']

# ─── Load model ─────────────────────────────────────────────────────────────
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

model = CNNLSTMFusion(n_channels=30, n_fusion_features=30, n_classes=5).to(device)
model.load_state_dict(torch.load('04_models/cnn_lstm_full_fusion.pt', map_location=device))
model.eval()

# ─── Create DataLoader with small batch size ──────────────────────────────
BATCH_SIZE = 64  # Adjust down if still OOM (try 32, 16)
test_dataset = TensorDataset(X_seq_test, X_fus_test)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ─── Evaluate in batches ──────────────────────────────────────────────────
all_preds = []
all_probs = []

print(f"Evaluating {len(X_seq_test)} test samples in batches of {BATCH_SIZE}...")
t0 = time.time()

with torch.no_grad():
    for batch_seq, batch_fus in test_loader:
        batch_seq = batch_seq.to(device)
        batch_fus = batch_fus.to(device)
        logits = model(batch_seq, batch_fus)
        preds = logits.argmax(1).cpu().numpy()
        all_preds.extend(preds)

elapsed = time.time() - t0

# ─── Convert predictions to labels ────────────────────────────────────────
y_pred = np.array([inv_label_map[i] for i in all_preds])

# ─── Metrics ──────────────────────────────────────────────────────────────
macro_f1 = f1_score(y_test, y_pred, average='macro')
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
per_window_ms = (elapsed / len(y_test)) * 1000

print(f"\nCNN-LSTM fusion -- Macro F1: {macro_f1:.3f}, Accuracy: {accuracy:.3f}")
print(f"Rough per-window inference time: {per_window_ms:.3f} ms (PyTorch, {device}, batched)")
print("Confusion matrix:\n", cm)

np.save('05_results/cnn_lstm_confusion_matrix.npy', cm)
