#!/usr/bin/env python3
# calibration_analysis.py (ULTIMATE FIX)
# Reliability diagrams and Expected Calibration Error (ECE)
# for: XGBoost, Random Forest, and the flagship ensemble model.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import joblib
import os
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

from cnn_lstm_fusion import CNNLSTMFusion

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")

# Data paths
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
SEQ_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/sequences_30ch_125t_corrected.npz")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_label_map_corrected.joblib")

# Model paths
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")
RF_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/rf_baseline_fixed.joblib")

# CNN-LSTM seeds (for ensemble)
CNN_MODEL_DIR = os.path.join(PROJECT_ROOT, "04_models/cnn_lstm_seeds")
CNN_SEEDS = list(range(10))

# Output paths
OUTPUT_FIG = os.path.join(PROJECT_ROOT, "05_results/fig_calibration_reliability_diagrams.png")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "05_results/calibration_results.csv")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ------------------------------------------------------------
# 2. LOAD TEST DATA
# ------------------------------------------------------------
print("\n[1] Loading test data...")

split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test = split_a['X_test']  # 144 features (DO NOT SCALE FOR XGBOOST/RF)
y_test_str = split_a['y_test']  # string labels

# Load label map
label_map = joblib.load(LABEL_MAP_PATH)  # {'contact':0, 'drift':1, ...}

# --- FIX: Force ground truth to integers ---
y_test_int = np.array([label_map[l] for l in y_test_str])

# Load sequences for CNN-LSTM
seq_data = np.load(SEQ_PATH, allow_pickle=True)
X_seq_all = seq_data['X_seq']
X_seq_test = X_seq_all[split_a['idx_test']]

# Fusion features
te_start, te_end = 96, 126
X_fus_test = X_test[:, te_start:te_end]

print(f"   Test size: {len(X_test)}")

# ------------------------------------------------------------
# 3. HELPER: Force Labels to Integers
# ------------------------------------------------------------
def to_int_labels(preds, l_map):
    """Safely converts string or integer predictions to strictly integers."""
    if np.issubdtype(preds.dtype, np.number):
        return preds
    return np.array([l_map[p] for p in preds])

# ------------------------------------------------------------
# 4. HELPER: ECE Calculation
# ------------------------------------------------------------
def expected_calibration_error(y_true, y_prob_max, y_pred, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n_samples = len(y_true)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob_max > lo) & (y_prob_max <= hi)
        if mask.sum() == 0: continue
        bin_acc = (y_pred[mask] == y_true[mask]).mean()
        bin_conf = y_prob_max[mask].mean()
        ece += (mask.sum() / n_samples) * abs(bin_acc - bin_conf)
    return ece

# ------------------------------------------------------------
# 5. HELPER: Plot Reliability Diagram
# ------------------------------------------------------------
def plot_reliability(y_true, y_prob_max, y_pred, name, ax, n_bins=10, color='steelblue'):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    centers, accs, bin_counts = [], [], []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob_max > lo) & (y_prob_max <= hi)
        count = mask.sum()
        if count > 0:
            centers.append((lo + hi) / 2)
            accs.append((y_pred[mask] == y_true[mask]).mean())
            bin_counts.append(count)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Perfect calibration')
    ax.plot(centers, accs, marker='o', markersize=8, linewidth=2, color=color, label=name)
    if bin_counts:
        max_count = max(bin_counts) if bin_counts else 1
        for i, (center, count) in enumerate(zip(centers, bin_counts)):
            bar_height = 0.03 * (count / max_count)
            ax.bar(center, bar_height, width=0.08, bottom=-0.01, color='gray', alpha=0.3)
    ax.set_xlabel('Model Confidence', fontsize=10)
    ax.set_ylabel('Observed Accuracy', fontsize=10)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3); ax.legend(loc='lower right', fontsize=8)

# ------------------------------------------------------------
# 6. GET PREDICTIONS: XGBoost
# ------------------------------------------------------------
print("\n[2] Getting XGBoost predictions...")
xgb_model = joblib.load(XGB_MODEL_PATH)
xgb_proba = xgb_model.predict_proba(X_test)  # NO SCALER!
xgb_pred = to_int_labels(xgb_model.predict(X_test), label_map)
xgb_conf = xgb_proba.max(axis=1)
xgb_acc = accuracy_score(y_test_int, xgb_pred)
xgb_ece = expected_calibration_error(y_test_int, xgb_conf, xgb_pred)
print(f"   XGBoost Accuracy: {xgb_acc:.4f} | ECE: {xgb_ece:.4f}")

# ------------------------------------------------------------
# 7. GET PREDICTIONS: Random Forest
# ------------------------------------------------------------
print("\n[3] Getting Random Forest predictions...")
if os.path.exists(RF_MODEL_PATH):
    rf_model = joblib.load(RF_MODEL_PATH)
    print("   ✅ Loaded Random Forest model")
else:
    from sklearn.ensemble import RandomForestClassifier
    print("   ⚠️ Training RF...")
    rf_model = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
    rf_model.fit(split_a['X_train'], to_int_labels(split_a['y_train'], label_map))

rf_proba = rf_model.predict_proba(X_test)  # NO SCALER!
rf_pred = to_int_labels(rf_model.predict(X_test), label_map)
rf_conf = rf_proba.max(axis=1)
rf_acc = accuracy_score(y_test_int, rf_pred)
rf_ece = expected_calibration_error(y_test_int, rf_conf, rf_pred)
print(f"   Random Forest Accuracy: {rf_acc:.4f} | ECE: {rf_ece:.4f}")

# ------------------------------------------------------------
# 8. GET PREDICTIONS: Ensemble (XGBoost + CNN-LSTM)
# ------------------------------------------------------------
print("\n[4] Getting Ensemble predictions...")

def get_cnn_probs(seed):
    model_path = os.path.join(CNN_MODEL_DIR, f"cnn_lstm_seed_{seed}.pt")
    if not os.path.exists(model_path): return None
    model = CNNLSTMFusion(n_channels=30, n_fusion_features=30, n_classes=5).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(X_seq_test), 128):
            batch_seq = torch.tensor(X_seq_test[i:i+128], dtype=torch.float32).to(DEVICE)
            batch_fus = torch.tensor(X_fus_test[i:i+128], dtype=torch.float32).to(DEVICE)
            out = model(batch_seq, batch_fus)
            all_probs.append(torch.softmax(out, dim=1).cpu().numpy())
    return np.vstack(all_probs)

print("   Loading CNN-LSTM models (10 seeds)...")
cnn_probs_list = [get_cnn_probs(s) for s in CNN_SEEDS]
cnn_probs_list = [p for p in cnn_probs_list if p is not None]

if len(cnn_probs_list) == 0:
    ensemble_proba = xgb_proba
else:
    cnn_avg_probs = np.mean(cnn_probs_list, axis=0)
    # Ensure column order matches XGBoost (alphabetical: contact, drift, friction, none, payload -> 0,1,2,3,4)
    xgb_classes = sorted(label_map.keys())
    cnn_order = [label_map[cls] for cls in xgb_classes]
    cnn_avg_reordered = cnn_avg_probs[:, cnn_order]
    ensemble_proba = 0.5 * xgb_proba + 0.5 * cnn_avg_reordered

ensemble_pred = np.argmax(ensemble_proba, axis=1)
ensemble_conf = ensemble_proba.max(axis=1)
ensemble_acc = accuracy_score(y_test_int, ensemble_pred)
ensemble_ece = expected_calibration_error(y_test_int, ensemble_conf, ensemble_pred)
print(f"   Ensemble Accuracy: {ensemble_acc:.4f} | ECE: {ensemble_ece:.4f}")

# ------------------------------------------------------------
# 9. PLOT AND SAVE
# ------------------------------------------------------------
print("\n[5] Generating reliability diagrams...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

models_data = [
    ('XGBoost', y_test_int, xgb_conf, xgb_pred, '#2E86AB'),
    ('Random Forest', y_test_int, rf_conf, rf_pred, '#A23B72'),
    ('Ensemble', y_test_int, ensemble_conf, ensemble_pred, '#F18F01'),
]

for ax, (name, y_true, conf, pred, color) in zip(axes, models_data):
    plot_reliability(y_true, conf, pred, name, ax, color=color)
    ece = expected_calibration_error(y_true, conf, pred)
    ax.set_title(f"{name}\nECE = {ece:.4f}", fontsize=11)

plt.tight_layout()
plt.savefig(OUTPUT_FIG, dpi=200)
print(f"   ✅ Figure saved to {OUTPUT_FIG}")

results_df = pd.DataFrame([
    {'Model': 'XGBoost', 'Accuracy': xgb_acc, 'ECE': xgb_ece},
    {'Model': 'Random Forest', 'Accuracy': rf_acc, 'ECE': rf_ece},
    {'Model': 'Ensemble', 'Accuracy': ensemble_acc, 'ECE': ensemble_ece},
])
results_df.to_csv(OUTPUT_CSV, index=False)
print(f"   ✅ Results saved to {OUTPUT_CSV}")

print("\n" + "="*70)
print("CALIBRATION SUMMARY")
print("="*70)
print(results_df.to_string(index=False))
print("\n✅ TASK 4 COMPLETE")
