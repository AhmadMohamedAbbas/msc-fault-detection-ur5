#!/usr/bin/env python3
# test_early_stopping_hypothesis.py
# Test whether default predict() uses all trees, but early-stopping truncation fixes it.

import numpy as np
import joblib
import os
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/xgboost_corrected.joblib")

split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test, y_test = split_a['X_test'], split_a['y_test']

# Load model and patch missing attributes (if needed)
model = joblib.load(XGB_MODEL_PATH)
if not hasattr(model, 'use_label_encoder'):
    model.use_label_encoder = False
if not hasattr(model, 'gpu_id'):
    model.gpu_id = 0
if not hasattr(model, 'predictor'):
    model.predictor = 'cpu_predictor'
if not hasattr(model, 'nthread'):
    model.nthread = -1

print("="*70)
print("EARLY STOPPING DIAGNOSTIC")
print("="*70)

print(f"\nbest_iteration: {getattr(model, 'best_iteration', 'NOT FOUND')}")
print(f"best_ntree_limit: {getattr(model, 'best_ntree_limit', 'NOT FOUND')}")
print(f"n_estimators (requested): {model.get_params().get('n_estimators')}")

# Recreate the exact label map from the training script
label_map = {name: i for i, name in enumerate(sorted(set(y_test)))}
inv_label_map = {v: k for k, v in label_map.items()}

def score(preds_idx, tag):
    preds = np.array([inv_label_map[i] for i in preds_idx])
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    print(f"   {tag}: accuracy={acc:.4f}, macro_f1={f1:.4f}")

print("\n[1] Default predict() — likely using all 200 trees")
score(model.predict(X_test), "Default predict()")

# If best_iteration exists, test truncated version
if hasattr(model, "best_iteration") and model.best_iteration is not None:
    print("\n[2] Explicit iteration_range up to best_iteration")
    preds = model.predict(X_test, iteration_range=(0, model.best_iteration + 1))
    score(preds, "Truncated to best_iteration")
else:
    print("\n⚠️ No best_iteration found. Early stopping may not have been used or saved.")

# Also check if the model was saved with best_iteration
print("\n[3] Check model attributes:")
for attr in ['best_iteration', 'best_ntree_limit', 'best_score', 'best_round']:
    if hasattr(model, attr):
        print(f"   {attr}: {getattr(model, attr)}")

print("\n" + "="*70)
print("DIAGNOSTIC COMPLETE")
print("="*70)
