#!/usr/bin/env python3
# train_correct_rf.py
# Train the correct 5-class Random Forest model on corrected data.

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "04_models/rf_baseline_fixed.joblib")

print("="*70)
print("TRAINING CORRECT RANDOM FOREST MODEL")
print("="*70)

# Load split
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_train = split_a['X_train']
y_train = split_a['y_train']
X_test = split_a['X_test']
y_test = split_a['y_test']

print(f"Train: {len(X_train)}, Test: {len(X_test)}")
print(f"Classes: {sorted(set(y_train))}")

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train
rf = RandomForestClassifier(
    n_estimators=200,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42
)
rf.fit(X_train_scaled, y_train)

# Verify classes
print(f"\nModel classes: {rf.classes_}")
print(f"Number of classes: {len(rf.classes_)}")

# Save
joblib.dump(rf, OUTPUT_PATH)
print(f"\n✅ Model saved to {OUTPUT_PATH}")

# Quick evaluation
from sklearn.metrics import f1_score, accuracy_score
X_test_scaled = scaler.transform(X_test)
y_pred = rf.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='macro')
print(f"Quick test: Accuracy={acc:.4f}, Macro F1={f1:.4f}")
