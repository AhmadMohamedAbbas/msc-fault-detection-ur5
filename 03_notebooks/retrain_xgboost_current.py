#!/usr/bin/env python3
# retrain_xgboost_current.py
# Retrain XGBoost on the current corrected dataset to get a trustworthy model.

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import f1_score, accuracy_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")

print("="*70)
print("RETRAIN XGBoost ON CURRENT CORRECTED DATA")
print("="*70)

# Load split
split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_train = split_a['X_train']
y_train = split_a['y_train']
X_test = split_a['X_test']
y_test = split_a['y_test']

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Classes: {np.unique(y_train)}")

# Encode labels for training
label_encoder = LabelEncoder()
y_train_enc = label_encoder.fit_transform(y_train)
y_test_enc = label_encoder.transform(y_test)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train_enc)
print(f"After SMOTE: {X_train_res.shape[0]} samples")

# Train XGBoost
model = xgb.XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    objective='multi:softmax',
    num_class=len(label_encoder.classes_),
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    use_label_encoder=False,
    eval_metric='mlogloss'
)
model.fit(X_train_res, y_train_res, eval_set=[(X_test_scaled, y_test_enc)], verbose=False)

# Evaluate
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test_enc, y_pred)
macro_f1 = f1_score(y_test_enc, y_pred, average='macro')

print(f"\nTest accuracy: {acc:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

# Save the new model, scaler, and label encoder
joblib.dump(model, os.path.join(PROJECT_ROOT, "04_models/xgboost_current.joblib"))
joblib.dump(scaler, os.path.join(PROJECT_ROOT, "04_models/scaler_current.joblib"))
joblib.dump(label_encoder, os.path.join(PROJECT_ROOT, "04_models/label_encoder_current.joblib"))
print("\n✅ Saved new model, scaler, and label encoder to 04_models/")
