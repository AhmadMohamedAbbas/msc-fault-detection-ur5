#!/usr/bin/env python3
# compute_3kg_recall.py – Compute in‑simulation recall for the 3.0 kg mild severity
# Using the existing combined feature matrix.

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, f1_score
from imblearn.over_sampling import SMOTE

# --- Load combined feature matrix ---
df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144_with_provenance.parquet')

# --- Filter for mild payload severity ---
payload_mild = df[(df['fault_type'] == 'payload') & (df['severity'] == 'mild')]
print(f"Found {len(payload_mild)} windows for payload mild severity")

if len(payload_mild) == 0:
    print("ERROR: No mild payload samples found in the combined matrix.")
    exit(1)

# --- Feature columns ---
feature_cols = [c for c in df.columns if c not in ['label','fault_type','severity','source','source_file']]
X_mild = payload_mild[feature_cols].values
y_mild = np.ones(len(X_mild))  # all positive (payload)

# --- Sample normal (non-payload) windows to balance the dataset ---
normal_df = df[df['fault_type'] == 'none']
normal_sample = normal_df.sample(n=len(payload_mild), random_state=42)
X_normal = normal_sample[feature_cols].values
y_normal = np.zeros(len(normal_sample))

# --- Combine ---
X = np.vstack([X_mild, X_normal])
y = np.hstack([y_mild, y_normal])

print(f"Combined dataset: {len(X)} samples, {np.sum(y)} payload, {len(y) - np.sum(y)} normal")

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- Apply SMOTE ---
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)

# --- Train Random Forest ---
rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\n=== 3.0 kg mild severity recall (in-simulation) ===")
print(f"Recall: {recall:.3f}")
print(f"F1: {f1:.3f}")
