#!/usr/bin/env python3
# leakage_check.py – compares the original random split against a grouped (leakage-safe) split
# Fixed to avoid Arrow indexing issues.

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE

# Load the feature matrix with provenance
df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144_corrected.parquet')

# Identify feature columns (exclude metadata and provenance)
feature_cols = [c for c in df.columns if c not in ['label','fault_type','severity','source','source_file']]

# Convert to numpy arrays to avoid Arrow indexing issues
X = df[feature_cols].to_numpy()
y = df['fault_type'].to_numpy()
groups = df['source_file'].to_numpy()

print(f"Total samples: {len(X)}")

# --- Original random split (Week 8) ---
X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
X_tr_r, y_tr_r = SMOTE(random_state=42).fit_resample(X_tr_r, y_tr_r)
rf_r = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
rf_r.fit(X_tr_r, y_tr_r)
f1_random = f1_score(y_te_r, rf_r.predict(X_te_r), average='macro')

# --- Grouped split (leakage-safe) ---
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))
X_tr_g, X_te_g, y_tr_g, y_te_g = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
X_tr_g, y_tr_g = SMOTE(random_state=42).fit_resample(X_tr_g, y_tr_g)
rf_g = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
rf_g.fit(X_tr_g, y_tr_g)
f1_grouped = f1_score(y_te_g, rf_g.predict(X_te_g), average='macro')

print(f"Random (window-level) split macro F1:  {f1_random:.3f}")
print(f"Grouped (file-level, leakage-safe) F1:  {f1_grouped:.3f}")
print(f"Gap: {f1_random - f1_grouped:+.3f}")
