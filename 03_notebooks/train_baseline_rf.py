#!/usr/bin/env python3
# train_baseline_rf.py -- Random Forest baseline, Split A, 5-fold CV
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE

data = np.load('02_data/combined/ml_ready/split_A.npz', allow_pickle=True)
X_train, y_train = data['X_train'], data['y_train']
X_test,  y_test  = data['X_test'],  data['y_test']

# Confirmed Monday: imbalance ratio = 6.78:1 (max class 'none'=59,935 vs min 'contact'=8,834)
# -- above the 2:1 threshold, so SMOTE is applied.
APPLY_SMOTE = True
if APPLY_SMOTE:
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    print(f"After SMOTE: {len(X_train)} training rows")

rf = RandomForestClassifier(
    n_estimators=200, max_depth=None,
    class_weight='balanced', n_jobs=-1, random_state=42)

# --- 5-fold stratified cross-validation on the training set ---
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(rf, X_train, y_train, cv=cv,
                         scoring=['accuracy', 'f1_macro'], n_jobs=-1)
print(f"5-fold CV accuracy: {scores['test_accuracy'].mean():.3f} "
      f"+/- {scores['test_accuracy'].std():.3f}")
print(f"5-fold CV macro F1:  {scores['test_f1_macro'].mean():.3f} "
      f"+/- {scores['test_f1_macro'].std():.3f}")

# --- Fit on full training set, evaluate on held-out test set ---
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

macro_f1  = f1_score(y_test, y_pred, average='macro')
precision = precision_score(y_test, y_pred, average='macro')
recall    = recall_score(y_test, y_pred, average='macro')
cm        = confusion_matrix(y_test, y_pred)

print(f"\nTest set -- Macro F1: {macro_f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")
print("Confusion matrix:\n", cm)

joblib.dump(rf, '04_models/rf_baseline.joblib')
np.save('05_results/rf_confusion_matrix.npy', cm)
