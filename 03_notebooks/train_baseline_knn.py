#!/usr/bin/env python3
# train_baseline_knn.py -- k-NN baseline (k=5), Split A
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import numpy as np, joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from imblearn.over_sampling import SMOTE

data = np.load('02_data/combined/ml_ready/split_A.npz', allow_pickle=True)
X_train, y_train = data['X_train'], data['y_train']
X_test,  y_test  = data['X_test'],  data['y_test']

# Confirmed Monday: imbalance ratio = 6.78:1 (max class 'none'=59,935 vs min 'contact'=8,834)
# -- well above the 2:1 threshold, so SMOTE is applied here too, matching the RF baseline,
# so every supervised model in Table 4.7 is trained under the same class-balance treatment.
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
print(f"After SMOTE: {len(X_train)} training rows")

knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(knn, X_train, y_train, cv=cv,
                         scoring=['accuracy', 'f1_macro'], n_jobs=-1)
print(f"5-fold CV macro F1: {scores['test_f1_macro'].mean():.3f} "
      f"+/- {scores['test_f1_macro'].std():.3f}")

knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
print(f"Test macro F1: {f1_score(y_test, y_pred, average='macro'):.3f}")
print(f"Test precision: {precision_score(y_test, y_pred, average='macro'):.3f}")
print(f"Test recall:    {recall_score(y_test, y_pred, average='macro'):.3f}")

joblib.dump(knn, '04_models/knn_baseline.joblib')
np.save('05_results/knn_confusion_matrix.npy', confusion_matrix(y_test, y_pred))
