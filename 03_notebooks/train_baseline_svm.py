#!/usr/bin/env python3
# train_baseline_svm.py -- SVM (RBF) baseline, Split A
# WITH SUB‑SAMPLING FALLBACK FOR SVM SPEED
# Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026

import numpy as np
import joblib
import time
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from imblearn.over_sampling import SMOTE

# ------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------
data = np.load('02_data/combined/ml_ready/split_A.npz', allow_pickle=True)
X_train, y_train = data['X_train'], data['y_train']
X_test,  y_test  = data['X_test'],  data['y_test']

print(f"Original training set size: {len(X_train):,} rows")

# ------------------------------------------------------------
# 2. Apply SMOTE (if using)
# ------------------------------------------------------------
APPLY_SMOTE = True
if APPLY_SMOTE:
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    print(f"After SMOTE: {len(X_train):,} training rows")

# ------------------------------------------------------------
# 3. Sub‑sampling trigger for SVM speed
# ------------------------------------------------------------
SUBSAMPLE_THRESHOLD = 60000   # If training set > this, sub‑sample
TARGET_SUBSAMPLE_SIZE = 30000 # Target size after sub‑sampling

original_size = X_train.shape[0]

if original_size > SUBSAMPLE_THRESHOLD:
    print(f"\n⚠️ Full training set size ({original_size:,} rows) exceeds threshold.")
    print(f"   SVM scales quadratically (O(n²)). Sub‑sampling to {TARGET_SUBSAMPLE_SIZE:,} rows.")
    print(f"   This is a deliberate choice to keep training time reasonable.")
    print(f"   Note: Sub‑sampling is documented in Section 4.4 of the dissertation.\n")

    # Stratified random sampling to preserve class distribution
    X_train, _, y_train, _ = train_test_split(
        X_train, y_train,
        train_size=TARGET_SUBSAMPLE_SIZE,
        stratify=y_train,
        random_state=42
    )
    print(f"✅ New training set size: {X_train.shape[0]:,} rows.")
    print(f"📊 Class distribution preserved.\n")
else:
    print(f"\n✅ Training set size ({original_size:,} rows) is below threshold.")
    print(f"   Using full training set.\n")

# ------------------------------------------------------------
# 4. SVM model
# ------------------------------------------------------------
svm = SVC(
    kernel='rbf',
    C=1.0,
    gamma='scale',
    class_weight='balanced',
    random_state=42
)

# ------------------------------------------------------------
# 5. Cross‑validation
# ------------------------------------------------------------
print("Running 5‑fold cross‑validation on training set...")
t0 = time.time()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(
    svm, X_train, y_train, cv=cv,
    scoring=['accuracy', 'f1_macro'],
    n_jobs=-1
)
cv_time = time.time() - t0
print(f"Cross‑validation time: {cv_time:.0f}s")
print(f"5‑fold CV accuracy: {scores['test_accuracy'].mean():.3f} +/- {scores['test_accuracy'].std():.3f}")
print(f"5‑fold CV macro F1:  {scores['test_f1_macro'].mean():.3f} +/- {scores['test_f1_macro'].std():.3f}")

# ------------------------------------------------------------
# 6. Train on full training set and evaluate on test set
# ------------------------------------------------------------
print("\nTraining final SVM on full training set...")
t0 = time.time()
svm.fit(X_train, y_train)
train_time = time.time() - t0
print(f"Training time: {train_time:.0f}s")

y_pred = svm.predict(X_test)

macro_f1  = f1_score(y_test, y_pred, average='macro')
precision = precision_score(y_test, y_pred, average='macro')
recall    = recall_score(y_test, y_pred, average='macro')
cm        = confusion_matrix(y_test, y_pred)

print(f"\nTest set -- Macro F1: {macro_f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")
print("Confusion matrix:\n", cm)

# ------------------------------------------------------------
# 7. Save results
# ------------------------------------------------------------
joblib.dump(svm, '04_models/svm_baseline.joblib')
np.save('05_results/svm_confusion_matrix.npy', cm)

# ------------------------------------------------------------
# 8. Save a summary of the sub‑sampling decision
# ------------------------------------------------------------
with open('05_results/svm_subsampling_note.txt', 'w') as f:
    f.write("SVM Sub‑sampling Decision\n")
    f.write("==========================\n")
    f.write(f"Original training set size: {original_size:,} rows\n")
    f.write(f"SMOTE applied: {APPLY_SMOTE}\n")
    f.write(f"Sub‑sampling threshold: {SUBSAMPLE_THRESHOLD:,} rows\n")
    f.write(f"Target sub‑sample size: {TARGET_SUBSAMPLE_SIZE:,} rows\n")
    f.write(f"Actual training set size used: {X_train.shape[0]:,} rows\n")
    f.write(f"Sub‑sampling performed: {'Yes' if original_size > SUBSAMPLE_THRESHOLD else 'No'}\n")
    f.write(f"Reason: SVM training time scales quadratically with dataset size.\n")
    f.write(f"This decision is documented in Section 4.4 of the dissertation.\n")

print("\n✅ SVM baseline complete. Results saved.")
print(f"   Model: 04_models/svm_baseline.joblib")
print(f"   Confusion matrix: 05_results/svm_confusion_matrix.npy")
print(f"   Sub‑sampling note: 05_results/svm_subsampling_note.txt")
