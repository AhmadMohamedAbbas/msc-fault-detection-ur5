#!/usr/bin/env python3
# check_class_balance.py – Check imbalance ratio in Split A training set
import numpy as np

data = np.load('02_data/combined/ml_ready/split_A.npz', allow_pickle=True)
labels, counts = np.unique(data['y_train'], return_counts=True)

print("Class distribution in Split A training set:")
for l, c in zip(labels, counts):
    print(f"  {l:20s}: {c:6d}")

ratio = counts.max() / counts.min()
print(f"\nImbalance ratio (max:min) = {ratio:.2f} : 1")

if ratio > 2.0:
    print("SMOTE required – classes are imbalanced.")
else:
    print("SMOTE not required – classes are reasonably balanced.")
