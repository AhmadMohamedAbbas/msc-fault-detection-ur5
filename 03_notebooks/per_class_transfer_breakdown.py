#!/usr/bin/env python3
# per_class_transfer_breakdown.py – Detailed classification report for sim‑only RF on real data
import joblib
import numpy as np
from sklearn.metrics import classification_report

data = np.load('02_data/combined/ml_ready/split_B_crossdomain.npz', allow_pickle=True)
X_real, y_real = data['X_test'], data['y_test']

rf = joblib.load('04_models/random_forest_simonly.joblib')
y_pred = rf.predict(X_real)
print(classification_report(y_real, y_pred, digits=3))
