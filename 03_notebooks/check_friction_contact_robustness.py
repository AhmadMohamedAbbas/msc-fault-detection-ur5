#!/usr/bin/env python3
# check_friction_contact_robustness.py -- tests whether friction/contact in-domain
# classification depends on the effort-magnitude scale artifact, by comparing
# Random Forest performance WITH vs WITHOUT the 48 raw-magnitude-sensitive
# effort features (time-domain + frequency-domain families).
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE

df = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144_with_provenance.parquet')
all_features = [c for c in df.columns if c not in ['label','fault_type','severity','source','source_file']]

# The 48 potentially scale-contaminated features (time-domain 72 includes effort;
# isolate just the eff_* columns specifically, both families):
effort_features = [c for c in all_features if '_eff_' in c]
print(f"Effort-derived features (potentially scale-contaminated): {len(effort_features)}")
safe_features = [c for c in all_features if c not in effort_features]
print(f"Remaining features (position/velocity/tracking_error/ee_pose): {len(safe_features)}")

X, y, groups = df[all_features].values, df['fault_type'].values, df['source_file'].values
X_safe = df[safe_features].values

gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))

for label, X_variant in [('WITH effort features (original)', X), ('WITHOUT effort features', X_safe)]:
    X_tr, X_te = X_variant[train_idx], X_variant[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    X_tr, y_tr = SMOTE(random_state=42).fit_resample(X_tr, y_tr)
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    y_pred = rf.predict(X_te)
    report = classification_report(y_te, y_pred, digits=3, output_dict=True)
    print(f"\n=== {label} ===")
    print(f"friction F1: {report['friction']['f1-score']:.3f}   contact F1: {report['contact']['f1-score']:.3f}")
    print(f"macro F1: {report['macro avg']['f1-score']:.3f}")
