# rf_native_importance_verified.py
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
SPLIT_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/ml_ready/split_A_grouped_corrected.npz")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")

# --- CHECK THIS PATH FIRST — confirm the actual filename in 04_models/ before running ---
RF_MODEL_PATH = os.path.join(PROJECT_ROOT, "04_models/rf_baseline_fixed.joblib")

print("="*70)
print("RANDOM FOREST NATIVE IMPORTANCE (VERIFIED)")
print("="*70)

split_a = np.load(SPLIT_PATH, allow_pickle=True)
X_test, y_test = split_a['X_test'], split_a['y_test']

rf_model = joblib.load(RF_MODEL_PATH)

# --- Sanity check FIRST — raw features, no scaler, same lesson as XGBoost ---
label_map = {name: i for i, name in enumerate(sorted(set(y_test)))}
inv_label_map = {v: k for k, v in label_map.items()}

raw_preds = rf_model.predict(X_test)

# RF might predict string labels directly (sklearn RF doesn't require integer encoding
# the way XGBoost's multi:softmax does) — handle both cases:
if raw_preds.dtype.kind in ('U', 'S', 'O'):  # already string labels
    preds_decoded = raw_preds
else:  # integer-encoded, needs decoding
    preds_decoded = np.array([inv_label_map[i] for i in raw_preds])

acc = accuracy_score(y_test, preds_decoded)
f1 = f1_score(y_test, preds_decoded, average='macro')
print(f"Test accuracy: {acc:.4f}  |  Macro F1: {f1:.4f}")
print(f"Expected (Table 4.6): Macro F1 = 0.8351")

if abs(f1 - 0.8351) > 0.01:
    print("\n❌ STOP — Macro F1 does not match. Do NOT trust importance below.")
    print("   Check: correct model file? correct X_test? does RF need scaling after all?")
else:
    print("\n✅ MATCH CONFIRMED — proceeding to feature importance.")

    df = pd.read_parquet(FEATURES_PATH)
    feature_cols = [c for c in df.columns if c not in ['label','fault_type','severity','source','source_file']]
    assert len(feature_cols) == X_test.shape[1], "Feature count mismatch — stop and investigate."

    importance = rf_model.feature_importances_
    imp_df = pd.DataFrame({'feature': feature_cols, 'importance': importance}) \
        .sort_values('importance', ascending=False).reset_index(drop=True)
    imp_df['rank'] = imp_df.index + 1
    imp_df.to_csv(os.path.join(PROJECT_ROOT, "05_results/rf_native_importance_verified.csv"), index=False)

    te20 = imp_df.head(20)['feature'].str.startswith('te_').sum()
    te10 = imp_df.head(10)['feature'].str.startswith('te_').sum()
    print(f"\nRF native importance — TE in top 10: {te10}/10 ({te10/10*100:.0f}%)")
    print(f"RF native importance — TE in top 20: {te20}/20 ({te20/20*100:.0f}%)")
    print("\nTop 20 features:")
    print(imp_df.head(20)[['rank','feature','importance']].to_string(index=False))
