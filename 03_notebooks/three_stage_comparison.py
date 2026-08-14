#!/usr/bin/env python3
"""
three_stage_comparison.py (CORRECTED)
3-Stage Correction Comparison for Week 1 Task 3.
Tests: Random Forest, k-NN, SVM, XGBoost
Stages: Raw -> +Domain Correction -> +Domain Correction + CORAL
Tasks: In-domain (sim only, leakage-safe grouped split) and
       Cross-domain (sim->real, 3 shared classes)

Fixes applied vs. the original version:
  1. In-domain evaluation now uses GroupShuffleSplit by source_file
     (leakage-safe), not a plain random window-level split.
  2. Labels are forced to plain numpy arrays (.astype(str).to_numpy())
     before any sklearn call -- df_raw's fault_type column is pyarrow-backed
     (ArrowStringArray), which breaks train_test_split's stratify logic with
     "only integer scalar arrays can be converted to a scalar index".
  3. Each stage is wrapped in its own try/except, so one stage failing
     doesn't discard results from the other stages for the same model.
  4. XGBoost uses a dynamically-sized num_class (via LabelEncoder) instead
     of a hardcoded 5 -- the cross-domain evaluation only ever sees 3
     classes, which would otherwise crash XGBoost.
  5. Fresh model instances are created per stage/call (a factory function,
     not one shared object reused across multiple .fit() calls).

Ahmad Mohamed Abbas -- MSc Fault Detection Project 2026
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, accuracy_score
from imblearn.over_sampling import SMOTE

from coral import coral_transform

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
RAW_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_with_provenance.parquet")
CORRECTED_PATH = os.path.join(PROJECT_ROOT, "02_data/combined/features/combined_feature_matrix_144_corrected.parquet")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "05_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SHARED_CLASSES = ['drift', 'none', 'payload']
XGBOOST_AVAILABLE = False
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    pass

MODEL_NAMES = ['Random Forest', 'k-NN', 'SVM'] + (['XGBoost'] if XGBOOST_AVAILABLE else [])
print(f"Models to evaluate: {MODEL_NAMES}")
if not XGBOOST_AVAILABLE:
    print("   (XGBoost not installed -- skipping)")

# ------------------------------------------------------------
# MODEL FACTORY -- always returns a FRESH, unfitted instance
# ------------------------------------------------------------
def make_model(model_name, n_classes=None):
    if model_name == 'Random Forest':
        return RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
    if model_name == 'k-NN':
        return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    if model_name == 'SVM':
        return SVC(kernel='rbf', C=1.0, class_weight='balanced', random_state=42)
    if model_name == 'XGBoost':
        return xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=6,
            objective='multi:softmax', num_class=n_classes,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric='mlogloss', n_jobs=-1, random_state=42)
    raise ValueError(f"Unknown model: {model_name}")

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def get_feature_cols(df):
    exclude = ['label', 'fault_type', 'severity', 'source', 'source_file', 'added_mass_kg']
    return [c for c in df.columns if c not in exclude]

def clean_labels(series):
    """Force a plain numpy string array -- avoids the ArrowStringArray bug."""
    return series.astype(str).to_numpy()

def fit_predict(model_name, X_train, y_train, X_test):
    """
    Fits a fresh model and returns predictions (as original string labels).
    Handles XGBoost's integer-label requirement transparently.
    """
    if model_name == 'XGBoost':
        le = LabelEncoder().fit(y_train)
        model = make_model(model_name, n_classes=len(le.classes_))
        model.fit(X_train, le.transform(y_train))
        y_pred_enc = model.predict(X_test)
        return le.inverse_transform(y_pred_enc), model
    else:
        model = make_model(model_name)
        model.fit(X_train, y_train)
        return model.predict(X_test), model

# ------------------------------------------------------------
# PART A: IN-DOMAIN EVALUATION (leakage-safe grouped split)
# ------------------------------------------------------------
def evaluate_in_domain(X, y, groups, model_name):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    X_train_r, y_train_r = SMOTE(random_state=42).fit_resample(X_train_s, y_train)
    y_pred, _ = fit_predict(model_name, X_train_r, y_train_r, X_test_s)

    return {'macro_f1': f1_score(y_test, y_pred, average='macro'),
            'accuracy': accuracy_score(y_test, y_pred)}

# ------------------------------------------------------------
# PART B: CROSS-DOMAIN EVALUATION (sim -> real, 3 shared classes)
# ------------------------------------------------------------
def split_domains(df, feature_cols, shared_classes):
    sim_mask = (df['source'] == 'simulation_downsampled') & (df['fault_type'].isin(shared_classes))
    real_mask = (df['source'] == 'real_ur5_rtde') & (df['fault_type'].isin(shared_classes))
    X_sim = df.loc[sim_mask, feature_cols].values
    y_sim = clean_labels(df.loc[sim_mask, 'fault_type'])
    X_real = df.loc[real_mask, feature_cols].values
    y_real = clean_labels(df.loc[real_mask, 'fault_type'])
    return X_sim, y_sim, X_real, y_real

def evaluate_cross_domain_raw(X_sim, y_sim, X_real, y_real, model_name):
    scaler = StandardScaler().fit(X_sim)
    X_sim_s, X_real_s = scaler.transform(X_sim), scaler.transform(X_real)
    X_sim_r, y_sim_r = SMOTE(random_state=42).fit_resample(X_sim_s, y_sim)
    y_pred, _ = fit_predict(model_name, X_sim_r, y_sim_r, X_real_s)
    return f1_score(y_real, y_pred, average='macro')

def evaluate_cross_domain_coral(X_sim, y_sim, X_real, y_real, model_name):
    scaler = StandardScaler().fit(X_sim)
    X_sim_s, X_real_s = scaler.transform(X_sim), scaler.transform(X_real)
    X_sim_aligned = coral_transform(X_sim_s, X_real_s)
    X_sim_r, y_sim_r = SMOTE(random_state=42).fit_resample(X_sim_aligned, y_sim)
    y_pred, _ = fit_predict(model_name, X_sim_r, y_sim_r, X_real_s)
    return f1_score(y_real, y_pred, average='macro')

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
print("=" * 70)
print("3-STAGE CORRECTION COMPARISON (corrected)")
print("=" * 70)

print("\n[1] Loading datasets...")
df_raw = pd.read_parquet(RAW_PATH)
df_corrected = pd.read_parquet(CORRECTED_PATH)
print(f"   Raw data:       {len(df_raw)} windows")
print(f"   Corrected data: {len(df_corrected)} windows")

feature_cols_raw = get_feature_cols(df_raw)
feature_cols_corr = get_feature_cols(df_corrected)
print(f"   Features (raw):       {len(feature_cols_raw)}")
print(f"   Features (corrected): {len(feature_cols_corr)}")

# ------------------------------------------------------------
# PART A: IN-DOMAIN
# ------------------------------------------------------------
print("\n" + "=" * 70)
print("PART A: IN-DOMAIN EVALUATION (sim, leakage-safe grouped split)")
print("=" * 70)

sim_raw = df_raw[df_raw['source'] == 'simulation_downsampled']
sim_corr = df_corrected[df_corrected['source'] == 'simulation_downsampled']

X_sim_raw_A = sim_raw[feature_cols_raw].values
y_sim_raw_A = clean_labels(sim_raw['fault_type'])
groups_raw_A = sim_raw['source_file'].values

X_sim_corr_A = sim_corr[feature_cols_corr].values
y_sim_corr_A = clean_labels(sim_corr['fault_type'])
groups_corr_A = sim_corr['source_file'].values

print(f"   Simulation windows: {len(X_sim_raw_A)}")

in_domain_results = []
for model_name in MODEL_NAMES:
    print(f"\n--- {model_name} ---")
    row = {'model': model_name}

    try:
        r1 = evaluate_in_domain(X_sim_raw_A, y_sim_raw_A, groups_raw_A, model_name)
        print(f"   Stage 1 (raw):              macro F1 = {r1['macro_f1']:.4f}")
        row['stage1_f1'] = r1['macro_f1']
    except Exception as e:
        print(f"   Stage 1 FAILED: {e}")
        row['stage1_f1'] = np.nan

    try:
        r2 = evaluate_in_domain(X_sim_corr_A, y_sim_corr_A, groups_corr_A, model_name)
        print(f"   Stage 2 (+domain correction): macro F1 = {r2['macro_f1']:.4f}")
        row['stage2_f1'] = r2['macro_f1']
    except Exception as e:
        print(f"   Stage 2 FAILED: {e}")
        row['stage2_f1'] = np.nan

    # CORAL is a cross-domain alignment technique -- not meaningful in-domain
    row['stage3_f1'] = row['stage2_f1']
    in_domain_results.append(row)

# ------------------------------------------------------------
# PART B: CROSS-DOMAIN
# ------------------------------------------------------------
print("\n" + "=" * 70)
print("PART B: CROSS-DOMAIN EVALUATION (sim -> real, 3 shared classes)")
print("=" * 70)

X_sim_raw_B, y_sim_raw_B, X_real_raw_B, y_real_raw_B = split_domains(df_raw, feature_cols_raw, SHARED_CLASSES)
X_sim_corr_B, y_sim_corr_B, X_real_corr_B, y_real_corr_B = split_domains(df_corrected, feature_cols_corr, SHARED_CLASSES)

print(f"   Simulation windows: {len(X_sim_raw_B)}")
print(f"   Real robot windows: {len(X_real_raw_B)}")
print(f"   Classes: {SHARED_CLASSES}")

cross_domain_results = []
for model_name in MODEL_NAMES:
    print(f"\n--- {model_name} ---")
    row = {'model': model_name}

    try:
        f1_s1 = evaluate_cross_domain_raw(X_sim_raw_B, y_sim_raw_B, X_real_raw_B, y_real_raw_B, model_name)
        print(f"   Stage 1 (raw):                       transfer F1 = {f1_s1:.4f}")
        row['stage1_f1'] = f1_s1
    except Exception as e:
        print(f"   Stage 1 FAILED: {e}")
        row['stage1_f1'] = np.nan

    try:
        f1_s2 = evaluate_cross_domain_raw(X_sim_corr_B, y_sim_corr_B, X_real_corr_B, y_real_corr_B, model_name)
        print(f"   Stage 2 (+domain correction):        transfer F1 = {f1_s2:.4f}")
        row['stage2_f1'] = f1_s2
    except Exception as e:
        print(f"   Stage 2 FAILED: {e}")
        row['stage2_f1'] = np.nan

    try:
        f1_s3 = evaluate_cross_domain_coral(X_sim_corr_B, y_sim_corr_B, X_real_corr_B, y_real_corr_B, model_name)
        print(f"   Stage 3 (+domain correction +CORAL): transfer F1 = {f1_s3:.4f}")
        row['stage3_f1'] = f1_s3
    except Exception as e:
        print(f"   Stage 3 FAILED: {e}")
        row['stage3_f1'] = np.nan

    if not np.isnan(row.get('stage1_f1', np.nan)) and not np.isnan(row.get('stage3_f1', np.nan)):
        row['total_improvement'] = row['stage3_f1'] - row['stage1_f1']
    cross_domain_results.append(row)

# ------------------------------------------------------------
# SAVE RESULTS
# ------------------------------------------------------------
print("\n" + "=" * 70)
print("SAVING RESULTS")
print("=" * 70)

in_domain_df = pd.DataFrame(in_domain_results)
in_domain_df.to_csv(os.path.join(RESULTS_DIR, "table_in_domain_corrected.csv"), index=False)
print("Saved: table_in_domain_corrected.csv")
print(in_domain_df.to_string(index=False))

cross_domain_df = pd.DataFrame(cross_domain_results)
cross_domain_df.to_csv(os.path.join(RESULTS_DIR, "table_3stage_comparison.csv"), index=False)
print("\nSaved: table_3stage_comparison.csv")
print(cross_domain_df.to_string(index=False))

# ------------------------------------------------------------
# FIGURE
# ------------------------------------------------------------
plot_df = cross_domain_df.dropna(subset=['stage1_f1', 'stage2_f1', 'stage3_f1'])
if len(plot_df) > 0:
    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(plot_df['model']))
    width = 0.25
    ax.bar(x - width, plot_df['stage1_f1'], width, label='Stage 1: Raw', color='#FF6B6B')
    ax.bar(x, plot_df['stage2_f1'], width, label='Stage 2: +Domain Correction', color='#4ECDC4')
    ax.bar(x + width, plot_df['stage3_f1'], width, label='Stage 3: +CORAL', color='#45B7D1')
    ax.set_xlabel('Model'); ax.set_ylabel('Transfer Macro F1')
    ax.set_title('3-Stage Correction Comparison: Sim-to-Real Transfer')
    ax.set_xticks(x); ax.set_xticklabels(plot_df['model'])
    ax.legend(); ax.set_ylim(0, 1.0)
    for bars in ax.containers:
        ax.bar_label(bars, fmt='%.3f', fontsize=8)
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "fig_3stage_comparison.png")
    plt.savefig(fig_path, dpi=300)
    print(f"\nSaved: {fig_path}")

print("\n" + "=" * 70)
print("TASK 3 COMPLETE")
print("=" * 70)
