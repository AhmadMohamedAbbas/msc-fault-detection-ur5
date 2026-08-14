# regenerate_5way_consensus.py
# Rebuild 5-way consensus from CURRENT parquet-derived rankings.

import pandas as pd
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_results")
SHAP_DIR = os.path.join(PROJECT_ROOT, "05_results/shap_analysis")
os.makedirs(SHAP_DIR, exist_ok=True)

print("="*70)
print("REGENERATING 5-WAY CONSENSUS (from current parquet)")
print("="*70)

# Load rankings (all from current parquet)
anova_path = os.path.join(PROJECT_ROOT, "05_results/anova_current_parquet.csv")
xgb_imp_path = os.path.join(PROJECT_ROOT, "05_results/xgb_importance_current_parquet.csv")
xgb_shap_path = os.path.join(SHAP_DIR, "shap_top20_xgboost_final.csv")
cnn_shap_path = os.path.join(SHAP_DIR, "cnn_shap_current_parquet.csv")

# RF importance needs to be regenerated too; for now, if it's stale, use parquet's built-in
# but the best is to regenerate from parquet. We'll assume you have it.

# Load each ranking
rankings = {}
if os.path.exists(anova_path):
    df = pd.read_csv(anova_path)
    rankings['ANOVA'] = list(df.head(20)['feature'])
    print(f"   ANOVA: {len(rankings['ANOVA'])} features")

if os.path.exists(xgb_imp_path):
    df = pd.read_csv(xgb_imp_path)
    rankings['XGBoost Importance'] = list(df.head(20)['feature'])
    print(f"   XGBoost Importance: {len(rankings['XGBoost Importance'])} features")

if os.path.exists(xgb_shap_path):
    df = pd.read_csv(xgb_shap_path)
    rankings['SHAP (XGBoost)'] = list(df['feature'])
    print(f"   SHAP (XGBoost): {len(rankings['SHAP (XGBoost)'])} features")

if os.path.exists(cnn_shap_path):
    df = pd.read_csv(cnn_shap_path)
    rankings['SHAP (CNN-LSTM)'] = list(df.head(20)['feature'])
    print(f"   SHAP (CNN-LSTM): {len(rankings['SHAP (CNN-LSTM)'])} features")

# RF Importance: if not available, train from parquet
rf_path = os.path.join(PROJECT_ROOT, "05_results/rf_importance_current_parquet.csv")
if os.path.exists(rf_path):
    df = pd.read_csv(rf_path)
    rankings['RF Importance'] = list(df.head(20)['feature'])
    print(f"   RF Importance: {len(rankings['RF Importance'])} features")
else:
    print("   ⚠️ RF Importance not found. Please regenerate from parquet first.")
    rankings['RF Importance'] = []

# Build consensus
all_features = set()
for v in rankings.values():
    all_features.update(v)

N_METHODS = len(rankings)
consensus = []
for feat in all_features:
    count = sum(1 for v in rankings.values() if feat in v)
    consensus.append({'feature': feat, 'consensus_count': count, 'methods': f"{count}/{N_METHODS}"})

consensus_df = pd.DataFrame(consensus).sort_values('consensus_count', ascending=False)

# Count TE features
consensus_df['is_te'] = consensus_df['feature'].str.startswith('te_')
te_in_top20 = consensus_df.head(20)['is_te'].sum()

print(f"\nTracking-error features in top 20 by consensus: {te_in_top20}/20 ({te_in_top20/20*100:.0f}%)")
print("\nTop 10 consensus features:")
print(consensus_df.head(10)[['feature', 'consensus_count']].to_string(index=False))

# Save
out_path = os.path.join(SHAP_DIR, "consensus_5way_current.csv")
consensus_df.to_csv(out_path, index=False)
print(f"\n✅ Saved to {out_path}")
