# feature_importance_rf.py
import pandas as pd, matplotlib.pyplot as plt, joblib

rf = joblib.load('04_models/rf_baseline.joblib')
feature_names = pd.read_parquet('02_data/combined/features/combined_feature_matrix_144.parquet').drop(
    columns=['label', 'fault_type', 'severity', 'source']).columns

importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
top20 = importances.head(20)
print(top20)

fig, ax = plt.subplots(figsize=(8, 6))
top20[::-1].plot.barh(ax=ax, color='#1A6EBF')
ax.set_xlabel('Gini importance')
ax.set_title('Random Forest -- Top 20 Feature Importances')
plt.tight_layout()
plt.savefig('05_results/rf_feature_importance_top20.png', dpi=200)

n_te = sum('te_' in f for f in top20.index)
print(f"\n{n_te} of the top 20 features belong to the tracking_error (novel) family.")

