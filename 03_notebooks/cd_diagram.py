#!/usr/bin/env python3
# cd_diagram_v2.py
# Regenerate Figure 4.7: model rank comparison (7 models), no overlapping labels,
# no Nemenyi CD bar (avoids contradicting the Bonferroni-Wilcoxon results in Section 4.6a).
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy.stats import rankdata, friedmanchisquare

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
STATS_PATH = os.path.join(PROJECT_ROOT, "05_results/full_statistical_comparison_stabilized_fixed.csv")
ENSEMBLE_PATH = os.path.join(PROJECT_ROOT, "05_results/ensemble_10seeds_results.csv")

df = pd.read_csv(STATS_PATH)
pivot = df.pivot(index='seed', columns='model', values='macro_f1')
ens_df = pd.read_csv(ENSEMBLE_PATH)
pivot['Ensemble'] = ens_df.set_index('seed')['ensemble_f1'].reindex(pivot.index)

all_models = ["Ensemble", "XGBoost", "Random Forest", "k-NN", "CNN-LSTM", "SVM", "LSTM-Only"]
rank_matrix = pivot[all_models].apply(lambda row: rankdata(-row), axis=1, result_type="expand")
rank_matrix.columns = all_models
avg_ranks = rank_matrix.mean().sort_values()

stat, p = friedmanchisquare(*[pivot[m] for m in all_models])
print(f"Friedman: χ²={stat:.2f}, p={p:.4g}  (dissertation reports χ²=57.30, p=1.59e-10)")
print(avg_ranks.to_string())

# --- Plot: single row of points on the rank axis, labels alternating above/below ---
ordered_models = avg_ranks.index.tolist()
ordered_ranks = avg_ranks.values

fig, ax = plt.subplots(figsize=(12, 5))

# Points all sit exactly on y=0 (the rank axis) — no vertical offsets that
# create the illusion of a second dimension. Labels alternate above/below,
# and immediately-close points get extra vertical stagger via leader lines.
label_rows = [0.35, 0.55, 0.75]  # increasing distance from axis, cycles for crowded clusters

# Detect clusters of points within 0.3 rank units of each other (these are the ones that collided before)
sorted_idx = np.argsort(ordered_ranks)
sorted_ranks = ordered_ranks[sorted_idx]
sorted_names = [ordered_models[i] for i in sorted_idx]

row_assignment = []
last_rank = -999
row_cycle = 0
for r in sorted_ranks:
    if r - last_rank < 0.35:
        row_cycle = (row_cycle + 1) % len(label_rows)
    else:
        row_cycle = 0
    row_assignment.append(row_cycle)
    last_rank = r

for name, rank, row in zip(sorted_names, sorted_ranks, row_assignment):
    y_label = label_rows[row]
    ax.plot(rank, 0, 'o', markersize=14, color='steelblue', zorder=10)
    ax.plot([rank, rank], [0, y_label - 0.05], color='gray', linewidth=0.8, zorder=5)
    ax.annotate(f"{name}\n({rank:.2f})", (rank, y_label), ha='center', va='bottom',
                fontsize=10, rotation=0)

ax.axhline(y=0, color='black', linewidth=1.5)
ax.set_xlabel('Average Rank (lower is better, 10 seeds)', fontsize=12)
ax.set_title('Average Model Ranks Across 10 Seeds (7 Models)', fontsize=13)
ax.set_xlim(min(ordered_ranks) - 0.6, max(ordered_ranks) + 0.6)
ax.set_ylim(-0.15, max(label_rows) + 0.25)
ax.set_yticks([])
for spine in ['left', 'right', 'top']:
    ax.spines[spine].set_visible(False)

plt.figtext(0.5, 0.02,
            "Pairwise significance assessed via Bonferroni-corrected Wilcoxon signed-rank tests\n",

            ha='center', fontsize=8, style='italic')

plt.tight_layout(rect=[0, 0.06, 1, 1])
output_fig = os.path.join(PROJECT_ROOT, "05_results/fig_rank_diagram_final_7models.png")
plt.savefig(output_fig, dpi=300)
print(f"Saved to {output_fig}")
