#!/usr/bin/env python3
# plot_confusion_grid.py – Confusion matrices for all three supervised baselines
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

names = ['rf', 'svm', 'knn']
labels = ['none', 'payload', 'friction', 'contact', 'drift']

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle('Confusion Matrices – Supervised Baselines (Split A, 5-class)', fontsize=14)

for ax, name in zip(axes, names):
    cm = np.load(f'05_results/{name}_confusion_matrix.npy')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                xticklabels=labels, yticklabels=labels)
    ax.set_title(name.upper())
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.tight_layout()
plt.savefig('05_results/fig4_5_confusion_matrices.png', dpi=200)
print("Saved: 05_results/fig4_5_confusion_matrices.png")
