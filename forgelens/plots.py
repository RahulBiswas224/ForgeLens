"""Charts for the report. Uses a non-interactive backend so it works on any machine."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from forgelens.utils import ensure_dir


def _save(fig, path):
    ensure_dir(Path(path).parent)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_matrix_plot(tp, fp, tn, fn, title, path):
    grid = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(grid, cmap="Blues")
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, int(v), ha="center", va="center",
                color="white" if v > grid.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["Real", "Forged"])
    ax.set_yticks([0, 1], ["Real", "Forged"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    _save(fig, path)


def roc_plot(y_true, score_columns, path, title="ROC curves"):
    """score_columns: dict of name -> array of scores."""
    fig, ax = plt.subplots(figsize=(4.6, 4))
    for name, scores in score_columns.items():
        scores = np.asarray(scores, dtype=float)
        if np.isnan(scores).any() or len(set(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, scores)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(fontsize=8)
    _save(fig, path)


def robustness_plot(table, path, metric="f1"):
    """table: DataFrame with columns condition, method, <metric>."""
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for method, grp in table.groupby("method", sort=False):
        ax.plot(grp["condition"], grp[metric], marker="o", label=method)
    ax.set_ylabel(metric.upper())
    ax.set_xlabel("Condition")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Robustness ({metric.upper()})")
    ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _save(fig, path)


def training_curves(log_df, path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].plot(log_df["epoch"], log_df["train_loss"], label="train")
    axes[0].plot(log_df["epoch"], log_df["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(log_df["epoch"], log_df["val_f1"], color="tab:green")
    axes[1].set_title("Validation F1")
    axes[1].set_xlabel("Epoch")
    _save(fig, path)
