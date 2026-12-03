"""Metrics used in every experiment."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)


def binary_metrics(y_true, y_score, threshold=0.5):
    """Accuracy, precision, recall, F1 and AUC for forged (1) versus real (0)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:                      # only one class present in y_true
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "accuracy": accuracy_score(y_true, y_pred),
            "precision": prec, "recall": rec, "f1": f1, "auc": auc,
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def best_threshold(y_true, y_score):
    """Threshold that gives the best F1. Use it on validation data only, never on test data."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    candidates = np.unique(np.round(np.quantile(y_score, np.linspace(0, 1, 101)), 4))
    # A threshold at or below the lowest score just calls everything forged,
    # which is never a useful answer. This matters for scores that are mostly 0.
    candidates = candidates[candidates > y_score.min()]
    if len(candidates) == 0:
        return 0.5, 0.0
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        f1 = precision_recall_fscore_support(
            y_true, (y_score >= t).astype(int), average="binary", zero_division=0)[2]
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def mask_iou_dice(pred, truth):
    """Overlap between a predicted and a true mask (any non-zero pixel counts as tampered)."""
    p = np.asarray(pred) > 0
    t = np.asarray(truth) > 0
    inter = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    iou = inter / union if union else 1.0
    denom = p.sum() + t.sum()
    dice = 2 * inter / denom if denom else 1.0
    return float(iou), float(dice)
