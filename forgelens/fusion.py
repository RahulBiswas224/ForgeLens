"""Combining the module scores into one decision.

The three classical scores are averaged into a single "classical" score. The
final fused score is a weighted mix of that and the CNN probability:

    fused = w * classical + (1 - w) * cnn

The weight and a threshold for each method are chosen on the validation set
by scripts/tune_fusion.py and saved to models/fusion.json.
"""
import json
from pathlib import Path

import numpy as np

from forgelens import config
from forgelens.metrics import best_threshold

CLASSICAL_KEYS = ("ela", "noise", "copy_move")


def classical_score(scores, use=CLASSICAL_KEYS):
    """Average of the classical module scores that are present."""
    values = [scores[k] for k in use if k in scores and scores[k] is not None]
    return float(np.mean(values)) if values else 0.0


def fuse(classical, cnn, mode="fusion", w=config.DEFAULT_CLASSICAL_WEIGHT):
    """mode is 'classical', 'cnn' or 'fusion'."""
    if mode == "classical" or cnn is None:
        return float(classical)
    if mode == "cnn":
        return float(cnn)
    return float(w * classical + (1.0 - w) * cnn)


def load_fusion(path=config.FUSION_PATH):
    """Read the tuned settings, or return the defaults if the file does not exist yet."""
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    return {"w_classical": config.DEFAULT_CLASSICAL_WEIGHT, "thresholds": {}}


def threshold_for(settings, key):
    return float(settings.get("thresholds", {}).get(key, config.DEFAULT_THRESHOLD))


def tune(y_true, classical, cnn, grid=None):
    """Pick the weight (and per-method thresholds) that give the best validation F1.

    y_true, classical, cnn are equal-length sequences. Returns a dict that can
    be saved straight to fusion.json.
    """
    y_true = np.asarray(y_true)
    classical = np.asarray(classical, dtype=float)
    cnn = np.asarray(cnn, dtype=float)
    grid = np.linspace(0, 1, 21) if grid is None else grid

    best = (-1.0, config.DEFAULT_CLASSICAL_WEIGHT, config.DEFAULT_THRESHOLD)
    for w in grid:
        fused = w * classical + (1 - w) * cnn
        t, f1 = best_threshold(y_true, fused)
        if f1 > best[0]:
            best = (f1, float(w), t)

    f1_fused, w_best, t_fused = best
    thresholds = {"fusion": t_fused}
    t_c, _ = best_threshold(y_true, classical)
    t_n, _ = best_threshold(y_true, cnn)
    thresholds["classical"] = t_c
    thresholds["cnn"] = t_n
    return {"w_classical": w_best, "thresholds": thresholds, "val_f1_fusion": f1_fused}


def save_fusion(settings, path=config.FUSION_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2))
