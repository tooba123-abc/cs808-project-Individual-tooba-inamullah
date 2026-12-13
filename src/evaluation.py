"""Small, shared metric helpers (used by train.py, tests and the dashboard).

Keeping them in one place means the dashboard recomputes metrics with exactly
the same code that produced the experiment log - nothing is hardcoded.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config


def confusion_counts(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
    }


def metrics_at_threshold(y_true, scores, threshold: float) -> dict:
    """Classification metrics when 'score >= threshold' means 'alert'."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    c = confusion_counts(y_true, scores >= threshold)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    out = {
        "n": n,
        "positives": int(y_true.sum()),
        "prevalence": float(y_true.mean()) if n else 0.0,
        "threshold": float(threshold),
        "accuracy": (tp + tn) / n if n else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cost": config.COST_FN * fn + config.COST_FP * fp,
        **c,
    }
    # ranking metrics need both classes to be present
    if 0 < y_true.sum() < n:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
        out["pr_auc"] = float(average_precision_score(y_true, scores))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in out.items()}


def best_cost_threshold(y_true, scores, grid=None) -> float:
    """Threshold with the lowest decision cost (ties -> the smaller threshold)."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    costs = [metrics_at_threshold(y_true, scores, t)["cost"] for t in grid]
    return float(grid[int(np.argmin(costs))])
