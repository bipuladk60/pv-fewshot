"""Metrics used for every model in the project.

Main metrics (do not depend on a decision threshold):
  - roc_auc: chance that a random defective cell gets a higher score than a
    random functional cell. 0.5 = guessing, 1.0 = perfect.
  - pr_auc (average precision): summarises precision vs recall for the
    defective class. Guessing gives about the defect rate (~0.31 here).

Threshold metrics (need a cut-off on the score):
  - balanced_accuracy: mean of sensitivity and specificity, so the 69/31
    class imbalance cannot make a lazy "always functional" model look good.
  - f1: harmonic mean of precision and recall for the defective class.
  - sensitivity (recall of defective) and specificity (recall of functional).

The threshold is chosen on the validation set (never the test set): the
value that maximises balanced accuracy there.
"""

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)


def pick_threshold(y_val: np.ndarray, score_val: np.ndarray) -> float:
    """Threshold on validation scores that maximises balanced accuracy.

    Candidates are midpoints between consecutive distinct scores, so the
    chosen value never sits exactly on a validation sample.
    """
    s = np.unique(score_val)
    if len(s) == 1:
        return float(s[0])
    candidates = (s[:-1] + s[1:]) / 2
    best = max(candidates, key=lambda t: balanced_accuracy_score(y_val, score_val >= t))
    return float(best)


def compute_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """All metrics for one set of predictions. `score` = higher means more defective."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    return {
        "roc_auc": roc_auc_score(y_true, score),
        "pr_auc": average_precision_score(y_true, score),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "accuracy": (tp + tn) / len(y_true),
        "threshold": threshold,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
