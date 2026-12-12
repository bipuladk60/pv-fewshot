"""Non-neural baselines on the full training data.

For every feature set and classifier, on each of the 6 splits
(5 block folds + random):
  1. fit on train for each value in the C grid, keep the C with the best
     validation ROC AUC;
  2. pick the decision threshold on validation (max balanced accuracy);
  3. report test metrics.

Classifiers (both weight classes by 1/frequency so the 31% defective class
counts as much as the 69% functional class):
  - logistic regression (linear) on standardised features
  - SVM with an RBF kernel (non-linear) on standardised features

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.run_baselines
"""

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import load_split
from src.evaluation import METRICS_DIR, iter_splits, summarize_runs
from src.features_classic import compute_features
from src.images import load_images
from src.metrics import compute_metrics, pick_threshold

FEATURE_SETS = {
    "brightness": ["brightness"],
    "intensity_stats": ["intensity_stats"],
    "lbp": ["lbp"],
    "hog": ["hog"],
    "lbp+hog": ["lbp", "hog"],
}
C_GRID = {"logreg": [0.001, 0.01, 0.1, 1, 10, 100], "svm_rbf": [0.1, 1, 10, 100]}


def make_model(kind: str, c: float):
    if kind == "logreg":
        # scikit-learn 1.10 renamed C to alpha = 1/C (same model, same results)
        clf = LogisticRegression(alpha=1 / c, class_weight="balanced", max_iter=5000)
    else:
        clf = SVC(C=c, kernel="rbf", gamma="scale", class_weight="balanced")
    return make_pipeline(StandardScaler(), clf)


def score(model, x: np.ndarray) -> np.ndarray:
    """Continuous score, higher = more defective."""
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict_proba(x)[:, 1]


def fit_and_evaluate(x, y, tr, va, te, kind: str) -> dict:
    best = None
    for c in C_GRID[kind]:
        model = make_model(kind, c).fit(x[tr], y[tr])
        auc = roc_auc_score(y[va], score(model, x[va]))
        if best is None or auc > best[0]:
            best = (auc, c, model)
    val_auc, c, model = best
    thr = pick_threshold(y[va], score(model, x[va]))
    out = compute_metrics(y[te], score(model, x[te]), thr)
    out.update({"C": c, "val_roc_auc": val_auc})
    return out


def main() -> None:
    table = load_split("block")
    t0 = time.time()
    images = load_images(table["path"])
    print(f"Loaded {len(images)} images in {time.time() - t0:.1f}s")

    feats = {}
    for name in {n for parts in FEATURE_SETS.values() for n in parts}:
        t0 = time.time()
        feats[name] = compute_features(images, name)
        print(f"  feature {name:16s} shape {feats[name].shape}  ({time.time() - t0:.1f}s)")

    rows = []
    for split_name, tab, tr, va, te in iter_splits():
        y = tab["defective"].to_numpy()
        for fs_name, parts in FEATURE_SETS.items():
            x = np.hstack([feats[p] for p in parts])
            kinds = ["logreg"] if x.shape[1] <= 5 else ["logreg", "svm_rbf"]
            for kind in kinds:
                res = fit_and_evaluate(x, y, tr, va, te, kind)
                rows.append({"split": split_name, "features": fs_name, "model": kind, **res})
                print(f"{split_name:8s} {fs_name:16s} {kind:8s} "
                      f"AUC {res['roc_auc']:.3f}  bal.acc {res['balanced_accuracy']:.3f}")

    runs = pd.DataFrame(rows)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(METRICS_DIR / "baselines_runs.csv", index=False)
    summary = summarize_runs(runs, ["features", "model"])
    summary.to_csv(METRICS_DIR / "baselines_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nSummary (block = mean/std over 5 module-level folds; random = leaky split):")
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
