"""Significance of selected few-shot comparisons (hierarchical bootstrap, src/stats.py).

All feature sets in src/fewshot.py use the same support sets per (fold, K, episode),
so methods on different features are paired episode by episode.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.fewshot_stats
"""

import pandas as pd

from src.evaluation import METRICS_DIR
from src.stats import compare

PAIRS = [
    ("resnet18_pinorm:logreg", "resnet18:logreg"),      # does removing brightness help few-shot?
    ("resnet50_pinorm:logreg", "resnet50:logreg"),
    ("resnet18_pinorm:logreg", "brightness:logreg_std"),
    ("resnet18_pinorm+brightness:logreg_std", "resnet18_pinorm:logreg"),
    ("dinov2_vitb14:logreg", "brightness:logreg_std"),
]


def main() -> None:
    runs = pd.read_csv(METRICS_DIR / "fewshot_runs.csv.gz")
    runs["method"] = runs["features"] + ":" + runs["method"]
    out = compare(runs, PAIRS, by=("k",), n_boot=5000)
    out.to_csv(METRICS_DIR / "fewshot_significance.csv", index=False)
    cols = ["k", "method_a", "method_b", "mean_diff", "ci_low", "ci_high", "folds_a_better", "significant"]
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(out[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
