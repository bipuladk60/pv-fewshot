"""Full-data linear probe: logistic regression on frozen embeddings.

Same procedure as the non-neural baselines (C chosen on validation ROC AUC,
threshold chosen on validation), but the input is a pretrained network's
embedding instead of hand-crafted features. Comparing it with
  - the baselines        -> how much pretrained features help;
  - full fine-tuning     -> how much adapting the whole network helps;
  - few-shot (K labels)  -> how many labels we can do without.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.run_linear_probe
"""

import argparse

import numpy as np
import pandas as pd

from src.backbones import BACKBONES, MODERN_BACKBONES
from src.evaluation import METRICS_DIR, iter_splits, summarize_runs
from src.extract_features import load_embeddings
from src.features_classic import FEATURE_DIR
from src.run_baselines import fit_and_evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="run only these feature sets and merge into the saved runs")
    args = ap.parse_args()
    rows = []
    extra = ("resnet18_pinorm", "resnet50_pinorm") + MODERN_BACKBONES
    names = list(BACKBONES) + [n for n in extra if (FEATURE_DIR / f"{n}.npy").exists()]
    # Self-supervised encoders are per block fold (each excluded its test fold's images),
    # so they have block-split results only.
    if all((FEATURE_DIR / f"ssl_fold{f}.npy").exists() for f in range(5)):
        names.append("ssl_resnet18")
    for name in names:
        if args.only and name not in args.only:
            continue
        for split_name, tab, tr, va, te in iter_splits(include_random=name != "ssl_resnet18"):
            if name == "ssl_resnet18":
                x = np.load(FEATURE_DIR / f"ssl_fold{split_name[-1]}.npy")
            else:
                x = load_embeddings(name)
            res = fit_and_evaluate(x, tab["defective"].to_numpy(), tr, va, te, "logreg")
            rows.append({"split": split_name, "features": name, "model": "linear_probe", **res})
            print(f"{split_name:8s} {name:16s} AUC {res['roc_auc']:.3f}  bal.acc {res['balanced_accuracy']:.3f}")
    runs = pd.DataFrame(rows)
    out = METRICS_DIR / "linear_probe_runs.csv"
    if args.only and out.exists():
        old = pd.read_csv(out)
        runs = pd.concat([old[~old["features"].isin(args.only)], runs], ignore_index=True)
    runs.to_csv(METRICS_DIR / "linear_probe_runs.csv", index=False)
    summary = summarize_runs(runs, ["features", "model"])
    summary.to_csv(METRICS_DIR / "linear_probe_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
