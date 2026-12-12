"""Significance of the main cross-type comparisons (hierarchical bootstrap, src/stats.py).

Support sets are drawn with the same seeds for both feature spaces, so a
method on base-trained features and a method on ImageNet features are paired
episode by episode.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.cross_type_stats
"""

import pandas as pd

from src.evaluation import METRICS_DIR
from src.stats import compare

PAIRS = [
    ("basetrained:calib_logreg", "basetrained:proto"),          # does the MAP prior help?
    ("basetrained:map_proto", "basetrained:proto"),
    ("basetrained:proto_median", "basetrained:proto"),          # do median prototypes help?
    ("basetrained:triplet_proto", "basetrained:proto"),         # does the triplet space help?
    ("basetrained:proto", "imagenet:proto"),                    # does base training help?
    ("basetrained:calib_logreg", "imagenet:brightness"),        # best method vs the 1-number rule
    ("imagenet:logreg", "imagenet:brightness"),
    ("ssl:proto", "imagenet:proto"),                            # does self-supervised pretraining help?
    # Foundation features: transfer the base-type classifier vs learning from K novel labels
    ("dinov2_vitb14:base_only", "dinov2_vitb14:proto"),
    ("dinov2_vitb14:base_only", "imagenet:brightness"),
    ("dinov2_vitb14:map_logreg_lam0.1", "dinov2_vitb14:base_only"),  # do K novel labels add anything?
    ("clip_vitb16:base_only", "clip_vitb16:proto"),
    ("clip_vitb16:map_logreg_lam0.1", "clip_vitb16:base_only"),
    ("dinov2_vitb14:base_only", "clip_vitb16:base_only"),
    ("dinov2_vitb14:triplet_proto", "dinov2_vitb14:proto"),     # triplet head on strong features
    ("clip_vitb16:triplet_proto", "clip_vitb16:proto"),
    ("dinov2_vitb14:triplet_proto", "dinov2_vitb14:base_only"),
]


def expand_zero_shot(runs: pd.DataFrame) -> pd.DataFrame:
    """K = 0 methods have one result per fold. Copy it to every (k, episode) so it can be
    paired with few-shot methods (the difference then only varies with the few-shot method)."""
    zero = runs[runs["k"] == 0]
    shots = runs[runs["k"] > 0][["direction", "split", "k", "episode"]].drop_duplicates()
    rep = zero.drop(columns=["k", "episode"]).merge(shots, on=["direction", "split"])
    return pd.concat([runs[runs["k"] > 0], rep], ignore_index=True)


def main() -> None:
    runs = pd.read_csv(METRICS_DIR / "cross_type_runs.csv.gz")
    runs["method"] = runs["features"] + ":" + runs["method"]
    runs = expand_zero_shot(runs)
    out = compare(runs, PAIRS, by=("direction", "k"), n_boot=5000)
    out.to_csv(METRICS_DIR / "cross_type_significance.csv", index=False)
    cols = ["direction", "k", "method_a", "method_b", "mean_diff", "ci_low", "ci_high", "folds_a_better", "significant"]
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(out[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
