"""Shared evaluation loop: the same 6 train/val/test splits for every model.

  block_0 ... block_4   module-level folds (main results; mean +/- std)
  random                cell-level split (only to measure leakage)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import N_FOLDS, load_split, split_from_folds

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results/metrics"


def iter_splits(include_random: bool = True):
    """Yield (name, table, train_idx, val_idx, test_idx) for each evaluation split.

    `table` is splits/block.csv (or random.csv) in file order; the index
    arrays are row positions, which also index the image array.
    """
    block = load_split("block")
    for k in range(N_FOLDS):
        split = split_from_folds(block["fold"], test_fold=k).to_numpy()
        yield (f"block_{k}", block, *_positions(split))
    if include_random:
        rand = load_split("random")
        yield ("random", rand, *_positions(rand["split"].to_numpy()))


def _positions(split: np.ndarray):
    return (np.flatnonzero(split == "train"), np.flatnonzero(split == "val"),
            np.flatnonzero(split == "test"))


def summarize_runs(rows: pd.DataFrame, group_cols, metrics=("roc_auc", "pr_auc",
                                                             "balanced_accuracy", "f1")) -> pd.DataFrame:
    """Mean and std over the 5 block folds, plus the random-split value, per group."""
    rows = rows.copy()
    rows["kind"] = np.where(rows["split"].str.startswith("block"), "block", "random")
    out = []
    for keys, g in rows.groupby(list(group_cols)):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rec = dict(zip(group_cols, keys))
        blk = g[g["kind"] == "block"]
        rnd = g[g["kind"] == "random"]
        for m in metrics:
            rec[f"{m}_mean"] = blk[m].mean()
            rec[f"{m}_std"] = blk[m].std(ddof=1)
            if len(rnd):
                rec[f"{m}_random"] = rnd[m].mean()
        rec["n_block_folds"] = len(blk)
        out.append(rec)
    return pd.DataFrame(out)
