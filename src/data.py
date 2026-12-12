"""Loading ELPV labels and building train/val/test splits.

Why splits need care here
-------------------------
ELPV gives no module ID per cell, but the files are stored module by module
(cell type changes only in runs that are multiples of a module size). Cells
from the same module look alike (same wafer type, same lighting, same
camera set-up), so if one module's cells land in both train and test, the
test score is inflated: the model partly recognises the *module*, not the
defect. This is called data leakage.

Our fix: cut the file order into blocks of about one module (60 cells),
never crossing a mono/poly boundary. This gives 44 blocks, the same number
of modules the dataset authors report. Whole blocks are then dealt into 5
folds with scikit-learn's StratifiedGroupKFold: "group" = block (a block is
never split), "stratified" = each fold gets a similar mix of
defective/functional x mono/poly cells. For fold k, fold k is the test set,
fold k+1 the validation set and the other three folds the training set
(60/20/20). Rotating k = 0..4 gives 5-fold cross-validation.

For comparison we also build an ordinary random split (cells shuffled
individually, stratified by label and type). The gap between the two
scores shows how much leakage would have inflated the result.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/raw/elpv-dataset/src/elpv_dataset/data"
SPLIT_DIR = ROOT / "splits"

BLOCK_SIZE = 60  # cells per block: the most common module size seen in the file order
SPLITS = ("train", "val", "test")


def load_labels(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Read labels.csv into one row per image.

    Columns: path, proba (0, 0.33, 0.67, 1), type (mono/poly),
    index (position in file order), defective (1 if proba >= 0.5).
    """
    # No header; columns are separated by runs of spaces.
    df = pd.read_csv(Path(data_dir) / "labels.csv", sep=r"\s+", header=None,
                     names=["path", "proba", "type"])
    df["index"] = np.arange(len(df))
    df["proba"] = df["proba"].round(2)
    df["defective"] = (df["proba"] >= 0.5).astype(int)
    return df


def make_blocks(types: pd.Series, block_size: int = BLOCK_SIZE) -> np.ndarray:
    """Give every cell a block number, in file order.

    Rules:
      - a block never contains both mono and poly cells;
      - each run of the same type is cut into chunks of `block_size`;
      - a leftover chunk smaller than half a block is merged into the
        previous block of the same run (so no tiny blocks).
    """
    types = list(types)
    block_ids = np.empty(len(types), dtype=int)
    next_id = 0
    start = 0
    while start < len(types):
        # Find the end of this run of identical types.
        end = start
        while end < len(types) and types[end] == types[start]:
            end += 1
        run_length = end - start

        n_full = max(run_length // block_size, 1)
        remainder = run_length - n_full * block_size
        if remainder >= block_size / 2:  # big enough to be its own block
            n_blocks = n_full + 1
        else:  # small leftover: absorbed by the last block
            n_blocks = n_full

        for offset in range(run_length):
            local = min(offset // block_size, n_blocks - 1)
            block_ids[start + offset] = next_id + local
        next_id += n_blocks
        start = end
    return block_ids


N_FOLDS = 5


def assign_block_folds(df: pd.DataFrame, seed: int = 0, n_folds: int = N_FOLDS) -> pd.Series:
    """Put every block into one of `n_folds` folds (0..n_folds-1).

    StratifiedGroupKFold keeps each block (group) whole and tries to give
    every fold the same share of each stratum. Our stratum is
    defective x type, e.g. "1_mono".
    """
    stratum = df["defective"].astype(str) + "_" + df["type"]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=df.index)
    for k, (_, test_idx) in enumerate(sgkf.split(df, stratum, groups=df["block"])):
        fold.iloc[test_idx] = k
    return fold


def fold_imbalance(df: pd.DataFrame, fold: pd.Series) -> float:
    """How unbalanced a fold assignment is (0 = perfect).

    The largest difference, over all folds, between a fold and the whole
    dataset in (a) defect rate, (b) mono share, and (c) fold size relative
    to the ideal 1/n_folds. Taking the maximum means the worst fold decides.
    """
    d = df.assign(fold=fold.to_numpy())
    n_folds = d["fold"].nunique()
    per_fold = d.groupby("fold").agg(defect=("defective", "mean"),
                                     mono=("type", lambda t: (t == "mono").mean()),
                                     size=("path", "size"))
    defect_gap = (per_fold["defect"] - d["defective"].mean()).abs().max()
    mono_gap = (per_fold["mono"] - (d["type"] == "mono").mean()).abs().max()
    size_gap = (per_fold["size"] / len(d) - 1 / n_folds).abs().max()
    return float(max(defect_gap, mono_gap, size_gap))


def choose_fold_seed(df: pd.DataFrame, n_candidates: int = 1000) -> int:
    """Seed (0..n_candidates-1) whose StratifiedGroupKFold folds are most balanced.

    With only 44 blocks one random fold assignment can be quite uneven, so we
    try many and keep the best. This uses labels and cell types only (never
    model results), so it cannot leak test performance into the design.
    """
    scores = [fold_imbalance(df, assign_block_folds(df, seed=s)) for s in range(n_candidates)]
    return int(np.argmin(scores))


def split_from_folds(fold: pd.Series, test_fold: int = 0, n_folds: int = N_FOLDS) -> pd.Series:
    """Fold `test_fold` -> test, the next fold -> val, the rest -> train."""
    val_fold = (test_fold + 1) % n_folds
    split = pd.Series("train", index=fold.index)
    split[fold == test_fold] = "test"
    split[fold == val_fold] = "val"
    return split


def assign_block_split(df: pd.DataFrame, seed: int = 0, test_fold: int = 0) -> pd.Series:
    """Block-level train/val/test split (about 60/20/20) for one fold."""
    return split_from_folds(assign_block_folds(df, seed=seed), test_fold=test_fold)


def assign_random_split(df: pd.DataFrame, seed: int = 0) -> pd.Series:
    """Ordinary cell-level split (60/20/20), stratified by label and type.

    Used only to measure leakage: it ignores which module a cell came from.
    """
    rng = np.random.default_rng(seed)
    split = pd.Series(index=df.index, dtype=object)
    for _, group in df.groupby(["defective", "type"]):
        idx = rng.permutation(group.index.to_numpy())
        n_test = round(0.2 * len(idx))
        n_val = round(0.2 * len(idx))
        split[idx[:n_test]] = "test"
        split[idx[n_test:n_test + n_val]] = "val"
        split[idx[n_test + n_val:]] = "train"
    return split


def summarize(df: pd.DataFrame, split_col: str = "split") -> pd.DataFrame:
    """Cells, defect rate and mono share per split."""
    return (df.groupby(split_col)
              .agg(cells=("path", "size"),
                   defect_rate=("defective", "mean"),
                   mono_share=("type", lambda t: (t == "mono").mean()))
              .reindex(list(SPLITS))
              .round(3))


def load_split(name: str = "block") -> pd.DataFrame:
    """Read a saved split file (splits/block.csv or splits/random.csv)."""
    return pd.read_csv(SPLIT_DIR / f"{name}.csv")
