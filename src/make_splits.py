"""Build and save the two splits used in the project.

  splits/block.csv   whole ~module blocks per split (main evaluation)
  splits/random.csv  cells shuffled individually (only to measure leakage)

block.csv also stores a `fold` column (0-4) for 5-fold cross-validation.
Both are 60/20/20 train/val/test and use a fixed seed, so re-running gives
identical files.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.make_splits
"""

from src.data import (SPLIT_DIR, assign_block_folds, assign_random_split, choose_fold_seed,
                      fold_imbalance, load_labels, make_blocks, split_from_folds, summarize)

SEED = 0  # random split
N_CANDIDATES = 1000  # fold assignments tried for the block split


def main() -> None:
    df = load_labels()
    df["block"] = make_blocks(df["type"])

    fold_seed = choose_fold_seed(df, n_candidates=N_CANDIDATES)
    block_df = df.copy()
    block_df["fold"] = assign_block_folds(block_df, seed=fold_seed)
    print(f"Most balanced of {N_CANDIDATES} fold assignments: seed {fold_seed}, "
          f"worst-fold gap {fold_imbalance(df, block_df['fold']):.3f}")
    block_df["split"] = split_from_folds(block_df["fold"], test_fold=0)
    random_df = df.copy()
    random_df["split"] = assign_random_split(random_df, seed=SEED)

    SPLIT_DIR.mkdir(exist_ok=True)
    cols = ["path", "proba", "type", "index", "defective", "block"]
    block_df[cols + ["fold", "split"]].to_csv(SPLIT_DIR / "block.csv", index=False)
    random_df[cols + ["split"]].to_csv(SPLIT_DIR / "random.csv", index=False)

    sizes = df.groupby("block").size()
    print(f"Blocks: {df['block'].nunique()} (sizes: min {sizes.min()}, max {sizes.max()}, "
          f"most common {sizes.mode().iloc[0]})")
    print(f"Overall: {len(df)} cells, defect rate {df['defective'].mean():.3f}, "
          f"mono share {(df['type'] == 'mono').mean():.3f}\n")
    print("Block folds (cells, defect rate, mono share per fold):")
    print(block_df.groupby("fold").agg(cells=("path", "size"), blocks=("block", "nunique"),
                                       defect_rate=("defective", "mean"),
                                       mono_share=("type", lambda s: (s == "mono").mean())).round(3), "\n")
    print("Block split for test fold 0 (main):")
    print(summarize(block_df), "\n")
    print("Random split (leakage comparison only):")
    print(summarize(random_df))
    print(f"\nSaved {SPLIT_DIR.name}/block.csv and {SPLIT_DIR.name}/random.csv")


if __name__ == "__main__":
    main()
