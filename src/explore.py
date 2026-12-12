"""Day 1: explore the ELPV dataset before any modelling.

What this script does:
  1. Load labels.csv and check every image (exists, 300x300, 8-bit grayscale).
  2. Count cells per defect probability and cell type (mono/poly).
  3. Save a grid of example images for each defect level.
  4. Plot cell type and defect label against file number, to inspect the
     module-order pattern we will rely on for the block split.

Run (from the project root, inside WSL):
  ~/venvs/pv-fewshot/bin/python src/explore.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write figures to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]  # project root (one level above src/)
DATA_DIR = ROOT / "data/raw/elpv-dataset/src/elpv_dataset/data"
FIG_DIR = ROOT / "results/figures"
METRICS_DIR = ROOT / "results/metrics"

SEED = 0  # fixed so the example grid is the same every run


def load_labels() -> pd.DataFrame:
    """Read labels.csv into a table with one row per image."""
    # The file has no header and columns separated by runs of spaces,
    # e.g. "images/cell0001.png  1.0   mono". sep=r"\s+" means "one or more spaces".
    df = pd.read_csv(
        DATA_DIR / "labels.csv",
        sep=r"\s+",
        header=None,
        names=["path", "proba", "type"],
    )
    # Position in file order (0, 1, 2, ...). Cells seem to be stored module by module,
    # so this index is what the block split will use later.
    df["index"] = np.arange(len(df))
    # Round 0.3333... to 0.33 so the four levels print neatly.
    df["proba"] = df["proba"].round(2)
    # Binary target used in the project: defective if probability >= 0.5.
    df["defective"] = (df["proba"] >= 0.5).astype(int)
    return df


def check_images(df: pd.DataFrame) -> pd.DataFrame:
    """Open every image once: confirm it exists and record shape and brightness."""
    shapes, modes, means = [], [], []
    for rel_path in df["path"]:
        with Image.open(DATA_DIR / rel_path) as img:  # raises an error if a file is missing
            modes.append(img.mode)  # "L" = 8-bit grayscale
            arr = np.asarray(img)
        shapes.append(arr.shape)
        means.append(arr.mean())
    df = df.copy()
    df["mean_intensity"] = means

    bad_shape = sum(s != (300, 300) for s in shapes)
    print(f"Images checked: {len(df)}")
    print(f"  image modes found: {sorted(set(modes))}")
    print(f"  images not 300x300: {bad_shape}")
    return df


def print_counts(df: pd.DataFrame) -> None:
    """Tables of how many cells fall in each group."""
    print("\nCells per defect probability and type:")
    table = pd.crosstab(df["proba"], df["type"], margins=True, margins_name="total")
    print(table)
    table.to_csv(METRICS_DIR / "label_counts.csv")

    n_def = df["defective"].sum()
    print(f"\nBinary label (proba >= 0.5): {n_def} defective ({n_def / len(df):.1%}), "
          f"{len(df) - n_def} functional")

    print("\nMean pixel intensity by type and label (is brightness a shortcut?):")
    print(df.groupby(["type", "defective"])["mean_intensity"].describe()[["count", "mean", "std"]].round(1))


def print_type_runs(df: pd.DataFrame) -> None:
    """Lengths of unbroken mono/poly runs in file order."""
    # A new run starts wherever the type differs from the row before.
    run_id = (df["type"] != df["type"].shift()).cumsum()
    runs = df.groupby(run_id).agg(type=("type", "first"), start=("index", "first"), length=("index", "size"))
    print("\nUnbroken runs of the same cell type in file order:")
    print(runs.to_string(index=False))


def save_example_grid(df: pd.DataFrame, per_level: int = 6) -> None:
    """One row per defect level, `per_level` random cells in each."""
    levels = sorted(df["proba"].unique())
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(len(levels), per_level, figsize=(2 * per_level, 2.2 * len(levels)))
    for row, level in enumerate(levels):
        subset = df[df["proba"] == level]
        picks = subset.iloc[rng.choice(len(subset), size=per_level, replace=False)]
        for col, (_, r) in enumerate(picks.iterrows()):
            ax = axes[row, col]
            ax.imshow(Image.open(DATA_DIR / r["path"]), cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"#{r['index']} {r['type']}", fontsize=8)
            ax.axis("off")
        axes[row, 0].text(-40, 150, f"p={level}", rotation=90, va="center", ha="right", fontsize=11)
    fig.suptitle("ELPV examples by defect probability (rows) - random picks, seed 0")
    fig.tight_layout()
    out = FIG_DIR / "examples_by_defect_level.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"\nSaved {out.relative_to(ROOT)}")


def save_file_order_plot(df: pd.DataFrame) -> None:
    """Cell type and defect label along file order, plus a rolling defect rate."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True)

    # Top: a coloured strip, one vertical line per cell: mono vs poly.
    is_poly = (df["type"] == "poly").to_numpy()[None, :]
    ax1.imshow(is_poly, aspect="auto", cmap="coolwarm", interpolation="nearest")
    ax1.set_yticks([])
    ax1.set_title("Cell type along file order (blue = mono, red = poly)")

    # Bottom: share of defective cells in a sliding window of 60 cells (about one module).
    rolling = df["defective"].rolling(60, center=True, min_periods=1).mean()
    ax2.plot(df["index"], rolling, lw=1)
    ax2.set_ylabel("defective share\n(window of 60)")
    ax2.set_xlabel("file index")
    ax2.set_ylim(0, 1)

    fig.tight_layout()
    out = FIG_DIR / "file_order_type_and_defects.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_labels()
    df = check_images(df)
    print_counts(df)
    print_type_runs(df)
    save_example_grid(df)
    save_file_order_plot(df)


if __name__ == "__main__":
    main()
