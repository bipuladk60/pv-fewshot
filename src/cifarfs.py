"""CIFAR-FS: the standard few-shot benchmark we use to check our PT+MAP code.

CIFAR-FS (Bertinetto et al., ICLR 2019) splits the 100 CIFAR-100 classes
into 64 base (train), 16 validation and 20 novel (test) classes, 600 images
of 32x32 pixels each. Few-shot methods are trained on the 64 base classes
and tested on 5-way episodes drawn only from the 20 unseen classes.

Source: the archive learn2learn reads, Zenodo record 7978538
(https://zenodo.org/record/7978538/files/cifar100.zip). The class lists
in data/splits_cifarfs/*.txt are copied from its splits/bertinetto folder;
counts 64/16/20 were checked. Images go to data/raw/cifarfs_zenodo/ (not
committed); a uint8 cache is written to data/processed/cifarfs.npz.
"""

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / "data" / "splits_cifarfs"
IMAGE_DIR = ROOT / "data" / "raw" / "cifarfs_zenodo" / "cifar100" / "data"
CACHE = ROOT / "data" / "processed" / "cifarfs.npz"
SPLITS = ("train", "val", "test")


def class_lists() -> dict[str, list[str]]:
    out = {}
    for s in SPLITS:
        names = [n.strip() for n in (SPLIT_DIR / f"{s}.txt").read_text().splitlines() if n.strip()]
        out[s] = names
    assert [len(out[s]) for s in SPLITS] == [64, 16, 20], "CIFAR-FS split must be 64/16/20"
    assert len(set(sum(out.values(), []))) == 100, "splits must not overlap"
    return out


def load_split(split: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Images (N, 32, 32, 3) uint8, labels 0..C-1 within this split, and class names."""
    if not CACHE.exists():
        build_cache()
    z = np.load(CACHE)
    return z[f"x_{split}"], z[f"y_{split}"], class_lists()[split]


def build_cache() -> None:
    arrays = {}
    for s, names in class_lists().items():
        xs, ys = [], []
        for c, name in enumerate(names):
            files = sorted((IMAGE_DIR / name).glob("*.png"))
            assert len(files) == 600, f"{name}: expected 600 images, found {len(files)}"
            xs += [np.asarray(Image.open(f).convert("RGB")) for f in files]
            ys += [c] * len(files)
        arrays[f"x_{s}"] = np.stack(xs).astype(np.uint8)
        arrays[f"y_{s}"] = np.array(ys, dtype=np.int64)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **arrays)
