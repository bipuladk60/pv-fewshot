"""Load all ELPV images once and cache them as one numpy array.

2,624 images x 300 x 300 bytes = about 236 MB. Reading 2,624 PNG files from
the Windows drive through WSL takes a while, so the first call saves
data/processed/images.npy and later calls load that file in about a second.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from src.data import DATA_DIR, ROOT

CACHE = ROOT / "data/processed/images.npy"


def load_images(paths, data_dir: Path = DATA_DIR, cache: Path | None = CACHE) -> np.ndarray:
    """Return uint8 array of shape (n, 300, 300), in the order of `paths`.

    The cache is only used when `paths` is the full list in file order
    (that is what is stored); any other request reads the PNGs directly.
    """
    paths = list(paths)
    if cache is not None and cache.exists():
        arr = np.load(cache, mmap_mode="r")
        names = np.load(cache.with_suffix(".paths.npy"), allow_pickle=False)
        if len(names) == len(paths) and (names == np.array(paths)).all():
            return np.asarray(arr)
    arr = np.stack([np.asarray(Image.open(Path(data_dir) / p).convert("L")) for p in paths])
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, arr)
        np.save(cache.with_suffix(".paths.npy"), np.array(paths))
    return arr
