"""Hand-crafted (non-neural) image features.

  brightness       1 number: mean pixel intensity. Measures the "dark means
                   defective" shortcut seen in exploration.
  intensity_stats  5 numbers: mean, std, 10th/50th/90th percentile.
  lbp              Local Binary Pattern histograms (texture). Each pixel is
                   compared with P neighbours on a circle of radius R; the
                   pattern of brighter/darker neighbours is a code, and we
                   count codes. "uniform" + rotation invariant codes
                   (Ojala et al. 2002) leave P + 2 bins per (P, R).
                   Three scales: (8,1), (16,2), (24,3) -> 10 + 18 + 26 = 54.
  hog              Histogram of Oriented Gradients (edges/cracks;
                   Dalal & Triggs 2005) on the image resized to 150x150:
                   15x15-pixel cells, 2x2-cell blocks, 9 orientations
                   -> 9 x 9 blocks x 4 cells x 9 bins = 2,916 numbers.
"""

import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage.transform import resize

from src.data import ROOT

FEATURE_DIR = ROOT / "data/processed/features"
LBP_SCALES = ((8, 1), (16, 2), (24, 3))


def brightness(img: np.ndarray) -> np.ndarray:
    return np.array([img.mean()], dtype=np.float32)


def intensity_stats(img: np.ndarray) -> np.ndarray:
    p10, p50, p90 = np.percentile(img, [10, 50, 90])
    return np.array([img.mean(), img.std(), p10, p50, p90], dtype=np.float32)


def lbp_histogram(img: np.ndarray, scales=LBP_SCALES) -> np.ndarray:
    """Concatenated, normalised uniform-LBP histograms at several (P, R) scales."""
    parts = []
    for p, r in scales:
        codes = local_binary_pattern(img, P=p, R=r, method="uniform")  # values 0..P+1
        hist = np.bincount(codes.astype(int).ravel(), minlength=p + 2).astype(np.float32)
        parts.append(hist / hist.sum())
    return np.concatenate(parts)


def hog_features(img: np.ndarray) -> np.ndarray:
    small = resize(img, (150, 150), anti_aliasing=True, preserve_range=True)
    return hog(small, orientations=9, pixels_per_cell=(15, 15), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


EXTRACTORS = {
    "brightness": brightness,
    "intensity_stats": intensity_stats,
    "lbp": lbp_histogram,
    "hog": hog_features,
}


def compute_features(images: np.ndarray, name: str, use_cache: bool = True) -> np.ndarray:
    """Feature matrix (n_images, n_features) for one extractor, cached on disk."""
    cache = FEATURE_DIR / f"{name}.npy"
    if use_cache and cache.exists():
        feats = np.load(cache)
        if len(feats) == len(images):
            return feats
    feats = np.stack([EXTRACTORS[name](img) for img in images])
    if use_cache:
        FEATURE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache, feats)
    return feats
