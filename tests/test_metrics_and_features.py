"""Tests for metrics, threshold choice, hand-crafted features and split iteration."""

import numpy as np
import pytest

from src.data import DATA_DIR
from src.features_classic import brightness, hog_features, intensity_stats, lbp_histogram
from src.metrics import compute_metrics, pick_threshold

needs_data = pytest.mark.skipif(not (DATA_DIR / "labels.csv").exists(),
                                reason="ELPV dataset not downloaded")


# ---------- metrics ----------

def test_perfect_scores_give_perfect_metrics():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), threshold=0.5)
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0
    assert m["balanced_accuracy"] == 1.0 and m["f1"] == 1.0
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (2, 2, 0, 0)


def test_always_functional_gets_balanced_accuracy_half():
    # 3 functional, 1 defective; predicting "functional" for all is 75% accurate
    # but balanced accuracy exposes it as useless.
    y = np.array([0, 0, 0, 1])
    m = compute_metrics(y, np.zeros(4), threshold=0.5)
    assert m["accuracy"] == 0.75
    assert m["balanced_accuracy"] == 0.5
    assert m["sensitivity"] == 0.0 and m["specificity"] == 1.0


def test_inverted_scores_give_auc_zero():
    y = np.array([0, 0, 1, 1])
    assert compute_metrics(y, np.array([0.9, 0.8, 0.2, 0.1]), 0.5)["roc_auc"] == 0.0


def test_threshold_separates_validation_classes():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    t = pick_threshold(y, s)
    assert 0.3 < t < 0.7
    assert compute_metrics(y, s, t)["balanced_accuracy"] == 1.0


def test_threshold_with_constant_scores_does_not_crash():
    assert pick_threshold(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5


# ---------- hand-crafted features ----------

@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(300, 300), dtype=np.uint8)


def test_brightness_is_mean(img):
    assert brightness(img)[0] == pytest.approx(img.mean())


def test_intensity_stats_shape_and_order(img):
    s = intensity_stats(img)
    assert s.shape == (5,)
    assert s[2] <= s[3] <= s[4]  # p10 <= median <= p90


def test_lbp_histograms_are_normalised(img):
    h = lbp_histogram(img)
    assert h.shape == (10 + 18 + 26,)
    assert h[:10].sum() == pytest.approx(1.0)
    assert h[10:28].sum() == pytest.approx(1.0)
    assert h[28:].sum() == pytest.approx(1.0)


def test_lbp_of_flat_image_is_one_code():
    flat = np.full((50, 50), 128, dtype=np.uint8)
    h = lbp_histogram(flat, scales=((8, 1),))
    # Every interior pixel sees 8 equal neighbours -> code P = 8 ("all >= centre").
    # The 1-pixel border has neighbours outside the image, so only the
    # 48 x 48 interior counts: 2304 / 2500.
    assert h[8] == pytest.approx(48 * 48 / (50 * 50))


def test_hog_length(img):
    assert hog_features(img).shape == (2916,)


def test_hog_sees_an_edge():
    blank = np.zeros((300, 300), dtype=np.uint8)
    edge = blank.copy()
    edge[:, 150:] = 255
    assert np.abs(hog_features(blank)).sum() == 0
    assert np.abs(hog_features(edge)).sum() > 0


# ---------- split iteration ----------

@needs_data
def test_iter_splits_gives_disjoint_complete_partitions():
    from src.evaluation import iter_splits
    names = []
    for name, tab, tr, va, te in iter_splits():
        names.append(name)
        all_idx = np.concatenate([tr, va, te])
        assert len(all_idx) == len(tab) == len(set(all_idx))
    assert names == ["block_0", "block_1", "block_2", "block_3", "block_4", "random"]
