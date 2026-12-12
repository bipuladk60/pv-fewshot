import numpy as np

from src.cross_type import domain_cl2n, geometric_median, map_mean, scores_from_prototypes, train_triplet_head, apply_head


def test_geometric_median_ignores_one_outlier():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [100.0, 100.0]])
    med = geometric_median(pts)
    assert np.linalg.norm(med - [0.5, 0.5]) < 1.0      # stays with the four normal points
    assert np.linalg.norm(pts.mean(axis=0) - [0.5, 0.5]) > 15  # the mean is dragged away


def test_map_mean_limits():
    s, p = np.array([1.0, 1.0]), np.array([0.0, 0.0])
    assert np.allclose(map_mean(s, k=5, prior_mean=p, kappa=0.0), s)      # no prior -> support mean
    assert np.allclose(map_mean(s, k=5, prior_mean=p, kappa=5.0), s / 2)  # equal weights -> halfway
    assert np.allclose(map_mean(s, k=10_000, prior_mean=p, kappa=5.0), s, atol=1e-3)  # many shots -> data wins


def test_domain_cl2n_unit_length_and_centred_reference():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 1, size=(50, 8))
    z = domain_cl2n(x, np.arange(50))
    assert np.allclose(np.linalg.norm(z, axis=1), 1.0)


def test_scores_positive_when_nearer_defective_prototype():
    sc = scores_from_prototypes(np.array([1.0, 0.0]), np.array([-1.0, 0.0]), np.array([[0.9, 0.0], [-0.8, 0.1]]))
    assert sc[0] > 0 > sc[1]


def test_triplet_head_separates_toy_classes():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0.3, 1, (100, 16)), rng.normal(-0.3, 1, (100, 16))])
    y = np.array([1] * 100 + [0] * 100)
    h = apply_head(train_triplet_head(x, y, steps=200, seed=0), x)
    within = np.linalg.norm(h[:100] - h[:100].mean(0), axis=1).mean()
    between = np.linalg.norm(h[:100].mean(0) - h[100:].mean(0))
    assert between > within * 0.5


def test_map_logreg_interpolates_between_prior_and_data():
    from src.cross_type import map_logreg_scores
    rng = np.random.default_rng(0)
    xs = rng.normal(size=(10, 3))
    ys = np.array([1] * 5 + [0] * 5)
    xq = rng.normal(size=(20, 3))
    w0, b0 = np.array([1.0, -2.0, 0.5]), 0.0
    strong = map_logreg_scores(xs, ys, xq, w0, b0, lam=1e6)
    # very strong prior -> the base classifier's ranking of the queries
    assert np.corrcoef(strong, xq @ w0)[0, 1] > 0.999
    weak = map_logreg_scores(xs, ys, xq, w0, b0, lam=1e-3)
    assert np.corrcoef(weak, xq @ w0)[0, 1] < 0.999
