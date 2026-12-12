import numpy as np

from src.name_prior import cos_scores, map_proto, normalize, text_prior


def test_text_prior_keeps_text_direction_and_moves_to_image_mean():
    rng = np.random.default_rng(0)
    tc = {0: normalize(rng.normal(size=8)), 1: normalize(rng.normal(size=8))}
    img_mean = rng.normal(size=8)
    p = text_prior(tc, img_mean)
    assert np.allclose((p[0] + p[1]) / 2, img_mean)          # centred on the images
    assert np.allclose(p[1] - p[0], tc[1] - tc[0])            # same class direction as text


def test_map_proto_limits():
    m, prior = np.ones(4), np.zeros(4)
    assert np.allclose(map_proto(m, 1000, prior), m, atol=0.01)  # many shots -> data wins
    assert np.allclose(map_proto(m, 1, prior, kappa=5), m / 6)


def test_cos_scores_sign():
    q = normalize(np.array([[1.0, 0.1], [0.1, 1.0]]))
    s = cos_scores(np.array([1.0, 0.0]), np.array([0.0, 1.0]), q)
    assert s[0] > 0 > s[1]
