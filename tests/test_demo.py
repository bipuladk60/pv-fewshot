import numpy as np

from demo.build_demo import quantize


def test_quantize_roundtrip_error_small():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 16)) * rng.uniform(0.1, 10, size=16)
    q, scale = quantize(x)
    assert q.dtype == np.int8
    err = np.abs(q * scale - x)
    assert (err <= scale / 2 + 1e-6).all()   # at most half a quantisation step per value
