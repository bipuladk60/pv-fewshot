import numpy as np

from demo.build_demo import quantize


def test_quantize_roundtrip_error_small():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 16)) * rng.uniform(0.1, 10, size=16)
    q, scale = quantize(x)
    assert q.dtype == np.int8
    err = np.abs(q * scale - x)
    assert (err <= scale / 2 + 1e-6).all()   # at most half a quantisation step per value


def test_sprite_layout_matches_page_assumptions():
    import io

    from PIL import Image

    from demo.build_demo import sprite

    imgs = np.random.default_rng(1).integers(0, 255, size=(130, 300, 300), dtype=np.uint8)
    sheet = Image.open(io.BytesIO(sprite(imgs, size=8, cols=64)))
    # 130 cells at 64 per row need 3 rows; the page positions thumbnails as a percentage of this grid
    assert sheet.size == (64 * 8, 3 * 8)


def test_example_cells_pick_one_of_each_kind():
    from demo.build_demo import example_cells

    typ = np.array(["mono"] * 20 + ["poly"] * 20)
    proba = np.tile([0.0, 1.0], 20)
    picks = example_cells(typ, proba)
    assert [typ[i] for i in picks] == ["mono", "mono", "poly", "poly"]
    assert [proba[i] for i in picks] == [0.0, 1.0, 0.0, 1.0]
