"""Tests for few-shot building blocks and GPU preprocessing."""

import numpy as np
import pytest
import torch

from src.fewshot import cl2n, prototype_scores, sample_support

# ---------- few-shot ----------


def test_sample_support_is_balanced_and_from_pool():
    rng = np.random.default_rng(0)
    pool = np.arange(100, 200)
    y_pool = (pool % 3 == 0).astype(int)
    idx, y_s = sample_support(y_pool, pool, k=5, rng=rng)
    assert len(idx) == 10 and len(set(idx)) == 10
    assert set(idx) <= set(pool)
    assert y_s.tolist() == [1] * 5 + [0] * 5
    assert all((i % 3 == 0) == bool(lab) for i, lab in zip(idx, y_s))  # labels match the pool


def test_prototype_scores_sign():
    support = np.array([[0.0, 0.0], [0.0, 0.2], [10.0, 10.0], [10.0, 9.8]])
    y_s = np.array([0, 0, 1, 1])
    query = np.array([[0.1, 0.1], [9.9, 9.9]])
    s = prototype_scores(support, y_s, query)
    assert s[0] < 0 < s[1]  # near functional -> negative, near defective -> positive


def test_prototype_score_is_zero_halfway():
    support = np.array([[0.0], [2.0]])
    s = prototype_scores(support, np.array([0, 1]), np.array([[1.0]]))
    assert s[0] == pytest.approx(0.0)


def test_cl2n_centres_and_normalises():
    x = np.array([[3.0, 4.0], [6.0, 8.0], [0.0, 1.0]])
    z = cl2n(x, mean=np.zeros(2))
    assert np.allclose(np.linalg.norm(z, axis=1), 1.0)
    assert np.allclose(z[0], z[1])  # same direction -> same normalised vector
    z2 = cl2n(x, mean=x.mean(axis=0))
    assert np.allclose(np.linalg.norm(z2, axis=1), 1.0)


# ---------- preprocessing ----------

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@cuda
def test_prepare_batch_shape_and_normalisation():
    from src.torch_data import IMAGENET_MEAN, IMAGENET_STD, prepare_batch, to_device_uint8
    imgs = np.full((4, 300, 300), 255, dtype=np.uint8)
    x = prepare_batch(to_device_uint8(imgs), augment=False)
    assert x.shape == (4, 3, 224, 224)
    expected = ((1.0 - IMAGENET_MEAN) / IMAGENET_STD).view(3)
    assert torch.allclose(x[0, :, 0, 0].cpu(), expected, atol=1e-4)


@cuda
def test_three_channels_are_identical_before_normalisation():
    from src.torch_data import IMAGENET_MEAN, IMAGENET_STD, prepare_batch, to_device_uint8
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(2, 300, 300), dtype=np.uint8)
    x = prepare_batch(to_device_uint8(imgs)).cpu()
    raw = x * IMAGENET_STD + IMAGENET_MEAN  # undo normalisation
    assert torch.allclose(raw[:, 0], raw[:, 1], atol=1e-5)
    assert torch.allclose(raw[:, 1], raw[:, 2], atol=1e-5)


@cuda
def test_augmentation_keeps_range_and_changes_images():
    from src.torch_data import augment_batch
    g = torch.Generator(device="cuda")
    g.manual_seed(0)
    x = torch.rand(16, 1, 32, 32, device="cuda")
    y = augment_batch(x, g)
    assert y.shape == x.shape
    assert y.min() >= 0 and y.max() <= 1
    assert not torch.allclose(x, y)


@cuda
def test_flip_of_symmetric_image_only_changes_by_jitter():
    from src.torch_data import augment_batch
    g = torch.Generator(device="cuda")
    g.manual_seed(1)
    x = torch.full((8, 1, 16, 16), 0.5, device="cuda")
    y = augment_batch(x, g)
    # A flat image is unchanged by flips; jitter only scales its constant value.
    assert torch.allclose(y.std(dim=(2, 3)), torch.zeros(8, 1, device="cuda"), atol=1e-6)


@cuda
def test_gradcam_heatmap_shape_and_range():
    from src.finetune import Classifier
    from src.gradcam import gradcam
    torch.manual_seed(0)
    model = Classifier("resnet18_random").cuda()
    img = torch.randint(0, 256, (1, 1, 300, 300), dtype=torch.uint8, device="cuda")
    cam = gradcam(model, img)
    assert cam.shape == (224, 224)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6


@cuda
def test_classifier_outputs_one_logit_per_image():
    from src.finetune import Classifier
    from src.torch_data import prepare_batch
    model = Classifier("resnet18_random").cuda().eval()
    x = prepare_batch(torch.zeros(3, 1, 300, 300, dtype=torch.uint8, device="cuda"))
    with torch.no_grad():
        assert model(x).shape == (3,)


@cuda
def test_per_image_norm_removes_brightness_and_contrast():
    from src.torch_data import prepare_batch, to_device_uint8
    rng = np.random.default_rng(0)
    base = rng.integers(60, 120, size=(300, 300)).astype(np.float64)
    darker = base
    brighter = base * 1.5 + 20  # same pattern, brighter and more contrast
    imgs = np.stack([darker, brighter]).astype(np.uint8)
    x = prepare_batch(to_device_uint8(imgs), per_image_norm=True)
    assert torch.allclose(x[0], x[1], atol=0.03)  # identical after normalisation (up to uint8 rounding)
    y = prepare_batch(to_device_uint8(imgs), per_image_norm=False)
    assert not torch.allclose(y[0], y[1], atol=0.03)  # but not without it
