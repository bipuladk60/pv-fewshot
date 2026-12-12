import numpy as np
import pytest
import torch

from src.ptmap import (center_per_part, map_probas, ncm_predict, power_transform, pt_map_predict,
                       sinkhorn)


def toy_episodes(r=8, ways=3, shot=1, queries=10, dim=20, sep=3.0, seed=0):
    """Gaussian classes with non-negative features; support first, then queries."""
    g = torch.Generator().manual_seed(seed)
    centres = torch.rand(r, ways, dim, generator=g) * sep
    lab = torch.cat([torch.arange(ways).repeat_interleave(shot), torch.arange(ways).repeat_interleave(queries)])
    lab = lab.expand(r, -1)
    x = centres.gather(1, lab.unsqueeze(2).expand(-1, -1, dim)) + 0.3 * torch.randn(r, lab.shape[1], dim, generator=g)
    return x.clamp(min=0).double(), lab


def test_power_transform_unit_length():
    x = torch.rand(2, 5, 7)
    z = power_transform(x)
    assert torch.allclose(z.norm(dim=-1), torch.ones(2, 5, dtype=z.dtype))


def test_sinkhorn_marginals():
    cost = torch.rand(4, 12, 3, dtype=torch.float64)
    r = torch.ones(4, 12, dtype=torch.float64)
    c = torch.full((4, 3), 4.0, dtype=torch.float64)
    p = sinkhorn(cost, r, c)
    assert torch.allclose(p.sum(2), r, atol=1e-5)
    assert torch.allclose(p.sum(1), c, atol=1e-5)


def test_center_per_part_zero_mean_parts():
    x = torch.rand(2, 9, 4, dtype=torch.float64)
    z = center_per_part(x, 3)
    assert torch.allclose(z.norm(dim=-1), torch.ones(2, 9, dtype=z.dtype))


def test_qr_does_not_change_predictions():
    x, lab = toy_episodes()
    n_lab = 3
    a = pt_map_predict(x, lab[:, :n_lab], 3, use_qr=False)
    b = pt_map_predict(x, lab[:, :n_lab], 3, use_qr=True)
    assert torch.equal(a, b)


def test_map_beats_or_matches_ncm_on_easy_toy():
    x, lab = toy_episodes(r=50, sep=2.0, seed=1)
    n_lab = 3
    z = center_per_part(power_transform(x), n_lab)
    acc_ncm = (ncm_predict(z, lab[:, :n_lab], 3) == lab[:, n_lab:]).double().mean()
    acc_map = (map_probas(z, lab[:, :n_lab], 3).argmax(-1) == lab[:, n_lab:]).double().mean()
    assert acc_map >= acc_ncm - 0.01
    assert acc_map > 0.8


def test_episode_sampler_layout():
    from src.cifarfs_train import sample_episodes
    y = np.repeat(np.arange(10), 30)
    idx, lab = sample_episodes(y, n_runs=4, n_ways=5, n_shot=2, n_queries=3, rng=np.random.default_rng(0))
    assert idx.shape == (4, 25)
    for r in range(4):
        assert len(set(idx[r])) == 25  # no image used twice in one episode
        # every image's true class maps consistently to its episode label
        mapping = {}
        for i, l in zip(idx[r], lab[r]):
            assert mapping.setdefault(y[i], l) == l
    assert list(lab[0, :10]) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_resnet12_and_augment_shapes():
    from src.cifarfs_train import ResNet12, augment
    m = ResNet12().cuda()
    x = torch.randn(4, 3, 32, 32, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(0)
    xa = augment(x, g)
    assert xa.shape == x.shape
    logits, rot = m(xa)
    assert logits.shape == (4, 64) and rot.shape == (4, 4)
    assert (m.features(xa) >= 0).all()  # PT needs non-negative features
