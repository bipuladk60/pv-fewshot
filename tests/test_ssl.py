import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@cuda
def test_random_views_shape_and_variety():
    from src.ssl_pretrain import random_views
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randint(0, 256, (4, 1, 300, 300), dtype=torch.uint8, device="cuda")
    v1, v2 = random_views(x, g), random_views(x, g)
    assert v1.shape == (4, 3, 224, 224)
    assert not torch.allclose(v1, v2)  # two views of the same images differ


def test_nt_xent_low_when_pairs_match():
    from src.ssl_pretrain import nt_xent
    torch.manual_seed(0)
    z = torch.randn(16, 32)
    matched = nt_xent(z, z + 0.01 * torch.randn_like(z))
    shuffled = nt_xent(z, z[torch.randperm(16)])
    assert matched < shuffled
