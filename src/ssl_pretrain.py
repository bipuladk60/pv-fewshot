"""Self-supervised pretraining on solar-cell images (no labels): SimCLR.

Idea (Chen et al., ICML 2020): take one image, make two randomly altered
copies (crop, flip, rotate, brightness/contrast, blur). Train the network so
the two copies of the SAME image get similar features, and copies of
DIFFERENT images get different features. No labels are needed, so the
network can learn what EL cell images look like (busbars, grain texture,
cracks) instead of relying only on ImageNet's cats and cars.

Leakage rule: for test fold f, pretraining uses only the images of the
train + val folds (unlabelled). Test-fold images are never seen.

Starting point: ImageNet ResNet-18 weights (continued pretraining), which
is usually better than random weights when only ~2,000 images are available.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.ssl_pretrain            # all 5 folds
  ~/venvs/pv-fewshot/bin/python -m src.ssl_pretrain --folds 0  # one fold
Saves data/processed/features/ssl_fold{f}.npy (embeddings of ALL cells,
from the encoder pretrained without fold f's images).
"""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.backbones import get_backbone
from src.data import load_split
from src.evaluation import iter_splits
from src.extract_features import embed_all
from src.features_classic import FEATURE_DIR
from src.images import load_images
from src.torch_data import IMAGENET_MEAN, IMAGENET_STD, to_device_uint8

SIZE = 224


def ssl_path(fold: int):
    return FEATURE_DIR / f"ssl_fold{fold}.npy"


def random_views(x_uint8: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """One random view per image: crop+resize, flip, 90-degree rotation, jitter, blur. Output normalised (b,3,S,S)."""
    b = x_uint8.shape[0]
    dev = x_uint8.device
    x = x_uint8.float() / 255.0

    # random resized crop via an affine grid: scale in [0.35, 1] of the area, aspect ratio in [3/4, 4/3]
    area = torch.empty(b, device=dev).uniform_(0.35, 1.0, generator=g)
    logr = torch.empty(b, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g)
    ratio = torch.exp(logr)
    sw = torch.sqrt(area * ratio).clamp(max=1.0)
    sh = torch.sqrt(area / ratio).clamp(max=1.0)
    tx = (torch.rand(b, device=dev, generator=g) * 2 - 1) * (1 - sw)
    ty = (torch.rand(b, device=dev, generator=g) * 2 - 1) * (1 - sh)
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = sw, sh, tx, ty
    grid = F.affine_grid(theta, (b, 1, SIZE, SIZE), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # flips and 90-degree rotations (cells look plausible in any orientation)
    flip = torch.rand(b, device=dev, generator=g) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    rot = torch.randint(0, 4, (b,), device=dev, generator=g)
    x = torch.stack([torch.rot90(x[i], int(rot[i]), dims=(1, 2)) for i in range(b)])

    # brightness / contrast jitter (strong: we WANT features that do not just measure brightness)
    bright = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.6, 1.4, generator=g)
    contr = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.6, 1.4, generator=g)
    m = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - m) * contr + m) * bright

    # Gaussian blur with probability 0.5 (sigma 0.1-2.0 px), as in SimCLR
    blur = torch.rand(b, device=dev, generator=g) < 0.5
    if blur.any():
        sigma = float(torch.empty(1).uniform_(0.1, 2.0))
        r = 4
        t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
        k1 = torch.exp(-t ** 2 / (2 * sigma ** 2))
        k1 = k1 / k1.sum()
        xb = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k1.view(1, 1, 1, -1))
        xb = F.conv2d(F.pad(xb, (0, 0, r, r), mode="reflect"), k1.view(1, 1, -1, 1))
        x = torch.where(blur[:, None, None, None], xb, x)

    x = x.clamp(0, 1).expand(-1, 3, -1, -1)
    return (x - IMAGENET_MEAN.to(dev)) / IMAGENET_STD.to(dev)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """SimCLR's contrastive loss: each view must pick its partner out of 2B-1 candidates."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n = z1.shape[0]
    sim = z @ z.T / temperature
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


class SimCLR(nn.Module):
    def __init__(self):
        super().__init__()
        self.body, dim = get_backbone("resnet18")
        self.proj = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(), nn.Linear(512, 128))

    def forward(self, x):
        return self.proj(self.body(x))


def pretrain(x_uint8: torch.Tensor, idx: np.ndarray, epochs: int = 60, batch: int = 128, lr: float = 3e-4,
             seed: int = 0, log=print) -> nn.Module:
    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    model = SimCLR().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(idx) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(seed)
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(idx)
        total = 0.0
        for i in range(0, len(perm) - batch + 1, batch):  # drop the last incomplete batch
            xb = x_uint8[perm[i:i + batch]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nt_xent(model(random_views(xb, g)).float(), model(random_views(xb, g)).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"  epoch {ep:3d}  loss {total / (len(perm) // batch):.3f}")
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    table = load_split("block")
    x = to_device_uint8(load_images(table["path"]))
    for split_name, tab, tr, va, te in iter_splits(include_random=False):
        fold = int(split_name[-1])
        if fold not in args.folds:
            continue
        t0 = time.time()
        print(f"{split_name}: pretraining on {len(tr) + len(va)} unlabelled train+val images", flush=True)
        model = pretrain(x, np.concatenate([tr, va]), epochs=args.epochs, seed=fold,
                         log=lambda s: print(s, flush=True))
        emb = embed_all(model.body, x)
        np.save(ssl_path(fold), emb)
        print(f"{split_name}: saved {emb.shape} ({time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
