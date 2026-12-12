"""Turning ELPV images into network inputs, on the GPU.

ImageNet-pretrained networks expect:
  - 3 colour channels: EL images are grayscale, so the one channel is
    copied into R, G and B;
  - pixel values scaled to [0, 1] and then normalised with the ImageNet
    mean and std per channel (the statistics the network was trained with);
  - roughly 224 x 224 pixels: our 300 x 300 cells are resized to 224.

The whole dataset is only 236 MB as uint8, so it is moved to the GPU once
and every batch is prepared there (resize, augment, normalise). This avoids
slow per-image Python loading.

Optional per-image normalisation (experiment): every image is rescaled to
the same mean and contrast, removing the "darker = defective" cue.

Training augmentation (only on training batches, never on val/test):
  - random horizontal and vertical flips: a crack is still a crack in a
    mirror image, and a cell has no "up";
  - small random brightness/contrast changes: EL exposure differs between
    modules, and we do not want the model to rely on absolute brightness.
"""

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
INPUT_SIZE = 224


def to_device_uint8(images, device: str = "cuda") -> torch.Tensor:
    """numpy uint8 (n, H, W) -> torch uint8 (n, 1, H, W) on `device`."""
    return torch.from_numpy(np.array(images, copy=True)).unsqueeze(1).to(device)


def prepare_batch(x_uint8: torch.Tensor, augment: bool = False, size: int = INPUT_SIZE,
                  generator: torch.Generator | None = None, per_image_norm: bool = False) -> torch.Tensor:
    """uint8 (b, 1, H, W) -> normalised float (b, 3, size, size)."""
    x = x_uint8.float() / 255.0
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    if augment:
        x = augment_batch(x, generator)
    if per_image_norm:
        x = normalize_per_image(x)
    x = x.expand(-1, 3, -1, -1)  # grayscale -> 3 identical channels
    mean = IMAGENET_MEAN.to(x.device)
    std = IMAGENET_STD.to(x.device)
    return (x - mean) / std


def normalize_per_image(x: torch.Tensor) -> torch.Tensor:
    """Give every image the same mean (0.5) and spread (std 0.15), clipped to [0, 1].

    This removes overall brightness and contrast, so a model can no longer
    use "how dark is the cell" and must rely on patterns (cracks, dark
    patches relative to the rest of the cell, texture).
    """
    m = x.mean(dim=(2, 3), keepdim=True)
    s = x.std(dim=(2, 3), keepdim=True).clamp(min=1e-3)
    return (0.5 + 0.15 * (x - m) / s).clamp(0, 1)


def augment_batch(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random flips and brightness/contrast jitter, independently per image. x in [0, 1]."""
    b = x.shape[0]
    dev = x.device

    def rand(*shape):
        return torch.rand(*shape, device=dev, generator=generator)

    hflip = rand(b) < 0.5
    vflip = rand(b) < 0.5
    x = torch.where(hflip.view(b, 1, 1, 1), x.flip(-1), x)
    x = torch.where(vflip.view(b, 1, 1, 1), x.flip(-2), x)
    brightness = 1 + (rand(b, 1, 1, 1) - 0.5) * 0.4  # x0.8 .. x1.2
    contrast = 1 + (rand(b, 1, 1, 1) - 0.5) * 0.4
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * contrast + mean * brightness
    return x.clamp(0, 1)
