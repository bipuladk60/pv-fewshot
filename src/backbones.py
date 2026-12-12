"""Pretrained networks used as feature extractors ("backbones").

A backbone maps an image to an embedding: a vector of numbers that
describes it. We remove the network's final ImageNet classification layer
and keep the vector just before it.

  resnet18        ImageNet-1k supervised (torchvision IMAGENET1K_V1), 512-d
  resnet50        ImageNet-1k supervised (torchvision IMAGENET1K_V2), 2048-d
  dinov2_vits14   self-supervised DINOv2 ViT-S/14 (Oquab et al. 2023), 384-d;
  dinov2_vitb14   the same, ViT-B/14, 768-d. Trained WITHOUT labels on 142M
                  curated images; known to transfer well to new domains.
                  Loaded with timm (weights only, from Meta's release on the
                  Hugging Face hub: no downloaded code is run).
  clip_vitb16     OpenAI CLIP ViT-B/16 image encoder (Radford et al. 2021), 512-d.
                  Trained to match images with their text captions, so its
                  features also live next to text embeddings (used for the
                  name-based prior). Loaded with open_clip.
  resnet18_random same ResNet-18 architecture with random weights: a control
                  that shows how much of the result comes from pretraining.
"""

import torch
import torch.nn as nn
import torchvision

BACKBONES = ("resnet18", "resnet50", "resnet18_random")
# Modern foundation models (approved 2026-12-12); extract with
#   python -m src.extract_features --backbones dinov2_vits14 dinov2_vitb14 clip_vitb16
MODERN_BACKBONES = ("dinov2_vits14", "dinov2_vitb14", "clip_vitb16")

# Our batches are normalised with ImageNet statistics; CLIP expects its own.
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
_CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class ClipImageEncoder(nn.Module):
    """Wrap an open_clip model: re-normalise ImageNet-normalised input, return image embeddings."""

    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model
        for name, t in (("im_mean", _IMAGENET_MEAN), ("im_std", _IMAGENET_STD),
                        ("clip_mean", _CLIP_MEAN), ("clip_std", _CLIP_STD)):
            self.register_buffer(name, t)

    def forward(self, x):
        x = (x * self.im_std + self.im_mean - self.clip_mean) / self.clip_std
        return self.clip.encode_image(x)


def get_backbone(name: str) -> tuple[nn.Module, int]:
    """Return (model, embedding_dim). model(x) -> (batch, embedding_dim)."""
    if name == "resnet18":
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        dim = m.fc.in_features
        m.fc = nn.Identity()
    elif name == "resnet18_random":
        torch.manual_seed(0)
        m = torchvision.models.resnet18(weights=None)
        dim = m.fc.in_features
        m.fc = nn.Identity()
    elif name == "resnet50":
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        dim = m.fc.in_features
        m.fc = nn.Identity()
    elif name in ("dinov2_vits14", "dinov2_vitb14"):
        import timm
        arch = {"dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
                "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m"}[name]
        # img_size=224 -> 16x16 patches; num_classes=0 -> forward() returns the pooled (CLS) embedding
        m = timm.create_model(arch, pretrained=True, num_classes=0, img_size=224)
        dim = m.num_features
    elif name == "clip_vitb16":
        import open_clip
        clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-quickgelu", pretrained="openai")
        m = ClipImageEncoder(clip_model)
        dim = clip_model.visual.output_dim
    else:
        raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES + MODERN_BACKBONES}")
    return m, dim
