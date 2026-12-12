"""Pretrained networks used as feature extractors ("backbones").

A backbone maps an image to an embedding: a vector of numbers that
describes it. We remove the network's final ImageNet classification layer
and keep the vector just before it.

  resnet18        ImageNet-1k supervised (torchvision IMAGENET1K_V1), 512-d
  resnet50        ImageNet-1k supervised (torchvision IMAGENET1K_V2), 2048-d
  dinov2_vits14   OPTIONAL. Self-supervised DINOv2 ViT-S/14 (Meta, torch.hub), 384-d.
                  Trained without labels on 142M curated images; its
                  features are known to transfer well to new domains.
  resnet18_random same ResNet-18 architecture with random weights: a control
                  that shows how much of the result comes from pretraining.
"""

import torch
import torch.nn as nn
import torchvision

BACKBONES = ("resnet18", "resnet50", "resnet18_random")
# DINOv2 is loaded with torch.hub, which downloads and RUNS code from Meta's
# GitHub repository. It is therefore not in the default list; add it only
# after deciding to trust that code.
OPTIONAL_BACKBONES = ("dinov2_vits14",)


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
    elif name == "dinov2_vits14":
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        dim = m.embed_dim  # forward() returns the CLS token embedding
    else:
        raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES + OPTIONAL_BACKBONES}")
    return m, dim
