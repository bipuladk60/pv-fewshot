import sys
import types

import torch


def test_clip_uses_quickgelu_config(monkeypatch):
    """OpenAI CLIP weights were trained with QuickGELU; the plain "ViT-B-16" config
    silently uses GELU instead (bug found 2026-12-12). Guard the config name."""
    calls = {}

    class FakeClip(torch.nn.Module):
        visual = types.SimpleNamespace(output_dim=512)

        def encode_image(self, x):
            return x.mean(dim=(2, 3))

    def fake_create(name, pretrained=None, **kw):
        calls["name"], calls["pretrained"] = name, pretrained
        return FakeClip(), None, None

    monkeypatch.setitem(sys.modules, "open_clip",
                        types.SimpleNamespace(create_model_and_transforms=fake_create))
    from src.backbones import get_backbone
    _, dim = get_backbone("clip_vitb16")
    assert calls == {"name": "ViT-B-16-quickgelu", "pretrained": "openai"}
    assert dim == 512
