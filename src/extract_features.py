"""Compute frozen embeddings of all 2,624 cells for each backbone.

No training happens here: the pretrained network is only run forwards
(model.eval() and torch.no_grad()), so the embeddings depend only on the
image, never on labels or splits. They are saved to
data/processed/features/<backbone>.npy and reused by the linear-probe and
few-shot experiments.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.extract_features
"""

import argparse
import time

import numpy as np
import torch

from src.backbones import BACKBONES, get_backbone
from src.data import load_split
from src.features_classic import FEATURE_DIR
from src.images import load_images
from src.torch_data import prepare_batch, to_device_uint8


@torch.no_grad()
def embed_all(model: torch.nn.Module, x_uint8: torch.Tensor, batch_size: int = 128,
              per_image_norm: bool = False) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x_uint8), batch_size):
        batch = prepare_batch(x_uint8[i:i + batch_size], augment=False, per_image_norm=per_image_norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(batch).float().cpu())
    return torch.cat(out).numpy()


def load_embeddings(name: str) -> np.ndarray:
    return np.load(FEATURE_DIR / f"{name}.npy")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image-norm", action="store_true",
                    help="remove overall brightness/contrast; saves <backbone>_pinorm.npy")
    ap.add_argument("--backbones", nargs="*", default=list(BACKBONES))
    args = ap.parse_args()
    suffix = "_pinorm" if args.per_image_norm else ""

    table = load_split("block")
    x = to_device_uint8(load_images(table["path"]))
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.backbones:
        t0 = time.time()
        model, dim = get_backbone(name)
        emb = embed_all(model.cuda(), x, per_image_norm=args.per_image_norm)
        assert emb.shape == (len(table), dim), emb.shape
        np.save(FEATURE_DIR / f"{name}{suffix}.npy", emb)
        print(f"{name}{suffix:8s} {emb.shape}  {time.time() - t0:.1f}s")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
