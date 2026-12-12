"""Grad-CAM heatmaps: where does the fine-tuned CNN "look"?

Grad-CAM (Selvaraju et al. 2017), in plain words:
  1. run an image through the network and keep the last convolutional
     feature maps (ResNet-18: 512 maps of 7 x 7);
  2. compute the gradient of the "defective" score with respect to each map;
  3. average each map's gradient over its 7 x 7 positions -> one weight per
     map ("how much does this map push the score up?");
  4. heatmap = ReLU(sum of weight x map), upsampled to the image size.
Bright regions are the parts of the image that raised the defect score.

This script retrains the fold-0 ResNet-18 with the same recipe and seed as
src/finetune.py, then draws heatmaps for the most confident correct
detections and for the worst mistakes (missed defects and false alarms) on
the fold-0 test set.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.gradcam
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data import ROOT
from src.evaluation import iter_splits
from src.finetune import predict, train_model
from src.images import load_images
from src.torch_data import prepare_batch, to_device_uint8

FIG_DIR = ROOT / "results/figures"
CKPT = ROOT / "results/checkpoints/finetune_resnet18_block_0.pt"


def gradcam(model, x_uint8_one: torch.Tensor) -> np.ndarray:
    """Heatmap in [0, 1] of size 224 x 224 for one image (uint8, 1 x 1 x H x W)."""
    model.eval()
    feats = {}
    layer = model.body.layer4  # last convolutional stage of ResNet

    def hook(_, __, out):
        out.retain_grad()
        feats["a"] = out

    h = layer.register_forward_hook(hook)
    x = prepare_batch(x_uint8_one, augment=False)
    logit = model(x)
    model.zero_grad()
    logit.sum().backward()
    h.remove()
    a, g = feats["a"], feats["a"].grad  # (1, 512, 7, 7)
    weights = g.mean(dim=(2, 3), keepdim=True)  # global-average-pooled gradients
    cam = F.relu((weights * a).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / cam.max().clamp(min=1e-8)).detach().cpu().numpy()


def draw(model, x, tab, positions, scores, title, out_name, n=6):
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.6))
    for j, pos in enumerate(positions[:n]):
        img = x[pos:pos + 1]
        cam = gradcam(model, img)
        shown = F.interpolate(img.float(), size=(224, 224), mode="bilinear")[0, 0].cpu().numpy()
        row = tab.iloc[pos]
        axes[0, j].imshow(shown, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(f"#{row['index']} {row['type']}\np={row['proba']} s={scores[pos]:.2f}", fontsize=8)
        axes[1, j].imshow(shown, cmap="gray", vmin=0, vmax=255)
        axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
        for ax in axes[:, j]:
            ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIG_DIR / out_name, dpi=110)
    plt.close(fig)
    print(f"Saved results/figures/{out_name}")


def main() -> None:
    name, tab, tr, va, te = next(iter_splits(include_random=False))  # block_0
    y = tab["defective"].to_numpy()
    x = to_device_uint8(load_images(tab["path"]))
    if CKPT.exists():
        from src.finetune import Classifier
        model = Classifier("resnet18").cuda()
        model.load_state_dict(torch.load(CKPT, map_location="cuda"))
    else:
        model, _ = train_model(x, y, tr, va, backbone="resnet18", seed=0, verbose=False)
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CKPT)

    scores = np.full(len(tab), np.nan)
    scores[te] = predict(model, x, te)
    te_def = te[y[te] == 1]
    te_fun = te[y[te] == 0]
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    draw(model, x, tab, te_def[np.argsort(-scores[te_def])], scores,
         "Fold-0 test: most confident correct defect detections", "gradcam_true_positives.png")
    draw(model, x, tab, te_def[np.argsort(scores[te_def])], scores,
         "Fold-0 test: missed defects (lowest scores among defective cells)", "gradcam_missed_defects.png")
    draw(model, x, tab, te_fun[np.argsort(-scores[te_fun])], scores,
         "Fold-0 test: false alarms (highest scores among functional cells)", "gradcam_false_alarms.png")


if __name__ == "__main__":
    main()
