"""Few-shot FINE-TUNING: train the whole ResNet-18 on only 2K labelled cells.

Same episodes as src/fewshot.py (identical random support sets, because the
random generator is seeded the same way), so results are directly paired
with the frozen-feature methods.

With so few labels there is no validation set, so there is no early
stopping: every episode trains for a fixed number of steps on the support
set (all 2K images per step, with augmentation), then classifies the whole
test fold. Threshold = 0.5 (the support set is balanced, so 0.5 is the
natural cut-off).

Fewer episodes than the frozen methods (each one trains a network).

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.fewshot_finetune
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data import load_split
from src.evaluation import METRICS_DIR, iter_splits
from src.fewshot import SEED, episode_metrics, sample_support
from src.finetune import Classifier, predict, set_seed
from src.images import load_images
from src.torch_data import prepare_batch, to_device_uint8

K_VALUES = (5, 10, 20, 50)
N_EPISODES = 10
STEPS = 60
LR_BODY, LR_HEAD = 1e-4, 1e-3


def train_on_support(x_uint8, s_idx, y_s, seed: int, per_image_norm: bool = False) -> nn.Module:
    g = set_seed(seed)
    model = Classifier("resnet18").cuda()
    opt = torch.optim.AdamW([{"params": model.body.parameters(), "lr": LR_BODY},
                             {"params": model.head.parameters(), "lr": LR_HEAD}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    loss_fn = nn.BCEWithLogitsLoss()  # support set is balanced: no class weighting needed
    y_t = torch.tensor(y_s, dtype=torch.float32, device="cuda")
    model.train()
    for _ in range(STEPS):
        batch = prepare_batch(x_uint8[s_idx], augment=True, generator=g, per_image_norm=per_image_norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch).float()
        loss = loss_fn(logits, y_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image-norm", action="store_true", help="remove overall brightness/contrast")
    args = ap.parse_args()
    pin = args.per_image_norm
    feat_name = "resnet18_pinorm" if pin else "resnet18"
    table = load_split("block")
    x = to_device_uint8(load_images(table["path"]))
    rows = []
    t0 = time.time()
    for split_name, tab, tr, va, te in iter_splits(include_random=False):
        y = tab["defective"].to_numpy()
        pool = np.concatenate([tr, va])
        for k in K_VALUES:
            rng = np.random.default_rng([SEED, int(split_name[-1]), k])  # same draws as src/fewshot.py
            for ep in range(N_EPISODES):
                s_idx, y_s = sample_support(y[pool], pool, k, rng)
                model = train_on_support(x, s_idx, y_s, seed=1000 * k + ep, per_image_norm=pin)
                p = predict(model, x, te, per_image_norm=pin)
                # convert probability to a log-odds-like score so "> 0" means "> 0.5"
                score = np.log(p.clip(1e-6, 1 - 1e-6)) - np.log((1 - p).clip(1e-6, 1 - 1e-6))
                rows.append({"features": feat_name, "method": "finetune", "split": split_name,
                             "k": k, "episode": ep, **episode_metrics(y[te], score)})
                del model
            done = pd.DataFrame([r for r in rows if r["split"] == split_name and r["k"] == k])
            print(f"{split_name} K={k:2d}: AUC {done['roc_auc'].mean():.3f}  "
                  f"bal.acc {done['balanced_accuracy'].mean():.3f}  ({time.time() - t0:.0f}s)")
    runs = pd.DataFrame(rows)
    runs.to_csv(METRICS_DIR / f"fewshot_finetune{'_pinorm' if pin else ''}_runs.csv", index=False)
    print(runs.groupby("k")[["roc_auc", "balanced_accuracy"]].mean().round(3))


if __name__ == "__main__":
    main()
