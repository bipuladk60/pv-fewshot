"""Fine-tune an ImageNet-pretrained CNN to classify defective vs functional cells.

Fine-tuning = start from the pretrained weights and keep training ALL
layers on our images (the new final layer starts random).

Recipe (kept simple and standard):
  - model: backbone + one linear layer giving a single number (a "logit");
    sigmoid(logit) is the predicted probability of "defective".
  - loss: binary cross-entropy with pos_weight = n_functional / n_defective,
    so mistakes on the rarer defective class cost more.
  - optimiser: AdamW; the new head learns 10x faster than the pretrained
    body (lr 1e-3 vs 1e-4) because the body only needs small adjustments.
  - schedule: cosine decay of the learning rate over all steps.
  - epochs: up to 15; after every epoch the validation ROC AUC is measured
    and the best epoch's weights are kept ("early stopping by selection").
  - augmentation: flips + brightness/contrast jitter (src/torch_data.py).
  - mixed precision (bfloat16) for speed.

The test set is touched exactly once, after training, with the weights
chosen on validation.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.finetune --backbone resnet18
"""

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from src.backbones import get_backbone
from src.data import ROOT, load_split
from src.evaluation import METRICS_DIR, iter_splits, summarize_runs
from src.images import load_images
from src.metrics import compute_metrics, pick_threshold
from src.torch_data import prepare_batch, to_device_uint8

PRED_DIR = ROOT / "results/predictions"


class Classifier(nn.Module):
    def __init__(self, backbone: str):
        super().__init__()
        self.body, dim = get_backbone(backbone)
        self.head = nn.Linear(dim, 1)

    def forward(self, x):
        return self.head(self.body(x)).squeeze(1)


def set_seed(seed: int) -> torch.Generator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    return g


@torch.no_grad()
def predict(model: nn.Module, x_uint8: torch.Tensor, idx: np.ndarray, batch_size: int = 128,
            per_image_norm: bool = False) -> np.ndarray:
    """Sigmoid probabilities for the images at positions `idx`."""
    model.eval()
    out = []
    for i in range(0, len(idx), batch_size):
        batch = prepare_batch(x_uint8[idx[i:i + batch_size]], augment=False, per_image_norm=per_image_norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(batch).float()).cpu())
    return torch.cat(out).numpy()


def train_model(x_uint8, y, tr, va, backbone="resnet18", epochs=15, batch_size=32,
                lr_body=1e-4, lr_head=1e-3, weight_decay=1e-4, seed=0, verbose=True,
                per_image_norm=False):
    """Train on positions `tr`; return (best model on val AUC, history list)."""
    g = set_seed(seed)
    model = Classifier(backbone).cuda()
    opt = torch.optim.AdamW([{"params": model.body.parameters(), "lr": lr_body},
                             {"params": model.head.parameters(), "lr": lr_head}],
                            weight_decay=weight_decay)
    steps_per_epoch = int(np.ceil(len(tr) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    y_t = torch.tensor(y, dtype=torch.float32, device="cuda")
    n_pos = y[tr].sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - n_pos) / n_pos, device="cuda"))

    best_auc, best_state, history = -1.0, None, []
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(tr)
        total = 0.0
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            batch = prepare_batch(x_uint8[b], augment=True, generator=g, per_image_norm=per_image_norm)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch).float()
            loss = loss_fn(logits, y_t[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        val_auc = roc_auc_score(y[va], predict(model, x_uint8, va, per_image_norm=per_image_norm))
        history.append({"epoch": epoch + 1, "train_loss": total / len(tr), "val_roc_auc": val_auc})
        if verbose:
            print(f"    epoch {epoch + 1:2d}  train loss {total / len(tr):.4f}  val AUC {val_auc:.4f}")
        if val_auc > best_auc:
            best_auc, best_state = val_auc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, history


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-image-norm", action="store_true", help="remove overall brightness/contrast")
    args = ap.parse_args()

    suffix = "_pinorm" if args.per_image_norm else ""
    table = load_split("block")
    x = to_device_uint8(load_images(table["path"]))
    rows, histories, preds = [], [], []
    for split_name, tab, tr, va, te in iter_splits():
        y = tab["defective"].to_numpy()
        t0 = time.time()
        print(f"{split_name}: train {len(tr)}, val {len(va)}, test {len(te)}")
        model, hist = train_model(x, y, tr, va, backbone=args.backbone, epochs=args.epochs, seed=args.seed,
                                  per_image_norm=args.per_image_norm)
        p_val = predict(model, x, va, per_image_norm=args.per_image_norm)
        p_te = predict(model, x, te, per_image_norm=args.per_image_norm)
        thr = pick_threshold(y[va], p_val)
        res = compute_metrics(y[te], p_te, thr)
        best = max(hist, key=lambda h: h["val_roc_auc"])
        rows.append({"split": split_name, "model": f"finetune_{args.backbone}{suffix}",
                     "best_epoch": best["epoch"], "val_roc_auc": best["val_roc_auc"],
                     "seconds": round(time.time() - t0, 1), **res})
        histories += [{"split": split_name, **h} for h in hist]
        preds.append(pd.DataFrame({"split": split_name, "position": te, "path": tab["path"].iloc[te].to_numpy(),
                                   "proba_label": tab["proba"].iloc[te].to_numpy(),
                                   "type": tab["type"].iloc[te].to_numpy(),
                                   "defective": y[te], "score": p_te, "threshold": thr}))
        print(f"  -> test AUC {res['roc_auc']:.4f}  bal.acc {res['balanced_accuracy']:.4f}  "
              f"(best epoch {best['epoch']}, {time.time() - t0:.0f}s)")
        del model
        torch.cuda.empty_cache()

    tag = f"finetune_{args.backbone}{suffix}_seed{args.seed}"
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(METRICS_DIR / f"{tag}_runs.csv", index=False)
    pd.DataFrame(histories).to_csv(METRICS_DIR / f"{tag}_history.csv", index=False)
    pd.concat(preds).to_csv(PRED_DIR / f"{tag}.csv", index=False)
    print(summarize_runs(runs, ["model"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
