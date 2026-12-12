"""Train a ResNet-12 on the 64 CIFAR-FS base classes, then save its features.

Hu's lab, like most of the field, first trains a backbone on base classes
with ordinary classification, then freezes it and runs the few-shot method
on its features. We do the same, with a smaller budget than the paper:

  backbone   ResNet-12 (the common few-shot design: 4 residual blocks of
             64-160-320-640 channels, each 3 conv layers + max-pool),
             ReLU everywhere so features are non-negative (PT needs that).
  loss       cross-entropy on 64 classes + a 4-way rotation-prediction
             head (predict 0/90/180/270 degrees). This self-supervised
             extra task is the "R" in the S2M2_R features PT+MAP used;
             we do NOT reproduce S2M2's Manifold Mixup fine-tuning stage.
  schedule   SGD, momentum 0.9, lr 0.05, weight decay 5e-4, cosine decay,
             batch 128, random crop (pad 4) + horizontal flip.
  selection  every 10 epochs: 5-way 1-shot nearest-class-mean accuracy on
             500 episodes from the 16 VALIDATION classes; keep the best.
             Test classes are never touched during training.

Outputs (data/processed/, not committed):
  cifarfs_resnet12.pt           best weights
  cifarfs_feats_{split}.npy     640-d features for every image of each split
Log: results/metrics/cifarfs_train_log.csv

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.cifarfs_train --epochs 100
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.cifarfs import load_split
from src.ptmap import ncm_predict

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed"
METRICS = ROOT / "results" / "metrics"
MEAN = torch.tensor([0.5071, 0.4865, 0.4409]).view(1, 3, 1, 1)
STD = torch.tensor([0.2673, 0.2564, 0.2762]).view(1, 3, 1, 1)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout)
        self.c2, self.b2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout)
        self.c3, self.b3 = nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout)
        self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        out = F.relu(self.b2(self.c2(out)))
        out = self.b3(self.c3(out))
        return F.max_pool2d(F.relu(out + self.short(x)), 2)


class ResNet12(nn.Module):
    def __init__(self, n_classes: int = 64, widths=(64, 160, 320, 640)):
        super().__init__()
        chans = (3,) + tuple(widths)
        self.blocks = nn.Sequential(*[Block(chans[i], chans[i + 1]) for i in range(4)])
        self.dim = widths[-1]
        self.fc = nn.Linear(self.dim, n_classes)
        self.rot = nn.Linear(self.dim, 4)

    def features(self, x):
        return self.blocks(x).mean(dim=(2, 3))  # (B, 640), non-negative

    def forward(self, x):
        f = self.features(x)
        return self.fc(f), self.rot(f)


def to_input(x_uint8: torch.Tensor) -> torch.Tensor:
    x = x_uint8.permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Random crop with 4-pixel zero padding and horizontal flip, on the GPU."""
    b = x.shape[0]
    pad = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (b,), device=x.device, generator=g)
    j = torch.randint(0, 9, (b,), device=x.device, generator=g)
    ar = torch.arange(32, device=x.device)
    rows = (i.view(b, 1) + ar).view(b, 1, 32, 1)          # (B, 1, 32, 1)
    cols = (j.view(b, 1) + ar).view(b, 1, 1, 32)          # (B, 1, 1, 32)
    bidx = torch.arange(b, device=x.device).view(b, 1, 1, 1)
    cidx = torch.arange(3, device=x.device).view(1, 3, 1, 1)
    out = pad[bidx, cidx, rows, cols]                      # (B, 3, 32, 32)
    flip = torch.rand(b, device=x.device, generator=g) < 0.5
    out[flip] = out[flip].flip(3)
    return out


@torch.no_grad()
def embed(model: ResNet12, x_uint8: np.ndarray, batch: int = 500) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(x_uint8), batch):
        xb = to_input(torch.from_numpy(x_uint8[s:s + batch]).cuda())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.features(xb).float().cpu())
    return torch.cat(out).numpy()


def sample_episodes(y: np.ndarray, n_runs: int, n_ways: int, n_shot: int, n_queries: int,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Index matrix (R, W*(S+Q)): all supports first (class-major), then all queries.

    Labels within an episode are 0..W-1. Returns (indices, labels).
    """
    classes = np.unique(y)
    by_class = {c: np.flatnonzero(y == c) for c in classes}
    idx = np.empty((n_runs, n_ways * (n_shot + n_queries)), dtype=np.int64)
    lab = np.empty_like(idx)
    for r in range(n_runs):
        chosen = rng.choice(classes, size=n_ways, replace=False)
        sup, qry = [], []
        for w, c in enumerate(chosen):
            pick = rng.choice(by_class[c], size=n_shot + n_queries, replace=False)
            sup.append(pick[:n_shot]); qry.append(pick[n_shot:])
        idx[r] = np.concatenate(sup + qry)
        lab[r] = np.concatenate([np.full(n_shot, w) for w in range(n_ways)] +
                                [np.full(n_queries, w) for w in range(n_ways)])
    return idx, lab


def val_accuracy(feats: np.ndarray, y: np.ndarray, n_runs: int = 500, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    idx, lab = sample_episodes(y, n_runs, 5, 1, 15, rng)
    x = torch.from_numpy(feats[idx]).cuda()
    x = x / x.norm(dim=-1, keepdim=True)
    lab = torch.from_numpy(lab).cuda()
    pred = ncm_predict(x, lab[:, :5], 5)
    return float((pred == lab[:, 5:]).float().mean())


def save_features(model: ResNet12) -> None:
    """Load the best (validation-selected) weights and save features of every split."""
    model.load_state_dict(torch.load(OUT / "cifarfs_resnet12.pt"))
    for split in ("train", "val", "test"):
        x, _, _ = load_split(split)
        np.save(OUT / f"cifarfs_feats_{split}.npy", embed(model, x))
    print("features saved", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extract-only", action="store_true",
                    help="skip training; load the saved best weights and only write the features")
    args = ap.parse_args()
    if args.extract_only:
        save_features(ResNet12().cuda())
        return

    torch.manual_seed(args.seed)
    g = torch.Generator(device="cuda").manual_seed(args.seed)
    x_tr, y_tr, _ = load_split("train")
    x_va, y_va, _ = load_split("val")
    xg = torch.from_numpy(x_tr).cuda()
    yg = torch.from_numpy(y_tr).cuda()

    model = ResNet12().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps_per_epoch = len(x_tr) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * steps_per_epoch)
    log, best, t0 = [], -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), device="cuda", generator=g)
        tot_ce = tot_rot = 0.0
        for s in range(steps_per_epoch):
            b = perm[s * args.batch:(s + 1) * args.batch]
            x = augment(to_input(xg[b]), g)
            # rotation task: each image rotated by a random multiple of 90 degrees
            k = torch.randint(0, 4, (len(b),), device="cuda", generator=g)
            xr = x.clone()
            for q in (1, 2, 3):
                m = k == q
                xr[m] = torch.rot90(x[m], q, dims=(2, 3))
            inp = torch.cat([x, xr]).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, rot_logits = model(inp)
                ce = F.cross_entropy(logits[:len(b)], yg[b])
                rot = F.cross_entropy(rot_logits[len(b):], k)
                loss = ce + rot
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot_ce += ce.item(); tot_rot += rot.item()
        row = {"epoch": epoch, "ce": tot_ce / steps_per_epoch, "rot": tot_rot / steps_per_epoch,
               "minutes": (time.time() - t0) / 60}
        if epoch % 10 == 0 or epoch == args.epochs:
            row["val_1shot_ncm"] = val_accuracy(embed(model, x_va), y_va)
            if row["val_1shot_ncm"] > best:
                best = row["val_1shot_ncm"]
                torch.save(model.state_dict(), OUT / "cifarfs_resnet12.pt")
        log.append(row)
        print(row, flush=True)
        pd.DataFrame(log).to_csv(METRICS / "cifarfs_train_log.csv", index=False)

    print(f"best val 1-shot NCM accuracy {best:.4f}", flush=True)
    save_features(model)


if __name__ == "__main__":
    main()
