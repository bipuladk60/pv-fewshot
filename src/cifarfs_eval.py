"""Evaluate PT+MAP and simpler baselines on CIFAR-FS novel classes.

Standard protocol (as in the PT+MAP paper): 5-way episodes from the 20 test
classes, 1 or 5 labelled images per class (shots), 15 unlabelled queries
per class, 10,000 random episodes; report mean accuracy and the 95%
interval 1.96 * std / sqrt(10,000). Every method sees the SAME episodes,
so differences between methods are paired.

Methods on frozen ResNet-12 features (src/cifarfs_train.py):
  ncm          L2-normalise, nearest class mean (inductive)
  cl2n_ncm     SimpleShot: subtract the mean BASE-class feature, L2, NCM (inductive)
  pt_ncm       power transform, subtract the PT'd base mean, L2, NCM (inductive)
  pt_map       the full official pipeline (transductive: uses all queries
               together and assumes 15 queries per class)

Stress test of the balanced-classes assumption (our addition). Real defect
data is not balanced (ELPV: ~27% defective). Here each episode still has
75 queries, but the per-class counts are drawn from a Dirichlet-multinomial
(concentration 2, at least 1 per class), e.g. 31/22/12/7/3. We compare
  pt_ncm               inductive, does not care about balance
  pt_map               still assumes 15 per class (as published)
  pt_map_oracle_counts told the true counts (not available in practice;
                       shows how much of the loss is due to the assumption)

Run (inside WSL) after training:
  ~/venvs/pv-fewshot/bin/python -m src.cifarfs_eval
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.cifarfs import load_split
from src.ptmap import map_probas, ncm_predict, power_transform, pt_map_predict

ROOT = Path(__file__).resolve().parent.parent
FEATS = ROOT / "data" / "processed"
METRICS = ROOT / "results" / "metrics"
N_WAYS, N_QUERIES, N_RUNS = 5, 15, 10_000
CHUNK = 1000

# Published PT+MAP numbers (README of github.com/yhu01/PT-MAP; WRN-28-10 S2M2_R backbone).
PAPER = {1: 87.69, 5: 90.68}


def sample(y: np.ndarray, n_runs: int, n_shot: int, counts: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Episodes with counts[r, w] queries for way w; supports first (class-major), then queries."""
    classes = np.unique(y)
    by_class = {c: np.flatnonzero(y == c) for c in classes}
    width = n_shot * N_WAYS + int(counts[0].sum())
    idx = np.empty((n_runs, width), dtype=np.int64)
    lab = np.empty_like(idx)
    for r in range(n_runs):
        chosen = rng.choice(classes, size=N_WAYS, replace=False)
        sup, qry, qlab = [], [], []
        for w, c in enumerate(chosen):
            pick = rng.choice(by_class[c], size=n_shot + counts[r, w], replace=False)
            sup.append(pick[:n_shot]); qry.append(pick[n_shot:]); qlab.append(np.full(counts[r, w], w))
        idx[r] = np.concatenate(sup + qry)
        lab[r] = np.concatenate([np.full(n_shot, w) for w in range(N_WAYS)] + qlab)
    return idx, lab


def imbalanced_counts(n_runs: int, rng, total: int = N_WAYS * N_QUERIES, conc: float = 2.0) -> np.ndarray:
    out = np.empty((n_runs, N_WAYS), dtype=np.int64)
    for r in range(n_runs):
        c = rng.multinomial(total - N_WAYS, rng.dirichlet(np.full(N_WAYS, conc))) + 1
        out[r] = c
    return out


def run_methods(feats: np.ndarray, base_mean_raw: np.ndarray, base_mean_pt: np.ndarray,
                idx: np.ndarray, lab: np.ndarray, n_shot: int, counts: np.ndarray, balanced: bool) -> dict:
    n_lab = n_shot * N_WAYS
    res = {}
    for s in range(0, len(idx), CHUNK):
        x = torch.from_numpy(feats[idx[s:s + CHUNK]]).cuda().double()
        y = torch.from_numpy(lab[s:s + CHUNK]).cuda()
        yl, yq = y[:, :n_lab], y[:, n_lab:]
        out = {}
        if balanced:
            z = x / x.norm(dim=-1, keepdim=True)
            out["ncm"] = ncm_predict(z, yl, N_WAYS)
            z = x - torch.from_numpy(base_mean_raw).cuda()
            out["cl2n_ncm"] = ncm_predict(z / z.norm(dim=-1, keepdim=True), yl, N_WAYS)
        z = power_transform(x) - torch.from_numpy(base_mean_pt).cuda()
        out["pt_ncm"] = ncm_predict(z / z.norm(dim=-1, keepdim=True), yl, N_WAYS)
        out["pt_map"] = pt_map_predict(x, yl, N_WAYS)
        if not balanced:
            c = torch.from_numpy(counts[s:s + CHUNK]).cuda().double()
            out["pt_map_oracle_counts"] = pt_map_predict(x, yl, N_WAYS, col_sums=c)
        for m, pred in out.items():
            res.setdefault(m, []).append((pred == yq).double().mean(1).cpu().numpy())
    return {m: np.concatenate(v) for m, v in res.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=N_RUNS)
    args = ap.parse_args()

    feats = np.load(FEATS / "cifarfs_feats_test.npy").astype(np.float64)
    base = np.load(FEATS / "cifarfs_feats_train.npy").astype(np.float64)
    _, y, _ = load_split("test")
    base_mean_raw = base.mean(0)
    base_mean_pt = power_transform(torch.from_numpy(base)).mean(0).numpy()

    rows = []
    for setting in ("balanced", "imbalanced"):
        for n_shot in (1, 5):
            rng = np.random.default_rng(1000 * n_shot + (setting == "imbalanced"))
            counts = (np.full((args.runs, N_WAYS), N_QUERIES) if setting == "balanced"
                      else imbalanced_counts(args.runs, rng))
            idx, lab = sample(y, args.runs, n_shot, counts, rng)
            accs = run_methods(feats, base_mean_raw, base_mean_pt, idx, lab, n_shot, counts,
                               balanced=setting == "balanced")
            for m, a in accs.items():
                rows.append(pd.DataFrame({"setting": setting, "shot": n_shot, "method": m,
                                          "episode": np.arange(len(a)), "acc": a}))
                print(f"{setting:10s} {n_shot}-shot {m:22s} {100 * a.mean():.2f} "
                      f"+- {196 * a.std() / np.sqrt(len(a)):.2f}", flush=True)
    runs = pd.concat(rows)
    runs.to_csv(METRICS / "cifarfs_ptmap_runs.csv.gz", index=False)
    summary = (runs.groupby(["setting", "shot", "method"])["acc"]
               .agg(acc=lambda a: 100 * a.mean(), ci95=lambda a: 196 * a.std() / np.sqrt(len(a)))
               .reset_index())
    summary["paper_pt_map_wrn"] = np.where((summary["method"] == "pt_map") & (summary["setting"] == "balanced"),
                                           summary["shot"].map(PAPER), np.nan)
    summary.round(2).to_csv(METRICS / "cifarfs_ptmap_summary.csv", index=False)

    # paired differences (same episodes): mean and 95% interval
    diffs = []
    pairs = [("pt_ncm", "ncm"), ("pt_ncm", "cl2n_ncm"), ("pt_map", "pt_ncm"),
             ("pt_map_oracle_counts", "pt_map")]
    for (setting, shot), sub in runs.groupby(["setting", "shot"]):
        wide = sub.pivot(index="episode", columns="method", values="acc")
        for a, b in pairs:
            if a in wide and b in wide:
                d = 100 * (wide[a] - wide[b])
                diffs.append({"setting": setting, "shot": shot, "a": a, "b": b, "mean_diff": d.mean(),
                              "ci95": 1.96 * d.std() / np.sqrt(len(d)), "a_better_frac": (d > 0).mean(),
                              "b_better_frac": (d < 0).mean()})
    pd.DataFrame(diffs).round(3).to_csv(METRICS / "cifarfs_ptmap_differences.csv", index=False)
    print(pd.DataFrame(diffs).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
