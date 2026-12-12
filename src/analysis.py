"""Collect all results into tables and figures for the README.

Outputs
  results/metrics/main_results.csv     every method on one table
  results/metrics/fewshot_table.csv    few-shot ROC AUC by K
  results/metrics/label_levels.csv     how the fine-tuned CNN treats p = 0, 1/3, 2/3, 1
  results/metrics/fold0_diagnostic.csv fold 0 with and without block 36 (post-hoc)
  results/figures/fewshot_curve.png    ROC AUC vs labels per class
  results/figures/leakage_gap.png      block split vs random split per method

Run from the project root (inside WSL), after all experiments:
  ~/venvs/pv-fewshot/bin/python -m src.analysis
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import ROOT, load_split

M = ROOT / "results/metrics"
FIG = ROOT / "results/figures"
PRED = ROOT / "results/predictions"
SEEDS = (0, 1, 2)
# Categorical palette (validated: lightness, chroma, colour-blind separation); fixed order.
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, TEXT = "#8a8a8a", "#222222"


def block_stats(runs: pd.DataFrame, metric: str = "roc_auc") -> tuple[float, float, float]:
    """(mean over the 5 block folds, std over folds, random-split value)."""
    blk = runs[runs["split"].str.startswith("block")].groupby("split")[metric].mean()
    rnd = runs.loc[runs["split"] == "random", metric]
    return blk.mean(), blk.std(ddof=1), (rnd.mean() if len(rnd) else np.nan)


def finetune_runs(tag: str = "resnet18") -> pd.DataFrame:
    """All seeds; per split the metric is averaged over seeds before fold statistics."""
    return pd.concat([pd.read_csv(M / f"finetune_{tag}_seed{s}_runs.csv").assign(seed=s) for s in SEEDS])


def main_table() -> pd.DataFrame:
    base = pd.read_csv(M / "baselines_runs.csv")
    probe = pd.read_csv(M / "linear_probe_runs.csv")
    ft = finetune_runs()
    entries = [
        ("Brightness only + logistic regression", "all", base[(base.features == "brightness") & (base.model == "logreg")]),
        ("LBP + logistic regression", "all", base[(base.features == "lbp") & (base.model == "logreg")]),
        ("LBP+HOG + RBF SVM", "all", base[(base.features == "lbp+hog") & (base.model == "svm_rbf")]),
        ("Random-weight ResNet-18 features + logistic regression", "all", probe[probe.features == "resnet18_random"]),
        ("ImageNet ResNet-50 features + logistic regression", "all", probe[probe.features == "resnet50"]),
        ("ImageNet ResNet-18 features + logistic regression", "all", probe[probe.features == "resnet18"]),
        ("Fine-tuned ResNet-18 (3 seeds)", "all", ft),
        ("ImageNet ResNet-18 features, brightness removed + logistic regression", "all",
         probe[probe.features == "resnet18_pinorm"]),
        ("Fine-tuned ResNet-18, brightness removed (3 seeds)", "all",
         finetune_runs("resnet18_pinorm") if (M / "finetune_resnet18_pinorm_seed2_runs.csv").exists() else None),
    ]
    rows = []
    for name, labels, r in entries:
        if r is None or len(r) == 0:
            print(f"(skipped, no results yet: {name})")
            continue
        rec = {"method": name, "training_labels": labels}
        for metric in ("roc_auc", "pr_auc", "balanced_accuracy", "f1"):
            mean, std, rnd = block_stats(r, metric)
            rec[f"{metric}_block_mean"], rec[f"{metric}_block_std"], rec[f"{metric}_random"] = mean, std, rnd
        rows.append(rec)
    seed_spread = ft[ft.split.str.startswith("block")].groupby("split")["roc_auc"].std(ddof=1).mean()
    print(f"Fine-tune: average seed-to-seed std of test AUC within a fold = {seed_spread:.3f}")
    return pd.DataFrame(rows)


def fewshot_table() -> pd.DataFrame:
    fs = pd.read_csv(M / "fewshot_runs.csv.gz")
    ft = pd.concat([pd.read_csv(f) for f in sorted(M.glob("fewshot_finetune*_runs.csv"))])
    allr = pd.concat([fs, ft])
    out = []
    for (f, m, k), g in allr.groupby(["features", "method", "k"]):
        fold = g.groupby("split")[["roc_auc", "balanced_accuracy"]].mean()
        out.append({"features": f, "method": m, "k": k, "episodes_per_fold": len(g) // g["split"].nunique(),
                    "roc_auc_mean": fold["roc_auc"].mean(), "roc_auc_fold_std": fold["roc_auc"].std(ddof=1),
                    "roc_auc_episode_std": g["roc_auc"].std(ddof=1),
                    "balanced_accuracy_mean": fold["balanced_accuracy"].mean()})
    return pd.DataFrame(out)


def label_levels() -> pd.DataFrame:
    """For each defect-probability level: share of cells the fine-tuned CNN flags as defective."""
    preds = pd.concat([pd.read_csv(PRED / f"finetune_resnet18_seed{s}.csv").assign(seed=s) for s in SEEDS])
    preds = preds[preds.split.str.startswith("block")]
    preds["flagged"] = preds["score"] >= preds["threshold"]
    t = (preds.groupby(["proba_label", "type"])
              .agg(cells=("path", "nunique"), mean_score=("score", "mean"), flagged_share=("flagged", "mean"))
              .reset_index())
    return t.round(3)


def fold0_diagnostic() -> pd.DataFrame:
    """POST-HOC look at fold 0: AUC with and without block 36 (the busbar-less 72-cell module).
    This does not replace the main result; it explains it."""
    blocks = load_split("block")[["path", "block"]]
    rows = []
    for s in SEEDS:
        p = pd.read_csv(PRED / f"finetune_resnet18_seed{s}.csv").merge(blocks, on="path")
        p = p[p.split == "block_0"]
        no36 = p[p.block != 36]
        rows.append({"seed": s, "auc_fold0": roc_auc_score(p.defective, p.score),
                     "auc_fold0_without_block36": roc_auc_score(no36.defective, no36.score),
                     "block36_cells": int((p.block == 36).sum()),
                     "block36_defective": int(p[p.block == 36].defective.sum()),
                     "block36_mean_score_functional": p[(p.block == 36) & (p.defective == 0)].score.mean()})
    return pd.DataFrame(rows).round(3)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def plot_fewshot(fst: pd.DataFrame, main: pd.DataFrame) -> None:
    series = [  # (features, method, label, colour, marker) in fixed palette order
        ("brightness", "logreg_std", "Brightness only (1 number)", C1, "o"),
        ("resnet18", "logreg", "ResNet-18 features + logistic regression", C2, "s"),
        ("resnet18", "proto_cl2n", "ResNet-18 features + prototypes (CL2N)", C3, "D"),
        ("resnet18", "finetune", "Fine-tuned ResNet-18", C4, "^"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for f, m, label, c, mk in series:
        d = fst[(fst.features == f) & (fst.method == m)].sort_values("k")
        ax.errorbar(d.k, d.roc_auc_mean, yerr=d.roc_auc_fold_std, color=c, marker=mk, ms=6, lw=2,
                    capsize=3, elinewidth=1, label=label)
    full = main.set_index("method")
    for name, short in [("Fine-tuned ResNet-18 (3 seeds)", "fine-tuned ResNet-18, all ~1,000 training labels")]:
        v = full.loc[name, "roc_auc_block_mean"]
        ax.axhline(v, color=GRAY, ls="--", lw=1)
        ax.text(0.85, v + 0.004, f"{short}: {v:.3f}", fontsize=7.5, color=TEXT)
    ax.axhline(0.5, color=GRAY, ls=":", lw=1)
    ax.text(0.85, 0.505, "guessing: 0.5", fontsize=7.5, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax.set_xlim(0.8, 70)
    ax.set_ylim(0.45, 0.9)
    ax.set_xlabel("Labelled cells per class (K)", fontsize=9, color=TEXT)
    ax.set_ylabel("Test ROC AUC (module-level folds)", fontsize=9, color=TEXT)
    ax.set_title("Defect detection ROC AUC vs number of labelled cells per class", fontsize=10, color=TEXT)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.text(0.01, 0.01, "Mean over 5 module-level test folds; bars = std across folds. "
             "200 episodes per fold (fine-tuning: 10). Fine-tuning not run for K = 1, 2.",
             fontsize=7, color=TEXT)
    style(ax)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fewshot_curve.png", dpi=150)
    plt.close(fig)


def plot_leakage(main: pd.DataFrame) -> None:
    d = main.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    y = np.arange(len(d))
    for i, r in d.iterrows():
        ax.plot([r.roc_auc_block_mean, r.roc_auc_random], [i, i], color="#cfcfcf", lw=2, zorder=1)
        ax.text(r.roc_auc_random + 0.006, i, f"+{r.roc_auc_random - r.roc_auc_block_mean:.3f}",
                va="center", fontsize=7.5, color=TEXT)
    ax.scatter(d.roc_auc_block_mean, y, color=C1, s=45, zorder=2, label="Module-level block split (honest)",
               edgecolor="white", linewidth=1.5)
    ax.scatter(d.roc_auc_random, y, color=C2, s=45, marker="s", zorder=2, label="Random cell split (leaky)",
               edgecolor="white", linewidth=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels(d.method, fontsize=7.5)
    ax.set_xlim(0.7, 1.0)
    ax.set_xlabel("Test ROC AUC", fontsize=9, color=TEXT)
    ax.set_title("Test ROC AUC: module-level split vs random cell split", fontsize=10, color=TEXT, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    style(ax)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.grid(axis="y", visible=False)
    fig.text(0.01, 0.01, "Block = mean over 5 folds. Numbers = AUC added by the leaky split.", fontsize=7, color=TEXT)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "leakage_gap.png", dpi=150)
    plt.close(fig)


def plot_cross_type() -> None:
    """New-cell-type transfer with DINOv2 features: few-shot on the new type vs transferring the old one."""
    path = M / "cross_type_summary.csv"
    if not path.exists():
        return
    s = pd.read_csv(path)
    series = [  # (features, method, label, colour, marker)
        ("imagenet", "brightness", "Brightness only (K new labels)", C1, "o"),
        ("dinov2_vitb14", "proto", "DINOv2 prototypes (K new labels only)", C2, "s"),
        ("dinov2_vitb14", "map_proto", "DINOv2 MAP prototypes (prior from old type)", C3, "D"),
        ("dinov2_vitb14", "map_logreg_lam0.1", "DINOv2 MAP classifier (old-type classifier as prior)", C4, "^"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for ax, direction, title in zip(axes, ["poly->mono", "mono->poly"],
                                    ["Learn on poly, adapt to mono", "Learn on mono, adapt to poly"]):
        d = s[s.direction == direction]
        for f, m, label, c, mk in series:
            r = d[(d.features == f) & (d.method == m)].sort_values("k")
            ax.errorbar(r.k, r.roc_auc_mean, yerr=r.roc_auc_fold_std, color=c, marker=mk, ms=6, lw=2,
                        capsize=3, elinewidth=1, label=label)
        z = d[(d.features == "dinov2_vitb14") & (d.method == "base_only")].roc_auc_mean.iloc[0]
        ax.axhline(z, color=GRAY, ls="--", lw=1)
        ax.text(1.0, z - 0.022, f"old-type classifier, 0 new labels: {z:.3f}", fontsize=7.5, color=TEXT)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20])
        ax.set_xticklabels(["1", "2", "5", "10", "20"])
        ax.set_xlabel("Labelled cells per class of the new type (K)", fontsize=9, color=TEXT)
        ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
        style(ax)
    axes[0].set_ylabel("Test ROC AUC on the new type", fontsize=9, color=TEXT)
    axes[0].set_ylim(0.55, 1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.04))
    fig.suptitle("New cell type with few labels: ROC AUC by method (DINOv2 ViT-B features)", fontsize=10, color=TEXT)
    fig.text(0.01, 0.005, "Mean over 5 module-level folds, 100 paired episodes each; bars = std across folds.",
             fontsize=7, color=TEXT)
    fig.tight_layout(rect=(0, 0.16, 1, 0.95))
    fig.savefig(FIG / "cross_type_dinov2.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plot_cross_type()
    main_t = main_table()
    main_t.to_csv(M / "main_results.csv", index=False)
    fst = fewshot_table()
    fst.to_csv(M / "fewshot_table.csv", index=False)
    lv = label_levels()
    lv.to_csv(M / "label_levels.csv", index=False)
    f0 = fold0_diagnostic()
    f0.to_csv(M / "fold0_diagnostic.csv", index=False)
    plot_fewshot(fst, main_t)
    plot_leakage(main_t)
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 200):
        print(main_t[["method", "roc_auc_block_mean", "roc_auc_block_std", "roc_auc_random",
                      "pr_auc_block_mean", "balanced_accuracy_block_mean", "f1_block_mean"]].round(3).to_string(index=False))
        piv = fst.pivot_table(index=["features", "method"], columns="k", values="roc_auc_mean").round(3)
        print(piv)
        print(lv.to_string(index=False))
        print(f0.to_string(index=False))


if __name__ == "__main__":
    main()
