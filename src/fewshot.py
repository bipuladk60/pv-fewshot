"""Few-shot experiments: what if only K labelled cells per class are available?

One "episode":
  1. from the TRAINING fold, draw K defective and K functional cells at
     random: the support set (the only labels the method may use);
  2. classify EVERY cell of the TEST fold (the query set; other modules);
  3. compute ROC AUC, PR AUC, balanced accuracy and F1.
Repeated for many random episodes, for each of the 5 block folds, so we
can report an average and its uncertainty.

Methods on frozen embeddings (src/extract_features.py):
  proto        prototype = mean support embedding of each class; a query
               belongs to the nearer prototype (Euclidean distance).
               Prototypical Networks (Snell et al. 2017) at test time.
  proto_cl2n   same, after SimpleShot's "CL2N" (Wang et al. 2019):
               subtract a mean feature, then scale every vector to length 1.
               Our mean = embeddings of the training fold WITHOUT labels
               (unlabelled images are cheap; test images are never used).
  logreg       logistic regression on the CL2N support embeddings
               (a "linear probe"; Chen et al. 2019's Baseline idea).
Non-neural comparison: logistic regression on LBP+HOG with K shots.

No validation labels are used (that would be more than K labels), so the
decision threshold is the method's natural one: nearer prototype, or
probability 0.5 for logistic regression trained on a balanced support set.

Run from the project root (inside WSL):
  ~/venvs/pv-fewshot/bin/python -m src.fewshot
"""

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

from src.backbones import BACKBONES, MODERN_BACKBONES
from src.data import load_split
from src.evaluation import METRICS_DIR, iter_splits
from src.extract_features import load_embeddings
from src.features_classic import FEATURE_DIR

K_VALUES = (1, 2, 5, 10, 20, 50)
N_EPISODES = 200
SEED = 0


def sample_support(y_pool: np.ndarray, pool_idx: np.ndarray, k: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """K random defective + K random functional positions from the pool."""
    pos = rng.choice(pool_idx[y_pool == 1], size=k, replace=False)
    neg = rng.choice(pool_idx[y_pool == 0], size=k, replace=False)
    return np.concatenate([pos, neg]), np.array([1] * k + [0] * k)


def cl2n(x: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Centre, then L2-normalise each row."""
    z = x - mean
    return z / np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-12)


def prototype_scores(support: np.ndarray, y_support: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Score = squared distance to functional prototype - squared distance to defective prototype.

    Positive -> closer to the defective prototype.
    """
    p_def = support[y_support == 1].mean(axis=0)
    p_fun = support[y_support == 0].mean(axis=0)
    d_def = ((query - p_def) ** 2).sum(axis=1)
    d_fun = ((query - p_fun) ** 2).sum(axis=1)
    return d_fun - d_def


def logreg_scores(support, y_support, query) -> np.ndarray:
    """Log-odds of 'defective' from a logistic regression fitted on the support set."""
    clf = LogisticRegression(alpha=1.0, max_iter=2000).fit(support, y_support)  # alpha = 1/C
    return clf.decision_function(query)


def episode_metrics(y_query: np.ndarray, score: np.ndarray) -> dict:
    pred = (score > 0).astype(int)  # natural threshold for both methods
    return {"roc_auc": roc_auc_score(y_query, score),
            "pr_auc": average_precision_score(y_query, score),
            "balanced_accuracy": balanced_accuracy_score(y_query, pred),
            "f1": f1_score(y_query, pred, zero_division=0)}


def standardize_with_pool(x, pool_idx):
    mu = x[pool_idx].mean(axis=0)
    sd = x[pool_idx].std(axis=0).clip(min=1e-6)
    return (x - mu) / sd


def run_feature_set(name: str, x_or_fn, methods, rows: list, n_episodes: int, k_values) -> None:
    """x_or_fn: one feature matrix for all folds, or a function fold -> matrix (per-fold features
    such as self-supervised pretraining that excluded that fold's images)."""
    for split_name, tab, tr, va, te in iter_splits(include_random=False):
        x = x_or_fn(int(split_name[-1])) if callable(x_or_fn) else x_or_fn
        y = tab["defective"].to_numpy()
        pool = np.concatenate([tr, va])  # all non-test cells may be drawn as support
        y_pool = y[pool]
        x_cl2n = cl2n(x, x[pool].mean(axis=0))
        x_std = standardize_with_pool(x, pool)
        for k in k_values:
            # Same seed for every method/backbone: identical support sets -> paired comparison.
            rng = np.random.default_rng([SEED, int(split_name[-1]), k])
            for ep in range(n_episodes):
                s_idx, y_s = sample_support(y_pool, pool, k, rng)
                for method in methods:
                    if method == "proto":
                        sc = prototype_scores(x[s_idx], y_s, x[te])
                    elif method == "proto_cl2n":
                        sc = prototype_scores(x_cl2n[s_idx], y_s, x_cl2n[te])
                    elif method == "logreg":
                        sc = logreg_scores(x_cl2n[s_idx], y_s, x_cl2n[te])
                    elif method == "logreg_std":
                        sc = logreg_scores(x_std[s_idx], y_s, x_std[te])
                    rows.append({"features": name, "method": method, "split": split_name, "k": k,
                                 "episode": ep, **episode_metrics(y[te], sc)})


def summarize_fewshot(runs: pd.DataFrame) -> pd.DataFrame:
    """Per (features, method, k): mean over folds of the per-fold episode mean,
    std across the 5 fold means, and a 95% interval over all episodes."""
    out = []
    for (f, m, k), g in runs.groupby(["features", "method", "k"]):
        rec = {"features": f, "method": m, "k": k, "episodes": len(g)}
        for metric in ("roc_auc", "pr_auc", "balanced_accuracy", "f1"):
            fold_means = g.groupby("split")[metric].mean()
            rec[f"{metric}_mean"] = fold_means.mean()
            rec[f"{metric}_fold_std"] = fold_means.std(ddof=1)
            rec[f"{metric}_ci95"] = 1.96 * g[metric].std(ddof=1) / np.sqrt(len(g))
        out.append(rec)
    return pd.DataFrame(out)


def feature_sets():
    """Yield (name, feature matrix, methods). Hand-crafted sets use standardised logistic regression."""
    for name in BACKBONES:
        yield name, load_embeddings(name), ["proto", "proto_cl2n", "logreg"]
    yield "lbp+hog", np.hstack([np.load(FEATURE_DIR / "lbp.npy"), np.load(FEATURE_DIR / "hog.npy")]), ["logreg_std"]
    # Controls for the brightness shortcut: how far do 1 or 5 intensity numbers get with K labels?
    yield "brightness", np.load(FEATURE_DIR / "brightness.npy"), ["logreg_std"]
    yield "intensity_stats", np.load(FEATURE_DIR / "intensity_stats.npy"), ["logreg_std"]
    # Self-supervised pretraining on EL images (src/ssl_pretrain.py): one encoder per fold.
    if all((FEATURE_DIR / f"ssl_fold{f}.npy").exists() for f in range(5)):
        yield "ssl_resnet18", (lambda f: np.load(FEATURE_DIR / f"ssl_fold{f}.npy")), ["proto", "proto_cl2n", "logreg"]
    # Modern foundation models (src/backbones.MODERN_BACKBONES), if extracted.
    for name in MODERN_BACKBONES:
        if (FEATURE_DIR / f"{name}.npy").exists():
            yield name, load_embeddings(name), ["proto", "proto_cl2n", "logreg"]
    # Brightness removed before the network (src/torch_data.normalize_per_image).
    for name in ("resnet18_pinorm", "resnet50_pinorm"):
        if (FEATURE_DIR / f"{name}.npy").exists():
            yield name, load_embeddings(name), ["proto", "proto_cl2n", "logreg"]
    # Does the network add information on top of brightness? Both inputs, standardised.
    if (FEATURE_DIR / "resnet18_pinorm.npy").exists():
        yield ("resnet18_pinorm+brightness",
               np.hstack([load_embeddings("resnet18_pinorm"), np.load(FEATURE_DIR / "brightness.npy")]),
               ["logreg_std"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="run only these feature sets and merge them into the saved runs")
    args = ap.parse_args()

    rows: list = []
    t0 = time.time()
    for name, x, methods in feature_sets():
        if args.only and name not in args.only:
            continue
        run_feature_set(name, x, methods, rows, N_EPISODES, K_VALUES)
        print(f"{name:16s} done ({time.time() - t0:.0f}s)")

    runs = pd.DataFrame(rows)
    out = METRICS_DIR / "fewshot_runs.csv.gz"
    if args.only and out.exists():  # replace those feature sets, keep the rest
        old = pd.read_csv(out)
        runs = pd.concat([old[~old["features"].isin(args.only)], runs], ignore_index=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out, index=False)
    summary = summarize_fewshot(runs)
    summary.to_csv(METRICS_DIR / "fewshot_summary.csv", index=False)
    cols = ["features", "method", "k", "roc_auc_mean", "roc_auc_fold_std", "balanced_accuracy_mean"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    load_split("block")  # fail early if splits are missing
    main()
