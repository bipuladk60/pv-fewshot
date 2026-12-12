"""Is method A really better than method B, or is it luck?

Few-shot results have two layers of randomness:
  * which modules are in the test fold (5 folds; the bigger effect here),
  * which K cells were drawn as support (many episodes per fold).
Episodes inside one fold share the same query cells, so they are NOT
independent samples. Treating 500 episodes as 500 independent tests would
make every tiny difference look "significant".

So we use a two-level (hierarchical) bootstrap on PAIRED differences:
  1. for each fold and episode, diff = metric(A) - metric(B) on the SAME support set;
  2. repeat 10,000 times: resample the 5 folds with replacement, then resample
     episodes inside each chosen fold; average the diffs;
  3. the middle 95% of those averages is the confidence interval.
If the interval excludes 0, A and B differ beyond what fold and episode luck explain.
We also report in how many of the 5 folds A beat B (a plain, robust check).

Reference: Davison & Hinkley (1997), Bootstrap Methods, sec. 3.8 (hierarchical data).
"""

import numpy as np
import pandas as pd


def paired_differences(runs: pd.DataFrame, method_a: str, method_b: str, metric: str = "roc_auc",
                       keys=("split", "episode")) -> pd.DataFrame:
    """One row per (fold, episode) with metric(A) - metric(B). Rows must be paired by keys."""
    a = runs[runs["method"] == method_a].set_index(list(keys))[metric]
    b = runs[runs["method"] == method_b].set_index(list(keys))[metric]
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
    if len(joined) == 0:
        raise ValueError(f"no paired rows for {method_a} vs {method_b}")
    joined["diff"] = joined["a"] - joined["b"]
    return joined.reset_index()


def hierarchical_bootstrap(diffs: pd.DataFrame, n_boot: int = 10_000, seed: int = 0,
                           group: str = "split") -> dict:
    rng = np.random.default_rng(seed)
    groups = [g["diff"].to_numpy() for _, g in diffs.groupby(group)]
    n_g = len(groups)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        chosen = rng.integers(n_g, size=n_g)
        boots[i] = np.mean([rng.choice(groups[j], size=len(groups[j])).mean() for j in chosen])
    fold_means = np.array([g.mean() for g in groups])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean_diff": float(np.mean(fold_means)), "ci_low": float(lo), "ci_high": float(hi),
            "folds_a_better": int((fold_means > 0).sum()), "n_folds": n_g,
            "significant": bool(lo > 0 or hi < 0)}


def compare(runs: pd.DataFrame, pairs, metric: str = "roc_auc", by=("k",), n_boot: int = 10_000) -> pd.DataFrame:
    """Run hierarchical_bootstrap for each (method_a, method_b) pair within each `by` group."""
    out = []
    for key, sub in runs.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        for a, b in pairs:
            if not {a, b} <= set(sub["method"]):
                continue
            res = hierarchical_bootstrap(paired_differences(sub, a, b, metric), n_boot=n_boot)
            out.append({**dict(zip(by, key)), "method_a": a, "method_b": b, **res})
    return pd.DataFrame(out)
