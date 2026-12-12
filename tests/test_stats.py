import numpy as np
import pandas as pd

from src.stats import compare, hierarchical_bootstrap, paired_differences


def _runs(shift: float, noise: float = 0.05, n_folds: int = 5, n_ep: int = 50, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(n_folds):
        fold_level = rng.normal(0.7, 0.1)  # folds differ a lot, like ours
        for ep in range(n_ep):
            base = fold_level + rng.normal(0, noise)
            rows.append({"split": f"block_{f}", "episode": ep, "k": 5, "method": "B", "roc_auc": base})
            rows.append({"split": f"block_{f}", "episode": ep, "k": 5, "method": "A",
                         "roc_auc": base + shift + rng.normal(0, noise)})
    return pd.DataFrame(rows)


def test_pairing_removes_fold_variation():
    d = paired_differences(_runs(0.05), "A", "B")
    assert len(d) == 250
    assert abs(d["diff"].mean() - 0.05) < 0.02


def test_clear_difference_is_significant():
    res = hierarchical_bootstrap(paired_differences(_runs(0.05), "A", "B"), n_boot=2000)
    assert res["significant"] and res["ci_low"] > 0 and res["folds_a_better"] == 5


def test_no_difference_is_not_significant():
    res = hierarchical_bootstrap(paired_differences(_runs(0.0), "A", "B"), n_boot=2000)
    assert not res["significant"]


def test_compare_returns_one_row_per_pair_and_k():
    out = compare(_runs(0.02), [("A", "B")], n_boot=500)
    assert list(out.columns[:3]) == ["k", "method_a", "method_b"] and len(out) == 1
