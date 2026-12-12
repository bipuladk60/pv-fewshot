"""Tests for src/data.py.

Small hand-made inputs check the rules exactly; tests marked `needs_data`
run on the real ELPV labels and are skipped if the dataset is not downloaded.
"""

import numpy as np
import pandas as pd
import pytest

from src.data import (DATA_DIR, N_FOLDS, assign_block_folds, assign_block_split,
                      assign_random_split, choose_fold_seed, fold_imbalance, load_labels,
                      make_blocks, split_from_folds)

needs_data = pytest.mark.skipif(not (DATA_DIR / "labels.csv").exists(),
                                reason="ELPV dataset not downloaded")


# ---------- load_labels ----------

def test_load_labels_parses_space_separated_file(tmp_path):
    (tmp_path / "labels.csv").write_text(
        "images/cell0001.png  1.0                 mono\n"
        "images/cell0002.png  0.3333333333333333  poly\n"
        "images/cell0003.png  0.6666666666666666  poly\n"
        "images/cell0004.png  0.0                 mono\n"
    )
    df = load_labels(tmp_path)
    assert list(df["path"]) == [f"images/cell000{i}.png" for i in range(1, 5)]
    assert list(df["proba"]) == [1.0, 0.33, 0.67, 0.0]
    assert list(df["type"]) == ["mono", "poly", "poly", "mono"]
    assert list(df["index"]) == [0, 1, 2, 3]


def test_defective_means_probability_at_least_half(tmp_path):
    (tmp_path / "labels.csv").write_text(
        "a.png 0.0 mono\nb.png 0.3333333333333333 mono\n"
        "c.png 0.6666666666666666 mono\nd.png 1.0 mono\n"
    )
    assert list(load_labels(tmp_path)["defective"]) == [0, 0, 1, 1]


# ---------- make_blocks ----------

def test_blocks_never_mix_cell_types():
    types = pd.Series(["mono"] * 130 + ["poly"] * 70 + ["mono"] * 20)
    blocks = make_blocks(types, block_size=60)
    for b in np.unique(blocks):
        assert types[blocks == b].nunique() == 1


def test_blocks_are_contiguous_and_increasing():
    types = pd.Series(["mono"] * 200 + ["poly"] * 100)
    blocks = make_blocks(types, block_size=60)
    assert blocks[0] == 0
    assert np.all(np.diff(blocks) >= 0)  # never goes back
    assert np.all(np.diff(blocks) <= 1)  # no skipped numbers


def test_small_leftover_is_merged_into_previous_block():
    # 72 = 60 + 12; 12 < 30, so one block of 72
    blocks = make_blocks(pd.Series(["mono"] * 72), block_size=60)
    assert np.unique(blocks).tolist() == [0]


def test_large_leftover_becomes_its_own_block():
    # 714 = 11*60 + 54; 54 >= 30, so 12 blocks, the last one of 54 cells
    blocks = make_blocks(pd.Series(["poly"] * 714), block_size=60)
    sizes = np.bincount(blocks)
    assert len(sizes) == 12
    assert sizes[-1] == 54


def test_run_shorter_than_block_is_one_block():
    blocks = make_blocks(pd.Series(["mono"] * 48 + ["poly"] * 60), block_size=60)
    assert np.bincount(blocks).tolist() == [48, 60]


# ---------- splits (real data) ----------

# Whole blocks of ~60 cells cannot be balanced perfectly; these are the
# largest differences from the overall rate we accept for any split.
TOL_DEFECT = 0.05
TOL_MONO = 0.10

@pytest.fixture(scope="module")
def elpv():
    df = load_labels()
    df["block"] = make_blocks(df["type"])
    return df


@needs_data
def test_real_labels_have_expected_counts(elpv):
    assert len(elpv) == 2624
    assert elpv["defective"].sum() == 821


@needs_data
def test_real_data_gives_44_blocks(elpv):
    # The dataset README says the cells come from 44 modules.
    assert elpv["block"].nunique() == 44


@needs_data
def test_every_block_is_in_exactly_one_fold(elpv):
    fold = assign_block_folds(elpv, seed=0)
    assert set(fold.unique()) == set(range(N_FOLDS))
    assert (elpv.assign(fold=fold).groupby("block")["fold"].nunique() == 1).all()


def test_split_from_folds_rotates_test_and_val():
    fold = pd.Series([0, 1, 2, 3, 4, 0, 4])
    assert split_from_folds(fold, test_fold=0).tolist() == \
        ["test", "val", "train", "train", "train", "test", "train"]
    # last fold wraps around: test=4, val=0
    assert split_from_folds(fold, test_fold=4).tolist() == \
        ["val", "train", "train", "train", "test", "val", "test"]


@needs_data
def test_block_split_keeps_each_block_in_one_split(elpv):
    split = assign_block_split(elpv, seed=0)
    assert split.notna().all()
    assert (elpv.assign(split=split).groupby("block")["split"].nunique() == 1).all()


@needs_data
def test_block_split_is_reproducible(elpv):
    assert assign_block_split(elpv, seed=0).equals(assign_block_split(elpv, seed=0))
    assert not assign_block_split(elpv, seed=0).equals(assign_block_split(elpv, seed=1))


@pytest.fixture(scope="module")
def best_seed(elpv):
    return choose_fold_seed(elpv, n_candidates=1000)


def test_fold_imbalance_is_zero_for_perfect_folds():
    df = pd.DataFrame({"path": list("abcdefgh"),
                       "defective": [0, 1, 0, 1, 0, 1, 0, 1],
                       "type": ["mono", "mono", "poly", "poly"] * 2})
    assert fold_imbalance(df, pd.Series([0, 0, 0, 0, 1, 1, 1, 1])) == 0.0
    assert fold_imbalance(df, pd.Series([0, 0, 1, 1, 0, 0, 1, 1])) > 0.0


@needs_data
def test_chosen_seed_beats_default_seed(elpv, best_seed):
    assert fold_imbalance(elpv, assign_block_folds(elpv, seed=best_seed)) <= \
        fold_imbalance(elpv, assign_block_folds(elpv, seed=0))


@needs_data
@pytest.mark.parametrize("test_fold", range(N_FOLDS))
def test_every_fold_split_is_balanced(elpv, best_seed, test_fold):
    df = elpv.assign(split=assign_block_split(elpv, seed=best_seed, test_fold=test_fold))
    share = df["split"].value_counts(normalize=True)
    assert 0.15 <= share["test"] <= 0.25
    assert 0.15 <= share["val"] <= 0.25
    overall_defect = df["defective"].mean()
    overall_mono = (df["type"] == "mono").mean()
    for name in ("train", "val", "test"):
        part = df[df["split"] == name]
        assert abs(part["defective"].mean() - overall_defect) < TOL_DEFECT, name
        assert abs((part["type"] == "mono").mean() - overall_mono) < TOL_MONO, name


@needs_data
def test_random_split_is_stratified(elpv):
    df = elpv.assign(split=assign_random_split(elpv, seed=0))
    assert df["split"].notna().all()
    for name in ("train", "val", "test"):
        part = df[df["split"] == name]
        assert abs(part["defective"].mean() - df["defective"].mean()) < 0.01, name
