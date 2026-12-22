"""Official Matbench 5-fold outer splits and leak-free inner validation splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedShuffleSplit, ShuffleSplit

OFFICIAL_KFOLD_PARAMS = {
    "n_splits": 5,
    "shuffle": True,
    "random_state": 18012019,
}

DEFAULT_VALIDATION_SUBSET = (
    Path(__file__).resolve().parents[2] / "data" / "matbench_v0.1_validation_subset.json"
)


@dataclass(frozen=True)
class FoldSplit:
    """Indices and IDs for one outer CV fold and its inner train/val partition."""

    fold: int
    outer_train_idx: np.ndarray
    outer_test_idx: np.ndarray
    inner_train_idx: np.ndarray
    inner_val_idx: np.ndarray


def build_outer_splits(
    dataset_name: str,
    df: pd.DataFrame,
    validation_subset_path: Path | None = DEFAULT_VALIDATION_SUBSET,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reproduce Matbench v0.1's 5-fold outer splits and verify against reference IDs."""
    kfold = KFold(**OFFICIAL_KFOLD_PARAMS)
    folds = [(np.asarray(tr, dtype=int), np.asarray(te, dtype=int)) for tr, te in kfold.split(df)]

    mbids = df["mbid"].tolist()
    if validation_subset_path is not None and validation_subset_path.exists():
        official = json.loads(validation_subset_path.read_text(encoding="utf-8"))
        expected_splits = official["splits"][dataset_name]
        for fold_idx, (tr, te) in enumerate(folds):
            exp = expected_splits[f"fold_{fold_idx}"]
            rep_train = [mbids[i] for i in tr]
            rep_test = [mbids[i] for i in te]
            if rep_train != exp["train"] or rep_test != exp["test"]:
                raise AssertionError(f"{dataset_name} fold_{fold_idx} failed Matbench reference check")

    for fold_idx, (tr, te) in enumerate(folds):
        if set(tr.tolist()) & set(te.tolist()):
            raise AssertionError(f"{dataset_name} fold_{fold_idx} has train/test index overlap")

    return folds


def make_inner_val_split(
    outer_train_idx: np.ndarray,
    targets: np.ndarray,
    val_fraction: float = 0.15,
    seed: int = 42,
    stratify_zero_gap: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically partition outer training indices into inner-train and inner-val.

    Never reads or touches outer test indices. For ``matbench_expt_gap``, stratifies
    on zero vs non-zero band gap so metals and semiconductors remain balanced.
    """
    if not (0.0 < val_fraction < 0.5):
        raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}")

    train_targets = targets[outer_train_idx]
    if stratify_zero_gap:
        is_metal = (train_targets == 0.0).astype(int)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        rel_tr, rel_val = next(splitter.split(outer_train_idx, is_metal))
    else:
        splitter = ShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        rel_tr, rel_val = next(splitter.split(outer_train_idx))

    inner_train = np.sort(outer_train_idx[rel_tr])
    inner_val = np.sort(outer_train_idx[rel_val])

    assert set(inner_train.tolist()).isdisjoint(set(inner_val.tolist()))
    assert set(inner_train.tolist()) | set(inner_val.tolist()) == set(outer_train_idx.tolist())
    return inner_train, inner_val


def build_cv_splits(
    dataset_name: str,
    df: pd.DataFrame,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> list[FoldSplit]:
    """Create all 5 outer + inner validation fold objects with strict disjointness checks."""
    outer_folds = build_outer_splits(dataset_name, df)
    targets = df["target"].to_numpy(dtype=float)
    stratify_zero = dataset_name == "matbench_expt_gap"

    splits: list[FoldSplit] = []
    for fold_idx, (outer_tr, outer_te) in enumerate(outer_folds):
        inner_tr, inner_val = make_inner_val_split(
            outer_train_idx=outer_tr,
            targets=targets,
            val_fraction=val_fraction,
            seed=seed + fold_idx,
            stratify_zero_gap=stratify_zero,
        )
        assert set(inner_tr.tolist()).isdisjoint(set(outer_te.tolist()))
        assert set(inner_val.tolist()).isdisjoint(set(outer_te.tolist()))
        splits.append(
            FoldSplit(
                fold=fold_idx,
                outer_train_idx=outer_tr,
                outer_test_idx=outer_te,
                inner_train_idx=inner_tr,
                inner_val_idx=inner_val,
            )
        )
    return splits
