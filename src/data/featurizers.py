"""Composition featurization: Magpie tabular features, Mat2Vec embeddings, and padded tensors."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition

DEFAULT_MAT2VEC_PATH = Path(__file__).resolve().parents[2] / "data" / "mat2vec.csv"
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"


def compute_magpie_features(
    df: pd.DataFrame,
    dataset_name: str | None = None,
    use_cache: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Compute row-independent 132-d Magpie features without imputing NaNs globally.

    Missing values (if any) are intentionally left as NaN so ``FeatureScaler``
    fits imputation statistics strictly on each training fold.
    """
    cache_file = (
        PROCESSED_DIR / f"{dataset_name}_magpie.npz"
        if use_cache and dataset_name is not None
        else None
    )
    if cache_file is not None and cache_file.exists():
        loaded = np.load(cache_file, allow_pickle=False)
        return loaded["X"], loaded["feature_names"].tolist()

    ep = ElementProperty.from_preset("magpie", impute_nan=False)
    feature_names = list(ep.feature_labels())
    comps = [Composition(dict(pairs)) for pairs in df["pairs"]]
    X = np.asarray(ep.featurize_many(comps, ignore_errors=False), dtype=np.float64)

    if X.shape != (len(df), len(feature_names)):
        raise RuntimeError(f"Unexpected Magpie shape {X.shape}")

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, X=X, feature_names=np.asarray(feature_names))

    return X, feature_names


def load_mat2vec_matrix(csv_path: Path = DEFAULT_MAT2VEC_PATH) -> torch.Tensor:
    """Load 200-d Mat2Vec element embeddings indexed by atomic number Z (0 = padding)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing mat2vec embedding table at {csv_path}")

    df = pd.read_csv(csv_path, index_col=0)
    values = df.to_numpy(dtype=np.float32)
    if values.shape != (118, 200):
        raise ValueError(f"Expected (118, 200) mat2vec matrix, got {values.shape}")

    pad_row = np.zeros((1, values.shape[1]), dtype=np.float32)
    full = np.vstack([pad_row, values])
    return torch.from_numpy(full)


def formulas_to_tensors(
    atomic_numbers_list: Sequence[Sequence[int]],
    fractions_list: Sequence[Sequence[float]],
    max_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert variable-length (Z, fraction) lists into padded PyTorch tensors.

    Returns:
        elem_ids: LongTensor of shape (N, L_max) with 0 for padding and Z in 1..118.
        fracs: FloatTensor of shape (N, L_max) with 0.0 for padding.
        pad_mask: BoolTensor of shape (N, L_max) where True marks padded slots.
    """
    n_samples = len(atomic_numbers_list)
    if n_samples != len(fractions_list):
        raise ValueError("atomic_numbers_list and fractions_list must have equal length")
    if n_samples == 0:
        raise ValueError("Cannot tensorize empty batch")

    inferred_max = max(len(z_seq) for z_seq in atomic_numbers_list)
    seq_len = max(inferred_max, max_len or 0)

    elem_ids = torch.zeros((n_samples, seq_len), dtype=torch.long)
    fracs = torch.zeros((n_samples, seq_len), dtype=torch.float32)
    pad_mask = torch.ones((n_samples, seq_len), dtype=torch.bool)

    for i, (zs, fs) in enumerate(zip(atomic_numbers_list, fractions_list)):
        k = len(zs)
        if k == 0 or k != len(fs):
            raise ValueError(f"Invalid element/fraction sequence at index {i}")
        elem_ids[i, :k] = torch.as_tensor(zs, dtype=torch.long)
        fracs[i, :k] = torch.as_tensor(fs, dtype=torch.float32)
        pad_mask[i, :k] = False

    return elem_ids, fracs, pad_mask
