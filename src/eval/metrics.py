"""Regression evaluation metrics and cross-validation aggregation."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 on 1D arrays in original target units."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(math.sqrt(mean_squared_error(yt, yp))),
        "r2": float(r2_score(yt, yp)),
    }


def aggregate_fold_metrics(
    fold_results: Iterable[dict[str, float]],
    keys: tuple[str, ...] = ("mae", "rmse", "r2"),
) -> dict[str, dict[str, float]]:
    """Compute mean and sample std (ddof=1) across folds for each metric."""
    rows = list(fold_results)
    if not rows:
        raise ValueError("Cannot aggregate empty fold_results")

    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1 if len(vals) > 1 else 0)),
        }
    return summary
