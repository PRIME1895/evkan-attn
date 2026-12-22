"""Leak-free target and feature scalers fit strictly on training subsets."""

from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class TargetScaler:
    """Standardize 1D regression targets and analytically unscale means, stds, and variances."""

    def __init__(self) -> None:
        self.mean_: float | None = None
        self.std_: float | None = None

    def fit(self, y_train: np.ndarray) -> TargetScaler:
        """Fit mean and population standard deviation on training targets only."""
        arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            raise ValueError("Cannot fit TargetScaler on empty array")
        self.mean_ = float(np.mean(arr))
        std = float(np.std(arr))
        self.std_ = std if std > 1e-12 else 1.0
        return self

    def _require_fitted(self) -> tuple[float, float]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("TargetScaler must be fitted before calling transform/unscale")
        return self.mean_, self.std_

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Standardize target values using training mean and std."""
        mean, std = self._require_fitted()
        return (np.asarray(y, dtype=np.float64) - mean) / std

    def fit_transform(self, y_train: np.ndarray) -> np.ndarray:
        """Fit on training targets and return standardized values."""
        return self.fit(y_train).transform(y_train)

    def inverse_transform(self, y_scaled: np.ndarray) -> np.ndarray:
        """Convert standardized predictions back to original target units."""
        mean, std = self._require_fitted()
        return np.asarray(y_scaled, dtype=np.float64) * std + mean

    def unscale_std(self, std_scaled: np.ndarray) -> np.ndarray:
        """Scale standard deviations from standardized space to target units."""
        _, std = self._require_fitted()
        return np.asarray(std_scaled, dtype=np.float64) * std

    def unscale_variance(self, var_scaled: np.ndarray) -> np.ndarray:
        """Scale variances by std^2 from standardized space to target units^2."""
        _, std = self._require_fitted()
        return np.asarray(var_scaled, dtype=np.float64) * (std**2)

    def state_dict(self) -> dict[str, float]:
        """Serialize fitted scaler parameters for checkpoint reproducibility."""
        mean, std = self._require_fitted()
        return {"mean": mean, "std": std}

    @classmethod
    def from_state_dict(cls, state: dict[str, float]) -> TargetScaler:
        """Restore a fitted TargetScaler from saved parameters."""
        scaler = cls()
        scaler.mean_ = float(state["mean"])
        scaler.std_ = float(state["std"])
        return scaler


class FeatureScaler:
    """Leak-free imputer + standardizer for tabular composition descriptors."""

    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="mean")
        self.scaler = StandardScaler()
        self.is_fitted_: bool = False

    def fit(self, X_train: np.ndarray) -> FeatureScaler:
        """Fit imputer and standard scaler strictly on training features."""
        X_arr = np.asarray(X_train, dtype=np.float64)
        X_imp = self.imputer.fit_transform(X_arr)
        self.scaler.fit(X_imp)
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Impute and standardize features using training statistics only."""
        if not self.is_fitted_:
            raise RuntimeError("FeatureScaler must be fitted before transform")
        X_arr = np.asarray(X, dtype=np.float64)
        return self.scaler.transform(self.imputer.transform(X_arr))

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        """Fit on training features and return transformed training matrix."""
        return self.fit(X_train).transform(X_train)
