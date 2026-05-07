"""
Abstract base class and shared data structures for all models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------

@dataclass
class ModelOutput:
    """Standardized container for model predictions.

    Attributes:
        predictions: 1-D array of point forecasts.
        actuals: 1-D array of ground-truth values (optional).
        timestamps: DatetimeIndex aligned with predictions (optional).
        metadata: Arbitrary dict for model-specific diagnostics.
    """

    predictions: np.ndarray
    actuals: Optional[np.ndarray] = None
    timestamps: Optional[pd.DatetimeIndex] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Serialize to a DataFrame with optional actuals column.

        Returns:
            DataFrame with columns ``prediction`` and optionally ``actual``.
        """
        data: dict[str, Any] = {"prediction": self.predictions}
        if self.actuals is not None:
            data["actual"] = self.actuals
        df = pd.DataFrame(data, index=self.timestamps)
        return df


# ---------------------------------------------------------------------------
# Base model
# ---------------------------------------------------------------------------

class BaseModel(ABC):
    """Abstract base class for all forecasting models.

    All models must implement :meth:`fit` and :meth:`predict`.

    Args:
        name: Human-readable model identifier used in experiment summaries.
    """

    def __init__(self, name: str = "BaseModel") -> None:
        self.name = name
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> "BaseModel":
        """Fit the model on training data.

        Args:
            X: Input features array of shape ``(n_samples, ...)``.
            y: Target array of shape ``(n_samples,)`` or ``(n_samples, h)``.
            **kwargs: Additional model-specific keyword arguments.

        Returns:
            self
        """

    @abstractmethod
    def predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Generate predictions.

        Args:
            X: Input features of shape ``(n_samples, ...)``.
            **kwargs: Additional keyword arguments.

        Returns:
            Predictions array of shape ``(n_samples,)`` or ``(n_samples, h)``.
        """

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} has not been fitted yet. Call fit() first.")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, fitted={self._is_fitted})"
