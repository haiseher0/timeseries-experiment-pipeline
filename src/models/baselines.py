"""
Baseline forecasting models.

These simple models serve as reference points that any learned model should
comfortably beat.

Models
------
- MovingAverageModel    : rolling mean forecast
- LinearRegressionModel : ordinary least squares on lagged features
- ARIMAModel            : ARIMA(p,d,q) using statsmodels (optional dep)
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Optional

import numpy as np

from .base import BaseModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Moving Average
# ---------------------------------------------------------------------------

class MovingAverageModel(BaseModel):
    """Forecast using the mean of the most recent ``window`` observations.

    This is a naive but surprisingly competitive baseline for stationary
    series.

    Args:
        window: Number of past steps to average (default 7).
        name: Model name for logging.

    Example::

        model = MovingAverageModel(window=24)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
    """

    def __init__(self, window: int = 7, name: str = "MovingAverage") -> None:
        super().__init__(name=name)
        self.window = window
        self._last_window: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> "MovingAverageModel":
        """Store the last ``window`` target values from the training set.

        Args:
            X: Ignored. Present for API compatibility.
            y: 1-D target array.

        Returns:
            self
        """
        y_flat = np.asarray(y).ravel()
        self._last_window = y_flat[-self.window:]
        self._is_fitted = True
        logger.info("%s fitted. Last window mean: %.4f", self.name, self._last_window.mean())
        return self

    def predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Return the rolling mean of the last ``window`` steps of each sample.

        Args:
            X: Array of shape ``(n_samples, window_size, n_features)`` or
               ``(n_samples, window_size)``.

        Returns:
            Predictions of shape ``(n_samples,)``.
        """
        self._require_fitted()
        X_arr = np.asarray(X)
        if X_arr.ndim == 3:
            # (n_samples, seq_len, n_features) -> use first feature
            targets = X_arr[:, :, 0]
        elif X_arr.ndim == 2:
            targets = X_arr
        else:
            targets = X_arr.reshape(len(X_arr), -1)

        w = min(self.window, targets.shape[1])
        preds = targets[:, -w:].mean(axis=1)
        return preds.astype(np.float32)


# ---------------------------------------------------------------------------
# Linear Regression (with lagged features)
# ---------------------------------------------------------------------------

class LinearRegressionModel(BaseModel):
    """Ordinary least-squares regression on flattened window features.

    The input window ``(seq_len, n_features)`` is flattened into a 1-D
    feature vector and passed to a closed-form OLS solver.

    Args:
        fit_intercept: Whether to fit a bias term (default True).
        name: Model name.

    Example::

        model = LinearRegressionModel()
        model.fit(X_train, y_train)     # X_train: (N, T, F)
        preds = model.predict(X_test)
    """

    def __init__(self, fit_intercept: bool = True, name: str = "LinearRegression") -> None:
        super().__init__(name=name)
        self.fit_intercept = fit_intercept
        self._weights: Optional[np.ndarray] = None
        self._bias: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> "LinearRegressionModel":
        """Fit OLS weights via the normal equation.

        Args:
            X: Feature array, any shape with leading sample dimension.
            y: Target array of shape ``(n_samples,)`` or ``(n_samples, 1)``.

        Returns:
            self
        """
        X_flat = np.asarray(X).reshape(len(X), -1).astype(np.float64)
        y_flat = np.asarray(y).ravel().astype(np.float64)

        if self.fit_intercept:
            ones = np.ones((len(X_flat), 1))
            X_aug = np.hstack([ones, X_flat])
        else:
            X_aug = X_flat

        # Normal equation: w = (X^T X)^{-1} X^T y
        try:
            self._weights, _, _, _ = np.linalg.lstsq(X_aug, y_flat, rcond=None)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("OLS fitting failed.") from exc

        self._is_fitted = True
        logger.info("%s fitted. Weights shape: %s", self.name, self._weights.shape)
        return self

    def predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Predict targets from input features.

        Args:
            X: Feature array, any shape with leading sample dimension.

        Returns:
            Predictions of shape ``(n_samples,)``.
        """
        self._require_fitted()
        X_flat = np.asarray(X).reshape(len(X), -1).astype(np.float64)

        if self.fit_intercept:
            ones = np.ones((len(X_flat), 1))
            X_aug = np.hstack([ones, X_flat])
        else:
            X_aug = X_flat

        return (X_aug @ self._weights).astype(np.float32)


# ---------------------------------------------------------------------------
# ARIMA-style model (statsmodels wrapper)
# ---------------------------------------------------------------------------

class ARIMAModel(BaseModel):
    """ARIMA(p, d, q) model wrapping ``statsmodels.tsa.arima.model.ARIMA``.

    Falls back to a MovingAverage baseline when ``statsmodels`` is not
    installed, so the rest of the pipeline continues to work.

    Args:
        order: ARIMA order tuple ``(p, d, q)`` (default ``(2, 1, 2)``).
        seasonal_order: Optional seasonal SARIMA order
            ``(P, D, Q, S)`` (default None, no seasonality).
        name: Model name.

    Example::

        model = ARIMAModel(order=(5, 1, 0))
        model.fit(None, y_train)
        preds = model.predict(None, n_steps=24)
    """

    def __init__(
        self,
        order: tuple[int, int, int] = (2, 1, 2),
        seasonal_order: Optional[tuple[int, int, int, int]] = None,
        name: str = "ARIMA",
    ) -> None:
        super().__init__(name=name)
        self.order = order
        self.seasonal_order = seasonal_order
        self._fitted_model: Any = None
        self._fallback: Optional[MovingAverageModel] = None

    def fit(self, X: Any, y: np.ndarray, **kwargs: Any) -> "ARIMAModel":
        """Fit the ARIMA model on the target series.

        Args:
            X: Ignored (ARIMA is univariate).
            y: 1-D target time series.

        Returns:
            self
        """
        y_series = np.asarray(y).ravel().astype(np.float64)

        try:
            from statsmodels.tsa.arima.model import ARIMA  # type: ignore

            kwargs_arima: dict[str, Any] = {"order": self.order}
            if self.seasonal_order:
                kwargs_arima["seasonal_order"] = self.seasonal_order

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arima_model = ARIMA(y_series, **kwargs_arima)
                self._fitted_model = arima_model.fit()

            logger.info("%s fitted (statsmodels). AIC=%.2f", self.name, self._fitted_model.aic)

        except ImportError:
            logger.warning(
                "statsmodels not installed. %s falling back to MovingAverage(7).", self.name
            )
            self._fallback = MovingAverageModel(window=7, name=f"{self.name}_fallback")
            dummy_X = y_series.reshape(-1, 1)
            self._fallback.fit(dummy_X, y_series)

        self._is_fitted = True
        return self

    def predict(self, X: Any, n_steps: int = 1, **kwargs: Any) -> np.ndarray:
        """Forecast ``n_steps`` ahead.

        Args:
            X: Ignored for univariate ARIMA.
            n_steps: Number of steps to forecast (default 1).

        Returns:
            Forecasts of shape ``(n_steps,)``.
        """
        self._require_fitted()

        if self._fallback is not None:
            # Fallback: return constant forecast equal to last known mean
            return np.full(n_steps, self._fallback._last_window.mean(), dtype=np.float32)

        forecast = self._fitted_model.forecast(steps=n_steps)
        return np.asarray(forecast, dtype=np.float32)
