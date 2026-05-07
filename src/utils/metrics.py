"""
Forecasting evaluation metrics.

All functions accept 1-D numpy arrays (or array-likes) and return a
scalar float. :func:`compute_metrics` dispatches a list of metric names
and returns a dict suitable for logging.

Available metrics
-----------------
- mae      : Mean Absolute Error
- rmse     : Root Mean Squared Error
- mape     : Mean Absolute Percentage Error
- smape    : Symmetric Mean Absolute Percentage Error
- r2_score : Coefficient of determination
"""

from __future__ import annotations

import logging
from typing import Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)

_METRIC_REGISTRY: dict[str, callable] = {}


def _register(name: str):
    """Decorator to register a metric function by name."""
    def decorator(fn):
        _METRIC_REGISTRY[name] = fn
        return fn
    return decorator


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------

@_register("mae")
def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error.

    Args:
        y_true: Ground-truth values, shape ``(n,)``.
        y_pred: Predicted values, shape ``(n,)``.

    Returns:
        Scalar MAE.
    """
    y_true, y_pred = _validate(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


@_register("rmse")
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.

    Returns:
        Scalar RMSE.
    """
    y_true, y_pred = _validate(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


@_register("mape")
def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Mean Absolute Percentage Error.

    Zero ground-truth values are masked out to avoid division by zero.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.
        eps: Small constant to prevent division by zero.

    Returns:
        MAPE in percent.
    """
    y_true, y_pred = _validate(y_true, y_pred)
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        logger.warning("All y_true values are near zero; MAPE is undefined.")
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / (np.abs(y_true[mask]) + eps))) * 100)


@_register("smape")
def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Symmetric Mean Absolute Percentage Error.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.
        eps: Small constant for numerical stability.

    Returns:
        SMAPE in percent.
    """
    y_true, y_pred = _validate(y_true, y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0 + eps
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


@_register("r2")
def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R².

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.

    Returns:
        R² score (1.0 is perfect; can be negative for bad models).
    """
    y_true, y_pred = _validate(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1.0 - ss_res / ss_tot)


@_register("mse")
def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.

    Returns:
        Scalar MSE.
    """
    y_true, y_pred = _validate(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: Union[np.ndarray, list],
    y_pred: Union[np.ndarray, list],
    metrics: Sequence[str] = ("mae", "rmse", "mape"),
) -> dict[str, float]:
    """Compute a set of metrics and return them in a flat dict.

    Args:
        y_true: Ground-truth array.
        y_pred: Predictions array.
        metrics: Sequence of metric names to compute. Available names:
            ``'mae'``, ``'rmse'``, ``'mape'``, ``'smape'``, ``'mse'``, ``'r2'``.

    Returns:
        Dict mapping metric name to scalar value.

    Raises:
        ValueError: If an unrecognised metric name is requested.

    Example::

        scores = compute_metrics(y_test, preds, metrics=["mae", "rmse", "mape"])
        # {"mae": 0.043, "rmse": 0.071, "mape": 3.21}
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    results: dict[str, float] = {}
    for name in metrics:
        name_lower = name.lower()
        if name_lower not in _METRIC_REGISTRY:
            raise ValueError(
                f"Unknown metric: {name!r}. Available: {sorted(_METRIC_REGISTRY)}"
            )
        results[name_lower] = _METRIC_REGISTRY[name_lower](y_true, y_pred)

    return results


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _validate(
    y_true: Union[np.ndarray, list],
    y_pred: Union[np.ndarray, list],
) -> tuple[np.ndarray, np.ndarray]:
    """Coerce inputs to float64 arrays and check shape compatibility."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}"
        )
    return y_true, y_pred
