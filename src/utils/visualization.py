"""
Visualization utilities for experiment results and time-series predictions.

All functions gracefully handle missing ``matplotlib`` by raising an
informative ImportError rather than crashing at module import time.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend safe for servers
        import matplotlib.pyplot as plt
        return plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for visualisation. "
            "Install it with: pip install matplotlib"
        ) from exc


# ---------------------------------------------------------------------------
# Prediction plot
# ---------------------------------------------------------------------------

def plot_predictions(
    actuals: np.ndarray,
    predictions: dict[str, np.ndarray],
    title: str = "Predictions vs Actuals",
    n_display: int = 500,
    save_path: Optional[str] = None,
) -> None:
    """Plot actual values vs model predictions on a single axes.

    Args:
        actuals: Ground-truth time-series array.
        predictions: Dict mapping model name to prediction array.
        title: Figure title.
        n_display: Maximum number of points to render (down-sampled if needed).
        save_path: If provided, save the figure to this path instead of showing.

    Example::

        plot_predictions(
            y_test,
            {"LSTM": lstm_preds, "MovingAvg": ma_preds},
            save_path="outputs/predictions.png",
        )
    """
    plt = _import_matplotlib()

    n = min(n_display, len(actuals))
    idx = np.linspace(0, len(actuals) - 1, n, dtype=int)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(idx, actuals[idx], label="Actual", color="black", linewidth=1.2, alpha=0.8)

    colors = plt.cm.tab10.colors  # type: ignore[attr-defined]
    for i, (name, preds) in enumerate(predictions.items()):
        ax.plot(idx, preds[idx], label=name, color=colors[i % 10], linewidth=1.0, alpha=0.75)

    ax.set_title(title)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    _save_or_show(plt, fig, save_path)


# ---------------------------------------------------------------------------
# Metrics bar chart
# ---------------------------------------------------------------------------

def plot_metrics_bar(
    results_df: pd.DataFrame,
    metrics: Sequence[str] = ("mae", "rmse", "mape"),
    title: str = "Model Comparison",
    save_path: Optional[str] = None,
) -> None:
    """Bar chart comparing models across multiple metrics.

    Args:
        results_df: DataFrame with a ``'model'`` column and one column per
            metric (as returned by :meth:`ExperimentSummary.results_df`).
        metrics: Metric columns to include in the chart.
        title: Figure title.
        save_path: If provided, save the figure here.

    Example::

        plot_metrics_bar(summary.results_df(), save_path="outputs/comparison.png")
    """
    plt = _import_matplotlib()

    available = [m for m in metrics if m in results_df.columns]
    if not available:
        logger.warning("No requested metrics found in results DataFrame.")
        return

    n_metrics = len(available)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5), sharey=False)
    if n_metrics == 1:
        axes = [axes]

    models = results_df["model"].tolist()
    x = np.arange(len(models))

    for ax, metric in zip(axes, available):
        vals = results_df[metric].values
        bars = ax.bar(x, vals, color=plt.cm.tab10.colors[: len(models)], edgecolor="white")  # type: ignore[attr-defined]
        ax.set_title(metric.upper())
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=25, ha="right")
        ax.set_ylabel(metric)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    _save_or_show(plt, fig, save_path)


# ---------------------------------------------------------------------------
# Training loss curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    train_losses: Sequence[float],
    val_losses: Optional[Sequence[float]] = None,
    title: str = "Training Loss",
    save_path: Optional[str] = None,
) -> None:
    """Plot training (and optionally validation) loss curves.

    Args:
        train_losses: Per-epoch training losses.
        val_losses: Per-epoch validation losses (optional).
        title: Figure title.
        save_path: If provided, save the figure here.
    """
    plt = _import_matplotlib()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(train_losses, label="Train loss", color="steelblue")
    if val_losses:
        ax.plot(val_losses, label="Val loss", color="coral")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_or_show(plt, fig, save_path)


# ---------------------------------------------------------------------------
# Residual histogram
# ---------------------------------------------------------------------------

def plot_residuals(
    actuals: np.ndarray,
    predictions: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
) -> None:
    """Plot a histogram of residuals (errors).

    Args:
        actuals: Ground-truth array.
        predictions: Predicted array.
        model_name: Label for the plot title.
        save_path: If provided, save the figure here.
    """
    plt = _import_matplotlib()

    residuals = np.asarray(actuals).ravel() - np.asarray(predictions).ravel()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(residuals, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.2)
    ax.set_title(f"Residuals: {model_name}")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_or_show(plt, fig, save_path)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _save_or_show(plt, fig, save_path: Optional[str]) -> None:
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", save_path)
    else:
        plt.show()
    plt.close(fig)
