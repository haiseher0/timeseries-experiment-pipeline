"""
Experiment summary: collects per-model results and formats them for
human-readable display and CSV export.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class ExperimentSummary:
    """Accumulates results from multiple models in a single experiment run.

    Args:
        experiment_name: Human-readable experiment identifier.

    Example::

        summary = ExperimentSummary("my_experiment")
        summary.add_result({"model": "LSTM", "mae": 0.12, "rmse": 0.18})
        summary.print_table()
        summary.to_csv("outputs/summary.csv")
    """

    def __init__(self, experiment_name: str = "experiment") -> None:
        self.experiment_name = experiment_name
        self._results: list[dict[str, Any]] = []

    def add_result(self, result: dict[str, Any]) -> None:
        """Append a model result dict to the summary.

        Args:
            result: Dictionary with at least a ``'model'`` key and metric values.
        """
        self._results.append(result)
        logger.debug("Added result for model: %s", result.get("model", "unknown"))

    def results_df(self) -> pd.DataFrame:
        """Return all results as a DataFrame sorted by MAE (if present).

        Returns:
            DataFrame with one row per model.
        """
        if not self._results:
            return pd.DataFrame()
        df = pd.DataFrame(self._results)
        if "mae" in df.columns:
            df = df.sort_values("mae").reset_index(drop=True)
        return df

    def best_model(self, metric: str = "mae") -> Optional[str]:
        """Return the name of the model with the lowest value for ``metric``.

        Args:
            metric: Metric column to rank by (lower is better).

        Returns:
            Model name string, or None if no results exist.
        """
        df = self.results_df()
        if df.empty or metric not in df.columns:
            return None
        return str(df.loc[df[metric].idxmin(), "model"])

    def print_table(self) -> None:
        """Print a formatted results table to stdout."""
        df = self.results_df()
        if df.empty:
            print("No results to display.")
            return

        print(f"\n{'=' * 60}")
        print(f"Experiment: {self.experiment_name}")
        print(f"{'=' * 60}")
        print(df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        print(f"{'=' * 60}")
        best = self.best_model()
        if best:
            print(f"Best model (lowest MAE): {best}")
        print()

    def to_csv(self, path: str) -> None:
        """Write the results table to a CSV file.

        Args:
            path: Destination file path.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df = self.results_df()
        df.to_csv(path, index=False)
        logger.info("Summary saved to %s", path)

    def to_json(self, path: str) -> None:
        """Write the results to a JSON file.

        Args:
            path: Destination file path.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self._results, fh, indent=2, default=str)
        logger.info("Summary JSON saved to %s", path)

    def to_markdown(self) -> str:
        """Render the results table as a Markdown string.

        Returns:
            Markdown table string.
        """
        df = self.results_df()
        if df.empty:
            return "*No results.*"
        return df.to_markdown(index=False, floatfmt=".5f")

    def __repr__(self) -> str:
        return f"ExperimentSummary(name={self.experiment_name!r}, n_models={len(self._results)})"
