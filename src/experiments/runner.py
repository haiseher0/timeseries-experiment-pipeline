"""
Experiment runner: orchestrates data loading, preprocessing, splitting,
model training, prediction, and metric collection.
"""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..data.loaders import CSVLoader, ParquetLoader, SyntheticLoader
from ..data.splits import TimeSeriesSplitter
from ..data.transforms import (
    Detrend,
    DifferenceTransform,
    MinMaxScaler,
    Pipeline as TransformPipeline,
    SlidingWindowTransform,
    StandardScaler,
)
from ..models.base import BaseModel
from ..models.baselines import ARIMAModel, LinearRegressionModel, MovingAverageModel
from ..models.lstm import LSTMModel
from ..utils.metrics import compute_metrics
from .config import ExperimentConfig, ModelConfig
from .summary import ExperimentSummary

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Orchestrates a complete experiment described by an :class:`ExperimentConfig`.

    Typical usage::

        config = ExperimentConfig.from_yaml("configs/lstm_experiment.yaml")
        runner = ExperimentRunner(config)
        summary = runner.run()
        summary.print_table()

    Args:
        config: Experiment configuration.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self._set_global_seed(config.seed)
        self.output_dir = Path(config.output_dir) / config.name
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> ExperimentSummary:
        """Execute the full experiment pipeline.

        Returns:
            :class:`ExperimentSummary` with per-model metrics and metadata.
        """
        logger.info("=" * 60)
        logger.info("Starting experiment: %s", self.config.name)

        # 1. Load data
        df = self._load_data()

        # 2. Split (on raw data so transforms are fit on train only)
        splitter = TimeSeriesSplitter(
            train_frac=self.config.split.train_frac,
            val_frac=self.config.split.val_frac,
            train_end=self.config.split.train_end,
            val_end=self.config.split.val_end,
        )
        data_split = splitter.split(df)
        logger.info("Data split: %s", data_split)

        # 3. Build and fit transform pipeline on training data only
        transform_pipe = self._build_transform_pipe()
        train_transformed = transform_pipe.fit_transform(data_split.train)
        val_transformed = transform_pipe.transform(data_split.val)
        test_transformed = transform_pipe.transform(data_split.test)

        # 4. Create sliding windows
        window_transform = SlidingWindowTransform(
            input_len=self.config.transforms.input_len,
            target_len=self.config.transforms.target_len,
            target_col=self.config.data.target_col,
            stride=self.config.transforms.stride,
        )
        X_train, y_train = window_transform.transform(train_transformed)
        X_val, y_val = window_transform.transform(val_transformed)
        X_test, y_test = window_transform.transform(test_transformed)

        logger.info(
            "Window shapes: X_train=%s, X_val=%s, X_test=%s",
            X_train.shape, X_val.shape, X_test.shape,
        )

        # 5. Train + evaluate each model
        summary = ExperimentSummary(experiment_name=self.config.name)

        for model_cfg in self.config.models:
            model = self._build_model(model_cfg, n_features=X_train.shape[2] if X_train.ndim == 3 else 1)
            result = self._run_model(
                model=model,
                model_cfg=model_cfg,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
            )
            summary.add_result(result)

        # 6. Persist outputs
        summary_path = self.output_dir / "summary.csv"
        summary.to_csv(str(summary_path))
        logger.info("Summary written to %s", summary_path)

        if self.config.plot:
            self._try_plot(summary, X_test, y_test)

        logger.info("Experiment complete: %s", self.config.name)
        return summary

    # ------------------------------------------------------------------
    # Private: data loading
    # ------------------------------------------------------------------

    def _load_data(self) -> pd.DataFrame:
        fmt = self.config.data.format.lower()
        if fmt == "synthetic":
            loader = SyntheticLoader(
                n_samples=self.config.data.synthetic_samples,
                n_features=self.config.data.synthetic_features,
                seed=self.config.seed,
            )
            df = loader.load()
        elif fmt == "csv":
            loader = CSVLoader(
                datetime_col=self.config.data.datetime_col,
                freq=self.config.data.freq,
            )
            df = loader.load(self.config.data.path)
        elif fmt == "parquet":
            loader = ParquetLoader(datetime_col=self.config.data.datetime_col)
            df = loader.load(self.config.data.path)
        else:
            raise ValueError(f"Unknown data format: {fmt}")

        # Select requested features
        if self.config.data.feature_cols:
            cols = self.config.data.feature_cols
            if self.config.data.target_col not in cols:
                cols = [self.config.data.target_col] + cols
            df = df[cols]

        logger.info("Loaded data: %s rows, %s cols", len(df), df.shape[1])
        return df

    # ------------------------------------------------------------------
    # Private: transforms
    # ------------------------------------------------------------------

    def _build_transform_pipe(self) -> TransformPipeline:
        steps = []
        cfg = self.config.transforms

        if cfg.detrend:
            steps.append(("detrend", Detrend(deg=1)))

        if cfg.difference:
            steps.append(("difference", DifferenceTransform(periods=1)))

        if cfg.normalize == "minmax":
            steps.append(("scale", MinMaxScaler()))
        elif cfg.normalize == "standard":
            steps.append(("scale", StandardScaler()))
        elif cfg.normalize != "none":
            raise ValueError(f"Unknown normalize option: {cfg.normalize!r}")

        return TransformPipeline(steps)

    # ------------------------------------------------------------------
    # Private: model building
    # ------------------------------------------------------------------

    def _build_model(self, cfg: ModelConfig, n_features: int = 1) -> BaseModel:
        mtype = cfg.type.lower()
        params = cfg.params or {}

        if mtype == "movingaverage":
            return MovingAverageModel(name=cfg.name, **params)
        elif mtype == "linearregression":
            return LinearRegressionModel(name=cfg.name, **params)
        elif mtype == "arima":
            return ARIMAModel(name=cfg.name, **params)
        elif mtype == "lstm":
            return LSTMModel(input_size=n_features, name=cfg.name, **params)
        else:
            raise ValueError(f"Unknown model type: {cfg.type!r}")

    # ------------------------------------------------------------------
    # Private: single model run
    # ------------------------------------------------------------------

    def _run_model(
        self,
        model: BaseModel,
        model_cfg: ModelConfig,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, Any]:
        logger.info("--- Training model: %s ---", model.name)

        fit_kwargs: dict[str, Any] = {}
        if isinstance(model, LSTMModel):
            fit_kwargs = {"X_val": X_val, "y_val": y_val}

        t0 = time.perf_counter()
        if isinstance(model, ARIMAModel):
            model.fit(None, y_train)
        else:
            model.fit(X_train, y_train, **fit_kwargs)
        train_time = time.perf_counter() - t0

        # Predict
        if isinstance(model, ARIMAModel):
            preds = model.predict(None, n_steps=len(y_test))
        else:
            preds = model.predict(X_test)

        preds = np.asarray(preds).ravel()
        actuals = y_test.ravel()

        # Align lengths (ARIMA may produce exactly n_steps)
        min_len = min(len(preds), len(actuals))
        preds = preds[:min_len]
        actuals = actuals[:min_len]

        metrics = compute_metrics(actuals, preds, metrics=self.config.metrics)

        result: dict[str, Any] = {
            "model": model.name,
            "train_time_s": round(train_time, 3),
            **metrics,
        }

        logger.info("Results for %s: %s", model.name, metrics)

        if self.config.save_predictions:
            pred_path = self.output_dir / f"predictions_{model.name}.csv"
            pd.DataFrame({"actual": actuals, "prediction": preds}).to_csv(pred_path)

        return result

    # ------------------------------------------------------------------
    # Private: plotting
    # ------------------------------------------------------------------

    def _try_plot(self, summary: ExperimentSummary, X_test: np.ndarray, y_test: np.ndarray) -> None:
        try:
            from ..utils.visualization import plot_metrics_bar
            plot_path = str(self.output_dir / "metrics_comparison.png")
            plot_metrics_bar(summary.results_df(), save_path=plot_path)
            logger.info("Saved metrics plot to %s", plot_path)
        except Exception as exc:
            logger.warning("Plotting failed (non-fatal): %s", exc)

    # ------------------------------------------------------------------
    # Private: seed
    # ------------------------------------------------------------------

    @staticmethod
    def _set_global_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass
