"""
Experiment configuration dataclasses and YAML loading utilities.

A single experiment is fully described by an :class:`ExperimentConfig` object,
which can be serialised to / deserialised from a YAML file for reproducibility.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    """Configuration for data ingestion.

    Attributes:
        path: Path to the data file (CSV or Parquet).
        format: ``'csv'`` or ``'parquet'`` or ``'synthetic'``.
        datetime_col: Column to use as the DatetimeIndex.
        target_col: Name of the target column to predict.
        feature_cols: Explicit list of feature columns, or empty list for all.
        freq: Resampling frequency alias (e.g. ``'1H'``).
        synthetic_samples: Number of samples for synthetic data.
        synthetic_features: Number of features for synthetic data.
    """

    path: Optional[str] = None
    format: str = "csv"
    datetime_col: Optional[str] = "timestamp"
    target_col: str = "feature_0"
    feature_cols: list[str] = field(default_factory=list)
    freq: Optional[str] = None
    synthetic_samples: int = 8760
    synthetic_features: int = 3


@dataclass
class TransformConfig:
    """Configuration for the preprocessing pipeline.

    Attributes:
        normalize: Normalization method: ``'minmax'``, ``'standard'``, or ``'none'``.
        detrend: Whether to remove a linear trend.
        difference: Whether to apply first-order differencing.
        input_len: Sliding window input length.
        target_len: Sliding window forecast horizon.
        stride: Stride for sliding window.
    """

    normalize: str = "standard"
    detrend: bool = False
    difference: bool = False
    input_len: int = 24
    target_len: int = 1
    stride: int = 1


@dataclass
class SplitConfig:
    """Configuration for train/val/test splitting.

    Attributes:
        train_frac: Training fraction.
        val_frac: Validation fraction.
        train_end: Explicit training cutoff date.
        val_end: Explicit validation cutoff date.
    """

    train_frac: float = 0.7
    val_frac: float = 0.15
    train_end: Optional[str] = None
    val_end: Optional[str] = None


@dataclass
class ModelConfig:
    """Configuration for a single model.

    Attributes:
        type: Model class name (``'MovingAverage'``, ``'LinearRegression'``,
              ``'ARIMA'``, ``'LSTM'``).
        params: Model-specific hyperparameters dict.
        name: Friendly name for this model run.
    """

    type: str = "MovingAverage"
    params: dict[str, Any] = field(default_factory=dict)
    name: Optional[str] = None

    def __post_init__(self) -> None:
        if self.name is None:
            self.name = self.type


# ---------------------------------------------------------------------------
# Top-level experiment config
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """Top-level configuration for a reproducible experiment run.

    Attributes:
        name: Human-readable experiment name.
        seed: Global random seed.
        output_dir: Directory where results, checkpoints, and plots are saved.
        data: Data ingestion config.
        transforms: Preprocessing pipeline config.
        split: Train/val/test split config.
        models: List of model configs to compare.
        metrics: List of metric names to compute (e.g. ``['mae', 'rmse', 'mape']``).
        save_predictions: Whether to write per-model prediction CSVs.
        plot: Whether to generate visualisation plots.
    """

    name: str = "experiment"
    seed: int = 42
    output_dir: str = "outputs"
    data: DataConfig = field(default_factory=DataConfig)
    transforms: TransformConfig = field(default_factory=TransformConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    models: list[ModelConfig] = field(default_factory=list)
    metrics: list[str] = field(default_factory=lambda: ["mae", "rmse", "mape"])
    save_predictions: bool = True
    plot: bool = True

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Recursively convert the config to a plain dict."""
        import dataclasses
        return dataclasses.asdict(self)

    def to_yaml(self, path: str) -> None:
        """Write the config to a YAML file.

        Args:
            path: Destination file path.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            yaml.dump(self.to_dict(), fh, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExperimentConfig":
        """Construct an :class:`ExperimentConfig` from a nested dict.

        Args:
            d: Dictionary, typically loaded from YAML.

        Returns:
            ExperimentConfig instance.
        """
        d = copy.deepcopy(d)

        data_cfg = DataConfig(**d.pop("data", {}))
        transform_cfg = TransformConfig(**d.pop("transforms", {}))
        split_cfg = SplitConfig(**d.pop("split", {}))

        model_dicts = d.pop("models", [])
        model_cfgs = [ModelConfig(**m) for m in model_dicts]

        return cls(
            data=data_cfg,
            transforms=transform_cfg,
            split=split_cfg,
            models=model_cfgs,
            **d,
        )

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        """Load an :class:`ExperimentConfig` from a YAML file.

        Args:
            path: Path to YAML config file.

        Returns:
            ExperimentConfig instance.
        """
        with open(path) as fh:
            d = yaml.safe_load(fh)
        return cls.from_dict(d)
