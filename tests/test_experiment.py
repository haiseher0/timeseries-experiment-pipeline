"""Integration test for the full experiment pipeline."""

from __future__ import annotations

import pytest

from src.experiments.config import ExperimentConfig, DataConfig, ModelConfig, TransformConfig, SplitConfig
from src.experiments.runner import ExperimentRunner
from src.experiments.summary import ExperimentSummary


@pytest.fixture
def synthetic_config(tmp_path) -> ExperimentConfig:
    return ExperimentConfig(
        name="test_run",
        seed=42,
        output_dir=str(tmp_path / "outputs"),
        data=DataConfig(
            format="synthetic",
            synthetic_samples=500,
            synthetic_features=2,
            target_col="feature_0",
        ),
        transforms=TransformConfig(
            normalize="standard",
            detrend=False,
            input_len=12,
            target_len=1,
            stride=2,
        ),
        split=SplitConfig(train_frac=0.7, val_frac=0.15),
        models=[
            ModelConfig(type="MovingAverage", params={"window": 6}, name="MA6"),
            ModelConfig(type="LinearRegression", name="LR"),
        ],
        metrics=["mae", "rmse"],
        save_predictions=True,
        plot=False,
    )


class TestExperimentRunner:
    def test_run_returns_summary(self, synthetic_config):
        runner = ExperimentRunner(synthetic_config)
        summary = runner.run()
        assert isinstance(summary, ExperimentSummary)

    def test_summary_has_all_models(self, synthetic_config):
        runner = ExperimentRunner(synthetic_config)
        summary = runner.run()
        df = summary.results_df()
        assert set(df["model"].tolist()) == {"MA6", "LR"}

    def test_metrics_are_finite(self, synthetic_config):
        import numpy as np
        runner = ExperimentRunner(synthetic_config)
        summary = runner.run()
        df = summary.results_df()
        for col in ["mae", "rmse"]:
            assert df[col].apply(np.isfinite).all()

    def test_best_model_returns_string(self, synthetic_config):
        runner = ExperimentRunner(synthetic_config)
        summary = runner.run()
        best = summary.best_model("mae")
        assert isinstance(best, str)

    def test_predictions_saved(self, synthetic_config):
        import os
        runner = ExperimentRunner(synthetic_config)
        runner.run()
        out_dir = runner.output_dir
        csvs = list(out_dir.glob("predictions_*.csv"))
        assert len(csvs) == 2

    def test_summary_csv_written(self, synthetic_config):
        runner = ExperimentRunner(synthetic_config)
        runner.run()
        assert (runner.output_dir / "summary.csv").exists()


class TestExperimentConfig:
    def test_yaml_roundtrip(self, synthetic_config, tmp_path):
        yaml_path = str(tmp_path / "config.yaml")
        synthetic_config.to_yaml(yaml_path)
        loaded = ExperimentConfig.from_yaml(yaml_path)
        assert loaded.name == synthetic_config.name
        assert loaded.seed == synthetic_config.seed
        assert len(loaded.models) == len(synthetic_config.models)

    def test_to_dict(self, synthetic_config):
        d = synthetic_config.to_dict()
        assert "name" in d
        assert "models" in d
        assert isinstance(d["models"], list)
