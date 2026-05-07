"""Tests for data loaders."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import CSVLoader, ParquetLoader, SyntheticLoader


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """A small synthetic DataFrame for reuse."""
    idx = pd.date_range("2023-01-01", periods=100, freq="1H")
    return pd.DataFrame({"value": np.random.randn(100)}, index=idx)


class TestSyntheticLoader:
    def test_output_shape(self):
        loader = SyntheticLoader(n_samples=200, n_features=2, seed=0)
        df = loader.load()
        assert df.shape == (200, 2)

    def test_datetime_index(self):
        loader = SyntheticLoader(n_samples=50)
        df = loader.load()
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_column_names(self):
        loader = SyntheticLoader(n_samples=10, n_features=3)
        df = loader.load()
        assert list(df.columns) == ["feature_0", "feature_1", "feature_2"]

    def test_seed_reproducibility(self):
        df1 = SyntheticLoader(seed=42).load()
        df2 = SyntheticLoader(seed=42).load()
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self):
        df1 = SyntheticLoader(seed=1).load()
        df2 = SyntheticLoader(seed=2).load()
        assert not df1.equals(df2)


class TestCSVLoader:
    def test_roundtrip(self, sample_df, tmp_path):
        csv_path = tmp_path / "test.csv"
        sample_df.to_csv(csv_path, index_label="timestamp")

        loader = CSVLoader(datetime_col="timestamp")
        df = loader.load(csv_path)

        assert isinstance(df.index, pd.DatetimeIndex)
        assert "value" in df.columns
        assert len(df) == len(sample_df)

    def test_file_not_found(self):
        loader = CSVLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent/path/data.csv")

    def test_load_many(self, tmp_path):
        for i in range(3):
            idx = pd.date_range(f"2023-0{i+1}-01", periods=10, freq="1H")
            df = pd.DataFrame({"value": np.arange(10)}, index=idx)
            df.to_csv(tmp_path / f"part_{i}.csv", index_label="timestamp")

        loader = CSVLoader(datetime_col="timestamp")
        combined = loader.load_many([tmp_path / f"part_{i}.csv" for i in range(3)])
        assert len(combined) == 30
        assert combined.index.is_monotonic_increasing


class TestParquetLoader:
    def test_roundtrip(self, sample_df, tmp_path):
        pq_path = tmp_path / "test.parquet"
        sample_df.to_parquet(pq_path)

        loader = ParquetLoader()
        df = loader.load(pq_path)

        assert isinstance(df.index, pd.DatetimeIndex)
        assert len(df) == len(sample_df)

    def test_file_not_found(self):
        loader = ParquetLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent/path/data.parquet")
