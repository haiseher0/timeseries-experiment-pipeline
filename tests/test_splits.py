"""Tests for time-series splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.splits import TimeSeriesSplitter


@pytest.fixture
def ts_df() -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=1000, freq="1H")
    return pd.DataFrame({"y": np.sin(np.arange(1000) / 10.0)}, index=idx)


class TestTimeSeriesSplitter:
    def test_ratio_split_sizes(self, ts_df):
        splitter = TimeSeriesSplitter(train_frac=0.7, val_frac=0.15)
        split = splitter.split(ts_df)
        total = split.sizes["train"] + split.sizes["val"] + split.sizes["test"]
        assert total == len(ts_df)

    def test_no_leakage(self, ts_df):
        splitter = TimeSeriesSplitter(train_frac=0.7, val_frac=0.15)
        split = splitter.split(ts_df)
        assert split.train.index.max() < split.val.index.min()
        assert split.val.index.max() < split.test.index.min()

    def test_date_split(self, ts_df):
        splitter = TimeSeriesSplitter(
            train_end="2020-02-01",
            val_end="2020-02-15",
        )
        split = splitter.split(ts_df)
        assert split.train.index.max() <= pd.Timestamp("2020-02-01")
        assert split.test.index.min() > pd.Timestamp("2020-02-15")

    def test_bad_fracs_raise(self):
        with pytest.raises(ValueError):
            TimeSeriesSplitter(train_frac=0.9, val_frac=0.4)

    def test_non_datetime_index_raises(self):
        df = pd.DataFrame({"y": [1, 2, 3]})  # integer index
        splitter = TimeSeriesSplitter()
        with pytest.raises(TypeError):
            splitter.split(df)

    def test_walk_forward_yields_correct_folds(self, ts_df):
        splitter = TimeSeriesSplitter(train_frac=0.6, val_frac=0.2)
        folds = list(splitter.walk_forward(ts_df, n_folds=4))
        assert len(folds) == 4
        for fold in folds:
            assert len(fold.train) > 0
            assert len(fold.val) > 0
            assert len(fold.test) > 0

    def test_walk_forward_no_leakage(self, ts_df):
        splitter = TimeSeriesSplitter(train_frac=0.6, val_frac=0.2)
        for fold in splitter.walk_forward(ts_df, n_folds=3):
            assert fold.train.index.max() < fold.val.index.min()
            assert fold.val.index.max() < fold.test.index.min()

    def test_fold_repr(self, ts_df):
        splitter = TimeSeriesSplitter()
        split = splitter.split(ts_df)
        assert "DataSplit" in repr(split)
