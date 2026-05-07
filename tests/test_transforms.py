"""Tests for data transforms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.transforms import (
    Detrend,
    DifferenceTransform,
    MinMaxScaler,
    Pipeline,
    SlidingWindowTransform,
    StandardScaler,
)


@pytest.fixture
def ts_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=200, freq="1H")
    return pd.DataFrame(
        {"a": rng.standard_normal(200), "b": rng.standard_normal(200) * 5 + 10},
        index=idx,
    )


class TestMinMaxScaler:
    def test_range(self, ts_df):
        scaler = MinMaxScaler()
        out = scaler.fit_transform(ts_df)
        assert out.min().min() >= -1e-9
        assert out.max().max() <= 1 + 1e-9

    def test_custom_range(self, ts_df):
        scaler = MinMaxScaler(feature_range=(-1, 1))
        out = scaler.fit_transform(ts_df)
        assert out.min().min() >= -1 - 1e-9
        assert out.max().max() <= 1 + 1e-9

    def test_inverse(self, ts_df):
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(ts_df)
        recovered = scaler.inverse_transform(scaled)
        pd.testing.assert_frame_equal(recovered, ts_df, atol=1e-5)

    def test_fit_required(self, ts_df):
        scaler = MinMaxScaler()
        with pytest.raises(RuntimeError):
            scaler.transform(ts_df)


class TestStandardScaler:
    def test_zero_mean(self, ts_df):
        scaler = StandardScaler()
        out = scaler.fit_transform(ts_df)
        np.testing.assert_allclose(out.mean().values, 0.0, atol=1e-10)

    def test_unit_std(self, ts_df):
        scaler = StandardScaler()
        out = scaler.fit_transform(ts_df)
        np.testing.assert_allclose(out.std(ddof=0).values, 1.0, atol=1e-10)

    def test_inverse(self, ts_df):
        scaler = StandardScaler()
        scaled = scaler.fit_transform(ts_df)
        recovered = scaler.inverse_transform(scaled)
        pd.testing.assert_frame_equal(recovered, ts_df, atol=1e-5)


class TestDetrend:
    def test_removes_trend(self):
        idx = pd.date_range("2023-01-01", periods=100, freq="1D")
        t = np.arange(100, dtype=float)
        df = pd.DataFrame({"y": 2 * t + 5}, index=idx)
        detrend = Detrend(deg=1)
        out = detrend.fit_transform(df)
        # residuals should be near zero
        np.testing.assert_allclose(out["y"].values, 0.0, atol=1e-6)

    def test_inverse(self):
        rng = np.random.default_rng(1)
        idx = pd.date_range("2023-01-01", periods=100, freq="1D")
        df = pd.DataFrame({"y": rng.standard_normal(100) + np.arange(100) * 0.1}, index=idx)
        detrend = Detrend(deg=1)
        out = detrend.fit_transform(df)
        recovered = detrend.inverse_transform(out)
        pd.testing.assert_frame_equal(recovered, df, atol=1e-5)


class TestDifferenceTransform:
    def test_output_length(self, ts_df):
        diff = DifferenceTransform(periods=1)
        out = diff.fit_transform(ts_df)
        assert len(out) == len(ts_df) - 1

    def test_drops_nan(self, ts_df):
        diff = DifferenceTransform(periods=1)
        out = diff.fit_transform(ts_df)
        assert not out.isnull().any().any()


class TestSlidingWindowTransform:
    def test_output_shape(self, ts_df):
        wt = SlidingWindowTransform(input_len=24, target_len=1, target_col="a")
        X, y = wt.transform(ts_df)
        expected_windows = (len(ts_df) - 25) // 1 + 1
        assert X.shape == (expected_windows, 24, 2)
        assert y.shape == (expected_windows, 1)

    def test_too_short_raises(self):
        idx = pd.date_range("2023-01-01", periods=5, freq="1H")
        df = pd.DataFrame({"a": np.arange(5)}, index=idx)
        wt = SlidingWindowTransform(input_len=10, target_len=5)
        with pytest.raises(ValueError):
            wt.transform(df)

    def test_stride(self, ts_df):
        wt_s1 = SlidingWindowTransform(input_len=10, target_len=1, stride=1)
        wt_s4 = SlidingWindowTransform(input_len=10, target_len=1, stride=4)
        X1, _ = wt_s1.transform(ts_df)
        X4, _ = wt_s4.transform(ts_df)
        assert len(X4) < len(X1)


class TestPipeline:
    def test_chain(self, ts_df):
        pipe = Pipeline([
            ("detrend", Detrend(deg=1)),
            ("scale", StandardScaler()),
        ])
        out = pipe.fit_transform(ts_df)
        assert out.shape == ts_df.shape

    def test_inverse_chain(self, ts_df):
        pipe = Pipeline([
            ("detrend", Detrend(deg=1)),
            ("scale", StandardScaler()),
        ])
        out = pipe.fit_transform(ts_df)
        recovered = pipe.inverse_transform(out)
        pd.testing.assert_frame_equal(recovered, ts_df, atol=1e-4)
