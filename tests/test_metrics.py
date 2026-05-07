"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from src.utils.metrics import compute_metrics, mae, mape, rmse, smape, r2_score


class TestIndividualMetrics:
    def test_mae_perfect(self):
        y = np.array([1.0, 2.0, 3.0])
        assert mae(y, y) == pytest.approx(0.0)

    def test_mae_known_value(self):
        y_true = np.array([0.0, 1.0, 2.0])
        y_pred = np.array([1.0, 1.0, 1.0])
        assert mae(y_true, y_pred) == pytest.approx(2.0 / 3.0)

    def test_rmse_perfect(self):
        y = np.array([1.0, 2.0, 3.0])
        assert rmse(y, y) == pytest.approx(0.0)

    def test_rmse_known_value(self):
        y_true = np.array([0.0, 0.0])
        y_pred = np.array([3.0, 4.0])
        # sqrt((9 + 16) / 2) = sqrt(12.5)
        assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(12.5))

    def test_mape_perfect(self):
        y = np.array([1.0, 2.0, 3.0])
        assert mape(y, y) == pytest.approx(0.0, abs=1e-6)

    def test_mape_zero_actuals_warning(self):
        y_true = np.array([0.0, 0.0])
        y_pred = np.array([1.0, 1.0])
        result = mape(y_true, y_pred)
        assert np.isnan(result)

    def test_smape_symmetry(self):
        y_true = np.array([1.0, 2.0])
        y_pred = np.array([2.0, 1.0])
        # should be symmetric
        assert smape(y_true, y_pred) == pytest.approx(smape(y_pred, y_true), abs=1e-8)

    def test_r2_perfect(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        assert r2_score(y, y) == pytest.approx(1.0)

    def test_r2_baseline(self):
        # Predicting the mean gives R2 = 0
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.full(4, y_true.mean())
        assert r2_score(y_true, y_pred) == pytest.approx(0.0, abs=1e-9)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            mae(np.array([1.0, 2.0]), np.array([1.0]))


class TestComputeMetrics:
    def test_returns_requested_keys(self):
        y = np.random.randn(50)
        scores = compute_metrics(y, y + 0.1, metrics=["mae", "rmse"])
        assert set(scores.keys()) == {"mae", "rmse"}

    def test_unknown_metric_raises(self):
        y = np.ones(10)
        with pytest.raises(ValueError, match="Unknown metric"):
            compute_metrics(y, y, metrics=["unknown_metric"])

    def test_accepts_lists(self):
        scores = compute_metrics([1, 2, 3], [1, 2, 3])
        assert scores["mae"] == pytest.approx(0.0)

    def test_all_metrics(self):
        rng = np.random.default_rng(99)
        y_true = rng.standard_normal(100) + 5  # offset to avoid zero
        y_pred = y_true + rng.standard_normal(100) * 0.1
        scores = compute_metrics(y_true, y_pred, metrics=["mae", "rmse", "mape", "smape", "mse", "r2"])
        assert all(np.isfinite(v) for v in scores.values())
