"""Tests for baseline and LSTM models."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.baselines import ARIMAModel, LinearRegressionModel, MovingAverageModel
from src.models.lstm import LSTMModel, TimeSeriesDataset


@pytest.fixture
def window_data():
    """Simple regression data: (N, T, F) inputs, (N,) targets."""
    rng = np.random.default_rng(0)
    N, T, F = 200, 12, 2
    X = rng.standard_normal((N, T, F)).astype(np.float32)
    y = X[:, -1, 0] + rng.standard_normal(N).astype(np.float32) * 0.1
    return X, y


class TestMovingAverageModel:
    def test_fit_predict(self, window_data):
        X, y = window_data
        model = MovingAverageModel(window=5)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)

    def test_not_fitted_raises(self, window_data):
        X, _ = window_data
        model = MovingAverageModel()
        with pytest.raises(RuntimeError):
            model.predict(X)

    def test_preds_are_float32(self, window_data):
        X, y = window_data
        model = MovingAverageModel()
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.dtype == np.float32


class TestLinearRegressionModel:
    def test_fit_predict(self, window_data):
        X, y = window_data
        model = LinearRegressionModel()
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)

    def test_fits_linear_signal(self):
        """LR should perfectly fit a noiseless linear signal."""
        N, F = 100, 1
        X = np.arange(N, dtype=np.float32).reshape(N, 1, F)
        y = np.arange(N, dtype=np.float32)
        model = LinearRegressionModel()
        model.fit(X, y)
        preds = model.predict(X)
        np.testing.assert_allclose(preds, y, atol=1e-3)

    def test_not_fitted_raises(self, window_data):
        X, _ = window_data
        model = LinearRegressionModel()
        with pytest.raises(RuntimeError):
            model.predict(X)


class TestARIMAModel:
    def test_fit_predict_fallback(self):
        """ARIMA should work (or fall back) without raising."""
        y = np.sin(np.linspace(0, 4 * np.pi, 50)).astype(np.float32)
        model = ARIMAModel(order=(1, 0, 1))
        model.fit(None, y)
        preds = model.predict(None, n_steps=5)
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))


class TestLSTMModel:
    def test_fit_predict(self, window_data):
        X, y = window_data
        split = len(X) // 5
        X_val, y_val = X[:split], y[:split]
        X_train, y_train = X[split:], y[split:]

        model = LSTMModel(
            input_size=2,
            hidden_size=16,
            n_layers=1,
            horizon=1,
            max_epochs=3,
            batch_size=32,
            device="cpu",
        )
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        preds = model.predict(X_val)
        assert preds.shape == (len(X_val),)
        assert np.all(np.isfinite(preds))

    def test_not_fitted_raises(self, window_data):
        X, _ = window_data
        model = LSTMModel(input_size=2)
        with pytest.raises(RuntimeError):
            model.predict(X)

    def test_save_load(self, window_data, tmp_path):
        X, y = window_data
        model = LSTMModel(input_size=2, hidden_size=16, n_layers=1, max_epochs=2, device="cpu")
        model.fit(X, y)

        save_path = str(tmp_path / "lstm.pt")
        model.save(save_path)

        model2 = LSTMModel(input_size=2, hidden_size=16, n_layers=1, device="cpu")
        model2.load(save_path)

        preds1 = model.predict(X)
        preds2 = model2.predict(X)
        np.testing.assert_allclose(preds1, preds2, atol=1e-5)


class TestTimeSeriesDataset:
    def test_len_and_item(self, window_data):
        X, y = window_data
        dataset = TimeSeriesDataset(X, y)
        assert len(dataset) == len(X)
        x_item, y_item = dataset[0]
        assert x_item.shape == (12, 2)
        assert y_item.shape == (1,)
