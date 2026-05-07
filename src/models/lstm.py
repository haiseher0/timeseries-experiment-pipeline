"""
PyTorch LSTM model for multi-step time-series forecasting.

Architecture
------------
Input  : (batch, seq_len, n_features)
LSTM   : configurable hidden size, layers, dropout
Head   : linear layer -> (batch, horizon)

Also provides a :class:`TimeSeriesDataset` for use with DataLoader.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .base import BaseModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TimeSeriesDataset(Dataset):
    """PyTorch Dataset wrapping (X, y) numpy arrays.

    Args:
        X: Input array of shape ``(n_samples, seq_len, n_features)``.
        y: Target array of shape ``(n_samples, horizon)`` or ``(n_samples,)``.

    Example::

        dataset = TimeSeriesDataset(X_train, y_train)
        loader  = DataLoader(dataset, batch_size=64, shuffle=True)
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        if self.y.ndim == 1:
            self.y = self.y.unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


# ---------------------------------------------------------------------------
# LSTM network
# ---------------------------------------------------------------------------

class _LSTMNet(nn.Module):
    """Internal PyTorch LSTM module.

    Args:
        n_features: Number of input channels.
        hidden_size: LSTM hidden state dimension.
        n_layers: Number of stacked LSTM layers.
        dropout: Dropout probability between LSTM layers (0 disables it).
        horizon: Number of output steps.
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        n_layers: int,
        dropout: float,
        horizon: int,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        out, _ = self.lstm(x)          # (batch, seq_len, hidden)
        last = out[:, -1, :]           # (batch, hidden)
        last = self.dropout(last)
        return self.head(last)         # (batch, horizon)


# ---------------------------------------------------------------------------
# High-level model wrapper
# ---------------------------------------------------------------------------

class LSTMModel(BaseModel):
    """LSTM forecaster with a standard training loop.

    Args:
        input_size: Number of input features.
        hidden_size: LSTM hidden state size (default 64).
        n_layers: Number of LSTM layers (default 2).
        dropout: Dropout rate (default 0.2).
        horizon: Forecast horizon, i.e. number of steps to predict.
        lr: Learning rate (default 1e-3).
        batch_size: Training batch size (default 64).
        max_epochs: Maximum number of training epochs (default 50).
        patience: Early-stopping patience in epochs (default 10).
        device: ``'cpu'``, ``'cuda'``, or ``'auto'`` (default ``'auto'``).
        name: Model name for experiment summaries.

    Example::

        model = LSTMModel(input_size=3, hidden_size=128, horizon=1, max_epochs=30)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        preds = model.predict(X_test)
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        n_layers: int = 2,
        dropout: float = 0.2,
        horizon: int = 1,
        lr: float = 1e-3,
        batch_size: int = 64,
        max_epochs: int = 50,
        patience: int = 10,
        device: str = "auto",
        name: str = "LSTM",
    ) -> None:
        super().__init__(name=name)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.dropout = dropout
        self.horizon = horizon
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.device = self._resolve_device(device)
        self._net: Optional[_LSTMNet] = None
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []

    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> "LSTMModel":
        """Train the LSTM on (X, y), optionally with early stopping via (X_val, y_val).

        Args:
            X: Training inputs ``(n_samples, seq_len, n_features)``.
            y: Training targets ``(n_samples,)`` or ``(n_samples, horizon)``.
            X_val: Validation inputs (optional, enables early stopping).
            y_val: Validation targets (optional).

        Returns:
            self
        """
        self._net = _LSTMNet(
            n_features=self.input_size,
            hidden_size=self.hidden_size,
            n_layers=self.n_layers,
            dropout=self.dropout,
            horizon=self.horizon,
        ).to(self.device)

        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        train_loader = DataLoader(
            TimeSeriesDataset(X, y),
            batch_size=self.batch_size,
            shuffle=True,
        )
        val_loader: Optional[DataLoader] = None
        if X_val is not None and y_val is not None:
            val_loader = DataLoader(
                TimeSeriesDataset(X_val, y_val),
                batch_size=self.batch_size,
                shuffle=False,
            )

        best_val_loss = float("inf")
        epochs_no_improve = 0
        best_state: Optional[dict] = None

        for epoch in range(1, self.max_epochs + 1):
            train_loss = self._train_epoch(train_loader, optimizer, criterion)
            self.train_losses.append(train_loss)

            if val_loader is not None:
                val_loss = self._eval_epoch(val_loader, criterion)
                self.val_losses.append(val_loss)

                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    epochs_no_improve = 0
                    best_state = {k: v.cpu().clone() for k, v in self._net.state_dict().items()}
                else:
                    epochs_no_improve += 1

                logger.info(
                    "Epoch %d/%d | train_loss=%.5f | val_loss=%.5f",
                    epoch, self.max_epochs, train_loss, val_loss,
                )

                if epochs_no_improve >= self.patience:
                    logger.info("Early stopping at epoch %d.", epoch)
                    break
            else:
                logger.info("Epoch %d/%d | train_loss=%.5f", epoch, self.max_epochs, train_loss)

        if best_state is not None:
            self._net.load_state_dict(best_state)

        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Generate forecasts.

        Args:
            X: Input array ``(n_samples, seq_len, n_features)``.

        Returns:
            Predictions ``(n_samples, horizon)`` or ``(n_samples,)`` if
            horizon == 1.
        """
        self._require_fitted()
        assert self._net is not None

        self._net.eval()
        tensor = torch.tensor(X, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            out = self._net(tensor)  # (n_samples, horizon)

        preds = out.cpu().numpy().astype(np.float32)
        return preds.squeeze(-1) if self.horizon == 1 else preds

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save model weights to a file.

        Args:
            path: Destination ``.pt`` file path.
        """
        self._require_fitted()
        assert self._net is not None
        torch.save(self._net.state_dict(), path)
        logger.info("Saved LSTM weights to %s", path)

    def load(self, path: str) -> "LSTMModel":
        """Load model weights from a file.

        Args:
            path: Source ``.pt`` file path.

        Returns:
            self
        """
        if self._net is None:
            self._net = _LSTMNet(
                n_features=self.input_size,
                hidden_size=self.hidden_size,
                n_layers=self.n_layers,
                dropout=self.dropout,
                horizon=self.horizon,
            ).to(self.device)
        self._net.load_state_dict(torch.load(path, map_location=self.device))
        self._is_fitted = True
        logger.info("Loaded LSTM weights from %s", path)
        return self

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _train_epoch(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
    ) -> float:
        self._net.train()  # type: ignore[union-attr]
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            optimizer.zero_grad()
            preds = self._net(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(self._net.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(X_batch)
        return total_loss / len(loader.dataset)  # type: ignore[arg-type]

    def _eval_epoch(self, loader: DataLoader, criterion: nn.Module) -> float:
        self._net.eval()  # type: ignore[union-attr]
        total_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                preds = self._net(X_batch)
                loss = criterion(preds, y_batch)
                total_loss += loss.item() * len(X_batch)
        return total_loss / len(loader.dataset)  # type: ignore[arg-type]
