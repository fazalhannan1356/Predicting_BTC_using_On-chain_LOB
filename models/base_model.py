"""
models/base_model.py
─────────────────────
Abstract base for all predictive models in the BTC engine.
Phase 2 will implement XGBoostPredictor and LSTMPredictor here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class BasePredictor(ABC):
    """Common interface for all horizon-specific predictors."""

    def __init__(self, horizon: str):
        """
        Parameters
        ----------
        horizon : one of '5m', '15m', '1h', '4h'
        """
        self.horizon = horizon
        self._trained = False

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BasePredictor":
        """Train the model. Returns self for chaining."""
        ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability of positive return. Shape: (n_samples,)"""
        ...

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Return directional signal: +1, 0, -1."""
        proba = self.predict_proba(X)
        signals = np.where(proba > threshold + 0.05,  1,
                  np.where(proba < threshold - 0.05, -1, 0))
        return signals

    @property
    def is_trained(self) -> bool:
        return self._trained

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(horizon={self.horizon}, trained={self._trained})"
