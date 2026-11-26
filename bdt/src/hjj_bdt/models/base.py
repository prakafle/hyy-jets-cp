"""Classifier interface. Implement this to plug in another ML algorithm."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Sequence

import numpy as np


class BaseClassifier(ABC):
    def __init__(self, params: Optional[dict] = None, early_stopping: Optional[dict] = None, seed: int = 42):
        self.params = dict(params or {})
        self.early_stopping = dict(early_stopping or {})
        self.seed = seed
        self.n_classes: Optional[int] = None
        self.feature_names: Optional[Sequence[str]] = None

    @abstractmethod
    def fit(self, X, y, sample_weight=None) -> "BaseClassifier":
        """Train. Any early-stopping validation split must be carved out of (X, y)."""

    @abstractmethod
    def predict_proba(self, X) -> np.ndarray:
        """(n_events, n_classes) class probabilities."""

    @abstractmethod
    def save(self, path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path) -> "BaseClassifier": ...

    def feature_importance(self, kind: str = "gain") -> Dict[str, float]:
        return {}

    def info(self) -> dict:
        return {}
