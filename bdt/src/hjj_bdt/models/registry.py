"""Model registry: `model.name` in the config -> classifier class."""
from __future__ import annotations

from typing import Dict, Type

from .base import BaseClassifier
from .xgb import XGBoostClassifier

MODELS: Dict[str, Type[BaseClassifier]] = {
    "xgboost": XGBoostClassifier,
}


def register_model(name: str, cls: Type[BaseClassifier]) -> None:
    MODELS[name] = cls


def build_model(model_cfg: dict, seed: int = 42) -> BaseClassifier:
    name = model_cfg.get("name", "xgboost")
    if name not in MODELS:
        raise KeyError(f"unknown model `{name}`; registered: {sorted(MODELS)}")
    return MODELS[name](model_cfg.get("params"), model_cfg.get("early_stopping"), seed)


def load_model(name: str, path) -> BaseClassifier:
    return MODELS[name].load(path)
