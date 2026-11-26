"""Common interface for classification strategies.

A strategy trains its models (k-fold), produces out-of-fold scores, and maps those
scores to two selection variables (x, y) with the selection x >= t1 and y >= t2.
Everything downstream (scans, metrics, plots, comparison) only relies on this."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..dataset import EventTable
from ..evaluation.optimize import default_grid
from ..training.kfold import KFoldTrainer


@dataclass
class ModelView:
    """One trained classifier output, for ROC / overtraining plots."""
    name: str
    score_column: str
    signal_processes: List[str]
    background_processes: List[str]
    mask_column: Optional[str] = None  # restrict to events where this boolean column is True


class Strategy(ABC):
    type: str = "base"

    def __init__(self, cfg):
        self.cfg = cfg
        self.scfg = cfg["strategy"]
        self.signal_class: str = self.scfg.get("signal_class", "ggh")
        self.seed = int(cfg.get("seed", 42))

    def plane_values(self, table) -> Optional[np.ndarray]:
        """Values of weights.planing.var for every event (None without planing)."""
        pcfg = self.cfg["weights"].get("planing")
        if not pcfg:
            return None
        if pcfg["var"] not in table.df:
            raise ValueError(f"weights.planing.var `{pcfg['var']}` is not in the event table; add it to "
                             "features.spectators")
        return table.df[pcfg["var"]].to_numpy(dtype=float)

    # ---- training / scoring ------------------------------------------------
    @abstractmethod
    def fit(self, table: EventTable) -> None: ...

    @abstractmethod
    def score(self, table: EventTable, infold: bool = False) -> pd.DataFrame:
        """Score columns for every event of `table` (by its fold's model).
        infold=True uses a model that trained on the event (overtraining checks)."""

    @abstractmethod
    def selection_variables(self, scores: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]: ...

    @abstractmethod
    def trainers(self) -> Dict[str, KFoldTrainer]: ...

    @abstractmethod
    def model_views(self) -> List[ModelView]: ...

    @property
    @abstractmethod
    def background_processes(self) -> List[str]: ...

    # ---- working points ----------------------------------------------------
    def grid(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        g = default_grid(int(self.cfg["evaluation"].get("n_thresholds", 51)))
        return g, g

    def valid_grid(self, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        return np.ones((len(t1), len(t2)), dtype=bool)

    def select(self, scores: pd.DataFrame, wp: dict) -> np.ndarray:
        x, y = self.selection_variables(scores)
        sel = np.nan_to_num(x, nan=-np.inf) >= wp["t1"]
        if y is not None and wp.get("t2") is not None:
            sel &= np.nan_to_num(y, nan=-np.inf) >= wp["t2"]
        return sel

    # ---- persistence -------------------------------------------------------
    def state(self) -> dict:
        return {}

    def set_state(self, state: dict) -> None:
        pass

    def save(self, directory) -> None:
        d = Path(directory)
        for name, tr in self.trainers().items():
            tr.save(d / name)
        (d / "strategy.json").write_text(json.dumps({"type": self.type, **self.state()}, indent=2))

    def load(self, directory) -> None:
        d = Path(directory)
        self.set_state(json.loads((d / "strategy.json").read_text()))
        for name in list(self.trainers()):
            setattr(self, f"_{name}", KFoldTrainer.load(d / name, self.cfg["model"], self.cfg["weights"]))


def build_strategy(cfg) -> Strategy:
    from .chained import ChainedStrategy
    from .multiclass import MulticlassStrategy

    kind = cfg["strategy"]["type"]
    return {"multiclass": MulticlassStrategy, "chained": ChainedStrategy}[kind](cfg)
