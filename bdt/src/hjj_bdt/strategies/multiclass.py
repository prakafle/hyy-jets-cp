"""Strategy A: one multi-class BDT (default classes aajj / vbf / ggh)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..dataset import EventTable
from ..training.kfold import KFoldTrainer
from .base import ModelView, Strategy


class MulticlassStrategy(Strategy):
    type = "multiclass"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.classes: List[str] = list(self.scfg.get("classes", ["aajj", "vbf", "ggh"]))
        if self.signal_class not in self.classes:
            raise ValueError("signal_class must be one of strategy.classes")
        self.class_map = {c: i for i, c in enumerate(self.classes)}
        sel = self.scfg.get("selection", {})
        self.mode = sel.get("mode", "two_cut")
        self.f_aajj = float(sel.get("f_aajj", 0.5))
        self._model = KFoldTrainer(cfg["model"], cfg["weights"], self.seed, name="A_multiclass")

    @property
    def background_processes(self) -> List[str]:
        return [c for c in self.classes if c != self.signal_class]

    def trainers(self) -> Dict[str, KFoldTrainer]:
        return {"model": self._model}

    def fit(self, table: EventTable) -> None:
        self._model.fit(table.X(), table.labels(self.class_map), table.df["weight"].to_numpy(),
                        table.folds, table.eval_folds(), plane=self.plane_values(table))

    def score(self, table: EventTable, infold: bool = False) -> pd.DataFrame:
        pred = (self._model.predict_infold if infold else self._model.predict_oof)(table.X(), table.folds)
        return pd.DataFrame({f"pA_{c}": pred[:, i] for c, i in self.class_map.items()}, index=table.df.index)

    def selection_variables(self, scores: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        p_sig = scores[f"pA_{self.signal_class}"].to_numpy()
        if self.mode == "two_cut":
            if "vbf" not in self.classes:
                raise ValueError("two_cut mode needs a `vbf` class")
            p_vbf = scores["pA_vbf"].to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                purity = p_sig / (p_sig + p_vbf)
            return p_sig, purity
        if self.mode == "discriminant":
            f = self.f_aajj
            with np.errstate(invalid="ignore", divide="ignore"):
                d = p_sig / (p_sig + f * scores["pA_aajj"].to_numpy() + (1 - f) * scores["pA_vbf"].to_numpy())
            return d, None
        raise ValueError(f"unknown selection mode {self.mode}")

    def grid(self):
        t1, t2 = super().grid()
        return (t1, None) if self.mode == "discriminant" else (t1, t2)

    def model_views(self) -> List[ModelView]:
        return [ModelView(f"A: p({self.signal_class})", f"pA_{self.signal_class}", [self.signal_class],
                          self.background_processes)]

    def state(self) -> dict:
        return {"classes": self.classes, "mode": self.mode, "f_aajj": self.f_aajj}
