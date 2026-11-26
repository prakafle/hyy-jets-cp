"""Strategy B: two chained binary BDTs, entirely in memory.

Stage 1 separates the signal from the stage-1 backgrounds (aajj). Stage 2 is trained
on events that pass s1 >= t1_train and separates the signal from the stage-2
backgrounds (VBF). Each fold i has its own chain (stage1_i, stage2_i), both trained
only on folds != i, so the full chain applied to fold i never saw those events."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..dataset import EventTable
from ..evaluation.optimize import default_grid, scan, signal_weights_for
from ..training.kfold import KFoldTrainer
from .base import ModelView, Strategy

log = logging.getLogger(__name__)


class ChainedStrategy(Strategy):
    type = "chained"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.bkg1: List[str] = list(self.scfg["stage1"]["background"])
        self.bkg2: List[str] = list(self.scfg["stage2"]["background"])
        self.include_aajj = bool(self.scfg["stage2"].get("include_aajj_in_training", False))
        self.t1_cfg = self.scfg.get("t1_train", {"mode": "optimise"})
        self.t1_train: Optional[float] = None
        self._stage1 = KFoldTrainer(cfg["model"], cfg["weights"], self.seed, name="B_stage1")
        self._stage2 = KFoldTrainer(cfg["model"], cfg["weights"], self.seed + 1000, name="B_stage2")

    @property
    def background_processes(self) -> List[str]:
        return list(dict.fromkeys(self.bkg1 + self.bkg2))

    def trainers(self) -> Dict[str, KFoldTrainer]:
        return {"stage1": self._stage1, "stage2": self._stage2}

    # ---- training ----------------------------------------------------------
    def _labels(self, table: EventTable, backgrounds: List[str]) -> np.ndarray:
        cmap = {p: 0 for p in backgrounds}
        cmap[self.signal_class] = 1
        return table.labels(cmap)

    def _optimise_t1(self, table: EventTable, s1: np.ndarray) -> float:
        ev = self.cfg["evaluation"]
        mask = table.process_mask([self.signal_class] + self.bkg1)
        grid = default_grid(int(ev.get("n_thresholds", 51)))
        res = scan(s1[mask], None, table.df.loc[mask], table.eval_weight[mask], grid, None,
                   signal_weights=signal_weights_for(self.cfg.samples, self.signal_class, ev.get("signal_samples", "all")),
                   background_processes=self.bkg1, mass_window=ev["mass_window"],
                   min_bkg_mc_events=int(ev.get("min_bkg_mc_events", 0)),
                   min_signal_mc_events=int(ev.get("min_signal_mc_events", 0)))
        best = res.best(ev["metric"])
        log.info("stage-1 threshold optimised on OOF scores: t1_train = %.4f (%s = %.3f)",
                 best["t1"], ev["metric"], best["z"][ev["metric"]])
        return float(best["t1"])

    def fit(self, table: EventTable) -> None:
        X, w, folds, eval_folds = table.X(), table.df["weight"].to_numpy(), table.folds, table.eval_folds()

        y1 = self._labels(table, self.bkg1)
        plane = self.plane_values(table)
        self._stage1.fit(X, y1, w, folds, eval_folds, plane=plane)
        s1_oof = self._stage1.predict_oof(X, folds)[:, 1]

        if self.t1_cfg.get("mode", "optimise") == "fixed":
            self.t1_train = float(self.t1_cfg["value"])
        else:
            self.t1_train = self._optimise_t1(table, s1_oof)

        # per-fold stage-2 training sets: events passing stage1_i (the chain of fold i)
        masks = {i: self._stage1.predict_model(i, X)[:, 1] >= self.t1_train for i in eval_folds}
        y2 = self._labels(table, self.bkg2 + (["aajj"] if self.include_aajj else []))
        self._stage2.fit(X, y2, w, folds, eval_folds, extra_mask=masks, plane=plane)

    # ---- scoring -----------------------------------------------------------
    def score(self, table: EventTable, infold: bool = False) -> pd.DataFrame:
        X, folds = table.X(), table.folds
        pred = (lambda tr: tr.predict_infold(X, folds)) if infold else (lambda tr: tr.predict_oof(X, folds))
        s1 = pred(self._stage1)[:, 1]
        s2 = pred(self._stage2)[:, 1]
        passed = s1 >= self.t1_train
        return pd.DataFrame({"pB_s1": s1, "pB_s2": np.where(passed, s2, np.nan), "pB_pass1": passed},
                            index=table.df.index)

    def selection_variables(self, scores: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        return scores["pB_s1"].to_numpy(), scores["pB_s2"].to_numpy()

    def grid(self):
        t1, t2 = super().grid()
        return np.unique(np.append(t1, self.t1_train)), t2

    def valid_grid(self, t1, t2) -> np.ndarray:
        # stage-2 scores only exist above the training cut
        return np.repeat((np.asarray(t1) >= self.t1_train - 1e-12)[:, None], len(t2), axis=1)

    def model_views(self) -> List[ModelView]:
        return [
            ModelView("B: stage 1", "pB_s1", [self.signal_class], self.bkg1),
            ModelView("B: stage 2", "pB_s2", [self.signal_class], self.bkg2, mask_column="pB_pass1"),
        ]

    def state(self) -> dict:
        return {"t1_train": self.t1_train, "bkg1": self.bkg1, "bkg2": self.bkg2,
                "include_aajj_in_training": self.include_aajj}

    def set_state(self, state: dict) -> None:
        self.t1_train = state["t1_train"]
