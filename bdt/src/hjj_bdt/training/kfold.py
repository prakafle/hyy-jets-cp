"""K-fold training with out-of-fold (OOF) predictions.

Model i is trained on events with fold != i and scores events with fold == i, so
every evaluated event is scored by a model that never saw it."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from ..models.registry import build_model, load_model
from .weights import training_weights

log = logging.getLogger(__name__)

MaskSpec = Union[None, np.ndarray, Dict[int, np.ndarray]]


class KFoldTrainer:
    def __init__(self, model_cfg: dict, weights_cfg: dict, seed: int = 42, name: str = "model"):
        self.model_cfg = model_cfg
        self.weights_cfg = weights_cfg
        self.seed = seed
        self.name = name
        self.models: Dict[int, object] = {}
        self.fold_info: Dict[int, dict] = {}
        self.train_index: Dict[int, np.ndarray] = {}  # kept for leakage tests
        self.n_classes: Optional[int] = None

    @staticmethod
    def _mask_for(extra: MaskSpec, i: int, n: int) -> np.ndarray:
        if extra is None:
            return np.ones(n, dtype=bool)
        if isinstance(extra, dict):
            return np.asarray(extra[i], dtype=bool)
        return np.asarray(extra, dtype=bool)

    def fit(self, X, y, w_phys, folds, eval_folds: List[int], extra_mask: MaskSpec = None,
            plane: Optional[np.ndarray] = None) -> "KFoldTrainer":
        """X: DataFrame of training features for ALL events; y: labels (-1 = not used);
        w_phys: physical weights; extra_mask: restricts training events, optionally per fold;
        plane: values of the weights.planing variable for ALL events (training weights flattened in it per class)."""
        pcfg = self.weights_cfg.get("planing")
        edges = None
        if pcfg:
            if plane is None:
                raise ValueError(f"[{self.name}] weights.planing is set but no values of `{pcfg['var']}` were passed")
            lo, hi = pcfg.get("range", [-np.pi, np.pi])
            edges = np.linspace(float(lo), float(hi), int(pcfg.get("bins", 24)) + 1)
        y = np.asarray(y)
        folds = np.asarray(folds)
        self.n_classes = int(y.max()) + 1
        for i in eval_folds:
            sel = (folds != i) & (y >= 0) & self._mask_for(extra_mask, i, len(y))
            idx = np.flatnonzero(sel)
            present = np.unique(y[idx])
            if len(present) < 2:
                raise ValueError(f"[{self.name}] fold {i}: training events of only class(es) {present.tolist()} "
                                 "(e.g. a stage-1 cut that removes every stage-2 background); nothing to train")
            w_train = training_weights(np.asarray(w_phys)[idx], y[idx],
                                       self.weights_cfg.get("training", "balance_classes"),
                                       self.weights_cfg.get("negative", "keep"),
                                       plane=None if edges is None else np.asarray(plane)[idx], plane_edges=edges)
            model = build_model(self.model_cfg, seed=self.seed + i)
            t0 = time.time()
            model.fit(X.iloc[idx], y[idx], sample_weight=w_train)
            dt = time.time() - t0
            self.models[i] = model
            self.train_index[i] = idx
            counts = {int(c): int((y[idx] == c).sum()) for c in range(self.n_classes)}
            self.fold_info[i] = {"n_train": int(len(idx)), "n_train_per_class": counts,
                                 "train_seconds": round(dt, 2), **model.info()}
            log.info("[%s] fold %d: %d training events %s, %.1fs, %s",
                     self.name, i, len(idx), counts, dt, model.info())
        return self

    def predict_oof(self, X, folds) -> np.ndarray:
        """(n, n_classes); rows whose fold has no model are NaN."""
        folds = np.asarray(folds)
        out = np.full((len(folds), self.n_classes), np.nan)
        for i, model in self.models.items():
            rows = np.flatnonzero(folds == i)
            if len(rows):
                out[rows] = model.predict_proba(X.iloc[rows])
        return out

    def predict_infold(self, X, folds) -> np.ndarray:
        """Score each event with a model that was trained on its fold (overtraining checks); events excluded
        from training by labels/masks are scored too."""
        folds = np.asarray(folds)
        out = np.full((len(folds), self.n_classes), np.nan)
        model_ids = sorted(self.models)
        for f in np.unique(folds):
            candidates = [i for i in model_ids if i != f]
            if not candidates:
                continue
            rows = np.flatnonzero(folds == f)
            out[rows] = self.models[candidates[0]].predict_proba(X.iloc[rows])
        return out

    def predict_model(self, i: int, X) -> np.ndarray:
        return self.models[i].predict_proba(X)

    def feature_importance(self, kind: str = "gain") -> Dict[str, Dict[str, float]]:
        """{feature: {'mean': .., 'std': ..}} across folds."""
        per_fold = [m.feature_importance(kind) for m in self.models.values()]
        names = per_fold[0].keys() if per_fold else []
        return {n: {"mean": float(np.mean([p.get(n, 0.0) for p in per_fold])),
                    "std": float(np.std([p.get(n, 0.0) for p in per_fold]))} for n in names}

    # ---- persistence -------------------------------------------------------
    def save(self, directory) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        for i, model in self.models.items():
            model.save(d / f"fold_{i}")
        (d / "trainer.json").write_text(json.dumps({
            "name": self.name, "model_name": self.model_cfg.get("name", "xgboost"),
            "n_classes": self.n_classes, "folds": sorted(self.models), "fold_info": self.fold_info,
        }, indent=2))

    @classmethod
    def load(cls, directory, model_cfg: dict, weights_cfg: dict) -> "KFoldTrainer":
        d = Path(directory)
        meta = json.loads((d / "trainer.json").read_text())
        obj = cls(model_cfg, weights_cfg, name=meta["name"])
        obj.n_classes = meta["n_classes"]
        obj.fold_info = {int(k): v for k, v in meta["fold_info"].items()}
        for i in meta["folds"]:
            obj.models[int(i)] = load_model(meta["model_name"], d / f"fold_{i}")
        return obj
