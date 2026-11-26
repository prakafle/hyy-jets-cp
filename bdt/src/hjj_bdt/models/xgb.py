"""XGBoost implementation of BaseClassifier (binary and multi-class)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import xgboost as xgb

from .base import BaseClassifier


class XGBoostClassifier(BaseClassifier):
    name = "xgboost"

    def _make(self, n_classes: int, with_es: bool) -> xgb.XGBClassifier:
        params = dict(self.params)
        params.setdefault("random_state", self.seed)
        if n_classes > 2:
            params.update(objective="multi:softprob", eval_metric=params.get("eval_metric", "mlogloss"))
        else:
            params.update(objective="binary:logistic", eval_metric=params.get("eval_metric", "logloss"))
        if with_es:
            params["early_stopping_rounds"] = int(self.early_stopping.get("rounds", 30))
        return xgb.XGBClassifier(**params)

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.n_classes = int(y.max()) + 1
        self.feature_names = list(getattr(X, "columns", [f"f{i}" for i in range(np.shape(X)[1])]))
        X = np.asarray(X)
        es = bool(self.early_stopping.get("enabled", False))
        self.model = self._make(self.n_classes, es)
        if es:
            rng = np.random.default_rng(self.seed)
            is_val = rng.random(len(y)) < float(self.early_stopping.get("validation_fraction", 0.1))
            self.model.fit(X[~is_val], y[~is_val], sample_weight=w[~is_val],
                           eval_set=[(X[is_val], y[is_val])], sample_weight_eval_set=[w[is_val]], verbose=False)
        else:
            self.model.fit(X, y, sample_weight=w, verbose=False)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(np.asarray(X))

    def feature_importance(self, kind: str = "gain") -> Dict[str, float]:
        raw = self.model.get_booster().get_score(importance_type=kind)
        names = self.feature_names or []
        out = {n: 0.0 for n in names}
        for key, val in raw.items():  # keys are f0, f1, ... because we fit on numpy
            idx = int(key[1:]) if key.startswith("f") and key[1:].isdigit() else None
            out[names[idx] if idx is not None else key] = float(val)
        total = sum(out.values()) or 1.0
        return {k: v / total for k, v in out.items()}

    def info(self) -> dict:
        best = getattr(self.model, "best_iteration", None)
        return {"best_iteration": int(best) if best is not None else None,
                "n_trees": int(self.model.get_booster().num_boosted_rounds())}

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path.with_suffix(".json")))
        meta = {"n_classes": self.n_classes, "feature_names": self.feature_names, "params": self.params,
                "early_stopping": self.early_stopping, "seed": self.seed, **self.info()}
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str))

    @classmethod
    def load(cls, path) -> "XGBoostClassifier":
        path = Path(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        obj = cls(meta["params"], meta["early_stopping"], meta["seed"])
        obj.n_classes, obj.feature_names = meta["n_classes"], meta["feature_names"]
        obj.model = xgb.XGBClassifier()
        obj.model.load_model(str(path.with_suffix(".json")))
        return obj
