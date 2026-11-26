"""Feature importance: gain (per model, fold-averaged), strategy-level permutation
importance (drop in significance at the fixed working point) and optional SHAP."""
from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np

from .optimize import scan
from .significance import METRICS

log = logging.getLogger(__name__)


def gain_importance(strategy) -> Dict[str, Dict[str, Dict[str, float]]]:
    return {name: tr.feature_importance("gain") for name, tr in strategy.trainers().items()}


def permutation_importance(strategy, table, wp: dict, *, signal_weights, background_processes, mass_window,
                           metric: str, max_events: int = 400000, seed: int = 0) -> Dict[str, dict]:
    """For each training feature: shuffle it among the evaluated events, re-score with
    the fold models and recompute Z at the fixed working point `wp`."""
    rng = np.random.default_rng(seed)
    df = table.df
    idx = np.flatnonzero(df["eval_weight"].to_numpy() > 0)
    if len(idx) > max_events:
        idx = np.sort(rng.choice(idx, max_events, replace=False))
    sub = table.subset(idx)
    scale = (df["eval_weight"].to_numpy() > 0).sum() / len(idx)
    ew = sub.eval_weight * scale

    t1 = np.array([wp["t1"]])
    t2 = None if wp.get("t2") is None else np.array([wp["t2"]])

    def z_of(tbl):
        x, y = strategy.selection_variables(strategy.score(tbl))
        res = scan(x, y, tbl.df, ew, t1, t2, signal_weights=signal_weights,
                   background_processes=background_processes, mass_window=mass_window)
        return float(METRICS[metric](res.s(), res.b())[0, 0])

    z0 = z_of(sub)
    out = {}
    for feat in table.train_features:
        perm = sub.subset(np.arange(len(sub)))
        perm.df[feat] = rng.permutation(perm.df[feat].to_numpy())
        z = z_of(perm)
        out[feat] = {"z_nominal": z0, "z_permuted": z, "delta_z": z0 - z, "rel_delta_z": (z0 - z) / z0 if z0 else 0.0}
        log.info("permutation importance %-16s dZ = %+.4f", feat, z0 - z)
    return out


def shap_importance(strategy, table, max_events: int = 20000, seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Mean |SHAP| per feature for the first fold model of every trainer (optional dependency)."""
    import shap  # noqa: WPS433

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(table), min(max_events, len(table)), replace=False)
    X = table.X().iloc[np.sort(idx)]
    out = {}
    for name, tr in strategy.trainers().items():
        model = tr.models[sorted(tr.models)[0]]
        vals = shap.TreeExplainer(model.model).shap_values(X.to_numpy())
        vals = np.asarray(vals)
        if vals.ndim == 3:  # multiclass: (n, features, classes) or (classes, n, features)
            axis_feat = 1 if vals.shape[1] == X.shape[1] else 2
            mean_abs = np.abs(vals).mean(axis=tuple(a for a in range(3) if a != axis_feat))
        else:
            mean_abs = np.abs(vals).mean(axis=0)
        out[name] = {f: float(v) for f, v in zip(X.columns, mean_abs)}
    return out
