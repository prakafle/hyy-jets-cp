"""Classifier-level metrics: weighted ROC/AUC, overtraining KS tests, confusion matrices."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve


def _view_mask(df: pd.DataFrame, scores: pd.DataFrame, view, processes: List[str]) -> np.ndarray:
    m = df["process"].astype(str).isin(processes).to_numpy() & np.isfinite(scores[view.score_column].to_numpy())
    if view.mask_column:
        m &= scores[view.mask_column].to_numpy().astype(bool)
    return m & (df["eval_weight"].to_numpy() > 0)


def roc_for_view(df, scores, view, background: Optional[str] = None) -> dict:
    """Weighted ROC of view.score_column: signal processes vs one (or all) background process."""
    bkgs = [background] if background else view.background_processes
    m = _view_mask(df, scores, view, view.signal_processes + bkgs)
    y = df.loc[m, "process"].astype(str).isin(view.signal_processes).to_numpy().astype(int)
    s = scores.loc[m, view.score_column].to_numpy()
    w = df.loc[m, "eval_weight"].to_numpy()
    if len(np.unique(y)) < 2:
        return {"auc": float("nan"), "fpr": np.array([]), "tpr": np.array([])}
    fpr, tpr, _ = roc_curve(y, s, sample_weight=w)
    return {"auc": float(roc_auc_score(y, s, sample_weight=w)), "fpr": fpr, "tpr": tpr}


def auc_table(df, scores, views) -> Dict[str, Dict[str, float]]:
    out = {}
    for v in views:
        row = {"all": roc_for_view(df, scores, v)["auc"]}
        for b in v.background_processes:
            row[b] = roc_for_view(df, scores, v, b)["auc"]
        out[v.name] = row
    return out


def overtraining_ks(df, scores_oof, scores_infold, views) -> Dict[str, Dict[str, dict]]:
    """KS test between in-fold (trained-on) and out-of-fold score distributions, per class."""
    out = {}
    for v in views:
        res = {}
        for label, procs in (("signal", v.signal_processes), ("background", v.background_processes)):
            # each frame carries its own eval_weight (in-fold: all trained-on events count)
            m_oof = _view_mask(df, scores_oof, v, procs)
            m_in = _view_mask(scores_infold, scores_infold, v, procs)
            a = scores_infold.loc[m_in, v.score_column].to_numpy()
            b = scores_oof.loc[m_oof, v.score_column].to_numpy()
            if len(a) < 2 or len(b) < 2:
                continue
            ks = stats.ks_2samp(a, b)
            res[label] = {"ks_stat": float(ks.statistic), "p_value": float(ks.pvalue)}
        out[v.name] = res
    return out


def weighted_confusion(true_labels: np.ndarray, pred_labels: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    """Row-normalised (true class) weighted confusion matrix."""
    cm = np.zeros((n, n))
    ok = (true_labels >= 0) & (pred_labels >= 0)
    np.add.at(cm, (true_labels[ok], pred_labels[ok]), w[ok])
    rows = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)


def selection_table(df: pd.DataFrame, selected: np.ndarray, mass_window) -> pd.DataFrame:
    """Per-sample yields before/after the selection, inside the mass window."""
    lo, hi = mass_window
    win = df["h_m"].between(lo, hi).to_numpy() & (df["eval_weight"].to_numpy() > 0)
    rows = []
    for name, g in df.groupby("sample", observed=True):
        m = (df["sample"] == name).to_numpy() & win
        w = df["eval_weight"].to_numpy()
        before, after = w[m].sum(), w[m & selected].sum()
        rows.append({"sample": name, "process": str(g["process"].iloc[0]),
                     "mc_events_before": int(m.sum()), "mc_events_after": int((m & selected).sum()),
                     "yield_before": before, "yield_after": after,
                     "stat_unc_after": float(np.sqrt((w[m & selected] ** 2).sum())),
                     "efficiency": after / before if before > 0 else 0.0})
    return pd.DataFrame(rows)
