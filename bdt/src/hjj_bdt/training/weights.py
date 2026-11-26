"""Training-weight policies. Physical weights are never modified; these are only
the sample weights handed to the classifier."""
from __future__ import annotations

from typing import Optional

import numpy as np


def plane_factors(x: np.ndarray, w: np.ndarray, y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Per-event factors that make the weighted distribution of x flat within each class ("planing"), so the classifier
    cannot use x, or its marginal correlations with the inputs, to separate the classes. Events outside the edges
    or with an empty bin keep factor 1."""
    f = np.ones(len(x))
    idx = np.digitize(x, edges) - 1
    inside = (idx >= 0) & (idx < len(edges) - 1) & np.isfinite(x)
    for c in np.unique(y[y >= 0]):
        m = inside & (y == c)
        h = np.bincount(idx[m], weights=w[m], minlength=len(edges) - 1)
        ok = h > 0
        target = h[ok].mean() if ok.any() else 1.0
        scale = np.where(ok, target / np.where(ok, h, 1.0), 1.0)
        f[m] = scale[idx[m]]
    return f


def training_weights(w: np.ndarray, y: np.ndarray, policy: str = "balance_classes",
                     negative: str = "keep", plane: Optional[np.ndarray] = None,
                     plane_edges: Optional[np.ndarray] = None) -> np.ndarray:
    """w: physical weights, y: integer labels (events with y < 0 get weight 0).

    balance_classes: every class gets the same total weight (legacy behaviour).
    raw            : physical weights as they are.
    The result is rescaled so the mean weight over used events is 1, which keeps
    regularisation such as XGBoost's min_child_weight independent of the
    arbitrary units of the event weights."""
    w = np.asarray(w, dtype=float).copy()
    y = np.asarray(y)
    if negative == "abs":
        w = np.abs(w)
    elif negative == "zero":
        w = np.clip(w, 0.0, None)
    used = y >= 0
    w[~used] = 0.0
    if negative == "keep" and np.any(w[used] < 0):
        raise ValueError(f"{int(np.sum(w[used] < 0))} training events have negative weights, which XGBoost >= 2 "
                         "rejects; set weights.negative to abs or zero (evaluation always keeps the sign)")
    if plane is not None:
        w = w * plane_factors(np.asarray(plane, dtype=float), w, y, np.asarray(plane_edges, dtype=float))
    if policy == "balance_classes":
        classes = np.unique(y[used])
        totals = {c: w[y == c].sum() for c in classes}
        target = max(totals.values())
        for c in classes:
            if totals[c] > 0:
                w[y == c] *= target / totals[c]
    elif policy != "raw":
        raise ValueError(f"unknown training-weight policy {policy}")
    mean = w[used].mean() if used.any() else 1.0
    return w / mean if mean > 0 else w
