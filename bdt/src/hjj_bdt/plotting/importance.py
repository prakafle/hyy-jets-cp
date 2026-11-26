"""Feature-importance bar charts."""
from __future__ import annotations

from typing import Dict

import numpy as np
import matplotlib.pyplot as plt

from .style import STRATEGY_COLORS


def plot_importance(groups: Dict[str, Dict[str, float]], xlabel: str, title: str = "",
                    errors: Dict[str, Dict[str, float]] = None):
    """groups: {model_label: {feature: value}} -> horizontal grouped bars, features
    sorted by the first group's value."""
    labels = list(groups)
    feats = sorted(groups[labels[0]], key=lambda f: groups[labels[0]][f])
    n, height = len(labels), 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(feats) * max(n, 1.5) + 1.2))
    y = np.arange(len(feats))
    for k, lab in enumerate(labels):
        vals = [groups[lab].get(f, 0.0) for f in feats]
        err = [errors[lab].get(f, 0.0) for f in feats] if errors and lab in errors else None
        ax.barh(y + (k - (n - 1) / 2) * height, vals, height=height * 0.9, xerr=err,
                color=STRATEGY_COLORS[k % len(STRATEGY_COLORS)], label=lab, error_kw={"linewidth": 1})
    ax.set_yticks(y)
    ax.set_yticklabels(feats)
    ax.set(xlabel=xlabel, title=title)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color="#52514e", linewidth=0.8)
    if n > 1:
        ax.legend()
    fig.tight_layout()
    return fig
