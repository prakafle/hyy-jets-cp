"""Score, mass and Delta-phi distributions."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt

from .style import CP_COLORS, CP_POINTS, INK_2, SLOTS, process_color, process_label


def plot_train_test_scores(infold: Dict[str, tuple], oof: Dict[str, tuple], title: str = "", bins: int = 40):
    """Port of the legacy `compare_train_test`.
    infold / oof: {'signal': (scores, weights), 'background': (scores, weights)}.
    Filled = trained-on (in-fold), points = out-of-fold (test)."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    edges = np.linspace(0, 1, bins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    colors = {"signal": SLOTS[2], "background": SLOTS[0]}
    for label in ("background", "signal"):
        if label in infold:
            s, w = infold[label]
            ax.hist(s, bins=edges, weights=w, density=True, histtype="stepfilled", alpha=0.35,
                    color=colors[label], label=f"{label} (train)")
        if label in oof:
            s, w = oof[label]
            h, _ = np.histogram(s, bins=edges, weights=w, density=True)
            n, _ = np.histogram(s, bins=edges)
            err = np.divide(h, np.sqrt(n), out=np.zeros_like(h), where=n > 0)
            ax.errorbar(centers, h, yerr=err, fmt="o", markersize=4, color=colors[label], label=f"{label} (test)")
    ax.set(xlabel="BDT score", ylabel="Normalised (weighted)", title=title, yscale="log")
    ax.legend()
    return fig


def plot_mass_stack(h_m_by_process: Dict[str, tuple], window, title: str = "", bins=np.linspace(110, 140, 31)):
    """Stacked weighted m_yy per background process, signal as a line on top of the stack."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bkgs = [p for p in h_m_by_process if p != "ggh"]
    if bkgs:
        ax.hist([h_m_by_process[p][0] for p in bkgs], bins=bins, weights=[h_m_by_process[p][1] for p in bkgs],
                stacked=True, color=[process_color(p) for p in bkgs], label=[process_label(p) for p in bkgs],
                edgecolor="white", linewidth=0.8)
    if "ggh" in h_m_by_process:
        s, w = h_m_by_process["ggh"]
        ax.hist(s, bins=bins, weights=w, histtype="step", color=process_color("ggh"), linewidth=2,
                label=process_label("ggh"))
    for x in window:
        ax.axvline(x, color=INK_2, linestyle="--", linewidth=1)
    ax.set(xlabel=r"$m_{\gamma\gamma}$ [GeV]", ylabel="Events (weighted)", title=title)
    ax.legend()
    return fig


def plot_cp_dphi(before: Dict[tuple, tuple], after: Dict[tuple, tuple], xlabel: str, title: str = "", bins: int = 24):
    """Normalised Delta phi_jj per CP point, before (left) and after (right) the selection."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    for ax, data, sub in ((axes[0], before, "before BDT selection"), (axes[1], after, "after BDT selection")):
        for cp, label in CP_POINTS:
            if cp not in data or len(data[cp][0]) == 0:
                continue
            v, w = data[cp]
            ax.hist(v, bins=edges, weights=w, density=True, histtype="step", color=CP_COLORS[cp], label=label)
        ax.set(xlabel=xlabel, title=sub)
    axes[0].set_ylabel("Normalised")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 0.93))
    return fig


def plot_feature_grid(df, features: List[str], processes: List[str], weight_col: str = "weight", ncols: int = 4):
    n = len(features)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows), squeeze=False)
    for ax, feat in zip(axes.flat, features):
        vals = df[feat].to_numpy()
        lo, hi = np.nanpercentile(vals, [0.5, 99.5])
        edges = np.linspace(lo, hi if hi > lo else lo + 1, 41)
        for p in processes:
            m = (df["process"].astype(str) == p).to_numpy()
            ax.hist(vals[m], bins=edges, weights=df.loc[m, weight_col], density=True, histtype="step",
                    color=process_color(p), label=process_label(p))
        ax.set_title(feat, fontsize=10)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    return fig
