"""ROC curves, significance scans and frontiers."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt

from ..evaluation.significance import LABELS
from .style import INK_2, SEQUENTIAL, STRATEGY_COLORS, process_color, process_label


def plot_roc(rocs: Dict[str, dict], title: str = ""):
    """rocs: {background_process_or_'all': {'fpr','tpr','auc'}} for one classifier."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for bkg, r in rocs.items():
        if not len(r["fpr"]):
            continue
        color = INK_2 if bkg == "all" else process_color(bkg)
        label = ("all backgrounds" if bkg == "all" else f"vs {process_label(bkg)}") + f"  (AUC {r['auc']:.3f})"
        ax.plot(r["fpr"], r["tpr"], color=color, label=label, linestyle="--" if bkg == "all" else "-")
    ax.plot([0, 1], [0, 1], color="#c3c2b7", linewidth=1)
    ax.set(xlabel="Background efficiency (weighted)", ylabel="Signal efficiency (weighted)", title=title,
           xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right")
    return fig


def plot_scan_heatmap(scan, metric: str, best: dict, xlabel: str, ylabel: str, title: str = ""):
    z = scan.z(metric)
    zplot = np.where(np.isfinite(z), z, np.nan)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    if scan.is_1d:
        ax.plot(scan.t1, zplot[:, 0], color=STRATEGY_COLORS[0])
        ax.axvline(best["t1"], color=INK_2, linestyle="--", linewidth=1)
        ax.set(xlabel=xlabel, ylabel=LABELS[metric], title=title)
        return fig
    mesh = ax.pcolormesh(scan.t1, scan.t2, zplot.T, cmap=SEQUENTIAL, shading="nearest")
    fig.colorbar(mesh, ax=ax, label=LABELS[metric])
    ax.plot(best["t1"], best["t2"], marker="*", markersize=14, color="#eb6834", markeredgecolor="white",
            linestyle="none", label=f"best: {best['z'][metric]:.3f}")
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend(loc="lower left")
    ax.grid(False)
    return fig


def plot_z_slices(scan, metric: str, best: dict, xlabel: str, title: str = ""):
    """Z vs t1 at the best t2 (and vs t2 at the best t1): two panels, one y-scale each."""
    z = np.where(np.isfinite(scan.z(metric)), scan.z(metric), np.nan)
    ncols = 1 if scan.is_1d else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4), squeeze=False)
    ax = axes[0, 0]
    ax.plot(scan.t1, z[:, best["j"]], color=STRATEGY_COLORS[0])
    ax.axvline(best["t1"], color=INK_2, linestyle="--", linewidth=1)
    ax.set(xlabel=xlabel, ylabel=LABELS[metric], title=title if scan.is_1d else f"{title}  (t2 = {best.get('t2')})")
    if not scan.is_1d:
        ax = axes[0, 1]
        ax.plot(scan.t2, z[best["i"], :], color=STRATEGY_COLORS[1])
        ax.axvline(best["t2"], color=INK_2, linestyle="--", linewidth=1)
        ax.set(xlabel="t2", ylabel=LABELS[metric], title=f"t1 = {best['t1']:.4g}")
    fig.tight_layout()
    return fig


def plot_frontiers(curves: Dict[str, tuple], ylabel: str, title: str = "", logy: bool = False):
    """curves: {label: (x, y)} - one line per strategy."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for k, (label, (x, y)) in enumerate(curves.items()):
        ax.plot(x, y, color=STRATEGY_COLORS[k % len(STRATEGY_COLORS)], label=label, drawstyle="steps-post")
    ax.set(xlabel="Signal efficiency (in mass window)", ylabel=ylabel, title=title, xlim=(0, 1))
    if logy:
        ax.set_yscale("log")
    ax.legend()
    return fig
