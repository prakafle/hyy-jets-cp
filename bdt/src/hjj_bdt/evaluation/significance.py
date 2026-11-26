"""Significance metrics (vectorised). All scale as sqrt(luminosity)."""
from __future__ import annotations

import numpy as np


def s_over_sqrt_b(s, b):
    s, b = np.asarray(s, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((b > 0) & (s > 0), s / np.sqrt(b), 0.0)


def s_over_sqrt_sb(s, b):
    """The metric the legacy `amsasimov()` actually returned."""
    s, b = np.asarray(s, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((s > 0) & (s + b > 0), s / np.sqrt(s + b), 0.0)


def asimov_z(s, b):
    """Asimov median discovery significance, Eq. 97 of arXiv:1007.1727."""
    s, b = np.asarray(s, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = 2.0 * ((s + b) * np.log1p(s / b) - s)
        return np.where((s > 0) & (b > 0), np.sqrt(np.clip(val, 0.0, None)), 0.0)


METRICS = {
    "s_over_sqrt_b": s_over_sqrt_b,
    "s_over_sqrt_sb": s_over_sqrt_sb,
    "asimov_z": asimov_z,
}

LABELS = {
    "s_over_sqrt_b": r"$s/\sqrt{b}$",
    "s_over_sqrt_sb": r"$s/\sqrt{s+b}$",
    "asimov_z": r"$Z_{\mathrm{Asimov}}$",
}


def compute(metric: str, s, b):
    return METRICS[metric](s, b)
