"""Common plot style: rcParams, fixed colour order, weighted histograms with sqrt(sum w^2) errors, bands, ratio
panels, process label and PDF + PNG output.

    import plot_style as PS
    PS.style()
    fig, ax, rx = PS.ratio_figure()
    h, dh = PS.hist(x, w, edges)
    PS.step(ax, edges, h, color=PS.C[0], label="...")
    PS.band(ax, edges, h, dh, PS.C[0])
    PS.ratio(rx, edges, num, dnum, den, dden, color=..., label=...)
    PS.process_label(ax, "particle level, SM")
    PS.save(fig, outdir, "name")

Colours are used in the fixed order of C (never cycled); reference curves are black (C_REF).
"""
import os

import numpy as np

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
C_REF = "#1a1a1a"
C_BAND_REF = "0.55"
LS = ["--", "-", "-", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1))]
ENERGY = "13.6"
GEN = "MG5_aMC + Pythia8"
PROCESS = r"$pp \to H(\to\gamma\gamma) + \geq 2$ jets"


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
        "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 11, "legend.fontsize": 9,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.linewidth": 0.8,
        "lines.linewidth": 1.6, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def label_text(extra="", gen=GEN, process=PROCESS, energy=ENERGY):
    s = f"{gen}, $\\sqrt{{s}}$ = {energy} TeV, {process}"
    return s + (f", {extra}" if extra else "")


def process_label(ax, extra="", fontsize=7.8, **kw):
    """the generator / energy / process line just above the frame (keeps the plot area free for the legend)."""
    ax.text(0.0, 1.015, label_text(extra, **kw), transform=ax.transAxes, va="bottom", ha="left", fontsize=fontsize)


def axis_label(ax, name, unit=None, axis="x"):
    t = name + (f" [{unit}]" if unit else "")
    (ax.set_xlabel if axis == "x" else ax.set_ylabel)(t)


def dsigma_label(name, unit=None, xs_unit="fb"):
    """y label for a differential cross-section: d sigma / d<name> [fb/unit]."""
    return r"$\mathrm{d}\sigma\,/\,\mathrm{d}$" + name + (f" [{xs_unit}/{unit}]" if unit else f" [{xs_unit}]")


def hist(x, w, edges, overflow=True):
    """weighted histogram and its statistical error sqrt(sum w^2); overflow into the last bin, underflow into the first."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(x)
    xc = np.clip(x[ok], edges[0], edges[-1] - 1e-9 * (edges[-1] - edges[0])) if overflow else x[ok]
    n = np.histogram(xc, edges, weights=w[ok])[0]
    v = np.histogram(xc, edges, weights=w[ok] ** 2)[0]
    return n, np.sqrt(v)


def step(ax, edges, y, **kw):
    kw.setdefault("lw", 1.6)
    return ax.stairs(y, edges, baseline=None, **kw)


def band(ax, edges, y, dy, color, alpha=0.30, **kw):
    y, dy = np.asarray(y, float), np.asarray(dy, float)
    return ax.fill_between(edges, np.r_[y - dy, (y - dy)[-1]], np.r_[y + dy, (y + dy)[-1]], step="post",
                           color=color, alpha=alpha, lw=0, **kw)


def points(ax, edges, y, dy, color=C_REF, label=None, ms=3.8, **kw):
    cen = 0.5 * (np.asarray(edges[1:]) + np.asarray(edges[:-1]))
    return ax.errorbar(cen, y, yerr=dy, fmt="o", ms=ms, color=color, elinewidth=1.0, capsize=0, label=label, zorder=5, **kw)


def ratio(rx, edges, num, dnum, den, dden, color, label=None, ls="-", both_errors=False):
    """num/den step with error bars; by default only the numerator's error (show the denominator's as a band, ref_band)."""
    num, dnum, den, dden = (np.asarray(a, float) for a in (num, dnum, den, dden))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den
        e = np.abs(r) * np.sqrt((dnum / np.where(num != 0, num, 1)) ** 2
                                + ((dden / np.where(den != 0, den, 1)) ** 2 if both_errors else 0))
    step(rx, edges, r, color=color, ls=ls, label=label)
    cen = 0.5 * (np.asarray(edges[1:]) + np.asarray(edges[:-1]))
    rx.errorbar(cen, r, yerr=e, fmt="none", ecolor=color, elinewidth=0.9)
    return r, e


def ref_band(rx, edges, den, dden, color=C_BAND_REF, alpha=0.35, label=None):
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.asarray(den) > 0, np.asarray(dden) / np.asarray(den), 0)
    band(rx, edges, np.ones(len(rel)), rel, color, alpha, label=label)
    rx.axhline(1.0, color=C_REF, lw=0.8)


def auto_ratio_limits(rx, lo=0.3, hi=2.2, pad=0.08):
    a, b = rx.get_ylim()
    rx.set_ylim(max(lo, min(0.75, a - pad)), min(hi, max(1.35, b + pad)))


def ratio_figure(figsize=(5.6, 5.6), height_ratios=(3, 1.35)):
    import matplotlib.pyplot as plt
    fig, (ax, rx) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                 gridspec_kw=dict(height_ratios=list(height_ratios), hspace=0.04))
    return fig, ax, rx


def headroom(ax, logy, factor_log=60.0, factor_lin=1.6):
    """space above the curves for the legend."""
    a, b = ax.get_ylim()
    ax.set_ylim(a, b * factor_log) if logy else ax.set_ylim(0 if a >= 0 else a, b * factor_lin)


def save(fig, outdir, name, formats=("pdf", "png")):
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"))
    plt.close(fig)
    return [os.path.join(outdir, f"{name}.{e}") for e in formats]
