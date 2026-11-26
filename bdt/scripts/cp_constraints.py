#!/usr/bin/env python
"""Expected (a_t, b_t) constraints in the BDT stage-1 categories for OO1, OO2, OO1 x OO2 and the signed / grouped dphi_jj
(method A: binned Poisson likelihood on Asimov SM data, templates taken as exact).

Per bin nu = a_t^2 E + a_t b_t I + b_t^2 O + V + H + C (E, I, O: the morphing basis of the ggF signal). Statistics:
  nll    Poisson -2 Delta ln L, statistics only
  gauss  profile likelihood with the continuum (sideband-constrained) and VBF (20%) normalisations as nuisances and the
         MC-statistical variance of the templates
Categories add in -2 Delta ln L. The binning of each observable comes from a convergence scan of the MC-noise-corrected
Fisher information on b_t, requiring enough MC per bin and agreement of the two event halves.
Also: injection closure and Poisson toys.

    python scripts/cp_constraints.py --run runs/<run> [--nproc 16]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cp_information as C  # noqa: E402
import oo_study as OS  # noqa: E402
import validate_cp_bdt as VB  # noqa: E402
import oo_me  # noqa: E402

PS = C.PS
PROJECT = VB.PROJECT
WIN = OS.WIN
CATS = OS.CATS
SELECTIONS = ("nobdt", "wp", "3cat")   # "3cat" = all stage-1 categories (NCAT of them)
NCAT = len(CATS) + 1
CATSEL = tuple(f"cat{k}" for k in range(1, NCAT + 1))


def CATLAB():
    """plot label of the categories (BDT, or the CPHJJ_SELECTOR transformer)"""
    return f"{NCAT} S/B-transformer categories" if OS.SELECTOR else f"{NCAT} BDT categories"


LUMI0 = 300.0
LUMIS = (300.0, 3000.0)
MIN_BKG_MC = 2             # background MC events per bin and category (bins with B > 0)
MIN_SIG_MC = 1

_c = oo_me.col
CMP = f"OO1xOO2_{oo_me.OTHER}"      # OOs of the other matrix element, for comparison
OBS = {   # name: (columns, kind, label, binnings to scan); OO columns from the matrix element selected in oo_me
    "OO1": ((_c("OO1"),), "sym", r"$\mathcal{O}_1$", [8, 12, 16, 24, 36, 48]),
    "OO2": ((_c("OO2"),), "quant", r"$\mathcal{O}_2$", [4, 6, 8, 12, 16]),
    "OO1xOO2": ((_c("OO1"), _c("OO2")), "sym_quant", r"$\mathcal{O}_1\times\mathcal{O}_2$",
                [(6, 3), (12, 3), (12, 6), (24, 3), (16, 6), (12, 8), (16, 8), (24, 6), (12, 12), (16, 12), (24, 8)]),
    "dphi": (("dphi_jj_signed",), "angle", r"$\Delta\phi_{jj}$ (signed)", [8, 12, 16, 24, 36]),
    "dphi_grp": (("dphi_jj_grpfb",), "angle", r"$\Delta\phi_{jj}^{\mathrm{grp}}$", [8, 12, 16, 24, 36]),
    # comparisons (nominal binning only, chosen like their grouped counterpart)
    "OO1xOO2_pt": ((_c("OO1", "reco_pt"), _c("OO2", "reco_pt")), "sym_quant", r"$\mathcal{O}_1\times\mathcal{O}_2$ ($p_{\mathrm{T}}$-ordered jets)",
                   [(12, 3), (12, 6), (24, 3), (16, 6), (16, 8), (12, 12), (16, 12)]),
    CMP: ((_c("OO1", me=oo_me.OTHER), _c("OO2", me=oo_me.OTHER)), "sym_quant",
          r"$\mathcal{O}_1\times\mathcal{O}_2$ (" + {"OL": "one-loop", "EFT": "EFT"}[oo_me.OTHER] + ")",
          [(12, 3), (12, 6), (24, 3), (16, 6), (16, 8), (12, 12), (16, 12)]),
}
MAIN = ["OO1xOO2", "OO1", "dphi_grp", "dphi", "OO2"]
# learned multi-jet OOs (--learned): (rho_I, rho_O) predicted for every fit sample. The networks were trained on the signal jobs
# with job_id % 5 != 4, so with --learned the signal templates of every observable use the test jobs only, scaled to the full yield.
FIT_PRED = PROJECT / "validation" / "ml_multijet" / "preds" / "fit"
LEARNED = {"learned_part": ("part_reco", r"$(\rho_I, \rho_O)$ ParT (learned)"),
           "learned_lgatr": ("lgatr_reco", r"$(\rho_I, \rho_O)$ L-GATr (learned)")}

def learned_from_env(default):
    """CPHJJ_LEARNED="name=prefix[,name=prefix...]" replaces the default ParT / L-GATr pair by other predictions
    (preds/fit/<prefix>_<sample>.npz)."""
    v = os.environ.get("CPHJJ_LEARNED")
    if not v:
        return default
    out = {}
    for item in v.split(","):
        n, o = item.split("=")
        out[n.strip()] = (o.strip(), default[n.strip()][1] if n.strip() in default
                          else r"$(\rho_I, \rho_O)$ learned (" + o.strip().replace("_", " ") + ")")
    return out


LEARNED = learned_from_env(LEARNED)
LEARNED_BINS = [(12, 3), (12, 6), (16, 6), (12, 8), (16, 8), (24, 8), (12, 12), (16, 12)]


def S_learned_mask(job_id):
    """test jobs (job_id % 5 == 4), or all jobs with cross-fitted predictions (CPHJJ_LEARNED_ALLFOLDS=1)"""
    job_id = np.asarray(job_id)
    return np.ones(len(job_id), bool) if os.environ.get("CPHJJ_LEARNED_ALLFOLDS") == "1" else job_id % 5 == 4


def attach_learned(res, sig):
    """rhoI_<obs>, rhoO_<obs> on the score rows (backgrounds, by row order, checked) and on the signal table (by key)."""
    s = res["sample"].astype(str).to_numpy()
    sk = sig["job_id"].to_numpy().astype(np.int64) * 10 ** 9 + sig["event_index"].to_numpy()
    for name, (o, _) in LEARNED.items():
        cI, cO = np.full(len(res), np.nan), np.full(len(res), np.nan)
        for smp in np.unique(s):
            f = FIT_PRED / f"{o}_{smp}.npz"
            if not f.exists() or smp.startswith("ggh"):
                continue
            z = np.load(f)
            rows = np.flatnonzero(s == smp)
            if not np.array_equal(res["job_id"].to_numpy()[rows], z["job_id"]):
                raise RuntimeError(f"{o} {smp}: rows do not match scores.pkl")
            cI[rows], cO[rows] = z["rhoI"], z["rhoO"]
        res[f"rhoI_{name}"], res[f"rhoO_{name}"] = cI, cO
        z = np.load(FIT_PRED / f"{o}_ggh_at1bt0.npz")
        zk = z["job_id"].astype(np.int64) * 10 ** 9 + z["event_index"]
        oz = np.argsort(zk)
        p = np.clip(np.searchsorted(zk[oz], sk), 0, len(zk) - 1)
        hit = zk[oz][p] == sk
        sig[f"rhoI_{name}"] = np.where(hit, z["rhoI"][oz][p], np.nan)
        sig[f"rhoO_{name}"] = np.where(hit, z["rhoO"][oz][p], np.nan)
        OBS[name] = ((f"rhoI_{name}", f"rhoO_{name}"), "sym_quant", LEARNED[name][1], LEARNED_BINS)
    return res, sig


# -------------------------------------------------------------------------------------------------------- binning
def edges_for(kind, vals, nb):
    if kind == "angle":
        return [np.linspace(-np.pi, np.pi, nb + 1)]
    if kind == "sym":
        q = np.quantile(np.abs(vals[0]), np.linspace(0, 1, nb // 2 + 1))[1:-1]
        return [np.r_[-np.inf, -q[::-1], 0.0, q, np.inf]]
    if kind == "quant":
        e = np.quantile(vals[0], np.linspace(0, 1, nb + 1))
        e[0], e[-1] = -np.inf, np.inf
        return [np.unique(e)]
    n1, n2 = nb
    q = np.quantile(np.abs(vals[0]), np.linspace(0, 1, n1 // 2 + 1))[1:-1]
    e2 = np.quantile(vals[1], np.linspace(0, 1, n2 + 1))
    e2[0], e2[-1] = -np.inf, np.inf
    return [np.r_[-np.inf, -q[::-1], 0.0, q, np.inf], np.unique(e2)]


def indices(cols, edges):
    a = cols[0]
    i = np.clip(np.searchsorted(edges[0], a, side="right") - 1, 0, len(edges[0]) - 2)
    ok = np.isfinite(a)
    nb = len(edges[0]) - 1
    if len(edges) == 2:
        b = cols[1]
        j = np.clip(np.searchsorted(edges[1], b, side="right") - 1, 0, len(edges[1]) - 2)
        ok &= np.isfinite(b)
        i = i * (len(edges[1]) - 1) + j
        nb *= len(edges[1]) - 1
    return np.where(ok, i, -1), nb


# ------------------------------------------------------------------------------------------------------- templates
def build(sig, bkg, idx_s, idx_b, nb, sel_s, sel_b, sbm):
    T = OS.cpscan_templates(sig, bkg, sel_s, sel_b, idx_s, idx_b, nb, sbm, {"edges": np.arange(-0.5, nb, 1.0)})
    m = sel_s & (idx_s >= 0)
    T["VI"] = np.bincount(idx_s[m], weights=sig["I"].to_numpy()[m] ** 2, minlength=nb)[:nb]
    T["nS"] = np.bincount(idx_s[m], minlength=nb)[:nb].astype(float)
    mb = sel_b & (idx_b >= 0)
    T["nB"] = np.bincount(idx_b[mb], minlength=nb)[:nb].astype(float)
    return T


def scale(T, f):
    out = dict(T)
    for k in ("E", "I", "O", "V", "H", "C", "n_sb"):
        out[k] = T[k] * f
    out["s2"] = T["s2"] * f * f
    out["VI"] = T["VI"] * f * f      # sum of w_I^2: the MC-noise variance of I scales like I^2
    return out


def fisher(Ts):
    F = 0.0
    for T in Ts:
        B = T["V"] + T["H"] + T["C"]
        den = T["E"] + B
        g = den > 0
        F += float(np.sum((T["I"][g] ** 2 - T["VI"][g]) / den[g]))
    return F


def min_mc(Ts):
    """smallest background / signal MC count over the populated bins of all categories."""
    nb = min(float(T["nB"][(T["V"] + T["H"] + T["C"]) > 0].min()) for T in Ts)
    ns = min(float(T["nS"][T["E"] > 0].min()) for T in Ts)
    return nb, ns


# ------------------------------------------------------------------------------------------------------------ stats
def qgrid(T, at, bt, stat="nll", n=None):
    """-2 Delta ln L (not minimum-subtracted) on the grid; n = Asimov SM if None."""
    A, Bt = np.meshgrid(at, bt, indexing="ij")
    A, Bt = A[..., None], Bt[..., None]
    sig = A * A * T["E"] + A * Bt * T["I"] + Bt * Bt * T["O"]
    if n is None:
        n = T["E"] + T["V"] + T["H"] + T["C"]
    if stat == "nll":
        nu = np.maximum(sig + T["V"] + T["H"] + T["C"], 1e-12)
        return 2 * np.sum(nu - n + np.where(n > 0, n * np.log(np.where(n > 0, n, 1) / nu), 0), axis=-1)
    w = 1.0 / np.maximum(n + T["s2"], 1e-12)
    s_th = np.sqrt(1.0 / max(T["n_sb"], 1.0) + 0.01 ** 2)
    s_v = 0.2
    r0 = n - sig - T["H"]
    Cc, V = T["C"], T["V"]
    a11 = np.sum(w * Cc * Cc) + 1 / s_th ** 2
    a22 = np.sum(w * V * V) + 1 / s_v ** 2
    a12 = np.sum(w * Cc * V)
    b1 = np.sum(w * Cc * r0, axis=-1) + 1 / s_th ** 2
    b2 = np.sum(w * V * r0, axis=-1) + 1 / s_v ** 2
    det = a11 * a22 - a12 * a12
    th = (a22 * b1 - a12 * b2) / det
    mv = (a11 * b2 - a12 * b1) / det
    res = r0 - th[..., None] * Cc - mv[..., None] * V
    return np.sum(w * res ** 2, axis=-1) + ((th - 1) / s_th) ** 2 + ((mv - 1) / s_v) ** 2


def combined_q(Ts, at, bt, stat="nll", truth=None):
    q = 0
    for T in Ts:
        n = None
        if truth is not None:
            a0, b0 = truth
            n = a0 * a0 * T["E"] + a0 * b0 * T["I"] + b0 * b0 * T["O"] + T["V"] + T["H"] + T["C"]
        q = q + qgrid(T, at, bt, stat, n)
    return q - q.min()


def pure_odd(Ts):
    """-2 Delta ln L of the best pure CP-odd point (a_t = 0) on the SM Asimov data (Poisson)."""
    bts = np.linspace(0.0, 1.5, 601)
    return float(qgrid_sum(Ts, np.array([0.0]), bts).min())


def qgrid_sum(Ts, at, bt):
    return sum(qgrid(T, at, bt, "nll") for T in Ts)


def intervals(q, at, bt):
    pos = at >= 0
    out = {}
    pb = q[pos].min(axis=0)
    pa = q[pos].min(axis=1)
    for cl, lev in ((68, 1.0), (95, 3.84)):
        out[f"bt_{cl}"] = list(VB_interval(bt, pb, lev))
        out[f"at_{cl}"] = list(VB_interval(at[pos], pa, lev))
    out["bt_best"] = float(bt[np.argmin(pb)])
    return out, pb, pa


def VB_interval(grid, prof, level):
    i = int(np.argmin(prof))
    lo, hi = i, i
    while lo > 0 and prof[lo - 1] <= level:
        lo -= 1
    while hi < len(prof) - 1 and prof[hi + 1] <= level:
        hi += 1
    # linear interpolation at the crossing
    def cross(k0, k1):
        if prof[k1] == prof[k0]:
            return grid[k0]
        return grid[k0] + (level - prof[k0]) * (grid[k1] - grid[k0]) / (prof[k1] - prof[k0])
    a = cross(lo, lo - 1) if lo > 0 else grid[0]
    b = cross(hi, hi + 1) if hi < len(prof) - 1 else grid[-1]
    return float(a), float(b)


def grids(lumi):
    if lumi <= 300:
        return np.round(np.linspace(0.0, 1.5, 76), 4), np.round(np.linspace(-1.0, 1.0, 401), 4)
    return np.round(np.linspace(0.4, 1.5, 111), 4), np.round(np.linspace(-0.8, 0.8, 401), 4)


# ------------------------------------------------------------------------------------------------------------ plots
COL = {"OO1xOO2": PS.C[0], "OO1": PS.C[1], "dphi_grp": PS.C[2], "dphi": PS.C[3], "OO2": PS.C[4],
       "OO1xOO2_pt": PS.C[5], CMP: PS.C[6]}
LSO = {"OO1xOO2": "-", "OO1": "--", "dphi_grp": "-.", "dphi": ":", "OO2": (0, (5, 1)), "OO1xOO2_pt": (0, (3, 1, 1, 1)),
       CMP: (0, (1, 1))}
COL.update(learned_part=PS.C[7], learned_lgatr=PS.C[5])
LSO.update(learned_part=(0, (5, 2)), learned_lgatr=(0, (2, 1)))
for _k, _n in enumerate(n for n in LEARNED if n not in COL):
    COL[_n], LSO[_n] = PS.C[(_k + 1) % len(PS.C)], PS.LS[(_k + 3) % len(PS.LS)]


def convergence_plot(conv, outdir, extra):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    keys = (("sigma_fisher", r"$\sigma(b_t)$, Fisher (MC noise subtracted)"),
            ("sigma_scan", r"68% CL half width on $b_t$"), ("width95", r"95% CL half width on $b_t$"))
    for name in MAIN:
        rows = conv[name]
        x = np.arange(len(rows))
        for ax, (k, _) in zip(axes, keys):
            y = [r[k] for r in rows]
            if not np.all(np.isfinite(y)):
                continue
            ax.plot(x, y, marker="o", color=COL[name], ls=LSO[name], label=OBS[name][2])
            for r, xx in zip(rows, x):
                if r["nominal"]:
                    ax.plot(xx, r[k], marker="*", ms=13, color=COL[name], mec="k", mew=0.6, ls="none")
    for ax, (_, t) in zip(axes, keys):
        ax.set_xlabel("binning index (finer to the right)")
        ax.set_ylabel(t)
    axes[0].legend(fontsize=8)
    axes[0].text(0.02, 0.03, "star = chosen binning", transform=axes[0].transAxes, fontsize=8)
    fig.suptitle(PS.label_text(f"{CATLAB()}, {extra}"), fontsize=7.8, x=0.04, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    PS.save(fig, outdir, "binning_convergence")


def profile_plot(prof, outdir, name, extra, lim, ymax=8):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for k, (o, (bt, pb)) in enumerate(prof.items()):
        ax.plot(bt, pb, color=COL[o], ls=LSO[o], label=OBS[o][2])
    for lev, lab in ((1.0, "68% CL"), (3.84, "95% CL")):
        ax.axhline(lev, color="0.5", lw=0.8, ls=":")
        ax.text(lim * 0.98, lev + 0.1, lab, ha="right", fontsize=8, color="0.4")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(0, ymax)
    PS.axis_label(ax, r"$b_t$")
    ax.set_ylabel(r"$-2\,\Delta\ln L$ ($a_t$ profiled)")
    ax.legend(loc="upper center", fontsize=8.3, ncol=2)
    PS.process_label(ax, extra, fontsize=6.6)
    PS.save(fig, outdir, name)


def contour_plot(qs, at, bt, outdir, name, extra, lim_b, lim_a, injected=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for o, q in qs.items():
        ax.contour(bt, at, q, levels=[2.30], colors=[COL[o]], linestyles=[LSO[o]], linewidths=1.6)
        ax.contour(bt, at, q, levels=[5.99], colors=[COL[o]], linestyles=[LSO[o]], linewidths=0.9, alpha=0.6)
        ax.plot([], [], color=COL[o], ls=LSO[o], label=OBS[o][2])
    tt = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.sin(tt) / np.sqrt(2.18), np.cos(tt), color="0.6", lw=0.8, ls=":")
    ax.plot([], [], color="0.6", lw=0.8, ls=":", label=r"SM rate: $a_t^2 + 2.18\,b_t^2 = 1$")
    pts = injected or [(1.0, 0.0)]
    for a0, b0 in pts:
        ax.plot(b0, a0, marker="*", ms=12, color="k", ls="none")
    ax.plot([], [], marker="*", ms=10, color="k", ls="none", label="injected (Asimov) point" if injected else "SM")
    ax.set_xlim(-lim_b, lim_b)
    ax.set_ylim(*lim_a)
    PS.axis_label(ax, r"$b_t$")
    PS.axis_label(ax, r"$a_t$", axis="y")
    ax.legend(loc="lower center", fontsize=7.6, ncol=2)
    ax.text(0.02, 0.97, "thick: 68% CL, thin: 95% CL", transform=ax.transAxes, fontsize=7.5, va="top")
    PS.process_label(ax, extra, fontsize=6.6)
    PS.save(fig, outdir, name)


def bars_plot(table, outdir, extra):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    names = [o for o in OBS if o in table]
    x = np.arange(len(names))
    for k, (sel, lab) in enumerate((("nobdt", "no BDT"), ("wp", "BDT working point"), ("3cat", f"{CATLAB()}"))):
        h = [0.5 * (table[o][sel]["300"]["nll"]["bt_68"][1] - table[o][sel]["300"]["nll"]["bt_68"][0]) for o in names]
        ax.bar(x + (k - 1) * 0.27, h, width=0.26, color=PS.C[k], label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([OBS[o][2] for o in names], rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel(r"68% CL half width on $b_t$ ($a_t$ profiled)")
    ax.legend(fontsize=8.5)
    PS.headroom(ax, False, 1.3)
    PS.process_label(ax, extra, fontsize=6.6)
    fig.tight_layout()
    PS.save(fig, outdir, "selection_comparison")


def template_plot(Ts, name, outdir, extra, label):
    """unrolled templates per category: expected events (background classes stacked, SM signal), and the CP shapes."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(Ts), figsize=(4.35 * len(Ts), 6.2), sharex="col", squeeze=False,
                             gridspec_kw=dict(height_ratios=(2.6, 1.4), hspace=0.05))
    for c, T in enumerate(Ts):
        ax, rx = axes[0, c], axes[1, c]
        nb = len(T["E"])
        e = np.arange(nb + 1) - 0.5
        base = np.zeros(nb)
        for k, (key, lab, colr) in enumerate((("H", r"VH, $t\bar{t}H$", "#f4d6c4"), ("V", "VBF", "#c9d7ee"),
                                              ("C", r"$\gamma\gamma jj$ (+ EW, fakes)", "0.80"))):
            ax.fill_between(e, np.r_[base, base[-1]], np.r_[base + T[key], (base + T[key])[-1]], step="post", color=colr, lw=0, label=lab)
            base = base + T[key]
        PS.step(ax, e, T["E"], color=PS.C[0], ls="--", label="ggF SM")
        PS.step(ax, e, T["O"], color=PS.C[1], label=r"ggF $(0,1)$")
        ax.set_yscale("log")
        ax.set_title(f"category {c + 1}", fontsize=10)
        with np.errstate(divide="ignore", invalid="ignore"):
            PS.step(rx, e, np.where(T["E"] > 0, T["I"] / T["E"], np.nan), color=PS.C[2], label=r"$I/E$")
            PS.step(rx, e, np.where(T["E"] > 0, T["O"] / T["E"] * T["E"].sum() / T["O"].sum(), np.nan), color=PS.C[1],
                    label=r"$(O/E)$ shape")
        rx.axhline(0, color="0.5", lw=0.6)
        rx.axhline(1, color="0.5", lw=0.6, ls=":")
        rx.set_xlabel(f"{label} bin (unrolled)")
        rx.set_ylim(-1.6, 2.6)
    axes[0, 0].set_ylabel("Expected events / bin")
    axes[1, 0].set_ylabel("per-bin ratio")
    axes[0, 0].legend(fontsize=7.2, ncol=2, loc="upper left")
    axes[1, 0].legend(fontsize=7.2, loc="lower left")
    for ax in axes[0]:
        ax.set_ylim(None, ax.get_ylim()[1] * 50)
    fig.suptitle(PS.label_text(extra), fontsize=7.8, x=0.04, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    PS.save(fig, outdir, f"templates_{name}")


def toys_plot(res, outdir, extra):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    bf = np.array(res["best_bt"])
    e = np.linspace(-0.8, 0.8, 41)
    n, _ = np.histogram(bf, e)
    axes[0].stairs(n, e, color=PS.C[0], label=f"toys: mean {bf.mean():+.3f}, std {bf.std():.3f}")
    s = res["asimov_halfwidth"]
    cen = 0.5 * (e[1:] + e[:-1])
    axes[0].plot(cen, len(bf) * np.diff(e)[0] / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (cen / s) ** 2), color=PS.C_REF, ls="--",
                 label=f"Gaussian with the Asimov half width {s:.3f}")
    PS.axis_label(axes[0], r"best-fit $b_t$ (toys, SM truth)")
    axes[0].set_ylabel("Toys / bin")
    axes[0].legend(fontsize=8)
    q0 = np.array(res["q_at_truth"])
    e2 = np.linspace(0, 8, 33)
    n2, _ = np.histogram(q0, e2)
    axes[1].stairs(n2, e2, color=PS.C[1], label=f"coverage 68%: {np.mean(q0 < 1):.3f}, 95%: {np.mean(q0 < 3.84):.3f}")
    x = np.linspace(0.05, 8, 200)
    chi1 = np.exp(-x / 2) / np.sqrt(2 * np.pi * x)
    axes[1].plot(x, chi1 * len(q0) * np.diff(e2)[0], color=PS.C_REF, ls="--", label=r"$\chi^2_1$")
    axes[1].set_yscale("log")
    PS.axis_label(axes[1], r"$-2\,\Delta\ln L$ at the true $b_t$ ($a_t$ profiled)")
    axes[1].set_ylabel("Toys / bin")
    axes[1].legend(fontsize=8)
    fig.suptitle(PS.label_text(extra), fontsize=7.8, x=0.04, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    PS.save(fig, outdir, "toys")


# ---------------------------------------------------------------------------------------------- parallel tasks
# The event tables live in _CTX, filled before the pool is created; forked workers inherit them without pickling.
_CTX = {}


def templates_for(name, nb, sels=None, halves=None):
    c = _CTX
    sig, bkg = c["sig"], c["bkg"]
    sels = CATSEL if sels is None else sels
    cols_, kind = OBS[name][0], OBS[name][1]
    vs = [sig[k].to_numpy() for k in cols_]
    vb = [bkg[k].to_numpy() if k in bkg else np.full(len(bkg), np.nan) for k in cols_]
    ok = c["ms0"] & np.all([np.isfinite(v) for v in vs], axis=0)
    ed = edges_for(kind, [v[ok] for v in vs], nb)
    idx_s, n = indices(vs, ed)
    idx_b, _ = indices(vb, ed)
    Ts = []
    for s_ in sels:
        ms, mb = c["SEL"][s_]
        if halves is not None:
            ms, mb = ms & c["halves_s"][halves], mb & c["halves_b"][halves]
        T = build(sig, bkg, idx_s, idx_b, n, ms, mb, c["SB"][s_])
        if halves is not None:
            T = scale(T, 2.0)
        Ts.append(T)
    return Ts, ed


def _conv_task(item):
    """one row of the binning convergence scan (3 categories, 300 fb-1)."""
    name, nb = item
    at3, bt3 = grids(300)
    Ts, ed = templates_for(name, nb)
    F = fisher(Ts)
    q = combined_q(Ts, at3, bt3)
    iv, _, _ = intervals(q, at3, bt3)
    hT = [templates_for(name, nb, halves=p)[0] for p in (0, 1)]
    h = [fisher(x) for x in hT]
    w95h = []
    for x in hT:
        ivh, _, _ = intervals(combined_q(x, at3, bt3), at3, bt3)
        w95h.append(0.5 * (ivh["bt_95"][1] - ivh["bt_95"][0]))
    mb, ms = min_mc(Ts)
    return {"binning": str(nb), "sigma_fisher": VB.sigma(F), "sigma_scan": 0.5 * (iv["bt_68"][1] - iv["bt_68"][0]),
            "width95": 0.5 * (iv["bt_95"][1] - iv["bt_95"][0]), "width95_halves": w95h,
            "q_pure_odd": pure_odd(Ts),
            "sigma_halves": [VB.sigma(x) for x in h], "min_bkg_mc": mb, "min_sig_mc": ms, "nominal": False}


def _constraint_task(item):
    """constraints of one (observable, nominal binning, selection) at both luminosities and both statistics.
    Returns (templates, edges, table entry, {lumi: (bt, b_t profile, q, at)} for the 3-category selection)."""
    name, nb, sel = item
    Ts, ed = templates_for(name, nb, sels=CATSEL if sel == "3cat" else (sel,))
    entry, prof = {}, {}
    for lumi in LUMIS:
        Tl = [scale(T, lumi / LUMI0) for T in Ts]
        at, bt = grids(lumi)
        entry[f"{lumi:.0f}"] = {"sigma_fisher": float("nan") if name == "OO2" else VB.sigma(fisher(Tl))}
        for stat in ("nll", "gauss"):
            q = combined_q(Tl, at, bt, stat)
            iv, pb, pa = intervals(q, at, bt)
            entry[f"{lumi:.0f}"][stat] = iv
            if sel == "3cat" and stat == "nll":
                prof[f"{lumi:.0f}"] = (bt, pb, q, at)
    return Ts, ed, entry, prof


def _toy_task(data):
    """one SM toy (its Poisson data per category): best-fit b_t and q at the truth, a_t profiled."""
    at_t, bt_t = _CTX["at_t"], _CTX["bt_t"]
    q = 0
    for T, n in zip(_CTX["toy_T"], data):
        q = q + qgrid(T, at_t, bt_t, "nll", n)
    q = q - q.min()
    pb = q.min(axis=0)
    return float(bt_t[np.argmin(pb)]), float(pb[np.argmin(np.abs(bt_t))])


def pmap(fn, items, nproc, chunksize=1):
    """map in forked worker processes, results in input order; nproc 1 = plain serial map."""
    items = list(items)
    if nproc <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(nproc, len(items))) as pool:
        return pool.map(fn, items, chunksize=chunksize)


# -------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--toys", type=int, default=1000)
    ap.add_argument("--nproc", type=int, default=min(16, os.cpu_count() or 1),
                    help="worker processes for the binning scan, the constraints and the toys (1 = serial; results identical)")
    ap.add_argument("--window", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="m_yy signal window in GeV (default: oo_study.WIN = 120-130); sidebands unchanged")
    ap.add_argument("--tag", default="", help="suffix of the output directory, e.g. win122_128")
    ap.add_argument("--min-drjj", type=float, default=None,
                    help="keep only events with dR(j1, j2) > this value, every process; use with --tag")
    ap.add_argument("--cats", default=None,
                    help="stage-1 score category boundaries, comma separated (default: oo_study.CATS = 0.66,0.89), e.g. "
                         "from optimize_cp_categories.py; the selection key stays '3cat' (= all categories); "
                         "'none' = a single category")
    ap.add_argument("--learned", action="store_true",
                    help="add the learned multi-jet OOs (rho_I, rho_O) of ParT and L-GATr and use the signal test jobs "
                         "(job_id %% 5 == 4) for every observable, scaled to the full yield; use with --tag")
    ap.add_argument("--force-bins", default=None, metavar="N1,N2",
                    help="use this one binning for every 2D (sym_quant) observable instead of the convergence pick, e.g. 16,8")
    args = ap.parse_args()
    global WIN, CATS, NCAT, CATSEL
    if args.cats:
        CATS = () if args.cats == "none" else tuple(float(x) for x in args.cats.split(","))
        OS.CATS = CATS
    NCAT = len(CATS) + 1
    CATSEL = tuple(f"cat{k}" for k in range(1, NCAT + 1))
    if args.window:
        WIN = tuple(args.window)
    PS.style()
    rundir = Path(args.run).resolve()
    out = PROJECT / "validation" / "bdt_cp" / rundir.name / ("cp_constraints" + (f"_{args.tag}" if args.tag else ""))
    plots, tdir, txt = out / "plots", out / "templates", out / "txt"
    for d in (plots, tdir, txt):
        d.mkdir(parents=True, exist_ok=True)
    cfg, metrics, res, oos = OS.load(rundir)
    res, oocols = OS.attach(res, oos)
    if args.min_drjj is not None:
        dr = np.hypot(res["deta_j1j2"].to_numpy(dtype=float), res["dphi_jj_signed"].to_numpy(dtype=float))
        keep = ~(dr <= args.min_drjj)
        print(f"--min-drjj {args.min_drjj}: keeping {keep.sum()} of {len(keep)} rows", flush=True)
        res = res[keep].copy()
    wp = metrics["best"][metrics["metric"]]
    t1, t2 = wp["t1"], wp["t2"]
    sig = VB.signal_table(res, oocols + ["dphi_jj_signed", "dphi_jj_grpfb"])
    if args.learned:
        res, sig = attach_learned(res, sig)
        test = S_learned_mask(sig["job_id"].to_numpy())
        hs_ = sig["h_m"].to_numpy()
        inw = (hs_ > WIN[0]) & (hs_ < WIN[1])
        ft = sig["E"].to_numpy()[inw].sum() / sig["E"].to_numpy()[inw & test].sum()
        sig = sig[test].copy()
        for k in [c for c in sig.columns if c in ("E", "I", "O") or c.startswith("w")]:
            sig[k] = sig[k] * ft
        nf = int((~np.isfinite(sig[f"rhoI_{next(iter(LEARNED))}"].to_numpy()[inw[test]])).sum())
        print(f"--learned: signal test jobs only ({test.sum()} of {len(test)} rows), weights x {ft:.4f}; "
              f"window rows without a prediction: {nf}", flush=True)
    bkg = res[(res["process"].astype(str) != "ggh") & (res["eval_weight"] > 0)].copy()
    cut_s = C.passes(sig["_x"].to_numpy(), sig["_y"].to_numpy(), t1, t2)
    cut_b = C.passes(bkg["_x"].to_numpy(), bkg["_y"].to_numpy(), t1, t2)
    s1_s, s1_b = np.nan_to_num(sig["_x"].to_numpy(), nan=-1), np.nan_to_num(bkg["_x"].to_numpy(), nan=-1)
    SEL = OS.masks(sig, bkg, cut_s, cut_b, s1_s, s1_b, *WIN)
    hb = bkg["h_m"].to_numpy()
    SB = {"nobdt": OS.sb_mask(hb), "wp": OS.sb_mask(hb) & cut_b}
    for k, (l, h) in enumerate(OS.cat_ranges(), start=1):
        SB[f"cat{k}"] = OS.sb_mask(hb) & (s1_b >= l) & (s1_b < h)
    halves_s = [sig["event_index"].to_numpy() % 2 == p for p in (0, 1)]
    halves_b = [bkg["event_index"].to_numpy() % 2 == p for p in (0, 1)]
    ms0 = SEL["nobdt"][0]
    extra = f"reco, {WIN[0]:.0f}$<m_{{\\gamma\\gamma}}<${WIN[1]:.0f} GeV, stat. only"

    if args.force_bins:
        fb = tuple(int(x) for x in args.force_bins.split(","))
        for k in list(OBS):
            if OBS[k][1] == "sym_quant":
                OBS[k] = (*OBS[k][:3], [fb])
    _CTX.update(sig=sig, bkg=bkg, ms0=ms0, SEL=SEL, SB=SB, halves_s=halves_s, halves_b=halves_b)

    # ---- 1. binning convergence (3 categories, 300 fb-1); every (observable, binning) is an independent task
    tasks = [(name, nb) for name in OBS for nb in OBS[name][3]]
    done = dict(zip(tasks, pmap(_conv_task, tasks, args.nproc)))
    conv, nominal = {}, {}
    for name in OBS:
        rows = [done[(name, nb)] for nb in OBS[name][3]]
        # metric: 1D observables: the Fisher width (MC-noise corrected; OO2, without linear information: the scan width);
        # 2D: the 95% CL half width, which also carries the b_t^2 (pure CP-odd) information of OO2.
        # Stable = the two event halves agree (Fisher widths within 10%, 95% widths within 5%).
        if OBS[name][1] == "sym_quant":
            key = "width95"
        else:
            key = "sigma_fisher" if all(np.isfinite(r["sigma_fisher"]) for r in rows) else "sigma_scan"
        def stable(r):
            h, w = r["sigma_halves"], r["width95_halves"]
            ok_w = abs(w[0] - w[1]) < 0.05 * r["width95"]
            if key == "sigma_fisher":
                return np.all(np.isfinite(h)) and abs(h[0] - h[1]) < 0.1 * r["sigma_fisher"]
            return ok_w
        ok = [r for r in rows if r["min_bkg_mc"] >= MIN_BKG_MC and r["min_sig_mc"] >= MIN_SIG_MC and stable(r)]
        ok = ok or rows[:1]
        best = min(r[key] for r in ok)
        pick = next(r for r in ok if r[key] <= 1.02 * best)       # coarsest within 2% of the best
        for r in rows:
            r["metric"] = key
        pick["nominal"] = True
        nominal[name] = OBS[name][3][rows.index(pick)]
        conv[name] = rows
        print(f"{name:12s} " + "  ".join(f"{r['binning']}:{r['sigma_fisher']:.3f}/{r['sigma_scan']:.3f}/{r['width95']:.3f}/q{r['q_pure_odd']:.1f}"
                                          f"{'*' if r['nominal'] else ''}" for r in rows), flush=True)
    convergence_plot(conv, plots, f"{LUMI0:.0f} fb$^{{-1}}$, {extra}")

    # ---- 2. constraints with the nominal binning: selections x luminosities x statistics
    table, profiles, contours = {}, {}, {}
    tasks = [(name, nominal[name], sel) for name in OBS for sel in SELECTIONS]
    done = dict(zip(tasks, pmap(_constraint_task, tasks, args.nproc)))
    for name in OBS:
        nb = nominal[name]
        table[name] = {"binning": str(nb)}
        for sel in SELECTIONS:
            Ts, ed, entry, prof = done[(name, nb, sel)]
            table[name][sel] = entry
            if sel == "3cat":
                for k, T in enumerate(Ts, start=1):
                    np.savez(tdir / f"{name}_cat{k}.npz", **{kk: np.asarray(v) for kk, v in T.items()},
                             **{f"axis{j}": e for j, e in enumerate(ed)}, lumi_fb=LUMI0)
                for lumi, (bt, pb, q, at) in prof.items():
                    profiles.setdefault(lumi, {})[name] = (bt, pb)
                    contours.setdefault(lumi, {})[name] = (q, at, bt)
            if sel == "3cat":
                if name in MAIN:
                    template_plot(Ts, name, plots, f"{LUMI0:.0f} fb$^{{-1}}$, {extra}, nominal binning {nb}", OBS[name][2])
                if name == "OO1xOO2":
                    nominal_T = Ts
        r = table[name]["3cat"]["300"]["nll"]
        print(f"{name:12s} 3cat 300 fb-1: bt 68% [{r['bt_68'][0]:+.3f}, {r['bt_68'][1]:+.3f}]  95% [{r['bt_95'][0]:+.3f}, {r['bt_95'][1]:+.3f}]"
              f"   at 68% [{r['at_68'][0]:.3f}, {r['at_68'][1]:.3f}]", flush=True)
    for lumi in ("300", "3000"):
        lim = 0.9 if lumi == "300" else 0.3
        profile_plot({o: profiles[lumi][o] for o in MAIN}, plots, f"profile_bt_{lumi}fb", f"{CATLAB()}, {lumi} fb$^{{-1}}$, {extra}", lim)
        profile_plot({o: profiles[lumi][o] for o in ("OO1xOO2", "OO1xOO2_pt", CMP)}, plots, f"profile_bt_{lumi}fb_variants",
                     f"{CATLAB()}, {lumi} fb$^{{-1}}$, {extra}", lim)
        if args.learned:
            lo_ = ("OO1xOO2", *LEARNED, "dphi_grp")
            profile_plot({o: profiles[lumi][o] for o in lo_}, plots, f"profile_bt_{lumi}fb_learned",
                         f"{CATLAB()}, {lumi} fb$^{{-1}}$, {extra}, signal test jobs", lim, ymax=11)
            _, at_, bt_ = contours[lumi]["OO1xOO2"]
            contour_plot({o: contours[lumi][o][0] for o in lo_}, at_, bt_, plots, f"contours_{lumi}fb_learned",
                         f"{CATLAB()}, {lumi} fb$^{{-1}}$, {extra}, signal test jobs",
                         1.0 if lumi == "300" else 0.3, (0.0, 1.5) if lumi == "300" else (0.6, 1.4))
        qs = {o: contours[lumi][o][0] for o in MAIN if o != "OO2"}
        _, at, bt = contours[lumi]["OO1"]
        contour_plot(qs, at, bt, plots, f"contours_{lumi}fb", f"{CATLAB()}, {lumi} fb$^{{-1}}$, {extra}",
                     1.0 if lumi == "300" else 0.3, (0.0, 1.5) if lumi == "300" else (0.6, 1.4))
    bars_plot(table, plots, f"{LUMI0:.0f} fb$^{{-1}}$, {extra}")

    # ---- 3. closure: Asimov at injected points, the nominal observable, 3 categories, 300 fb-1
    at, bt = grids(300)
    clo = {}
    qs_inj = {}
    for a0, b0 in ((1.0, 0.3), (0.9, -0.3), (0.8, 0.45)):
        q = combined_q(nominal_T, at, bt, "nll", truth=(a0, b0))
        i, j = np.unravel_index(np.argmin(q[at >= 0]), q[at >= 0].shape)
        clo[f"{a0},{b0}"] = {"best_at": float(at[at >= 0][i]), "best_bt": float(bt[j])}
        qs_inj[(a0, b0)] = q
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for k, ((a0, b0), q) in enumerate(qs_inj.items()):
        ax.contour(bt, at, q, levels=[2.30, 5.99], colors=[PS.C[k]], linewidths=[1.6, 0.9])
        ax.plot(b0, a0, marker="*", ms=12, color=PS.C[k], mec="k", ls="none",
                label=f"injected ({a0}, {b0}); best fit ({clo[f'{a0},{b0}']['best_at']:.2f}, {clo[f'{a0},{b0}']['best_bt']:.2f})")
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1.5)
    PS.axis_label(ax, r"$b_t$")
    PS.axis_label(ax, r"$a_t$", axis="y")
    ax.legend(fontsize=7.5, loc="lower center")
    PS.process_label(ax, rf"$\mathcal{{O}}_1\times\mathcal{{O}}_2$, {CATLAB()}, 300 fb$^{{-1}}$, {extra}", fontsize=6.4)
    PS.save(fig, plots, "closure_injection")

    # ---- 4. toys: SM truth, nominal observable, 3 categories, 300 fb-1, a_t profiled
    rng = np.random.default_rng(11)
    at_t, bt_t = np.round(np.linspace(0.6, 1.4, 41), 3), np.round(np.linspace(-0.9, 0.9, 181), 3)
    nu0 = [T["E"] + T["V"] + T["H"] + T["C"] for T in nominal_T]
    # draw the toys serially (reproducible for any --nproc), fit them in parallel
    data = [[rng.poisson(nu).astype(float) for nu in nu0] for _ in range(args.toys)]
    _CTX.update(toy_T=nominal_T, at_t=at_t, bt_t=bt_t)
    res_t = pmap(_toy_task, data, args.nproc, chunksize=max(1, args.toys // (4 * max(1, args.nproc))))
    best, q0 = [r[0] for r in res_t], [r[1] for r in res_t]
    r = table["OO1xOO2"]["3cat"]["300"]["nll"]["bt_68"]
    toys = {"n": args.toys, "best_bt": best, "q_at_truth": q0, "asimov_halfwidth": 0.5 * (r[1] - r[0]),
            "mean": float(np.mean(best)), "std": float(np.std(best)), "coverage68": float(np.mean(np.array(q0) < 1)),
            "coverage95": float(np.mean(np.array(q0) < 3.84))}
    toys_plot(toys, plots, rf"$\mathcal{{O}}_1\times\mathcal{{O}}_2$, {CATLAB()}, 300 fb$^{{-1}}$, {extra}, {args.toys} toys")

    summary = {"run": str(rundir), "categories_stage1": CATS, "window": WIN, "nominal_binning": {k: str(v) for k, v in nominal.items()},
               "convergence": conv, "constraints": table, "closure": clo,
               "toys": {k: v for k, v in toys.items() if k not in ("best_bt", "q_at_truth")}}
    (txt / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    lines = [f"{'observable':14s}{'binning':10s}{'sel':7s}{'lumi':>6s}  {'bt 68% (nll)':>18s} {'bt 95% (nll)':>18s} {'bt 68% (gauss)':>18s}"
             f" {'at 68% (nll)':>16s} {'sigma Fisher':>12s}"]
    for name in OBS:
        for sel in SELECTIONS:
            for lumi in ("300", "3000"):
                d = table[name][sel][lumi]
                f = lambda iv: f"[{iv[0]:+.3f},{iv[1]:+.3f}]"  # noqa: E731
                lines.append(f"{name:14s}{table[name]['binning']:10s}{sel:7s}{lumi:>6s}  {f(d['nll']['bt_68']):>18s} {f(d['nll']['bt_95']):>18s}"
                             f" {f(d['gauss']['bt_68']):>18s} {f(d['nll']['at_68']):>16s} {d['sigma_fisher']:12.3f}")
    lines.append(f"closure: {json.dumps(clo)}")
    lines.append(f"toys: mean {toys['mean']:+.4f} std {toys['std']:.4f} (Asimov half width {toys['asimov_halfwidth']:.4f}), "
                 f"coverage 68% {toys['coverage68']:.3f}, 95% {toys['coverage95']:.3f}")
    (txt / "constraints.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
