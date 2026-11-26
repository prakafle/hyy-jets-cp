#!/usr/bin/env python
"""OO study of a BDT selection: 8 OO variants (one-loop / EFT x reco / hard scatter x pT-ordered / grouped jets).

Inputs: a BDT run (scores.pkl, metrics.json) and its OOs from scripts/compute_oos.py (<run>/oos/*.npz).
Output (validation/bdt_cp/<run>/oo_study/):
  plots/      yields and shapes per OO column before | after the WP, OO1 x OO2 maps, reco vs hard-scatter
  templates/  OO1 x OO2 templates in the cpscan format (E, I, O, V, H, C, s2, n_sb, edges, e1, e2, VI) for no BDT,
              the WP and three stage-1 score categories; per-event arrays go to data/oo_cache/bdt_v2/events/<run>/
  txt/        sigma(b_t) per variant / observable / selection (Fisher information with background)

Morphing at template level: nu_b(a_t, b_t) = a_t^2 E_b + a_t b_t I_b + b_t^2 O_b + V_b + H_b + C_b.

    python scripts/oo_study.py --run runs/<run>
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cp_information as C  # noqa: E402
import validate_cp_bdt as VB  # noqa: E402

PS = C.PS
PROJECT = VB.PROJECT
CPS, CPW = VB.CPS, VB.CPW
WIN = (120.0, 130.0)
SB = ((105.0, 120.0), (130.0, 160.0))
CATS = (0.66, 0.89)          # stage-1 score boundaries of the 3 categories (held-out optimum for reco OO1)
# CPHJJ_SELECTOR = "<scores>:<c1>,<c2>": categories from a transformer selector's D (validation/ml_multijet/sbcmp/preds/)
# instead of the BDT stage-1 score, with boundaries (c1, c2). Unset: the BDT.
SELECTOR = os.environ.get("CPHJJ_SELECTOR")
if SELECTOR:
    CATS = tuple(float(c) for c in SELECTOR.split(":")[1].split(","))
SEL_VARIANTS = ("jes_up", "jes_down", "jer", "pu3", "aa01j_pu")
CLASS = {"aajj": "C", "aajj_ew": "C", "fakes": "C", "vbf": "V", "vh": "H", "tth": "H",
         "aajj_b2": "C", "fakes_b2": "C", "aajj_b3": "C"}   # _b2/_b3: further MC batches
CLASS_LABEL = {"C": r"$\gamma\gamma jj$ (+ EW, $\gamma j$ fakes)", "V": "VBF", "H": r"VH, $t\bar{t}H$"}
LEVEL_LABEL = {"reco": "reco", "hs": "hard scatter"}
JET_LABEL = {"pt": r"$p_{\mathrm{T}}$-ordered jets", "grp": "grouped jets"}
ME_LABEL = {"OL": "one-loop", "EFT": "EFT"}
VARIANTS = [(me, lvl, jt) for lvl in ("reco", "hs") for jt in ("pt", "grp") for me in ("OL", "EFT")]
BIN2D = {"6x3": (6, 3), "12x6": (12, 6)}


def vname(me, lvl, jt):
    return f"{me}_{lvl}_{jt}"


def col(a, v):
    return f"{a}_{v}"


# ------------------------------------------------------------------------------------------------------------- data
def load(rundir: Path):
    import yaml
    cfg = yaml.safe_load((rundir / "config.yaml").read_text())
    metrics = json.loads((rundir / "metrics.json").read_text())
    res = pd.read_pickle(rundir / "scores.pkl")
    x, y = C.selection_vars(res, metrics)
    res["_x"], res["_y"] = x, (y if y is not None else np.nan)
    if SELECTOR:
        res["_x"] = selector_scores(res, rundir)
    oos = {}
    for f in sorted((rundir / "oos").glob("*.npz")):
        oos[f.stem] = dict(np.load(f))
    return cfg, metrics, res, oos


def selector_scores(res, rundir):
    """D of the CPHJJ_SELECTOR transformer on the scores rows (by sample, job_id, event_index; every ggF copy takes the
    ggh_at1bt0 row of the same event). The variant is read from the run name (..._jes_up, ..._pu3, ...)."""
    name = SELECTOR.split(":")[0]
    var = next((v for v in SEL_VARIANTS if rundir.name.endswith("_" + v)), None)
    f = PROJECT / "validation" / "ml_multijet" / "sbcmp" / "preds" / (f"{name}_{var}.npz" if var else f"{name}.npz")
    z = np.load(f, allow_pickle=True)
    names = [str(n) for n in z["sample_names"]]
    key = z["job_id"].astype(np.int64) * 10 ** 9 + z["event_index"].astype(np.int64)
    smp = res["sample"].astype(str).to_numpy()
    rk = res["job_id"].to_numpy().astype(np.int64) * 10 ** 9 + res["event_index"].to_numpy().astype(np.int64)
    out = np.full(len(res), np.nan)
    for k, n in enumerate(names):
        m = z["sample_id"] == k
        kk, dd = key[m], z["D"][m].astype(np.float64)
        o = np.argsort(kk)
        kk, dd = kk[o], dd[o]
        rows = np.flatnonzero(np.char.startswith(smp.astype(str), "ggh") if n.startswith("ggh") else smp == n)
        p = np.clip(np.searchsorted(kk, rk[rows]), 0, max(len(kk) - 1, 0))
        hit = (kk[p] == rk[rows]) if len(kk) else np.zeros(len(rows), bool)
        out[rows[hit]] = dd[p[hit]]
    need = np.isnan(out) & ((res["eval_weight"].to_numpy() > 0) | np.char.startswith(smp.astype(str), "ggh"))
    print(f"CPHJJ_SELECTOR {SELECTOR} on {rundir.name}: scores {f.name}; {int(need.sum())} fit rows without a score",
          flush=True)
    return out


def attach(res, oos):
    """OO columns onto scores rows: background samples by row order (checked), signal copies by (job_id, event_index)."""
    s = res["sample"].astype(str).to_numpy()
    cols = [k for k in oos["ggh_at1bt0"] if k.startswith("OO")] + ["grp_valid_reco", "grp_valid_hs", "hs_valid"]
    out = {c: np.full(len(res), np.nan) for c in cols}
    for name, d in oos.items():
        rows = np.flatnonzero(s == name)
        if not np.array_equal(res["job_id"].to_numpy()[rows], d["job_id"]):
            raise RuntimeError(f"{name}: OO rows do not match scores")
        for c in cols:
            out[c][rows] = d[c]
    sig = pd.DataFrame({"job_id": oos["ggh_at1bt0"]["job_id"], "event_index": oos["ggh_at1bt0"]["event_index"],
                        **{c: oos["ggh_at1bt0"][c] for c in cols}})
    for name in ("ggh_at1bt1", "ggh_at0bt1", "ggh_at1btm1", "ggh_cpmix"):
        rows = np.flatnonzero(s == name)
        if not len(rows):
            continue
        m = res.iloc[rows][["job_id", "event_index"]].merge(sig, on=["job_id", "event_index"], how="left")
        for c in cols:
            out[c][rows] = m[c].to_numpy()
    for c in cols:
        res[c] = out[c]
    return res, cols


def cat_ranges(cats=None):
    """(low, high) stage-1 score range of every category for the boundaries `cats` (default: CATS)."""
    e = [-1] + list(CATS if cats is None else cats) + [2]
    return list(zip(e[:-1], e[1:]))


def masks(sig, bkg, cut_s, cut_b, s1_s, s1_b, lo, hi):
    """selections: name -> (signal mask, background mask), all in the mass window."""
    ws = (sig["h_m"].to_numpy() > lo) & (sig["h_m"].to_numpy() < hi)
    wb = (bkg["h_m"].to_numpy() > lo) & (bkg["h_m"].to_numpy() < hi)
    sel = {"nobdt": (ws, wb), "wp": (ws & cut_s, wb & cut_b)}
    for k, (l, h) in enumerate(cat_ranges(), start=1):
        sel[f"cat{k}"] = (ws & (s1_s >= l) & (s1_s < h), wb & (s1_b >= l) & (s1_b < h))
    return sel


def sb_mask(h):
    return ((h > SB[0][0]) & (h < SB[0][1])) | ((h > SB[1][0]) & (h < SB[1][1]))


# ------------------------------------------------------------------------------------------------------- templates
def cpscan_templates(sig, bkg, ms, mb, idx_s, idx_b, nbins, sb_bkg_mask, edges_meta):
    """cpscan-format template dict from bin indices (nan / -1 = not filled). Background samples without per-event
    OO (fakes; hard-scatter OO of the fakes) take the gamma-gamma-jj shape at their own yield."""
    def h(idx, w):
        ok = idx >= 0
        return np.bincount(idx[ok], weights=w[ok], minlength=nbins)[:nbins]
    T = {}
    for k in ("E", "I", "O"):
        T[k] = h(np.where(ms, idx_s, -1), sig[k].to_numpy())
    s2 = h(np.where(ms, idx_s, -1), sig["E"].to_numpy() ** 2)
    w = bkg["eval_weight"].to_numpy()
    smp = bkg["sample"].astype(str).to_numpy()
    for c in ("V", "H", "C"):
        T[c] = np.zeros(nbins)
    aajj_shape = None
    m_aa = mb & (smp == "aajj") & (idx_b >= 0)
    if m_aa.any():
        aajj_shape = h(np.where(m_aa, idx_b, -1), w)
        aajj_shape = aajj_shape / aajj_shape.sum()
    for name in np.unique(smp):
        m = mb & (smp == name)
        if not m.any():
            continue
        have = m & (idx_b >= 0)
        tot = w[m].sum()
        if have.sum() >= 0.5 * m.sum():
            hh = h(np.where(have, idx_b, -1), w)
            hh = hh * (tot / w[have].sum())                 # events without a value: same shape
            s2 += h(np.where(have, idx_b, -1), w ** 2) * (tot / w[have].sum()) ** 2
        elif aajj_shape is not None:
            hh = aajj_shape * tot
            s2 += aajj_shape * np.sum(w[m] ** 2)
        else:
            continue
        T[CLASS[name]] += hh
    T["s2"] = s2
    T["n_sb"] = float(w[sb_bkg_mask & np.isin(smp, [k for k, v in CLASS.items() if v == "C"])].sum())
    T.update(edges_meta)
    return T


def fisher_T(T):
    B = T["V"] + T["H"] + T["C"]
    den = T["E"] + B
    g = den > 0
    # MC noise of I is not stored per bin in the cpscan format; computed separately (key "VI") when present
    VI = T.get("VI", np.zeros_like(den))
    F = float(np.sum((T["I"][g] ** 2 - VI[g]) / den[g]))
    c = T["E"].sum() / T["O"].sum() if T["O"].sum() > 0 else 0
    D = float(np.sum((c * T["O"] - T["E"])[g] ** 2 / den[g]))
    return F, D


def bin_indices(a, b, e1, e2=None):
    i1 = np.clip(np.searchsorted(e1, a, side="right") - 1, 0, len(e1) - 2)
    if e2 is None:
        return np.where(np.isfinite(a), i1, -1)
    i2 = np.clip(np.searchsorted(e2, b, side="right") - 1, 0, len(e2) - 2)
    return np.where(np.isfinite(a) & np.isfinite(b), i1 * (len(e2) - 1) + i2, -1)


# ------------------------------------------------------------------------------------------------------------ plots
def yields_figure(sig, bkg, var_col, label, edges, ms_pair, mb_pair, outdir, name, extra, logy=True):
    """weighted yields (expected events / bin): background stacked by class + the 4 CP points; below: shapes / SM."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11.0, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=(3, 1.35), hspace=0.05, wspace=0.18)
    smp = bkg["sample"].astype(str).to_numpy()
    wb = bkg["eval_weight"].to_numpy()
    vb = bkg[var_col].to_numpy() if var_col in bkg else np.full(len(bkg), np.nan)
    vs = sig[var_col].to_numpy()
    top, bot, ylims = [], [], []
    for colk, (title, ms, mb) in enumerate((("before BDT selection", ms_pair[0], mb_pair[0]),
                                            ("after BDT selection (WP)", ms_pair[1], mb_pair[1]))):
        ax, rx = fig.add_subplot(gs[0, colk]), fig.add_subplot(gs[1, colk])
        top.append(ax)
        bot.append(rx)
        base = np.zeros(len(edges) - 1)
        for k, c in ((2, "H"), (1, "V"), (0, "C")):     # small classes at the bottom, visible on the log scale
            m = mb & np.isin(smp, [s for s, cc in CLASS.items() if cc == c]) & np.isfinite(vb)
            n, _ = PS.hist(vb[m], wb[m], edges)
            tot = wb[mb & np.isin(smp, [s for s, cc in CLASS.items() if cc == c])].sum()
            if n.sum() > 0:
                n = n * tot / n.sum()      # samples / events without a value (e.g. hard-scatter fakes): same shape
            ax.fill_between(edges, np.r_[base, base[-1]], np.r_[base + n, (base + n)[-1]], step="post",
                            color=["0.80", "#c9d7ee", "#f4d6c4"][k], lw=0, label=f"{CLASS_LABEL[c]}")
            base = base + n
        PS.step(ax, edges, base, color="0.35", lw=1.0)
        h = {}
        for k, cp in enumerate(CPS):
            w = sig[CPW[cp]].to_numpy()
            ok = ms & np.isfinite(vs)
            n, dn = PS.hist(vs[ok], w[ok], edges)
            PS.step(ax, edges, n, color=PS.C[k], ls=PS.LS[k], label=f"ggF {C.CP_LABEL[cp]}")
            h[cp] = (n / n.sum(), dn / n.sum())
        for k, cp in enumerate(CPS[1:], start=1):
            PS.ratio(rx, edges, h[cp][0], h[cp][1], h[(1, 0)][0], h[(1, 0)][1], color=PS.C[k], ls=PS.LS[k])
        PS.ref_band(rx, edges, h[(1, 0)][0], h[(1, 0)][1])
        ax.set_title(title, fontsize=10.5)
        ax.tick_params(labelbottom=False)
        for a in (ax, rx):
            a.set_xlim(edges[0], edges[-1])
        PS.axis_label(rx, label)
        rx.set_ylabel("Shape / SM")
        PS.auto_ratio_limits(rx)
        ylims.append(rx.get_ylim())
        if logy:
            ax.set_yscale("log")
    lo = min(a for a, _ in ylims)
    hi = max(b for _, b in ylims)
    ymax = max(a.get_ylim()[1] for a in top)
    ymin = min(max(a.get_ylim()[0], 1e-3) for a in top)
    for ax, rx in zip(top, bot):
        rx.set_ylim(lo, hi)
        ax.set_ylim(ymin, ymax * (600 if logy else 1.6))
    top[0].set_ylabel("Expected events / bin")
    top[0].legend(loc="upper left", ncol=2, fontsize=7.6)
    fig.suptitle(PS.label_text(extra), fontsize=7.8, x=0.07, ha="left", y=0.955)
    PS.save(fig, outdir, name)


def map2d(sig, bkg, v, ms_pair, mb_pair, e1, e2, outdir, extra):
    """OO1 x OO2 maps (fraction per bin, log colour) of the SM signal and the background, before | after."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), sharex=True, sharey=True)
    a_s, b_s = sig[col("OO1", v)].to_numpy(), sig[col("OO2", v)].to_numpy()
    a_b, b_b = bkg[col("OO1", v)].to_numpy(), bkg[col("OO2", v)].to_numpy()
    for j, (title, ms, mb) in enumerate((("before BDT", ms_pair[0], mb_pair[0]), ("after BDT (WP)", ms_pair[1], mb_pair[1]))):
        for i, (lab, a, b, w, m) in enumerate((("ggF signal (SM)", a_s, b_s, sig["E"].to_numpy(), ms),
                                               ("background", a_b, b_b, bkg["eval_weight"].to_numpy(), mb))):
            ok = m & np.isfinite(a) & np.isfinite(b)
            H, _, _ = np.histogram2d(np.clip(a[ok], e1[0], e1[-1] - 1e-9), np.clip(b[ok], e2[0], e2[-1] - 1e-9), [e1, e2],
                                     weights=w[ok])
            H = H / H.sum()
            im = axes[i, j].pcolormesh(e1, e2, np.where(H > 0, H, np.nan).T, cmap="Blues", norm=LogNorm(1e-5, 0.3))
            axes[i, j].set_title(f"{lab}, {title}", fontsize=10)
    for ax in axes[1]:
        PS.axis_label(ax, r"$\mathcal{O}_1$")
    for ax in axes[:, 0]:
        PS.axis_label(ax, r"$\mathcal{O}_2$", axis="y")
    fig.colorbar(im, ax=axes, label="Fraction of events / bin", shrink=0.85)
    fig.suptitle(PS.label_text(extra), fontsize=7.8, x=0.05, ha="left", y=0.97)
    PS.save(fig, outdir, f"map2d_{v}")


def reco_vs_hs(sig, me, jt, ms, outdir, extra):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    out = {}
    for ax, a, lim in zip(axes, ("OO1", "OO2"), ((-6, 6), (0, 12))):
        x, y = sig[col(a, vname(me, "hs", jt))].to_numpy(), sig[col(a, vname(me, "reco", jt))].to_numpy()
        ok = ms & np.isfinite(x) & np.isfinite(y)
        e = np.linspace(*lim, 61)
        H, _, _ = np.histogram2d(np.clip(x[ok], *lim), np.clip(y[ok], *lim), [e, e], weights=sig["E"].to_numpy()[ok])
        im = ax.pcolormesh(e, e, np.where(H > 0, H / H.sum(), np.nan).T, cmap="Blues", norm=LogNorm(1e-5, 0.1))
        ax.plot(lim, lim, color="0.4", lw=0.8, ls=":")
        r = float(np.corrcoef(x[ok], y[ok])[0, 1])
        out[a] = r
        ax.text(0.03, 0.94, f"correlation {r:.3f}\nhard scatter defined: {np.isfinite(x[ms]).mean():.0%}", transform=ax.transAxes,
                fontsize=8, va="top")
        sym = r"$\mathcal{O}_1$" if a == "OO1" else r"$\mathcal{O}_2$"
        PS.axis_label(ax, f"{sym} (hard scatter)")
        PS.axis_label(ax, f"{sym} (reco)", axis="y")
    fig.colorbar(im, ax=axes, label="Fraction of SM signal / bin", shrink=0.9)
    fig.suptitle(PS.label_text(f"ggF SM, {ME_LABEL[me]}, {JET_LABEL[jt]}, {extra}"), fontsize=7.8, x=0.05, ha="left")
    PS.save(fig, outdir, f"reco_vs_hs_{me}_{jt}")
    return out


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    PS.style()
    rundir = Path(args.run).resolve()
    out = Path(args.out) if args.out else PROJECT / "validation" / "bdt_cp" / rundir.name / "oo_study"
    plots, tdir, txt = out / "plots", out / "templates", out / "txt"
    for d in (plots, tdir, txt):
        d.mkdir(parents=True, exist_ok=True)
    cfg, metrics, res, oos = load(rundir)
    res, oocols = attach(res, oos)
    wp = metrics["best"][metrics["metric"]]
    t1, t2 = wp["t1"], wp["t2"]
    lumi = cfg["weights"]["luminosity"] / 1000.0
    extra = f"reco selection, {lumi:.0f} fb$^{{-1}}$, {WIN[0]:.0f}$<m_{{\\gamma\\gamma}}<${WIN[1]:.0f} GeV"

    sig = VB.signal_table(res, oocols + ["pB_s1", "pB_s2"])
    bkg = res[(res["process"].astype(str) != "ggh") & (res["eval_weight"] > 0)].copy()
    has_y = metrics["strategy"] == "chained" or metrics["strategy_state"].get("mode") == "two_cut"
    cut_s = C.passes(sig["_x"].to_numpy(), sig["_y"].to_numpy() if has_y else None, t1, t2 if has_y else None)
    cut_b = C.passes(bkg["_x"].to_numpy(), bkg["_y"].to_numpy() if has_y else None, t1, t2 if has_y else None)
    s1_s, s1_b = np.nan_to_num(sig["_x"].to_numpy(), nan=-1), np.nan_to_num(bkg["_x"].to_numpy(), nan=-1)
    SEL = masks(sig, bkg, cut_s, cut_b, s1_s, s1_b, *WIN)
    hb = bkg["h_m"].to_numpy()
    SBSEL = {"nobdt": sb_mask(hb), "wp": sb_mask(hb) & cut_b}
    a, b = CATS
    for k, (l, h) in enumerate(((-1, a), (a, b), (b, 2)), start=1):
        SBSEL[f"cat{k}"] = sb_mask(hb) & (s1_b >= l) & (s1_b < h)
    ms0 = SEL["nobdt"][0]

    # ---- plots: 16 OO columns
    for me, lvl, jt in VARIANTS:
        v = vname(me, lvl, jt)
        for a_ in ("OO1", "OO2"):
            c_ = col(a_, v)
            x = sig[c_].to_numpy()[ms0]
            x = x[np.isfinite(x)]
            if a_ == "OO1":
                lim = np.percentile(np.abs(x), 99.5)
                edges = np.linspace(-lim, lim, 31)
            else:
                edges = np.linspace(0, np.percentile(x, 99.5), 31)
            lab = ((r"$\mathcal{O}_1$" if a_ == "OO1" else r"$\mathcal{O}_2$")
                   + f" ({ME_LABEL[me]}, {LEVEL_LABEL[lvl]}, {JET_LABEL[jt]})")
            yields_figure(sig, bkg, c_, lab, edges, (SEL["nobdt"][0], SEL["wp"][0]), (SEL["nobdt"][1], SEL["wp"][1]), plots,
                          f"oo_{c_}", extra)

    # ---- binning (fixed per variant from the SM signal before the BDT), templates, sigma(bt)
    table = {}
    corr = {}
    for me, lvl, jt in VARIANTS:
        v = vname(me, lvl, jt)
        A_s, B_s = sig[col("OO1", v)].to_numpy(), sig[col("OO2", v)].to_numpy()
        A_b, B_b = bkg[col("OO1", v)].to_numpy() if col("OO1", v) in bkg else None, bkg[col("OO2", v)].to_numpy()
        ok0 = ms0 & np.isfinite(A_s) & np.isfinite(B_s)
        Ew = sig["E"].to_numpy()
        table[v] = {}
        q99 = np.percentile(np.abs(A_s[ok0]), 99)
        binnings = {"OO1_24": (np.r_[-np.inf, np.linspace(-q99, q99, 23), np.inf], None)}
        for bn, (n1, n2) in BIN2D.items():
            e1 = np.quantile(A_s[ok0], np.linspace(0, 1, n1 + 1))
            e2 = np.quantile(B_s[ok0], np.linspace(0, 1, n2 + 1))
            e1[0], e1[-1], e2[0], e2[-1] = -np.inf, np.inf, -np.inf, np.inf
            binnings[f"OO1xOO2_{bn}"] = (e1, e2)
        for bn, (e1, e2) in binnings.items():
            idx_s = bin_indices(A_s, B_s, e1, e2)
            idx_b = bin_indices(A_b, B_b, e1, e2)
            nb = (len(e1) - 1) * ((len(e2) - 1) if e2 is not None else 1)
            meta = {"edges": np.arange(-0.5, nb, 1.0), "e1": e1, "e2": e2 if e2 is not None else np.array([])}
            table[v][bn] = {}
            Fcat = 0.0
            for sname, (ms, mb) in SEL.items():
                T = cpscan_templates(sig, bkg, ms, mb, idx_s, idx_b, nb, SBSEL[sname], meta)
                mm = ms & (idx_s >= 0)
                T["VI"] = np.bincount(idx_s[mm], weights=sig["I"].to_numpy()[mm] ** 2, minlength=nb)[:nb]
                F, D = fisher_T(T)
                table[v][bn][sname] = {"sigma_bt": VB.sigma(F), "F_I": F, "D_quad": D, "S": float(T["E"].sum()),
                                       "B": float((T["V"] + T["H"] + T["C"]).sum())}
                if sname.startswith("cat"):
                    Fcat += F
                if not bn.startswith("OO1_"):
                    np.savez(tdir / f"{v}_{sname}_{bn}.npz", **{k: np.asarray(x_) for k, x_ in T.items()})
            table[v][bn]["3cat"] = {"sigma_bt": VB.sigma(Fcat), "F_I": Fcat}
        if lvl == "reco" and me == "OL":
            map2d(sig, bkg, v, (SEL["nobdt"][0], SEL["wp"][0]), (SEL["nobdt"][1], SEL["wp"][1]),
                  np.linspace(-6, 6, 49), np.linspace(0, 12, 49), plots, extra)
    for me in ("OL", "EFT"):
        for jt in ("pt", "grp"):
            corr[f"{me}_{jt}"] = reco_vs_hs(sig, me, jt, ms0, plots, extra)

    # ---- per-event arrays for an unbinned fit (window events; signal E, I, O; background weights)
    keep_s, keep_b = ms0, SEL["nobdt"][1]
    edir = PROJECT / "data" / "oo_cache" / "bdt_v2" / "events" / rundir.name     # large (~250 MB): not in git
    edir.mkdir(parents=True, exist_ok=True)
    (tdir / "EVENTS_LOCATION.txt").write_text(f"{edir}\n(per-event arrays for the unbinned fit; git-ignored, remake with "
                                              "scripts/oo_study.py)\n")
    cat_s = np.where(s1_s < CATS[0], 1, np.where(s1_s < CATS[1], 2, 3))
    cat_b = np.where(s1_b < CATS[0], 1, np.where(s1_b < CATS[1], 2, 3))
    np.savez(edir / "events_signal.npz", E=sig["E"].to_numpy()[keep_s], I=sig["I"].to_numpy()[keep_s],
             O=sig["O"].to_numpy()[keep_s], s1=s1_s[keep_s], s2=sig["_y"].to_numpy()[keep_s], wp=cut_s[keep_s],
             cat=cat_s[keep_s], m_yy=sig["h_m"].to_numpy()[keep_s], fold=sig["fold"].to_numpy()[keep_s],
             **{c_: sig[c_].to_numpy()[keep_s] for c_ in oocols})
    np.savez(edir / "events_background.npz", w=bkg["eval_weight"].to_numpy()[keep_b],
             sample=bkg["sample"].astype(str).to_numpy()[keep_b], s1=s1_b[keep_b], s2=bkg["_y"].to_numpy()[keep_b],
             wp=cut_b[keep_b], cat=cat_b[keep_b], m_yy=hb[keep_b], fold=bkg["fold"].to_numpy()[keep_b],
             **{c_: bkg[c_].to_numpy()[keep_b] for c_ in oocols})

    summary = {"run": str(rundir), "wp": {"t1": t1, "t2": t2}, "categories_stage1": CATS, "window": WIN, "lumi_fb": lumi,
               "sigma_bt": table, "reco_vs_hs_correlation": corr,
               "coverage": {k: v_["coverage_in_window"] for k, v_ in json.loads((rundir / "oos" / "summary.json").read_text()).items()},
               "notes": "stat. only, Fisher information with background and MC-noise subtraction; hard-scatter templates "
                        "use the background's hard-scatter OO where defined (fakes: gamma-gamma-jj shape)"}
    (txt / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    lines = [f"run {rundir.name}  WP t1={t1} t2={t2}; categories in the stage-1 score at {CATS}",
             f"{'variant':16s}{'binning':14s}{'no BDT':>9s}{'WP':>9s}{'cat1':>9s}{'cat2':>9s}{'cat3':>9s}{'3 cat':>9s}"]
    for v, d in table.items():
        for bn, dd in d.items():
            lines.append(f"{v:16s}{bn:14s}"
                         + "".join(f"{dd[k]['sigma_bt']:9.3f}" for k in ("nobdt", "wp", "cat1", "cat2", "cat3", "3cat")))
    lines.append("reco vs hard-scatter correlation (SM signal): " + json.dumps(corr))
    (txt / "sigma_bt.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
