#!/usr/bin/env python
"""Validation of a BDT selection for the b_t measurement, from a finished run (scores.pkl, metrics.json).

Per CP point (a_t, b_t) = (1,0), (0,1), (1,1), (1,-1): CP observables and kinematics before and after the working
point, BDT scores, ROCs, background m_yy before/after, efficiencies, input importance, and the expected sigma(b_t)
per observable (no BDT, at the WP, along the score, 3 score categories) with its robustness (halves, folds).

Reco OO1/OO2 (one-loop) come from the CP-fit cache (JVT-efficiency jets, 121 < m_yy < 129 GeV), joined on the slim
entry. aajj_ew and the gamma-jet fakes have no per-event OO and take the gamma-gamma-jj OO shape at their own yield.

    python scripts/validate_cp_bdt.py --run runs/<run>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cp_information as C  # noqa: E402
from hjj_bdt.utils.rundir import repo_root  # noqa: E402

PS = C.PS
PROJECT = repo_root().parent
OO_CACHE = PROJECT / "validation" / "cp_fit" / "cache"
OO_FILES = {"ggh": "signal", "aajj": "aajj", "vbf": "vbf", "vh": "vh", "tth": "tth"}   # sample (prefix) -> cache name
NO_OO = ("aajj_ew", "fakes")                                                         # take the aajj OO shape
OO_WIN = (121.0, 129.0)
CPS = [(1, 0), (0, 1), (1, 1), (1, -1)]
CPW = {cp: f"w{cp[0]}{cp[1]}" for cp in CPS}
PROC = {"aajj": r"$\gamma\gamma jj$ (+ EW, $\gamma j$ fakes)", "vbf": r"VBF, VH, $t\bar{t}H$"}
PI_TICKS = ([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])

# observable: (label, unit, edges or None = from the SM distribution, reco (has background), angle)
DPHI = np.linspace(-np.pi, np.pi, 25)
CP_OBS = {
    "dphi_jj_signed": (r"$\Delta\phi_{jj}$ (reco, signed)", "rad", DPHI, True, True),
    "dphi_jj_grpfb": (r"$\Delta\phi_{jj}^{\mathrm{grp,fb}}$ (reco)", "rad", DPHI, True, True),
    "dphi_jj_grp": (r"$\Delta\phi_{jj}^{\mathrm{grp}}$ (reco)", "rad", DPHI, True, True),
    "ptcl_dphi_jj": (r"$\Delta\phi_{jj}$ (particle level, signed)", "rad", DPHI, False, True),
    "OO1_reco": (r"$\mathcal{O}_1$ (reco, one-loop)", None, None, True, False),
    "OO2_reco": (r"$\mathcal{O}_2$ (reco, one-loop)", None, None, True, False),
    "oo1_rwgt": (r"$\mathcal{O}_1$ (parton level)", None, None, False, False),
    "oo2_rwgt": (r"$\mathcal{O}_2$ (parton level)", None, None, False, False),
}
KIN = {
    "m_jj": (r"$m_{jj}$", "GeV", np.r_[np.linspace(0, 1000, 21), 1500, 2500], True),
    "eta_spread_j": (r"$|\Delta\eta_{jj}|$", None, np.linspace(0, 8, 17), False),
    "h_pT": (r"$p_{\mathrm{T}}^{\gamma\gamma}$", "GeV", np.r_[np.linspace(0, 400, 21), 600], True),
    "j1_pT": (r"$p_{\mathrm{T}}^{j_1}$", "GeV", np.r_[np.linspace(30, 330, 21), 500], True),
    "N_j": (r"$N_{\mathrm{jets}}$", None, np.arange(1.5, 7.5, 1.0), False),
    "HT30": (r"$H_{\mathrm{T}}$", "GeV", np.r_[np.linspace(60, 660, 21), 1000], True),
}
# axis labels of the BDT inputs
LABELS = {"dphi_jj_signed": r"$\Delta\phi_{jj}$ (signed)", "dphi_jj_grp": r"$\Delta\phi_{jj}^{\mathrm{grp}}$",
          "dphi_jj_grpfb": r"$\Delta\phi_{jj}^{\mathrm{grp,fb}}$", "ptcl_dphi_jj": r"$\Delta\phi_{jj}$ (particle level)",
          "oo1_rwgt": r"$\mathcal{O}_1$ (parton)", "oo2_rwgt": r"$\mathcal{O}_2$ (parton)",
          "dphi_jj_h": r"$\Delta\phi(\gamma\gamma, jj)$", "m_jj": r"$m_{jj}$",
          "deta_j1j2": r"$\eta_{j_1}-\eta_{j_2}$ (signed, $p_{\mathrm{T}}$-ordered)",
          "eta_spread_j": r"$|\eta_{j_1}-\eta_{j_2}|$", "j1_pT": r"$p_{\mathrm{T}}^{j_1}$", "j2_pT": r"$p_{\mathrm{T}}^{j_2}$",
          "j1_eta": r"$\eta_{j_1}$", "j2_eta": r"$\eta_{j_2}$", "h_pT": r"$p_{\mathrm{T}}^{\gamma\gamma}$",
          "pT_yyjj": r"$p_{\mathrm{T}}^{\gamma\gamma jj}$", "m_yyjj": r"$m_{\gamma\gamma jj}$", "HT30": r"$H_{\mathrm{T}}$",
          "zeppenfeld_var": r"$\eta^{\mathrm{Zepp}}$", "cosTS_yy_jj": r"$\cos\theta^*_{\gamma\gamma,jj}$",
          "min_deltaR_aj": r"$\Delta R^{\min}_{\gamma j}$",
          "rel_pTt_yy": r"$p_{\mathrm{Tt}}^{\gamma\gamma}/m_{\gamma\gamma}$",
          "relpT_a1": r"$p_{\mathrm{T}}^{\gamma_1}/m_{\gamma\gamma}$", "relpT_a2": r"$p_{\mathrm{T}}^{\gamma_2}/m_{\gamma\gamma}$",
          "N_j": r"$N_{\mathrm{jets}}$", "j3_pT": r"$p_{\mathrm{T}}^{j_3}$", "phot1_pT": r"$p_{\mathrm{T}}^{\gamma_1}$",
          "phot2_pT": r"$p_{\mathrm{T}}^{\gamma_2}$", "lhe_npartons": r"$N_{\mathrm{partons}}^{\mathrm{LHE}}$",
          "centrality_yy": r"$|y_{\gamma\gamma}-(y_{j_1}+y_{j_2})/2|$",
          "activity_ratio": r"$H_{\mathrm{T}}/p_{\mathrm{T}}^{\gamma\gamma jj}$",
          "has_jet3": r"$N_{\mathrm{jets}}\geq 3$", "pt_ratio_j1j2": r"$p_{\mathrm{T}}^{j_2}/p_{\mathrm{T}}^{j_1}$",
          "asymmetry_jj": r"$(p_{\mathrm{T}}^{j_1}-p_{\mathrm{T}}^{j_2})/(p_{\mathrm{T}}^{j_1}+p_{\mathrm{T}}^{j_2})$",
          "pt_balance_yyjj": r"$p_{\mathrm{T}}^{jj}/(p_{\mathrm{T}}^{\gamma\gamma}+p_{\mathrm{T}}^{jj})$"}
for _j in (1, 2):
    LABELS[f"j{_j}_ncharged"] = rf"$N_{{\mathrm{{ch}}}}^{{j_{_j}}}$"
    LABELS[f"j{_j}_nneutral"] = rf"$N_{{\mathrm{{neu}}}}^{{j_{_j}}}$"
    LABELS[f"j{_j}_cef"] = rf"$f_{{\mathrm{{ch,E}}}}^{{j_{_j}}}$"
    LABELS[f"j{_j}_ptd"] = rf"$p_{{\mathrm{{T}}}}D^{{j_{_j}}}$"
    LABELS[f"j{_j}_girth"] = rf"girth$^{{j_{_j}}}$"
    LABELS[f"j{_j}_m"] = rf"$m^{{j_{_j}}}$"


# ---------------------------------------------------------------------------------------------------------------- data
def attach_oo(res: pd.DataFrame) -> pd.DataFrame:
    """OO1_reco / OO2_reco per row from the CP-fit cache (NaN where not cached)."""
    for k in ("OO1_reco", "OO2_reco"):
        res[k] = np.nan
    sample = res["sample"].astype(str).to_numpy()
    entry = res["entry"].to_numpy()
    for prefix, name in OO_FILES.items():
        rows = np.flatnonzero(np.char.startswith(sample.astype(str), prefix) & ~np.isin(sample, NO_OO))
        if not len(rows):
            continue
        hits = sorted(OO_CACHE.glob(f"oo_{name}_nopu_jvteff_n*_boost.npz"),
                      key=lambda p: -int(p.stem.split("_n")[-1].split("_")[0]))
        if not hits:
            print(f"  no OO cache for {name}")
            continue
        c = np.load(hits[0])
        n = len(c["OO1_OL"])
        ok = entry[rows] < n
        res.loc[res.index[rows[ok]], "OO1_reco"] = c["OO1_OL"][entry[rows[ok]]]
        res.loc[res.index[rows[ok]], "OO2_reco"] = c["OO2_OL"][entry[rows[ok]]]
    return res


def load(rundir: Path):
    import yaml
    cfg = yaml.safe_load((rundir / "config.yaml").read_text())
    metrics = json.loads((rundir / "metrics.json").read_text())
    res = attach_oo(pd.read_pickle(rundir / "scores.pkl"))
    x, y = C.selection_vars(res, metrics)
    res["_x"], res["_y"] = x, (y if y is not None else np.nan)
    return cfg, metrics, res


def signal_table(res, extra):
    """one row per ggF event: E, O, I and the four CP weights, all observables (eval weights, all m_yy)."""
    s = res["sample"].astype(str)
    cols = list(dict.fromkeys(["job_id", "event_index", "entry", "fold", "h_m", "_x", "_y"]
                              + [c for c in extra if c in res]))
    sig = None
    for name, cp in C.CP.items():
        d = res.loc[s == name, cols + ["eval_weight"]].rename(columns={"eval_weight": CPW[cp]})
        sig = d if sig is None else sig.merge(d[["job_id", "event_index", CPW[cp]]], on=["job_id", "event_index"])
    sig["E"], sig["O"] = sig["w10"], sig["w01"]
    sig["I"] = sig["w11"] - sig["E"] - sig["O"]
    return sig


def bkg_class(sample):
    return np.where(np.isin(sample, ["vbf", "vh", "tth"]), "vbf", "aajj")


# ------------------------------------------------------------------------------------------------------- information
def templates(sv, E, O, I, bv, bw, bsample, edges):
    """binned E, O, I, V = sum I^2, B; samples without OO (NaN) and the aajj_ew/fakes yield get the aajj shape."""
    def h(v, w):
        ok = np.isfinite(v)
        return np.histogram(np.clip(v[ok], edges[0], edges[-1] - 1e-9), edges, weights=w[ok])[0]
    T = {"E": h(sv, E), "O": h(sv, O), "I": h(sv, I), "V": h(sv, I ** 2)}
    B = np.zeros(len(edges) - 1)
    for smp in np.unique(bsample):
        m = bsample == smp
        if smp in NO_OO and not np.isfinite(bv[m]).any():
            continue
        hb = h(bv[m], bw[m])
        cover = bw[m][np.isfinite(bv[m])].sum()
        B += hb * (bw[m].sum() / cover if cover > 0 else 0.0)     # events without a cached value: same shape
    # yields with no per-event value: aajj shape
    miss = np.isin(bsample, NO_OO) & ~np.isfinite(bv)
    if miss.any():
        ma = (bsample == "aajj") & np.isfinite(bv)
        ha = h(bv[ma], bw[ma])
        if ha.sum() > 0:
            B += ha / ha.sum() * bw[miss].sum()
    T["B"] = B
    return T


def fisher(T):
    den = T["E"] + T["B"]
    g = den > 0
    F = float(np.sum((T["I"][g] ** 2 - T["V"][g]) / den[g]))
    c = T["E"].sum() / T["O"].sum() if T["O"].sum() > 0 else 0.0
    D = float(np.sum((c * T["O"] - T["E"])[g] ** 2 / den[g]))
    return F, D


def sigma(F):
    return float(1 / np.sqrt(F)) if F > 0 else float("nan")


def oo_edges(sig, var, msk):
    v = sig[var].to_numpy()[msk]
    v = v[np.isfinite(v) & (v > -900)]
    if var.startswith(("OO2", "oo2")):
        return np.linspace(0, np.percentile(v, 99), 25)
    lim = np.percentile(np.abs(v), 99)
    return np.linspace(-lim, lim, 25)


# ------------------------------------------------------------------------------------------------------------- plots
def _ax_dphi(ax, angle):
    if angle:
        ax.set_xticks(PI_TICKS[0])
        ax.set_xticklabels(PI_TICKS[1])


def shapes_figure(sig, bkg, var, label, unit, edges, reco, angle, msig, mbkg, outdir, name, extra, logy=False):
    """normalised shapes per CP point (+ background) before | after the WP, ratio to the SM below."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11.0, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=(3, 1.35), hspace=0.05, wspace=0.18)
    width = np.diff(edges)
    ymax, ylims = 0.0, []
    axes = []
    for col, (title, ms, mb) in enumerate((("before BDT selection", msig[0], mbkg[0]),
                                           ("after BDT selection (WP)", msig[1], mbkg[1]))):
        ax, rx = fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col])
        axes.append((ax, rx))
        v = sig[var].to_numpy()
        ok = ms & np.isfinite(v) & (v > -900)
        h = {}
        for k, cp in enumerate(CPS):
            w = sig[CPW[cp]].to_numpy()
            n, dn = PS.hist(v[ok], w[ok], edges)
            t = n.sum()
            h[cp] = (n / t / width, dn / t / width)
            PS.step(ax, edges, h[cp][0], color=PS.C[k], ls=PS.LS[k], label=C.CP_LABEL[cp])
            PS.band(ax, edges, h[cp][0], h[cp][1], PS.C[k])
            ymax = max(ymax, np.nanmax(h[cp][0]))
        if reco and var in bkg:
            bv = bkg[var].to_numpy()
            okb = mb & np.isfinite(bv) & (bv > -900)
            nb, dnb = PS.hist(bv[okb], bkg["eval_weight"].to_numpy()[okb], edges)
            if nb.sum() > 0:
                PS.step(ax, edges, nb / nb.sum() / width, color="0.45", ls=":", lw=1.4, label="background (all)")
                ymax = max(ymax, np.nanmax(nb / nb.sum() / width))
        for k, cp in enumerate(CPS[1:], start=1):
            PS.ratio(rx, edges, h[cp][0], h[cp][1], h[(1, 0)][0], h[(1, 0)][1], color=PS.C[k], ls=PS.LS[k])
        PS.ref_band(rx, edges, h[(1, 0)][0], h[(1, 0)][1])
        ax.set_title(title, fontsize=10.5)
        ax.tick_params(labelbottom=False)
        rx.set_xlim(edges[0], edges[-1])
        ax.set_xlim(edges[0], edges[-1])
        _ax_dphi(rx, angle)
        PS.axis_label(rx, label, unit)
        rx.set_ylabel("Shape / SM")
        PS.auto_ratio_limits(rx)
        ylims.append(rx.get_ylim())
    lo, hi = min(a for a, _ in ylims), max(b for _, b in ylims)
    for ax, rx in axes:
        rx.set_ylim(lo, hi)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(None, ymax * 30)
        else:
            ax.set_ylim(0, ymax * 1.5)
    ylab = r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$" + (f" [1/{unit}]" if unit else "")
    axes[0][0].set_ylabel(ylab)
    axes[0][0].legend(loc="upper left", ncol=2, fontsize=8.3)
    fig.suptitle(PS.label_text(f"reco selection, {extra}"), fontsize=7.8, x=0.07, ha="left", y=0.955)
    PS.save(fig, outdir, name)


def score_plots(res, metrics, outdir, extra):
    """stage scores per class: out-of-fold (test, steps) vs in-fold (train, points); ROC curves."""
    import matplotlib.pyplot as plt
    stages = [("pB_s1", r"stage-1 score (ggH vs $\gamma\gamma jj$)", None),
              ("pB_s2", r"stage-2 score (ggH vs VBF/VH/$t\bar{t}H$, after stage 1)", "pB_pass1")] \
        if metrics["strategy"] == "chained" else [("pA_ggh", r"$p(\mathrm{ggH})$", None)]
    s = res["sample"].astype(str).to_numpy()
    proc = res["process"].astype(str).to_numpy()
    w = res["eval_weight"].to_numpy()
    wtr = res["weight"].to_numpy()
    cls = {"ggh": (s == "ggh_at1bt0"), "aajj": proc == "aajj", "vbf": proc == "vbf"}
    out = {}
    for col, xlab, pmask in stages:
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        edges = np.linspace(0, 1, 41)
        base = np.ones(len(res), bool) if pmask is None else res[pmask].to_numpy().astype(bool)
        for k, (c, lab) in enumerate((("ggh", "ggF signal (SM)"), ("aajj", PROC["aajj"]), ("vbf", PROC["vbf"]))):
            m = cls[c] & base & np.isfinite(res[col].to_numpy())
            for kind, sc, ww in (("test", res[col].to_numpy(), w), ("train", res[f"infold_{col}"].to_numpy(), wtr)):
                mm = m & np.isfinite(sc) & (ww > 0) if kind == "test" else m & np.isfinite(sc)
                n, dn = PS.hist(sc[mm], np.abs(ww[mm]), edges)
                t = n.sum()
                if t <= 0:
                    continue
                if kind == "test":
                    PS.step(ax, edges, n / t, color=PS.C[k], ls=PS.LS[k], label=f"{lab}, test (out-of-fold)")
                    PS.band(ax, edges, n / t, dn / t, PS.C[k])
                else:
                    PS.points(ax, edges, n / t, dn / t, color=PS.C[k], ms=2.6, label=f"{lab}, train (in-fold)")
        ax.set_yscale("log")
        ax.set_xlim(0, 1)
        PS.axis_label(ax, xlab)
        ax.set_ylabel("Fraction of events / 0.025")
        PS.headroom(ax, True, factor_log=12)
        ax.legend(loc="upper center", fontsize=7.2, ncol=2)
        ks = metrics.get("overtraining_ks", {})
        key = [k for k in ks if ("1" in k if col.endswith("s1") else "2" in k if col.endswith("s2") else True)]
        if key:
            kk = ks[key[0]]
            ax.text(0.02, 0.03, f"KS train/test: signal {kk['signal']['ks_stat']:.3f}, "
                    f"background {kk['background']['ks_stat']:.3f}", transform=ax.transAxes, fontsize=7.5)
        PS.process_label(ax, f"reco, {extra}", fontsize=6.6)
        PS.save(fig, outdir, f"score_{col}")
        # ROC (test scores)
        fig, ax = plt.subplots(figsize=(5.2, 5.0))
        sc = res[col].to_numpy()
        for k, (c, lab) in enumerate((("aajj", PROC["aajj"]), ("vbf", PROC["vbf"]))):
            ms, mb = cls["ggh"] & base & np.isfinite(sc) & (w > 0), cls[c] & base & np.isfinite(sc) & (w > 0)
            if mb.sum() == 0:
                continue
            ts = np.linspace(0, 1, 401)
            es = np.array([w[ms][sc[ms] >= t].sum() for t in ts]) / w[ms].sum()
            eb = np.array([w[mb][sc[mb] >= t].sum() for t in ts]) / w[mb].sum()
            auc = float(np.trapz(es[::-1], eb[::-1]))
            out[f"auc_{col}_{c}"] = auc
            ax.plot(eb, es, color=PS.C[k], ls=PS.LS[k], label=f"vs {lab}, AUC = {auc:.3f}")
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Background efficiency")
        ax.set_ylabel("Signal efficiency (ggF, SM)")
        ax.legend(loc="lower right", fontsize=8)
        PS.process_label(ax, xlab.split(" (")[0], fontsize=6.6)
        PS.save(fig, outdir, f"roc_{col}")
    return out


def myy_plot(res, mwp_all, outdir, extra):
    """background m_yy before / after the WP (does the selection sculpt the fit variable?)"""
    fig, ax, rx = PS.ratio_figure(figsize=(6.2, 5.6))
    edges = np.linspace(105, 160, 23)
    proc = res["process"].astype(str).to_numpy()
    w = res["eval_weight"].to_numpy()
    hm = res["h_m"].to_numpy()
    m0 = (proc != "ggh") & (w > 0)
    h = {}
    for k, (lab, m) in enumerate((("background, before BDT", m0), ("background, after BDT (WP)", m0 & mwp_all))):
        n, dn = PS.hist(hm[m], w[m], edges)
        t = n.sum()
        h[k] = (n / t / np.diff(edges), dn / t / np.diff(edges))
        if k == 0:
            PS.points(ax, edges, h[k][0], h[k][1], label=lab)
        else:
            PS.step(ax, edges, h[k][0], color=PS.C[1], label=lab)
            PS.band(ax, edges, h[k][0], h[k][1], PS.C[1])
    PS.ratio(rx, edges, h[1][0], h[1][1], h[0][0], h[0][1], color=PS.C[1])
    PS.ref_band(rx, edges, h[0][0], h[0][1])
    for a in (ax, rx):
        a.axvspan(120, 130, color="0.85", alpha=0.5, lw=0)
    ax.text(125, ax.get_ylim()[1] * 0.05, "signal window", ha="center", fontsize=7.5, color="0.35")
    ax.set_ylabel(r"$(1/N)\,\mathrm{d}N/\mathrm{d}m_{\gamma\gamma}$ [1/GeV]")
    rx.set_ylabel("After / before")
    PS.axis_label(rx, r"$m_{\gamma\gamma}$", "GeV")
    rx.set_xlim(105, 160)
    PS.auto_ratio_limits(rx)
    PS.headroom(ax, False, factor_lin=1.5)
    ax.legend(loc="upper right", fontsize=8.5)
    PS.process_label(ax, f"reco, shapes, {extra}", fontsize=6.6)
    PS.save(fig, outdir, "myy_background_before_after")
    n0, _ = PS.hist(hm[m0], w[m0], edges)
    n1, _ = PS.hist(hm[m0 & mwp_all], w[m0 & mwp_all], edges)
    # sculpting metric: slope of after/before over 105-160 (fit of a line to the ratio)
    cen = 0.5 * (edges[1:] + edges[:-1])
    r = (n1 / n1.sum()) / np.where(n0 > 0, n0 / n0.sum(), 1)
    return {"myy_ratio_slope_per_10GeV": float(np.polyfit(cen, r, 1)[0] * 10)}


def eff_plot(sig, t1s, t2, msig_base, outdir, xlabel, extra, wp_t1):
    import matplotlib.pyplot as plt
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(6.2, 5.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=(3, 1.35), hspace=0.05))
    x, y = sig["_x"].to_numpy(), sig["_y"].to_numpy()
    eff = {}
    for k, cp in enumerate(CPS):
        w = sig[CPW[cp]].to_numpy()
        tot = w[msig_base].sum()
        eff[cp] = np.array([w[msig_base & C.passes(x, y if t2 is not None else None, t, t2)].sum() / tot for t in t1s])
        ax.plot(t1s, eff[cp], color=PS.C[k], ls=PS.LS[k], label=C.CP_LABEL[cp])
    for k, cp in enumerate(CPS[1:], start=1):
        rx.plot(t1s, eff[cp] / eff[(1, 0)], color=PS.C[k], ls=PS.LS[k])
    for a in (ax, rx):
        a.axvline(wp_t1, color=PS.C_REF, ls=":", lw=1.0)
    rx.axhline(1.0, color=PS.C_REF, lw=0.8)
    rx.set_ylim(0.9, 1.15)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Signal efficiency")
    rx.set_ylabel("Ratio to SM")
    PS.axis_label(rx, xlabel)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.text(wp_t1, 1.02, " WP", fontsize=8)
    PS.process_label(ax, f"reco, ggF, {extra}", fontsize=6.6)
    PS.save(fig, outdir, "efficiency_per_cp_point")


def importance_plot(metrics, outdir, extra):
    import matplotlib.pyplot as plt
    gain = metrics.get("importance_gain", {})
    perm = metrics.get("importance_permutation", {})
    panels = [(f"gain, {k}", {f: v["mean"] for f, v in g.items()}) for k, g in gain.items()]
    if perm:
        panels.append(("permutation: drop in Asimov Z at the WP", {f: v["delta_z"] for f, v in perm.items()}))
    if not panels:
        return
    feats = sorted(panels[0][1], key=lambda f: -panels[0][1][f])
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 1.5, 0.24 * len(feats) + 1.6), sharey=True)
    axes = np.atleast_1d(axes)
    yy = np.arange(len(feats))
    for k, (ax, (title, d)) in enumerate(zip(axes, panels)):
        ax.barh(yy, [d.get(f, 0.0) for f in feats], color=PS.C[k], alpha=0.85, height=0.7)
        ax.set_xlabel(title, fontsize=9)
        ax.minorticks_off()
        ax.set_ylim(len(feats) - 0.4, -0.6)
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels([LABELS.get(f, f.replace("_", r"\_")) for f in feats], fontsize=8)
    fig.suptitle(PS.label_text(f"BDT input importance, {extra}"), fontsize=7.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    PS.save(fig, outdir, "input_importance")


def sigma_scan_plot(rows, wp_t1, xlabel, outdir, extra, nocut):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    t = np.array([r["t1"] for r in rows])
    for k, (key, lab) in enumerate((("dphi_jj_signed", r"$\Delta\phi_{jj}$ (signed)"),
                                    ("dphi_jj_grpfb", r"$\Delta\phi_{jj}^{\mathrm{grp}}$ (fallback signed)"),
                                    ("OO1_reco", r"$\mathcal{O}_1$ (reco)"))):
        v = np.array([r[key] for r in rows])
        ax.plot(t, v, color=PS.C[k], ls=PS.LS[k], label=f"{lab}  (no BDT: {nocut[key]:.3f})")
    ax.axvline(wp_t1, color=PS.C_REF, ls=":", lw=1.0)
    ax.text(wp_t1, ax.get_ylim()[1] * 0.97, " WP", fontsize=8, va="top")
    PS.axis_label(ax, xlabel)
    ax.set_ylabel(r"expected $\sigma(b_t)$ (stat. only, with background)")
    PS.headroom(ax, False, factor_lin=1.35)
    ax.legend(loc="upper left", fontsize=8.2)
    PS.process_label(ax, f"reco, {extra}", fontsize=6.6)
    PS.save(fig, outdir, "sigma_bt_vs_threshold")


# -------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None, help="default: validation/bdt_cp/<run name>")
    ap.add_argument("--compare", default=None, help="another run dir (e.g. the fast run) for the robustness table")
    args = ap.parse_args()
    PS.style()
    rundir = Path(args.run).resolve()
    out = Path(args.out) if args.out else PROJECT / "validation" / "bdt_cp" / rundir.name
    plots, txt = out / "plots", out / "txt"
    txt.mkdir(parents=True, exist_ok=True)
    cfg, metrics, res = load(rundir)
    wp = metrics["best"][metrics["metric"]]
    t1, t2 = wp["t1"], wp["t2"]
    lumi = cfg["weights"]["luminosity"] / 1000.0
    win = tuple(cfg["evaluation"]["mass_window"])
    extra = f"{lumi:.0f} fb$^{{-1}}$"
    has_y = metrics["strategy"] == "chained" or metrics["strategy_state"].get("mode") == "two_cut"
    xlabel = r"stage-1 threshold $t_1$" if metrics["strategy"] == "chained" else r"threshold on $p(\mathrm{ggH})$"

    extra_cols = list(CP_OBS) + list(KIN)
    sig = signal_table(res, extra_cols)
    bkg = res[(res["process"].astype(str) != "ggh") & (res["eval_weight"] > 0)].copy()
    bsample = bkg["sample"].astype(str).to_numpy()
    hm_s, hm_b = sig["h_m"].to_numpy(), bkg["h_m"].to_numpy()
    xs, ys, xb, yb = sig["_x"].to_numpy(), sig["_y"].to_numpy(), bkg["_x"].to_numpy(), bkg["_y"].to_numpy()
    cut_s = C.passes(xs, ys if has_y else None, t1, t2 if has_y else None)
    cut_b = C.passes(xb, yb if has_y else None, t1, t2 if has_y else None)
    cut_all = C.passes(res["_x"].to_numpy(), res["_y"].to_numpy() if has_y else None, t1, t2 if has_y else None)
    wins = {"dphi": win, "oo": OO_WIN}
    closure = float(abs((sig["E"] + sig["O"] - sig["I"]).sum() - sig["w1-1"].sum()) / sig["w1-1"].sum())
    cover = {}
    for k in ("OO1_reco",):
        m = (hm_s > OO_WIN[0]) & (hm_s < OO_WIN[1])
        cover["signal"] = float(np.isfinite(sig[k].to_numpy()[m]).mean())
        mb = (hm_b > OO_WIN[0]) & (hm_b < OO_WIN[1])
        for smp in np.unique(bsample):
            mm = mb & (bsample == smp)
            cover[smp] = float(np.isfinite(bkg[k].to_numpy()[mm]).mean()) if mm.any() else float("nan")

    def masks(var):
        lo, hi = wins["oo" if var.startswith("OO") else "dphi"]
        return (hm_s > lo) & (hm_s < hi), (hm_b > lo) & (hm_b < hi)

    # ---- CP observables + kinematics before / after
    for var, (label, unit, edges, reco, angle) in CP_OBS.items():
        if var not in sig:
            continue
        ws, wb = masks(var)
        e = edges if edges is not None else oo_edges(sig, var, ws)
        shapes_figure(sig, bkg, var, label, unit, e, reco, angle, (ws, ws & cut_s), (wb, wb & cut_b), plots,
                      f"cp_{var}", f"{extra}, {wins['oo' if var.startswith('OO') else 'dphi'][0]:.0f}"
                      f"$<m_{{\\gamma\\gamma}}<${wins['oo' if var.startswith('OO') else 'dphi'][1]:.0f} GeV",
                      logy=not angle)
    for var, (label, unit, edges, logy) in KIN.items():
        if var not in sig:
            continue
        ws, wb = masks(var)
        shapes_figure(sig, bkg, var, label, unit, edges, True, False, (ws, ws & cut_s), (wb, wb & cut_b), plots,
                      f"kin_{var}", f"{extra}, {win[0]:.0f}$<m_{{\\gamma\\gamma}}<${win[1]:.0f} GeV", logy=logy)

    # ---- sigma(bt) per observable: no BDT, at the WP, along t1, 3 categories (held out), halves, folds
    obs_fit = {"dphi_jj_signed": DPHI, "dphi_jj_grpfb": DPHI, "OO1_reco": None, "OO2_reco": None}
    edges_fit = {}
    for var in obs_fit:
        ws, _ = masks(var)
        edges_fit[var] = obs_fit[var] if obs_fit[var] is not None else oo_edges(sig, var, ws)

    def info_at(var, ms, mb):
        T = templates(sig[var].to_numpy()[ms], sig["E"].to_numpy()[ms], sig["O"].to_numpy()[ms],
                      sig["I"].to_numpy()[ms], bkg[var].to_numpy()[mb] if var in bkg else np.full(mb.sum(), np.nan),
                      bkg["eval_weight"].to_numpy()[mb], bsample[mb], edges_fit[var])
        return fisher(T), float(sig["E"].to_numpy()[ms].sum()), float(bkg["eval_weight"].to_numpy()[mb].sum())

    table = {}
    for var in obs_fit:
        ws, wb = masks(var)
        (F0, D0), S0, B0 = info_at(var, ws, wb)
        (F1, D1), S1, B1 = info_at(var, ws & cut_s, wb & cut_b)
        halves = []
        for par in (0, 1):
            ps, pb = sig["event_index"].to_numpy() % 2 == par, bkg["event_index"].to_numpy() % 2 == par
            (Fh, _), _, _ = info_at(var, ws & cut_s & ps, wb & cut_b & pb)
            halves.append(sigma(2 * Fh))
        folds = []
        nf = int(max(sig["fold"].max(), bkg["fold"].max())) + 1
        for f in range(nf):
            fs, fb = sig["fold"].to_numpy() == f, bkg["fold"].to_numpy() == f
            (Ff, _), _, _ = info_at(var, ws & cut_s & fs, wb & cut_b & fb)
            folds.append(sigma(nf * Ff))
        if var.startswith("OO2"):     # CP-even observable: no linear (interference) information by construction
            F0 = F1 = float("nan")
            halves, folds = [float("nan")] * 2, [float("nan")] * len(folds)
        table[var] = {"no_bdt": {"sigma_bt": sigma(F0), "F_I": F0, "D_quad": D0, "S": S0, "B": B0},
                      "wp": {"sigma_bt": sigma(F1), "F_I": F1, "D_quad": D1, "S": S1, "B": B1},
                      "retention_F_I": F1 / F0 if F0 > 0 else float("nan"),
                      "retention_D_quad": D1 / D0 if D0 > 0 else float("nan"),
                      "wp_halves_sigma": halves, "wp_folds_sigma": folds}
    # 3 categories in the x score, boundaries on one half, evaluated on the other (x2), for dphi and OO1
    for var in ("dphi_jj_signed", "OO1_reco"):
        ws, wb = masks(var)
        nb = 50
        def cat_templates(ps, pb):
            out_ = []
            for i in range(nb):
                ms = ws & ps & (np.clip((np.nan_to_num(xs, nan=-1) * nb).astype(int), -1, nb - 1) == i)
                mb = wb & pb & (np.clip((np.nan_to_num(xb, nan=-1) * nb).astype(int), -1, nb - 1) == i)
                T = templates(sig[var].to_numpy()[ms], sig["E"].to_numpy()[ms], sig["O"].to_numpy()[ms],
                              sig["I"].to_numpy()[ms], bkg[var].to_numpy()[mb], bkg["eval_weight"].to_numpy()[mb],
                              bsample[mb], edges_fit[var])
                T["nS"], T["nB"] = int(ms.sum()), int(mb.sum())
                out_.append(T)
            return out_
        res_c = []
        TT = [cat_templates(sig["event_index"].to_numpy() % 2 == p, bkg["event_index"].to_numpy() % 2 == p)
              for p in (0, 1)]
        cum = []
        for Th in TT:
            c = {k: np.vstack([np.zeros_like(Th[0][k]), np.cumsum([T[k] for T in Th], axis=0)])
                 for k in ("E", "O", "I", "V", "B")}
            c["nS"] = np.r_[0, np.cumsum([T["nS"] for T in Th])]
            c["nB"] = np.r_[0, np.cumsum([T["nB"] for T in Th])]
            cum.append(c)

        def Fseg(c, a, b):
            if c["nS"][b] - c["nS"][a] < C.MIN_MC or c["nB"][b] - c["nB"][a] < C.MIN_MC:
                return -np.inf
            return fisher({k: c[k][b] - c[k][a] for k in ("E", "O", "I", "V", "B")})[0]
        for a_, b_ in ((0, 1), (1, 0)):
            best, bF = None, -np.inf
            for i in range(1, nb - 1):
                for j in range(i + 1, nb):
                    f = Fseg(cum[a_], 0, i) + Fseg(cum[a_], i, j) + Fseg(cum[a_], j, nb)
                    if f > bF:
                        best, bF = (i, j), f
            i, j = best
            fe = Fseg(cum[b_], 0, i) + Fseg(cum[b_], i, j) + Fseg(cum[b_], j, nb)
            res_c.append({"boundaries": [i / nb, j / nb], "sigma_bt": sigma(2 * fe)})
        table[var]["categories3"] = res_c
    # along t1 (chained: stage 1 alone, stage-2 scores exist only above the stage-1 training cut; multiclass two_cut:
    # with the WP's t2)
    scan_y = has_y and metrics["strategy"] != "chained"
    rows = []
    for tt in np.round(np.arange(0.0, 0.96, 0.02), 3):
        cs = C.passes(xs, ys if scan_y else None, tt, t2 if scan_y else None)
        cb = C.passes(xb, yb if scan_y else None, tt, t2 if scan_y else None)
        if cs.sum() < 200 or cb.sum() < 50:
            break
        r = {"t1": float(tt)}
        for var in ("dphi_jj_signed", "dphi_jj_grpfb", "OO1_reco"):
            ws, wb = masks(var)
            (F, _), _, _ = info_at(var, ws & cs, wb & cb)
            r[var] = sigma(F)
        rows.append(r)
    nocut = {v: table[v]["no_bdt"]["sigma_bt"] for v in table}
    sigma_scan_plot(rows, t1, xlabel + (f" ($t_2$ = {t2})" if scan_y else ""), plots, extra + ", stat. only", nocut)

    # ---- performance plots
    perf = score_plots(res, metrics, plots, extra)
    perf.update(myy_plot(res, cut_all, plots, extra))
    ws, _ = masks("dphi_jj_signed")
    eff_plot(sig, np.round(np.arange(0.0, 0.96, 0.01), 3), t2 if scan_y else None, ws, plots, xlabel, extra, t1)
    importance_plot(metrics, plots, extra)
    effs = {str(cp): float(sig[CPW[cp]].to_numpy()[ws & cut_s].sum() / sig[CPW[cp]].to_numpy()[ws].sum()) for cp in CPS}

    summary = {"run": str(rundir), "wp": {"t1": t1, "t2": t2}, "metric": metrics["metric"],
               "asimov_z_wp": wp["z"]["asimov_z"], "fold_spread_z": metrics.get("fold_spread"),
               "morph_closure_1m1": closure, "oo_coverage_121_129": cover, "efficiency_per_cp": effs,
               "performance": perf, "sigma_bt": table, "sigma_bt_vs_t1": rows,
               "notes": "stat. only; Fisher information of 24-bin templates with MC-noise subtraction; OO from the CP-fit "
                        "cache (nopu_jvteff, 121-129 GeV); aajj_ew + fakes take the aajj OO shape"}
    if args.compare:
        cj = Path(args.compare) / "cp_information" / "cp_information.json"
        if cj.exists():
            cc = json.loads(cj.read_text())
            summary["compare"] = {"run": args.compare, "sigma_bt_dphi_wp": cc["at_wp"]["sigma_bt_dphi"],
                                  "asimov_z_wp": cc["at_wp"]["asimov_z"]}
    (txt / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    lines = [f"run {rundir.name}  WP t1={t1} t2={t2}  Z_A={wp['z']['asimov_z']:.2f}  morph closure {closure:.1e}",
             f"OO coverage (121-129 GeV): " + ", ".join(f"{k} {v:.3f}" for k, v in cover.items()),
             "efficiency per CP point (mass window): " + ", ".join(f"{k} {v:.3f}" for k, v in effs.items()),
             f"{'observable':16s}{'sigma no BDT':>13s}{'sigma WP':>10s}{'F kept':>8s}{'D kept':>8s}{'halves':>16s}"
             f"{'folds (min-max)':>18s}{'3 cat (held out)':>20s}"]
    for var, d in table.items():
        cats = d.get("categories3")
        lines.append(f"{var:16s}{d['no_bdt']['sigma_bt']:13.3f}{d['wp']['sigma_bt']:10.3f}{d['retention_F_I']:8.2f}"
                     f"{d['retention_D_quad']:8.2f}{d['wp_halves_sigma'][0]:8.3f}{d['wp_halves_sigma'][1]:8.3f}"
                     f"{min(d['wp_folds_sigma']):9.3f}{max(d['wp_folds_sigma']):9.3f}"
                     + (f"{cats[0]['sigma_bt']:10.3f}{cats[1]['sigma_bt']:10.3f}" if cats else ""))
    lines.append("performance: " + ", ".join(f"{k} {v:.4f}" for k, v in perf.items()))
    (txt / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
