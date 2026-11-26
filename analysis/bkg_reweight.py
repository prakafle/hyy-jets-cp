#!/usr/bin/env python3
"""Event-by-event reweighting of the MG5 LO gamma gamma + jets continuum (bkg_aajj) to Sherpa MEPS@NLO.

    w_bkg = w_MG5 x r(x),   r(x) = sigma_Sherpa(x) / sigma_MG5(x)   (density ratio including the rate ratio)

Sherpa describes the continuum better but has far fewer events; the reweighted MG5 sample gives Sherpa kinematics
with MG5 statistics. Both samples are taken at reco level (no pile-up, JVT efficiency, diphoton + >= 2 jets,
105 < m_yy < 160 GeV), so r is a pure generator correction. The continuum is CP-even, so azimuthal features are
allowed (|dphi_jj| unsigned, keeping r symmetric in the signed angle); signed / grouped dphi_jj, OO1 / OO2, m_yyjj
and third-jet variables are held out for closure.
  ml:     XGBoost MG5 (0) vs Sherpa (1) with a signed-weight logistic loss, 5 folds, r = scale x p / (1 - p);
          MG5 events of the training slim get r out of fold, other samples the average of the fold models.
  binned: 3D map N_j x pT_j1 x |dy_jj|, a cross-check (ml - binned = reweighting systematic).

  python3 analysis/bkg_reweight.py
  in code:  import bkg_reweight as BR; r = BR.factor(ev)   # ev from pileup_study.build(..., "nopu_jvteff", ...)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in ("common", "generation", "analysis"):
    sys.path.insert(0, os.path.join(ROOT, p))
import paths  # noqa: E402
import plot_style as PS  # noqa: E402

VERSION = "v1"
OUT = os.path.join(paths.VALIDATION, "bkg_reweight")
SH, MG = "bkg_aajj_sherpa", "bkg_aajj"                               # slim names
CACHE = os.path.join(paths.VALIDATION, "bkg_aajj_sherpa", "cache")   # OO cache
MODELS = os.path.join(OUT, "models")
PI = np.pi
NFOLD = 5
R_CLIP = (0.05, 30.0)
FEATURES = ["m_yy", "x1", "x2", "eta_y1", "eta_y2", "costs_yy", "pt_yy", "nj30", "j1_pt", "j2_pt", "j3_pt0", "j1_eta",
            "j2_eta", "m_jj", "dy_jj", "absdphi_jj", "dphi_yy_jj", "pt_yyjj", "ht30", "zepp"]
XGB = dict(max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=400.0, reg_lambda=5.0,
           tree_method="hist", nthread=8, base_score=0.5)
NROUND = 300
NJ_EDGES = [2, 3, 4, 99]
PT_EDGES = [30, 50, 70, 100, 150, 250, 1e9]
DY_EDGES = [0.0, 1.0, 2.0, 3.0, 4.5, 99.0]
WIN = (121.0, 129.0)


def features(ev, mask=None):
    X = {k: ev[k] for k in FEATURES if k in ev}
    X["j3_pt0"] = np.nan_to_num(ev["j3_pt"], nan=0.0)
    X["absdphi_jj"] = np.abs(ev["dphi_jj"])
    M = np.column_stack([X[k] for k in FEATURES]).astype(np.float32)
    return M if mask is None else M[mask]


def _folds(n, seed):
    return np.random.default_rng(seed).integers(0, NFOLD, n)


def _signed_logistic(w):
    def obj(margin, dtrain):
        y = dtrain.get_label()
        p = 1.0 / (1.0 + np.exp(-margin))
        return w * (p - y), np.maximum(np.abs(w) * p * (1 - p), 1e-12)
    return obj


def _predict(b, X):
    import xgboost as xgb
    return 1.0 / (1.0 + np.exp(-b.predict(xgb.DMatrix(X), output_margin=True)))


def _p_to_r(p, scale):
    with np.errstate(divide="ignore"):
        return np.clip(scale * p / (1 - p), *R_CLIP)


def load_reco(name, rng):
    """Reco events of a slim (pileup_study variant nopu_jvteff) with weights in fb."""
    import awkward as ak
    import pileup_study as PU
    a, nl, _ = PU.read(name)
    ev = PU.build(a, "nopu_jvteff", rng)
    ev["w"] = ak.to_numpy(a["w_nominal"]).astype(float) * 1e3 / nl
    ev["job"] = ak.to_numpy(a["job_id"])
    return ev


# --- training
def train(mg, sh):
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    mm, ms = mg["pass"], sh["pass"]
    XM, XS = features(mg, mm), features(sh, ms)
    wm, ws = mg["w"][mm], sh["w"][ms]
    scale = ws.sum() / wm.sum()                       # sigma_Sherpa / sigma_MG5 in the region
    n = len(wm) + len(ws)
    wmn, wsn = wm / wm.sum() * 0.5 * n, ws / ws.sum() * 0.5 * n
    fm, fs = _folds(len(mg["w"]), 31)[mm], _folds(len(sh["w"]), 32)[ms]
    pm, ps = np.full(len(wm), np.nan), np.full(len(ws), np.nan)
    models, metrics = [], []
    for k in range(NFOLD):
        tm, ts = fm != k, fs != k
        X = np.vstack([XM[tm], XS[ts]])
        y = np.r_[np.zeros(tm.sum()), np.ones(ts.sum())]
        w = np.r_[wmn[tm], wsn[ts]]
        b = xgb.train(XGB, xgb.DMatrix(X, label=y), num_boost_round=NROUND, obj=_signed_logistic(w))
        pm[~tm] = _predict(b, XM[~tm])
        ps[~ts] = _predict(b, XS[~ts])
        yv = np.r_[np.zeros((~tm).sum()), np.ones((~ts).sum())]
        pv = np.r_[pm[~tm], ps[~ts]]
        wv = np.r_[wmn[~tm], wsn[~ts]]
        auc = roc_auc_score(yv, pv, sample_weight=np.abs(wv))
        ll = float(-np.sum(wv * (yv * np.log(pv) + (1 - yv) * np.log(1 - pv))) / np.sum(wv))
        metrics.append(dict(fold=k, auc_absw=float(auc), logloss_signed=ll, logloss_const=float(np.log(2))))
        models.append(b)
        print(f"  fold {k}: AUC(|w|) {auc:.4f}, signed log loss {ll:.5f} (constant {np.log(2):.5f})", flush=True)
    r = np.ones(len(mg["w"]))
    r[mm] = _p_to_r(pm, scale)
    # p/(1-p) of the regularised classifier is not calibrated: fix sum_MG5 w r = sigma_Sherpa, the ML gives the shape
    norm = ws.sum() / (wm * r[mm]).sum()
    r[mm] *= norm
    return dict(models=models, r_oof=r, scale=float(scale), norm=float(norm), metrics=metrics,
                clipped=float(np.mean((r[mm] <= R_CLIP[0]) | (r[mm] >= R_CLIP[1]))))


def _cells(ev):
    nj = np.clip(np.digitize(ev["nj30"], NJ_EDGES) - 1, 0, len(NJ_EDGES) - 2)
    pt = np.clip(np.digitize(ev["j1_pt"], PT_EDGES) - 1, 0, len(PT_EDGES) - 2)
    dy = np.clip(np.digitize(ev["dy_jj"], DY_EDGES) - 1, 0, len(DY_EDGES) - 2)
    return (nj * (len(PT_EDGES) - 1) + pt) * (len(DY_EDGES) - 1) + dy


def build_binned(mg, sh):
    nc = (len(NJ_EDGES) - 1) * (len(PT_EDGES) - 1) * (len(DY_EDGES) - 1)
    cm = np.bincount(_cells(mg)[mg["pass"]], mg["w"][mg["pass"]], nc)
    cs = np.bincount(_cells(sh)[sh["pass"]], sh["w"][sh["pass"]], nc)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(cm > 0, cs / cm, cs.sum() / cm.sum())
    return np.clip(f, *R_CLIP)


def save(T, fmap):
    os.makedirs(MODELS, exist_ok=True)
    for k, m in enumerate(T["models"]):
        m.save_model(os.path.join(MODELS, f"fold{k}.json"))
    json.dump(dict(version=VERSION, scale=T["scale"], norm=T["norm"], features=FEATURES, r_clip=R_CLIP, metrics=T["metrics"],
                   binned=dict(nj=NJ_EDGES, pt=PT_EDGES, dy=DY_EDGES, f=fmap.tolist())),
              open(os.path.join(MODELS, "bkg_reweight.json"), "w"), indent=1)


def factor(ev, method="ml"):
    """r for the events of ev (pileup_study.build output, nopu_jvteff); 1 for events failing the selection."""
    M = json.load(open(os.path.join(MODELS, "bkg_reweight.json")))
    m = ev["pass"]
    r = np.ones(len(m))
    if method == "binned":
        r[m] = np.asarray(M["binned"]["f"])[_cells(ev)[m]]
        return r
    import xgboost as xgb
    X = features(ev, m)
    p = np.zeros(len(X))
    for k in range(NFOLD):
        b = xgb.Booster()
        b.load_model(os.path.join(MODELS, f"fold{k}.json"))
        p += _predict(b, X) / NFOLD
    r[m] = _p_to_r(p, M["scale"]) * M["norm"]
    return r


def factor_oof(ev, entry, n_entries, method="ml"):
    """Out-of-fold r for events of the MG5 training slim: entry = slim entry of each event, n_entries = slim size.
    Folds as in train(), independent of the selection; 1 for events failing ev["pass"]."""
    if method == "binned":
        return factor(ev, "binned")
    import xgboost as xgb
    M = json.load(open(os.path.join(MODELS, "bkg_reweight.json")))
    fold = _folds(n_entries, 31)[np.asarray(entry)]
    m = ev["pass"]
    X = features(ev)
    r = np.ones(len(m))
    for k in range(NFOLD):
        mk = m & (fold == k)
        if mk.any():
            b = xgb.Booster()
            b.load_model(os.path.join(MODELS, f"fold{k}.json"))
            r[mk] = _p_to_r(_predict(b, X[mk]), M["scale"]) * M["norm"]
    return r


# --- validation
VARS = {   # key: (label, unit, edges, logy, role)
    "m_yy": (r"$m_{\gamma\gamma}$", "GeV", np.linspace(105, 160, 23), False, "train"),
    "pt_yy": (r"$p_{\mathrm{T}}^{\gamma\gamma}$", "GeV", np.array([0, 15, 30, 45, 60, 80, 100, 120, 150, 200, 260, 350, 500.]), True, "train"),
    "nj30": (r"$N_{\mathrm{jets}}$", None, np.arange(1.5, 7.5, 1.0), True, "train"),
    "j1_pt": (r"$p_{\mathrm{T}}^{j_1}$", "GeV", np.array([30, 40, 50, 60, 80, 100, 120, 150, 200, 300, 500.]), True, "train"),
    "j2_pt": (r"$p_{\mathrm{T}}^{j_2}$", "GeV", np.array([30, 35, 40, 50, 60, 80, 100, 150, 200, 300.]), True, "train"),
    "j1_eta": (r"$\eta^{j_1}$", None, np.linspace(-4.5, 4.5, 19), False, "train"),
    "j2_eta": (r"$\eta^{j_2}$", None, np.linspace(-4.5, 4.5, 19), False, "train"),
    "m_jj": (r"$m_{jj}$", "GeV", np.array([0, 60, 120, 200, 300, 400, 550, 750, 1000, 1500, 2500.]), True, "train"),
    "dy_jj": (r"$|\Delta y_{jj}|$", None, np.linspace(0, 8, 17), True, "train"),
    "ht30": (r"$H_{\mathrm{T}}$", "GeV", np.array([60, 80, 100, 130, 160, 200, 250, 350, 500, 800.]), True, "train"),
    "zepp": (r"$\eta^{*}$", None, np.linspace(-5, 5, 21), True, "train"),
    "dphi_yy_jj": (r"$|\Delta\phi(\gamma\gamma, jj)|$", "rad", np.linspace(0, PI, 13), True, "train"),
    "ptt_yy": (r"$p_{\mathrm{Tt}}^{\gamma\gamma}$", "GeV", np.array([0, 10, 20, 30, 45, 60, 80, 100, 150, 250, 400.]), True, "held"),
    "m_yyjj": (r"$m_{\gamma\gamma jj}$", "GeV", np.array([150, 250, 350, 450, 600, 800, 1000, 1400, 2000, 3000.]), True, "held"),
    "j3_pt": (r"$p_{\mathrm{T}}^{j_3}$ ($\geq 3$ jets)", "GeV", np.array([30, 35, 40, 50, 60, 80, 100, 150, 300.]), True, "held"),
    "dphi_jj": (r"$\Delta\phi_{jj}$ (signed)", "rad", np.linspace(-PI, PI, 13), False, "angle"),
    "dphi_grp": (r"$\Delta\phi_{jj}^{\mathrm{grouped}}$", "rad", np.linspace(-PI, PI, 13), False, "angle"),
}
L_SH = r"Sherpa MEPS@NLO (target)"
L_MG = r"MG5_aMC LO $\gamma\gamma$ + 2,3j (unweighted)"
L_RW = r"MG5_aMC LO $\otimes\,r$ (ML, out of fold)"
L_BN = r"MG5_aMC LO $\otimes\,r$ (binned 3D)"


def chi2_shapes(h1, e1, h2, e2):
    s1, s2 = h1.sum(), h2.sum()
    a, da, b, db = h1 / s1, e1 / abs(s1), h2 / s2, e2 / abs(s2)
    ok = (da > 0) | (db > 0)
    return float((((a - b) ** 2) / (da ** 2 + db ** 2))[ok].sum()), int(ok.sum()) - 1


def chi2_abs(h1, e1, h2, e2):
    ok = (e1 > 0) | (e2 > 0)
    return float((((h1 - h2) ** 2) / (e1 ** 2 + e2 ** 2))[ok].sum()), int(ok.sum())


def figure(name, key, spec, sh, mg, ms, mm, rml, rbn, level, rows, absolute=True):
    import matplotlib.pyplot as plt
    lab, unit, e, logy, role = spec
    hs, ds = PS.hist(sh[key][ms], sh["w"][ms], e)
    h0, d0 = PS.hist(mg[key][mm], mg["w"][mm], e)
    h1, d1 = PS.hist(mg[key][mm], (mg["w"] * rml)[mm], e)
    h2, d2 = PS.hist(mg[key][mm], (mg["w"] * rbn)[mm], e)
    width = np.ones(len(e) - 1) if key == "nj30" else np.diff(e)
    nrm = (lambda h: h.sum()) if not absolute else (lambda h: 1.0)
    fig, ax, rx = PS.ratio_figure()
    for h, d, c, ls, lb in ((h0, d0, PS.C[1], PS.LS[0], L_MG), (h2, d2, PS.C[2], PS.LS[3], L_BN), (h1, d1, PS.C[0], PS.LS[1], L_RW)):
        PS.band(ax, e, h / nrm(h) / width, d / nrm(h) / width, c, 0.25)
        PS.step(ax, e, h / nrm(h) / width, color=c, ls=ls, label=lb)
    PS.points(ax, e, hs / nrm(hs) / width, ds / nrm(hs) / width, label=L_SH)
    if logy:
        ax.set_yscale("log")
    base = lab.split(" (")[0]
    if key == "nj30":
        ax.set_ylabel(r"$\sigma$ per bin [fb]" if absolute else "Fraction per bin")
    elif absolute:
        ax.set_ylabel(r"$\mathrm{d}\sigma\,/\,\mathrm{d}$" + base + (f" [fb/{unit}]" if unit else " [fb]"))
    else:
        ax.set_ylabel(r"$(1/\sigma)\,\mathrm{d}\sigma/\mathrm{d}x$" + (f" [1/{unit}]" if unit else ""))
    PS.headroom(ax, logy, factor_log=2000.0, factor_lin=2.3)
    ax.set_xlim(e[0], e[-1])
    PS.process_label(ax, level, gen="MG5_aMC / Sherpa, Delphes", process=r"$pp \to \gamma\gamma + \geq 2$ jets")
    ax.legend(loc="upper left", fontsize=7.6)
    c_before = chi2_shapes(h0, d0, hs, ds)
    c_after = chi2_shapes(h1, d1, hs, ds)
    c_bin = chi2_shapes(h2, d2, hs, ds)
    tag = {"train": "training feature", "held": "held out", "angle": "held out, CP observable"}.get(role, role)
    ax.text(0.03, 0.69, f"shape $\\chi^2$/ndf vs Sherpa ({tag}):\nMG5 {c_before[0]:.0f}, ML {c_after[0]:.0f}, "
            f"binned {c_bin[0]:.0f} / {c_after[1]}", transform=ax.transAxes, ha="left", va="top", fontsize=7.6)
    sn = 1.0 if absolute else 1.0
    PS.ref_band(rx, e, hs / nrm(hs), ds / nrm(hs))
    for h, d, c, ls in ((h0, d0, PS.C[1], PS.LS[0]), (h2, d2, PS.C[2], PS.LS[3]), (h1, d1, PS.C[0], PS.LS[1])):
        PS.ratio(rx, e, h / nrm(h) * sn, d / nrm(h), hs / nrm(hs), ds / nrm(hs), color=c, ls=ls)
    rx.set_ylabel("MC / Sherpa" + ("" if absolute else "\n(shapes)"), fontsize=9.5)
    PS.auto_ratio_limits(rx, 0.0, 3.0)
    PS.axis_label(rx, lab, unit)
    if key == "nj30":
        rx.set_xticks([2, 3, 4, 5, 6, 7])
        rx.set_xticklabels(["2", "3", "4", "5", "6", "≥ 7"])
        rx.minorticks_off()
    if key in ("dphi_jj", "dphi_grp"):
        rx.set_xticks([-PI, -PI / 2, 0, PI / 2, PI])
        rx.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    PS.save(fig, os.path.join(OUT, "plots"), name)
    plt.close(fig)
    rows.append((name, role, hs.sum(), h0.sum(), h1.sum(), h2.sum(), c_before, c_after, c_bin))


def modulation(x, w):
    ok = np.isfinite(x)
    x, w = x[ok], w[ok]
    W = w.sum()
    out = {}
    for k, f in (("c2", np.cos(2 * x)), ("s2", np.sin(2 * x))):
        m = (w * f).sum() / W
        out[k] = (2 * m, 2 * np.sqrt((w ** 2 * (f - m) ** 2).sum()) / abs(W))
    return out


def main():
    import matplotlib.pyplot as plt
    import optimal_observables as OO
    for d in ("plots", "txt"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    PS.style()
    rng = np.random.default_rng(20261002)                  # fixed JVT draw sequence (Sherpa first, then MG5)
    sh = load_reco(SH, rng)
    mg = load_reco(MG, rng)
    for ev in (sh, mg):
        ev["pass"] = ev["pass"] & (ev["m_yy"] > 105) & (ev["m_yy"] < 160)
    lines = []

    def rep(s=""):
        print(s, flush=True)
        lines.append(s)

    rep(f"MG5 -> Sherpa reweighting of the gamma gamma + jets continuum ({VERSION}); reco, no pile-up, JVT eff., >= 2 jets,"
        f" 105-160 GeV")
    rep(f"  Sherpa: {int(sh['pass'].sum())} events, N_eff {sh['w'][sh['pass']].sum() ** 2 / (sh['w'][sh['pass']] ** 2).sum():.0f},"
        f" sigma {sh['w'][sh['pass']].sum():.1f} fb;  MG5: {int(mg['pass'].sum())} events, sigma {mg['w'][mg['pass']].sum():.1f} fb")
    T = train(mg, sh)
    fmap = build_binned(mg, sh)
    save(T, fmap)
    rml = T["r_oof"]
    rbn = np.ones(len(mg["w"]))
    rbn[mg["pass"]] = fmap[_cells(mg)[mg["pass"]]]
    m = mg["pass"]
    wrw = mg["w"][m] * rml[m]
    rep(f"  calibration: normalisation factor applied to the ML r = {T['norm']:.4f} (sum w r = sigma_Sherpa exactly)")
    rep(f"  scale sigma_Sh / sigma_MG5 = {T['scale']:.4f}; r (ML, OOF): mean {np.average(rml[m], weights=mg['w'][m]):.3f},"
        f" median {np.median(rml[m]):.3f}, 1-99% [{np.percentile(rml[m], 1):.3f}, {np.percentile(rml[m], 99):.3f}],"
        f" clipped {T['clipped']:.4f}")
    rep(f"  reweighted MG5: sigma {wrw.sum():.1f} fb (Sherpa {sh['w'][sh['pass']].sum():.1f}); N_eff {wrw.sum() ** 2 / (wrw ** 2).sum():.0f}"
        f" of {int(m.sum())} (N_eff/N = {wrw.sum() ** 2 / (wrw ** 2).sum() / m.sum():.3f})")
    for k, mt in enumerate(T["metrics"]):
        lines.append(f"  fold {k}: AUC(|w|) {mt['auc_absw']:.4f}, signed log loss {mt['logloss_signed']:.5f}"
                     f" (constant {mt['logloss_const']:.5f})")

    # r distribution
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    e = np.logspace(np.log10(R_CLIP[0]), np.log10(R_CLIP[1]), 41)
    for rr, c, ls, lb in ((rml, PS.C[0], PS.LS[1], "ML (out of fold)"), (rbn, PS.C[2], PS.LS[3], "binned 3D")):
        h, _ = np.histogram(np.clip(rr[m], e[0], e[-1] * 0.999), e, weights=mg["w"][m])
        PS.step(ax, e, h / h.sum(), color=c, ls=ls, label=lb)
    ax.axvline(T["scale"], color=PS.C_REF, lw=0.8, ls=":", label=f"inclusive ratio {T['scale']:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(e[0], e[-1])
    PS.axis_label(ax, r"$r = \sigma_{\mathrm{Sherpa}}/\sigma_{\mathrm{MG5}}$ per event")
    ax.set_ylabel(r"Fraction of MG5 $\sigma$ / bin")
    PS.headroom(ax, True, factor_log=20)
    ax.legend(loc="upper right", fontsize=8)
    PS.process_label(ax, "reco, $\\geq 2$ jets", gen="MG5_aMC $\\to$ Sherpa", process=r"$pp \to \gamma\gamma + \geq 2$ jets")
    PS.save(fig, os.path.join(OUT, "plots"), "r_distribution")
    plt.close(fig)

    # closure figures
    level = "reco, no pile-up, $105 < m_{\\gamma\\gamma} < 160$ GeV"
    rows = []
    ms = sh["pass"]
    for key, spec in VARS.items():
        if key == "j3_pt":
            figure(f"closure_{key}", key, spec, sh, mg, ms & np.isfinite(sh["j3_pt"]), m & np.isfinite(mg["j3_pt"]),
                   rml, rbn, level, rows)
            continue
        figure(f"closure_{key}", key, spec, sh, mg, ms, m, rml, rbn, level, rows)
    for key in ("dphi_jj", "dphi_grp"):
        figure(f"closure_{key}_dy2_shape", key, VARS[key], sh, mg, ms & (sh["dy_jj"] > 2), m & (mg["dy_jj"] > 2), rml, rbn,
               level + r", $|\Delta y_{jj}| > 2$", rows, absolute=False)
    # OO1 / OO2 in the window
    for nm, ev in (("sherpa", sh), ("mg5", mg)):
        w_ = ev["pass"] & (ev["m_yy"] > WIN[0]) & (ev["m_yy"] < WIN[1]) & np.isfinite(ev["j2_pt"])
        res = OO.compute(ev, f"{nm}_nopu_jvteff_n{len(w_)}", CACHE, mask=w_, workers=8, chunk=4000)
        ev["OO1"], ev["OO2"] = np.where(w_, res["OO1_OL"], np.nan), np.where(w_, res["OO2_OL"], np.nan)
        ev["win"] = w_
    q = np.quantile(mg["OO1"][mg["win"]], [0.04, 0.96])
    lim = max(abs(q[0]), abs(q[1]))
    oov = {"OO1": (r"$\mathcal{O}_1$ (interference OO)", None, np.linspace(-lim, lim, 13), False, "angle"),
           "OO2": (r"$\mathcal{O}_2$ (quadratic OO)", None, np.linspace(0, np.quantile(mg["OO2"][mg["win"]], 0.97), 13), False, "angle")}
    for key, spec in oov.items():
        figure(f"closure_{key}_window", key, spec, sh, mg, sh["win"], mg["win"], rml, rbn,
               f"reco, {WIN[0]:.0f} < $m_{{\\gamma\\gamma}}$ < {WIN[1]:.0f} GeV", rows, absolute=False)

    rep("")
    rep("closure: sigma in the region [fb] and shape chi2/ndf against Sherpa (MG5 unweighted / ML / binned)")
    rep(f"  {'figure':32s} {'role':6s} {'Sherpa':>8s} {'MG5':>8s} {'MG5xr ML':>9s} {'binned':>8s}   {'chi2 MG5':>9s} {'ML':>7s} {'binned':>7s} ndf")
    tot = {"train": [0, 0, 0, 0], "held": [0, 0, 0, 0], "angle": [0, 0, 0, 0]}
    for name, role, s, a, b, c, cb, ca, cn in rows:
        rep(f"  {name:32s} {role:6s} {s:8.2f} {a:8.2f} {b:9.2f} {c:8.2f}   {cb[0]:9.1f} {ca[0]:7.1f} {cn[0]:7.1f} {ca[1]}")
        t = tot[role]
        t[0] += cb[0]; t[1] += ca[0]; t[2] += cn[0]; t[3] += ca[1]  # noqa: E702
    for role, t in tot.items():
        rep(f"  sum {role:6s}: MG5 {t[0]:.0f}, ML {t[1]:.0f}, binned {t[2]:.0f}  (ndf {t[3]})")

    # dphi modulation
    rep("")
    rep("signed dphi_jj modulation c2 = 2<cos 2dphi> (s2 = 2<sin 2dphi>):")
    for reg, cut in (("all", 0.0), ("|dy_jj| > 2", 2.0)):
        a = modulation(sh["dphi_jj"][ms & (sh["dy_jj"] > cut)], sh["w"][ms & (sh["dy_jj"] > cut)])
        mm_ = m & (mg["dy_jj"] > cut)
        b = modulation(mg["dphi_jj"][mm_], mg["w"][mm_])
        c = modulation(mg["dphi_jj"][mm_], (mg["w"] * rml)[mm_])
        d = modulation(mg["dphi_jj"][mm_], (mg["w"] * rbn)[mm_])
        rep(f"  {reg:12s} Sherpa {a['c2'][0]:+.3f}±{a['c2'][1]:.3f}  MG5 {b['c2'][0]:+.3f}  ML {c['c2'][0]:+.3f}±{c['c2'][1]:.3f}"
            f"  binned {d['c2'][0]:+.3f};  s2: Sherpa {a['s2'][0]:+.3f}, ML {c['s2'][0]:+.3f}")
    with open(os.path.join(OUT, "txt", "bkg_reweight.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    np.savez_compressed(os.path.join(OUT, "models", "r_oof_bkg_aajj.npz"), r_ml=rml, r_binned=rbn, n=len(rml))


if __name__ == "__main__":
    main()
