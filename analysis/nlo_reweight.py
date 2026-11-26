#!/usr/bin/env python3
"""NLO correction of the LO ggF CP signal (morphing basis E, I, O): a per-event kinematic factor r(x) from the FxFx
NLO sample fxfx_h012j_v2 (SM), times a flat K.

    w_NLO(a_t, b_t) = [a_t^2 w_E + a_t b_t w_I + b_t^2 w_O] x r(x) x K

r is learned on the SM weight w_E and multiplies E, I and O alike, so x must be CP-blind: no azimuthal information,
and no variable set that rebuilds |dphi_jj| (m_jj with the jet pT and dy_jj, or pT_yy / pT_yyjj by momentum balance).
FEATURES are per-object magnitudes and rapidities only; m_jj, pT_yy and the angles serve as held-out closure checks.
r is shape-only on the fiducial >= 2-jet region (fid2), and
  K = [sigma_FxFx(fid2) / sigma_LO(fid2)] x [52.17 pb / sigma_FxFx(incl)].

Methods: binned (3D map in N_j x pT_j1 x |dy_jj|) or ml (XGBoost LO-vs-NLO classifier, r = p / (1 - p), 5 folds,
out-of-fold on the training slim). Events outside fid2 get a 2D (N_j, pT_j1) map; r = 1 without any particle jet.

  python3 analysis/nlo_reweight.py build [--lo signal_h0123j]   # maps, ML models, closure plots
  python3 analysis/nlo_reweight.py reco                         # reco-level closure (no PU, PU + JVT)
  in code:  import nlo_reweight as NR; M = NR.load()
            r = NR.factor_for_slim(M, slim_path, method="binned"); w_nlo = w_lo * r * M["K"]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
sys.path.insert(0, HERE)
import paths  # noqa: E402

VERSION = "v2"
BR = 2.27e-3
SIGMA_N3LO_PB = 52.17          # ggF, 13.6 TeV, mH = 125.09 (LHCHWG, arXiv:2402.09955)
NLO_SLIM = "fxfx_h012j_v2_nopu_v2_merged.root"
# LO sample, from CPHJJ_LO at import or --lo. lowmult: the sample has H + 0,1j, so out-of-fid2 events with N_j < 2
# get their own rows of the out-of-fid2 map instead of the N_j = 2 row.
LO_SAMPLES = {
    "signal_paper": dict(slim="signal_paper_v2_merged.root", out="nlo_reweight", lowmult=False, label="H + 2,3j"),
    "signal_h0123j": dict(slim="signal_h0123j_v2_merged.root", out="nlo_reweight_h0123j", lowmult=True, label="H + 0,1,2,3j"),
    "signal_h0123j_pu": dict(slim="signal_h0123j_pu_v2_merged.root", out="nlo_reweight_h0123j_pu", lowmult=True, label="H + 0,1,2,3j (PU)"),
}


def use_lo(name):
    """Switch the module to LO sample `name`: LO_SLIM, OUT, MAP, MLDIR."""
    global LO_NAME, LO_SLIM, OUT, MAP, MLDIR, LO_LOWMULT, LO_LABEL
    c = LO_SAMPLES[name]
    LO_NAME, LO_SLIM, LO_LOWMULT, LO_LABEL = name, c["slim"], c["lowmult"], c["label"]
    OUT = os.path.join(paths.VALIDATION, c["out"])
    MAP = os.path.join(OUT, "nlo_reweight_map.json")
    MLDIR = os.path.join(OUT, "ml")


use_lo(os.environ.get("CPHJJ_LO", "signal_paper"))
NJ_EDGES = [2, 3, 99]                                     # N_j = 2, >= 3
PT_EDGES = [30, 50, 70, 100, 150, 250, 1e9]               # pT_j1 [GeV]
DY_EDGES = [0.0, 1.5, 3.0, 99.0]                          # |dy_jj|
F_CLIP = (0.2, 5.0)
R_CLIP = (0.1, 10.0)
NFOLD = 5
FEATURES = ["nj30c", "j1_pt", "j2_pt", "j3_pt0", "absy_j1", "absy_j2", "dy_jj", "absy_yy", "ht30", "abs_zepp", "y1y2"]
XGB = dict(max_depth=4, eta=0.05, subsample=0.8, min_child_weight=50.0, reg_lambda=1.0, tree_method="hist", nthread=8,
           base_score=0.5)
NROUND = 300
TRUTH_BR = ["job_id", "ptcl_stage", "ptcl_ph_pt", "ptcl_ph_eta", "ptcl_ph_phi", "ptcl_jet_pt", "ptcl_jet_eta",
            "ptcl_jet_phi", "ptcl_jet_m", "ptcl_jet_y"]


# --- data
def particle(path, lo):
    """Particle-level event variables of a FilterH_v2 slim, aligned with its Events entries (cpscan.levels definitions:
    HGam-like photons, jets pT > 30, |y| < 4.4, dR(j, photon) > 0.4). Weights in fb per event (BR(yy) included):
    LO: E, I, O (capped morphing basis) and w = E; NLO: w = w_nominal. fid2 = fiducial photons and >= 2 jets."""
    import awkward as ak
    import uproot
    from cpscan import levels as LV
    from rwgt_weights import cap_basis
    f = uproot.open(path)
    t = f["Events"]
    br = TRUTH_BR + (["w_at1bt0", "w_at0bt1", "w_at1bt1"] if lo else ["w_nominal"])
    a = t.arrays(br, library="ak")
    nlhe = int(f["Metadata"].arrays(["n_lhe"], library="np")["n_lhe"].sum())
    ev = LV._truth_events(a, "particle", "signal", None)
    norm = BR * 1e3 / nlhe
    if lo:
        w10, w01, wi, _ = cap_basis(ak.to_numpy(a["w_at1bt0"]), ak.to_numpy(a["w_at0bt1"]), ak.to_numpy(a["w_at1bt1"]))
        ev.update(E=w10 * norm, O=w01 * norm, I=wi * norm)
        ev["w"] = ev["E"]
    else:
        ev["w"] = ak.to_numpy(a["w_nominal"]).astype(float) * norm
    nj = ev["nj30"]
    ev["fid"] = ak.to_numpy(a["ptcl_stage"]) >= 1
    ev["fid2"] = ev["fid"] & (nj >= 2)
    ev["nj30c"] = np.minimum(nj, 5).astype(float)
    ev["j3_pt0"] = np.nan_to_num(ev["j3_pt"], nan=0.0)
    ev["absy_j1"], ev["absy_j2"], ev["absy_yy"] = np.abs(ev["j1_y"]), np.abs(ev["j2_y"]), np.abs(ev["y_yy"])
    ev["dr_jj"] = np.hypot(ev["j1_eta"] - ev["j2_eta"], (ev["j1_phi"] - ev["j2_phi"] + np.pi) % (2 * np.pi) - np.pi)
    ev["abs_zepp"] = np.abs(ev["zepp"])                 # rapidity combinations (CP-blind): relative signs of y_j1, y_j2, y_yy
    ev["y1y2"] = ev["j1_y"] * ev["j2_y"]
    ev["dphi_grpfb"] = np.where(np.isfinite(ev["dphi_grp"]), ev["dphi_grp"], ev["dphi_jj"])
    ev["_nlhe"] = nlhe
    ev["_path"] = path
    return ev


def features(ev, mask=None):
    X = np.column_stack([np.asarray(ev[k], dtype=float) for k in FEATURES])
    return X if mask is None else X[mask]


# --- binned
def _idx(x, edges, fill):
    return np.clip(np.digitize(np.nan_to_num(np.asarray(x, dtype=float), nan=fill), edges) - 1, 0, len(edges) - 2)


def _ratio_map(idx_lo, w_lo, idx_nlo, w_nlo, shape):
    """normalised NLO / LO shape ratio on a grid (flat index), with errors; clipped, empty cells 1."""
    n = int(np.prod(shape))
    hl = np.bincount(idx_lo, w_lo, n)
    vl = np.bincount(idx_lo, w_lo ** 2, n)
    hn = np.bincount(idx_nlo, w_nlo, n)
    vn = np.bincount(idx_nlo, w_nlo ** 2, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (hn / hn.sum()) / (hl / hl.sum())
        ef = np.abs(f) * np.sqrt(vn / hn ** 2 + vl / hl ** 2)
    bad = ~np.isfinite(f) | (f < F_CLIP[0]) | (f > F_CLIP[1])
    f = np.where(np.isfinite(f), np.clip(f, *F_CLIP), 1.0)
    return f.reshape(shape), np.nan_to_num(ef, nan=0.0).reshape(shape), bad.reshape(shape)


def _cell3(ev):
    i = _idx(np.maximum(ev["nj30"], 2), NJ_EDGES, 2)
    j = _idx(ev["j1_pt"], PT_EDGES, PT_EDGES[0])
    k = _idx(ev["dy_jj"], DY_EDGES, 0.0)
    return (i * (len(PT_EDGES) - 1) + j) * (len(DY_EDGES) - 1) + k


def _cell2(ev):
    i = _idx(np.maximum(ev["nj30"], 2), NJ_EDGES, 2)
    j = _idx(ev["j1_pt"], PT_EDGES, PT_EDGES[0])
    return i * (len(PT_EDGES) - 1) + j


def build_binned(lo, nlo):
    ml, mn = lo["fid2"], nlo["fid2"]
    s3 = (len(NJ_EDGES) - 1, len(PT_EDGES) - 1, len(DY_EDGES) - 1)
    s2 = s3[:2]
    f3, e3, b3 = _ratio_map(_cell3(lo)[ml], lo["w"][ml], _cell3(nlo)[mn], nlo["w"][mn], s3)
    f2, e2, b2 = _ratio_map(_cell2(lo)[ml], lo["w"][ml], _cell2(nlo)[mn], nlo["w"][mn], s2)
    # shape-only on fid2
    n3 = (lo["w"][ml] * f3.ravel()[_cell3(lo)[ml]]).sum() / lo["w"][ml].sum()
    n2 = (lo["w"][ml] * f2.ravel()[_cell2(lo)[ml]]).sum() / lo["w"][ml].sum()
    return {"f3": (f3 / n3).tolist(), "f3_err": (e3 / n3).tolist(), "f3_clipped": b3.tolist(),
            "f2": (f2 / n2).tolist(), "f2_err": (e2 / n2).tolist(), "f2_clipped": b2.tolist(),
            "nj_edges": NJ_EDGES, "pt_edges": PT_EDGES, "dy_edges": DY_EDGES}


def build_lowmult(lo, nlo):
    """Out-of-fid2 factors for N_j = 0 and 1 (samples with H + 0,1j only): photon-fiducial events with exactly 0 / 1
    particle jets; f = [sigma_NLO(cell) / sigma_NLO(fid2)] / [sigma_LO(cell) / sigma_LO(fid2)], so that w_LO x f x K gives
    the NLO rate of that cell with the same normalisation as fid2 (f2 / f3 are shape-only on fid2). N_j = 1: pT_j1 bins
    (PT_EDGES); N_j = 0: one number."""
    sl, sn = lo["w"][lo["fid2"]].sum(), nlo["w"][nlo["fid2"]].sum()
    out = {}
    for nj, key in ((0, "f0"), (1, "f1")):
        ml, mn = lo["fid"] & (lo["nj30"] == nj), nlo["fid"] & (nlo["nj30"] == nj)
        il = _idx(lo["j1_pt"][ml], PT_EDGES, PT_EDGES[0]) if nj == 1 else np.zeros(ml.sum(), int)
        jn = _idx(nlo["j1_pt"][mn], PT_EDGES, PT_EDGES[0]) if nj == 1 else np.zeros(mn.sum(), int)
        n = len(PT_EDGES) - 1 if nj == 1 else 1
        hl, vl = np.bincount(il, lo["w"][ml], n), np.bincount(il, lo["w"][ml] ** 2, n)
        hn, vn = np.bincount(jn, nlo["w"][mn], n), np.bincount(jn, nlo["w"][mn] ** 2, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = (hn / sn) / (hl / sl)
            ef = np.abs(f) * np.sqrt(vn / hn ** 2 + vl / hl ** 2)
        bad = ~np.isfinite(f) | (f < F_CLIP[0]) | (f > F_CLIP[1])
        out[key] = np.where(np.isfinite(f), np.clip(f, *F_CLIP), 1.0).tolist()
        out[key + "_err"] = np.nan_to_num(ef, nan=0.0).tolist()
        out[key + "_clipped"] = bad.tolist()
    return out


def _fallback(M, ev):
    """2D (N_j, pT_j1) map outside fid2; 1 without a particle jet. With a low-multiplicity map (M["lowmult"], samples
    with H + 0,1j): N_j = 1 -> f1(pT_j1), N_j = 0 -> f0."""
    f2 = np.asarray(M["binned"]["f2"]).ravel()[_cell2(ev)]
    if "lowmult" in M:
        L = M["lowmult"]
        f1 = np.asarray(L["f1"])[_idx(ev["j1_pt"], PT_EDGES, PT_EDGES[0])]
        return np.where(ev["nj30"] < 1, L["f0"][0], np.where(ev["nj30"] == 1, f1, f2))
    return np.where((ev["nj30"] < 1) | ~np.isfinite(ev["j1_pt"]), 1.0, f2)


def binned_factor(M, ev):
    f3 = np.asarray(M["binned"]["f3"]).ravel()[_cell3(ev)]
    return np.where(ev["fid2"], f3, _fallback(M, ev))


# --- ML
def _folds(n, seed=20261002):
    return np.random.default_rng(seed).integers(0, NFOLD, n)


def _p_to_r(p, scale):
    with np.errstate(divide="ignore"):
        return np.clip(scale * p / (1 - p), *R_CLIP)


def _signed_logistic(w):
    """custom binary logistic objective with SIGNED weights (FxFx has ~31% negative weights; XGBoost >= 2 refuses
    negative sample weights): gradient w (p - y), hessian |w| p (1 - p) (a positive surrogate; the minimum is still the
    signed-weight one, i.e. the density ratio of the signed distributions)."""
    def obj(margin, dtrain):
        y = dtrain.get_label()
        p = 1.0 / (1.0 + np.exp(-margin))
        return w * (p - y), np.maximum(np.abs(w) * p * (1 - p), 1e-12)
    return obj


def _predict(b, X):
    import xgboost as xgb
    return 1.0 / (1.0 + np.exp(-b.predict(xgb.DMatrix(X), output_margin=True)))


def train_ml(lo, nlo):
    """5-fold XGBoost LO (0) vs NLO (1) on fid2. Returns dict: boosters, out-of-fold p for LO and NLO fid2 events,
    fold ids, per-fold metrics. Class weights normalised to equal sums; overall mean |w| about 1 (min_child_weight scale)."""
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    ml, mn = lo["fid2"], nlo["fid2"]
    XL, XN = features(lo, ml), features(nlo, mn)
    wl, wn = lo["w"][ml], nlo["w"][mn]
    wl = wl / wl.sum() * 0.5 * (len(wl) + len(wn))
    wn = wn / wn.sum() * 0.5 * (len(wl) + len(wn))
    fl, fn = _folds(len(lo["w"]))[ml], _folds(len(nlo["w"]), seed=20261003)[mn]
    pl, pn = np.full(len(wl), np.nan), np.full(len(wn), np.nan)
    models, metrics = [], []
    for k in range(NFOLD):
        tl, tn = fl != k, fn != k
        X = np.vstack([XL[tl], XN[tn]])
        y = np.r_[np.zeros(tl.sum()), np.ones(tn.sum())]
        w = np.r_[wl[tl], wn[tn]]
        b = xgb.train(XGB, xgb.DMatrix(X, label=y), num_boost_round=NROUND, obj=_signed_logistic(w))
        pl[~tl] = _predict(b, XL[~tl])
        pn[~tn] = _predict(b, XN[~tn])
        yv = np.r_[np.zeros((~tl).sum()), np.ones((~tn).sum())]
        pv = np.r_[pl[~tl], pn[~tn]]
        wv = np.r_[wl[~tl], wn[~tn]]
        auc = roc_auc_score(yv, pv, sample_weight=np.abs(wv))
        # signed-weight log loss on the held-out fold (lower = better), and the same for the constant p = 1/2
        ll = float(-np.sum(wv * (yv * np.log(pv) + (1 - yv) * np.log(1 - pv))) / np.sum(wv))
        metrics.append({"fold": k, "auc_absw": float(auc), "logloss_signed": ll, "logloss_const": float(np.log(2)),
                        "n_lo": int((~tl).sum()), "n_nlo": int((~tn).sum())})
        models.append(b)
        print(f"  ML fold {k}: AUC(|w|) {auc:.4f}, signed log loss {ll:.5f} (constant {np.log(2):.5f})", flush=True)
    return {"models": models, "p_lo": pl, "p_nlo": pn, "fold_lo": fl, "fold_nlo": fn, "metrics": metrics,
            "w_lo": wl, "w_nlo": wn}


def save_ml(T, lo, scale):
    os.makedirs(MLDIR, exist_ok=True)
    for k, m in enumerate(T["models"]):
        m.save_model(os.path.join(MLDIR, f"fold{k}.json"))
    r = np.full(len(lo["w"]), np.nan)
    r[lo["fid2"]] = _p_to_r(T["p_lo"], scale)
    np.savez_compressed(os.path.join(MLDIR, "oof_lo.npz"), r=r, n=len(r), slim=os.path.basename(lo["_path"]))
    np.savez_compressed(os.path.join(MLDIR, "oof_nlo.npz"), p=T["p_nlo"], fold=T["fold_nlo"], fold_lo=T["fold_lo"])


def ml_factor(M, ev):
    """out-of-fold r for the training slim (cached), else the average of the fold models; fallback outside fid2."""
    oof = os.path.join(MLDIR, "oof_lo.npz")
    if os.path.basename(ev["_path"]) == M["lo_slim"] and os.path.exists(oof):
        c = np.load(oof)
        if int(c["n"]) == len(ev["w"]):
            return np.where(ev["fid2"], c["r"], _fallback(M, ev))
    import xgboost as xgb
    X = features(ev, ev["fid2"])
    p = np.zeros(len(X))
    for k in range(NFOLD):
        b = xgb.Booster()
        b.load_model(os.path.join(MLDIR, f"fold{k}.json"))
        p += _predict(b, X) / NFOLD
    r = np.ones(len(ev["w"]))
    r[ev["fid2"]] = _p_to_r(p, M["ml"]["scale"])
    return np.where(ev["fid2"], r, _fallback(M, ev))


# --- public
def load(path=None):
    """the map of the current LO sample (MAP at call time, so it follows use_lo())."""
    with open(path or MAP) as fh:
        return json.load(fh)


def factor(M, ev, method="binned"):
    if method == "binned":
        return binned_factor(M, ev)
    if method == "ml":
        return ml_factor(M, ev)
    if method in ("none", "lo", None):
        return np.ones(len(ev["w"]))
    raise ValueError(method)


def factor_for_slim(M, slim_path, method="binned", lo=True):
    return factor(M, particle(slim_path, lo=lo), method)


# --- validation
def wmean_mod(x, w):
    """(c, s) of 1 + c cos 2x + s sin 2x, normalised by sum w (weights may be signed), and their errors."""
    ok = np.isfinite(x)
    x, w = x[ok], w[ok]
    S = w.sum()
    c, s = 2 * np.sum(w * np.cos(2 * x)) / S, 2 * np.sum(w * np.sin(2 * x)) / S
    ec = 2 * np.sqrt(np.sum((w * (np.cos(2 * x) - c / 2)) ** 2)) / abs(S)
    es = 2 * np.sqrt(np.sum((w * (np.sin(2 * x) - s / 2)) ** 2)) / abs(S)
    return c, ec, s, es


def hist_norm(x, w, e, norm=None):
    ok = np.isfinite(x)
    xc = np.clip(x[ok], e[0], e[-1] - 1e-9 * (e[-1] - e[0]))
    n, _ = np.histogram(xc, e, weights=w[ok])
    v, _ = np.histogram(xc, e, weights=w[ok] ** 2)
    S = n.sum() if norm is None else norm
    return n / S, np.sqrt(v) / abs(S)


def chi2(a, ea, b, eb):
    ok = (ea ** 2 + eb ** 2) > 0
    return float(np.sum((a[ok] - b[ok]) ** 2 / (ea[ok] ** 2 + eb[ok] ** 2))), int(ok.sum())


PI = np.pi
VARS = {   # name: (label, edges, role) role: train / held (CP-blind held-out) / angle (CP-sensitive, held-out)
    "nj30": ("N_jets", np.arange(1.5, 7.5, 1), "train"),
    "j1_pt": ("pT_j1 [GeV]", np.array([30, 40, 50, 60, 80, 100, 130, 170, 250, 400, 1000.]), "train"),
    "j2_pt": ("pT_j2 [GeV]", np.array([30, 40, 50, 60, 80, 100, 150, 250, 600.]), "train"),
    "j3_pt": ("pT_j3 [GeV]", np.array([30, 40, 50, 70, 100, 150, 400.]), "train"),
    "absy_j1": ("|y_j1|", np.linspace(0, 4.4, 12), "train"),
    "absy_j2": ("|y_j2|", np.linspace(0, 4.4, 12), "train"),
    "dy_jj": ("|dy_jj|", np.linspace(0, 8, 17), "train"),
    "absy_yy": ("|y_yy|", np.linspace(0, 2.4, 9), "train"),
    "ht30": ("H_T [GeV]", np.array([60, 100, 150, 200, 300, 400, 600, 1000, 2500.]), "train"),
    "pt_yy": ("pT_yy [GeV]", np.array([0, 20, 40, 60, 80, 100, 130, 170, 250, 400, 1000.]), "held"),
    "m_jj": ("m_jj [GeV]", np.array([0, 60, 120, 200, 300, 400, 600, 800, 1200, 2000, 4000.]), "held"),
    "pt_yyjj": ("pT_yyjj [GeV]", np.array([0, 10, 20, 30, 50, 80, 120, 200, 500.]), "held"),
    "dr_jj": ("dR_jj", np.array([0.4, 0.6, 0.8, 1.0, 1.5, 2, 2.5, 3, 3.5, 4, 5, 8.]), "held"),
    "eta_y1": ("eta_y1", np.linspace(-2.37, 2.37, 11), "held"),
    "zepp": ("y_yy - (y_j1 + y_j2)/2", np.linspace(-5, 5, 11), "train"),
    "dphi_jj": ("signed dphi_jj", np.linspace(-PI, PI, 13), "angle"),
    "dphi_grp": ("grouped dphi_jj", np.linspace(-PI, PI, 13), "angle"),
    "dphi_yy_jj": ("|dphi(yy, jj)|", np.linspace(0, PI, 9), "angle"),
}
REGIONS = {"fid2": "fiducial >= 2j", "dy2": "|dy_jj| > 2", "vbf": "m_jj > 400, |dy_jj| > 2"}
COL = {"LO": "#e8a33b", "binned": "#945ecf", "ml": "#2a9d55", "NLO": "#1f5aa6"}


def region(ev, name):
    m = ev["fid2"]
    if name == "dy2":
        m = m & (ev["dy_jj"] > 2)
    elif name == "vbf":
        m = m & (ev["dy_jj"] > 2) & (ev["m_jj"] > 400)
    return m


def closure_page(plt, lo, nlo, rs, vars_, reg, fname, title, R, table):
    """LO, LO x r per method, NLO normalised; ratio to NLO with the NLO stat band."""
    ml, mn = region(lo, reg), region(nlo, reg)
    nv = len(vars_)
    ncol = min(nv, 5)
    nrow = (nv + ncol - 1) // ncol
    fig = plt.figure(figsize=(3.4 * ncol, 3.6 * nrow))
    gs = fig.add_gridspec(2 * nrow, ncol, height_ratios=[3, 1.2] * nrow, hspace=0.08, wspace=0.32)
    for k, v in enumerate(vars_):
        lab, e, role = VARS[v]
        r0, c0 = divmod(k, ncol)
        ax = fig.add_subplot(gs[2 * r0, c0])
        rx = fig.add_subplot(gs[2 * r0 + 1, c0], sharex=ax)
        b, eb = hist_norm(nlo[v][mn], nlo["w"][mn], e)
        cen = 0.5 * (e[1:] + e[:-1])
        rx.fill_between(e, np.r_[1 - eb / np.where(b != 0, np.abs(b), 1), 1], np.r_[1 + eb / np.where(b != 0, np.abs(b), 1), 1],
                        step="post", color=COL["NLO"], alpha=0.18, lw=0)
        ax.stairs(b, e, color=COL["NLO"], lw=1.6, label="FxFx NLO v2")
        row = {"var": v, "role": role, "region": reg, "nbins": len(e) - 1}
        for name, r in [("LO", None)] + list(rs.items()):
            w = lo["w"][ml] * (1 if r is None else r[ml])
            a, ea = hist_norm(lo[v][ml], w, e)
            c2, nb = chi2(a, ea, b, eb)
            row[name] = c2
            ax.stairs(a, e, color=COL[name], lw=1.1, label=("LO (1,0)" if name == "LO" else f"LO x r_{name}"))
            with np.errstate(divide="ignore", invalid="ignore"):
                rx.plot(cen, a / b, "o", ms=2.6, color=COL[name])
        table.append(row)
        rx.axhline(1, color="0.4", lw=0.6)
        rx.set_ylim(0.6, 1.4)
        rx.set_xlabel(lab, fontsize=8)
        if c0 == 0:
            rx.set_ylabel("/ NLO", fontsize=7)
        tag = {"train": "[trained]", "held": "[held out]", "angle": "[CP-sensitive, held out]"}[role]
        ax.set_title(f"{lab} {tag}", fontsize=7.5)
        ax.text(0.97, 0.95, "\n".join(f"{n}: {row[n]:.1f}/{nb}" for n in ["LO"] + list(rs)), transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5)
        if v in ("j1_pt", "j2_pt", "j3_pt", "pt_yy", "ht30", "m_jj", "pt_yyjj", "nj30"):
            ax.set_yscale("log")
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.tick_params(labelsize=7)
        rx.tick_params(labelsize=7)
        if k == 0:
            ax.legend(fontsize=6.5, loc="lower left")
    fig.suptitle(f"{title} ({REGIONS[reg]}, particle level, normalised shapes; chi2/bins vs FxFx v2)", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "plots", f"{fname}.{ext}"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    R(f"  wrote plots/{fname}.png")


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(OUT, "plots"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "txt"), exist_ok=True)
    lines = []

    def R(s=""):
        print(s, flush=True)
        lines.append(s)
    lo = particle(os.path.join(paths.DATA_SLIM, LO_SLIM), lo=True)
    nlo = particle(os.path.join(paths.DATA_SLIM, NLO_SLIM), lo=False)
    ml, mn = lo["fid2"], nlo["fid2"]
    s_lo, s_nlo = lo["w"][ml].sum(), nlo["w"][mn].sum()
    s_nlo_incl = nlo["w"].sum() / BR / 1e3
    k_nlo_lo, k_n3lo = s_nlo / s_lo, SIGMA_N3LO_PB / s_nlo_incl
    neff = lambda w: w.sum() ** 2 / (w ** 2).sum()  # noqa: E731
    R(f"NLO correction of the LO ggF CP signal, {VERSION} (analysis/nlo_reweight.py)")
    R(f"  LO  {LO_SLIM}: sigma x BR fid2 = {s_lo:.4f} fb ({ml.sum()} events, N_eff {neff(lo['w'][ml]):.0f})")
    R(f"  NLO {NLO_SLIM}: sigma x BR fid2 = {s_nlo:.4f} fb ({mn.sum()} events, N_eff {neff(nlo['w'][mn]):.0f}, "
      f"negative fraction {(nlo['w'][mn] < 0).mean():.3f}); inclusive sigma (BR 1) = {s_nlo_incl:.3f} pb")
    R(f"  K_NLO/LO(fid2) = {k_nlo_lo:.4f};  K_N3LO/NLO = {SIGMA_N3LO_PB} / {s_nlo_incl:.3f} = {k_n3lo:.4f};"
      f"  K = {k_nlo_lo * k_n3lo:.4f}")

    # --- binned
    B = build_binned(lo, nlo)
    M = {"version": VERSION, "description": "w_NLO = w_LO(E, I, O) x r x K; r from fxfx_h012j_v2 / signal_paper (1,0), "
         "particle level, CP-blind, shape-only on fiducial >= 2 jets; analysis/nlo_reweight.py",
         "binned": B, "K_nlo_lo": k_nlo_lo, "K_n3lo_nlo": k_n3lo, "K": k_nlo_lo * k_n3lo, "sigma_n3lo_pb": SIGMA_N3LO_PB,
         "sigma_fxfx_incl_pb": s_nlo_incl, "sigma_lo_fid2_fb": s_lo, "sigma_nlo_fid2_fb": s_nlo,
         "lo_slim": LO_SLIM, "nlo_slim": NLO_SLIM, "features": FEATURES}
    if LO_LOWMULT:
        M["description"] = M["description"].replace("signal_paper", LO_NAME)
        M["lo_name"] = LO_NAME
        M["lowmult"] = build_lowmult(lo, nlo)
        Lm = M["lowmult"]
        R(f"  out-of-fid2 low-multiplicity map (photon-fiducial, normalised to fid2): f0 (N_j = 0) {Lm['f0'][0]:.3f}+-"
          f"{Lm['f0_err'][0]:.3f}; f1 (N_j = 1) vs pT_j1: " + "  ".join(
              f"{x:.3f}+-{e:.3f}{'*' if c else ''}" for x, e, c in zip(Lm["f1"], Lm["f1_err"], Lm["f1_clipped"])))
    f3 = np.asarray(B["f3"])
    R(f"  binned map f3 (N_j x pT_j1 x |dy|), pT edges {PT_EDGES[:-1]}, dy edges {DY_EDGES[:-1]}; * = clipped:")
    for i, lab in enumerate(("N_j = 2 ", "N_j >= 3")):
        for kk in range(len(DY_EDGES) - 1):
            R(f"    {lab} |dy| bin {kk}: " + "  ".join(
                f"{f3[i, j, kk]:.3f}+-{np.asarray(B['f3_err'])[i, j, kk]:.3f}{'*' if B['f3_clipped'][i][j][kk] else ''}"
                for j in range(len(PT_EDGES) - 1)))

    # --- ML
    T = train_ml(lo, nlo)
    # calibration constant: classes balanced in weight, so r = p/(1-p); renormalise shape-only on LO fid2
    r_raw = _p_to_r(T["p_lo"], 1.0)
    scale = lo["w"][ml].sum() / (lo["w"][ml] * r_raw).sum()
    M["ml"] = {"scale": float(scale), "xgb": XGB, "nround": NROUND, "nfold": NFOLD, "clip": R_CLIP, "metrics": T["metrics"]}
    save_ml(T, lo, scale)
    with open(MAP, "w") as fh:
        json.dump(M, fh, indent=1)
    R(f"  ML: scale {scale:.4f}; fold AUC(|w|) " + ", ".join(f"{m['auc_absw']:.4f}" for m in T["metrics"]))
    R(f"  wrote {MAP} and {MLDIR}/")

    rs = {"binned": binned_factor(M, lo), "ml": ml_factor(M, lo)}
    for name, r in rs.items():
        w = lo["w"][ml] * r[ml]
        R(f"  r_{name}: weighted mean {np.average(r[ml], weights=lo['w'][ml]):.4f}, 1-99% [{np.percentile(r[ml], 1):.3f}, "
          f"{np.percentile(r[ml], 99):.3f}], clipped {np.mean((r[ml] <= R_CLIP[0]) | (r[ml] >= R_CLIP[1])):.4f}, "
          f"N_eff LO {neff(lo['w'][ml]):.0f} -> {neff(w):.0f}")
    np.savez_compressed(os.path.join(OUT, "txt", "r_lo.npz"), binned=rs["binned"], ml=rs["ml"], fid2=ml)

    # --- diagnostics: r distributions, ROC, calibration, importance
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    for name, r in rs.items():
        for nj, ls in ((2, "-"), (3, "--")):
            m = ml & ((lo["nj30"] == 2) if nj == 2 else (lo["nj30"] >= 3))
            axs[0].hist(r[m], np.linspace(0, 3, 61), weights=lo["w"][m], histtype="step", color=COL[name], ls=ls,
                        density=True, label=f"r_{name}, N_j {'= 2' if nj == 2 else '>= 3'}")
    axs[0].set_xlabel("r (LO fid2 events, LO-weighted)")
    axs[0].legend(fontsize=7)
    from sklearn.metrics import roc_curve
    for k in range(NFOLD):
        vl, vn = T["fold_lo"] == k, T["fold_nlo"] == k
        y = np.r_[np.zeros(vl.sum()), np.ones(vn.sum())]
        p = np.r_[T["p_lo"][vl], T["p_nlo"][vn]]
        w = np.abs(np.r_[T["w_lo"][vl], T["w_nlo"][vn]])
        fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
        axs[1].plot(fpr, tpr, lw=0.8, label=f"fold {k}: AUC {T['metrics'][k]['auc_absw']:.3f}")
    axs[1].plot([0, 1], [0, 1], color="0.6", lw=0.5)
    axs[1].set_xlabel("FPR (LO)")
    axs[1].set_ylabel("TPR (NLO)")
    axs[1].legend(fontsize=7)
    axs[1].set_title("ML LO vs NLO, out-of-fold, |w|", fontsize=9)
    # calibration: in bins of predicted r, the true NLO/LO weight ratio (signed weights, out-of-fold)
    rl, rn = _p_to_r(T["p_lo"], scale), _p_to_r(T["p_nlo"], scale)
    eb = np.quantile(rl, np.linspace(0, 1, 16))
    hl = np.histogram(rl, eb, weights=T["w_lo"])[0]
    hn = np.histogram(rn, eb, weights=T["w_nlo"])[0]
    vn = np.histogram(rn, eb, weights=T["w_nlo"] ** 2)[0]
    mr = np.histogram(rl, eb, weights=T["w_lo"] * rl)[0] / hl
    true = hn / hl * (T["w_lo"].sum() / T["w_nlo"].sum()) * scale
    axs[2].errorbar(mr, true, yerr=np.sqrt(vn) / hl * (T["w_lo"].sum() / T["w_nlo"].sum()) * scale, fmt="o", ms=3)
    axs[2].plot([0, 3], [0, 3], color="0.6", lw=0.6)
    axs[2].set_xlabel("mean predicted r (bin)")
    axs[2].set_ylabel("NLO / LO weight ratio in bin")
    axs[2].set_title("ML calibration (out-of-fold, 15 quantile bins)", fontsize=9)
    gains = np.zeros(len(FEATURES))
    for m in T["models"]:
        g = m.get_score(importance_type="gain")
        for i in range(len(FEATURES)):
            gains[i] += g.get(f"f{i}", 0.0) / NFOLD
    axs[3].barh(FEATURES, gains / gains.sum(), color=COL["ml"])
    axs[3].set_xlabel("relative gain")
    axs[3].set_title("ML feature importance", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "plots", f"reweighter_diagnostics.{ext}"), dpi=110)
    plt.close(fig)
    R("  wrote plots/reweighter_diagnostics.png (r distributions, ROC, calibration, importance)")
    R("  ML feature gain: " + ", ".join(f"{f} {g / gains.sum():.3f}" for f, g in zip(FEATURES, gains)))

    # --- closure
    table = []
    tr = [v for v, x in VARS.items() if x[2] == "train"]
    held = [v for v, x in VARS.items() if x[2] != "train"]
    closure_page(plt, lo, nlo, rs, tr, "fid2", "closure_train_fid2", "Closure, training variables", R, table)
    closure_page(plt, lo, nlo, rs, held, "fid2", "closure_heldout_fid2", "Closure, held-out variables", R, table)
    key = ["nj30", "j1_pt", "j2_pt", "ht30", "pt_yy", "m_jj", "dy_jj", "dr_jj", "dphi_jj", "dphi_grp"]
    closure_page(plt, lo, nlo, rs, key, "dy2", "closure_dy2", "Closure in |dy_jj| > 2", R, table)
    closure_page(plt, lo, nlo, rs, key, "vbf", "closure_vbf", "Closure in the VBF-like region", R, table)
    R("")
    R("  closure chi2/bins vs FxFx v2 (normalised shapes):")
    R(f"  {'region':>6} {'var':>11} {'role':>6} {'LO':>10} {'binned':>10} {'ml':>10}")
    for t in table:
        R(f"  {t['region']:>6} {t['var']:>11} {t['role']:>6} " + " ".join(f"{t[n]:7.1f}/{t['nbins']:<2d}" for n in ("LO", "binned", "ml")))
    with open(os.path.join(OUT, "txt", "closure_chi2.json"), "w") as fh:
        json.dump(table, fh, indent=1)
    # honest closure: LO events of fold k (reweighted by the model that did not see fold k) against the NLO events of
    # fold k ONLY (also unseen by that model); chi2 summed over the folds (5 x nbins). The full-sample closure above
    # compares with NLO events the models were trained on, so it would hide an overfit to NLO fluctuations.
    R("")
    R("  honest per-fold closure (fold-k LO x r_k vs fold-k NLO, unseen by model k), chi2 summed over folds / (5 x bins):")
    honest = []
    fl, fn = T["fold_lo"], T["fold_nlo"]
    rml = rs["ml"][ml]
    rbn = rs["binned"][ml]
    for v in [x for x in VARS if VARS[x][2] != "angle"]:
        e = VARS[v][1]
        c = {"LO": 0.0, "binned": 0.0, "ml": 0.0}
        nbt = 0
        for k in range(NFOLD):
            b, eb = hist_norm(nlo[v][mn][fn == k], nlo["w"][mn][fn == k], e)
            for name, rr in (("LO", 1.0), ("binned", rbn[fl == k]), ("ml", rml[fl == k])):
                a, ea = hist_norm(lo[v][ml][fl == k], lo["w"][ml][fl == k] * rr, e)
                c2, nb = chi2(a, ea, b, eb)
                c[name] += c2
            nbt += nb
        honest.append({"var": v, "role": VARS[v][2], "nbins_total": nbt, **c})
        R(f"    {v:>9} {VARS[v][2]:>5}: LO {c['LO']:7.1f}  binned {c['binned']:7.1f}  ml {c['ml']:7.1f}   / {nbt}")
    for role in ("train", "held"):
        sel = [h for h in honest if h["role"] == role]
        R(f"    sum {role:>5}: " + "  ".join(f"{n} {sum(h[n] for h in sel):.0f}" for n in ("LO", "binned", "ml"))
          + f"  / {sum(h['nbins_total'] for h in sel)}")
    with open(os.path.join(OUT, "txt", "closure_honest.json"), "w") as fh:
        json.dump(honest, fh, indent=1)
    for role in ("train", "held", "angle"):
        for reg in REGIONS:
            sel = [t for t in table if t["role"] == role and t["region"] == reg]
            if sel:
                nb = sum(t["nbins"] for t in sel)
                R(f"  sum {role:>5} {reg:>4}: " + "  ".join(f"{n} {sum(t[n] for t in sel):.0f}/{nb}" for n in ("LO", "binned", "ml")))

    # --- per-basis invariance of the CP modulations, and the LO vs NLO shape systematic (dphi)
    basis = {}
    R("")
    R("  per-basis modulation (c cos 2dphi + s sin 2dphi, normalised to the basis' own E sum in the region):")
    fig, axs = plt.subplots(len(REGIONS), 6, figsize=(20, 3.2 * len(REGIONS)))
    e = np.linspace(-PI, PI, 13)
    for ir, reg in enumerate(REGIONS):
        m = region(lo, reg)
        for io, obs in enumerate(("dphi_jj", "dphi_grp")):
            x = lo[obs][m]
            for ib, b in enumerate("EIO"):
                ax = axs[ir, io * 3 + ib]
                for name, r in [("LO", None)] + list(rs.items()):
                    rr = 1 if r is None else r[m]
                    wE = (lo["E"][m] * rr)[np.isfinite(x)].sum()
                    wb = lo[b][m] * rr
                    c, ec, s, es = wmean_mod(x, wb)
                    rel = wb[np.isfinite(x)].sum() / wE           # basis rate relative to E (after r)
                    cE = 2 * np.nansum(wb * np.cos(2 * x)) / wE
                    sE = 2 * np.nansum(wb * np.sin(2 * x)) / wE
                    basis[f"{reg}/{obs}/{b}/{name}"] = {"rate_over_E": float(rel), "c_over_E": float(cE), "s_over_E": float(sE),
                                                       "c_own": float(c), "s_own": float(s), "ec_own": float(ec), "es_own": float(es)}
                    h, eh = hist_norm(x, wb, e, norm=wE)
                    ax.stairs(h, e, color=COL[name], label=f"{name}: c/E {cE:+.3f} s/E {sE:+.3f}")
                ax.set_title(f"{REGIONS[reg]}: {obs}, basis {b} (/ sum w_E)", fontsize=7.5)
                ax.legend(fontsize=6)
                ax.tick_params(labelsize=7)
                R(f"    {reg:>4} {obs:>8} {b}: " + "  ".join(
                    f"{n}: rate/E {basis[f'{reg}/{obs}/{b}/{n}']['rate_over_E']:+.4f} c/E {basis[f'{reg}/{obs}/{b}/{n}']['c_over_E']:+.4f} "
                    f"s/E {basis[f'{reg}/{obs}/{b}/{n}']['s_over_E']:+.4f}" for n in ["LO"] + list(rs)))
    fig.suptitle("Per-basis dphi shapes before / after r (each normalised to its sum of w_E after the same r)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "plots", f"basis_invariance_dphi.{ext}"), dpi=110)
    plt.close(fig)
    with open(os.path.join(OUT, "txt", "basis_coeffs.json"), "w") as fh:
        json.dump(basis, fh, indent=1)
    R("  wrote plots/basis_invariance_dphi.png, txt/basis_coeffs.json")

    syst = {}
    R("")
    R("  LO x r vs FxFx v2 in the CP-sensitive angles (SM): cos 2dphi coefficient c, and the per-bin ratio (8 bins, as the fit)")
    e8 = np.linspace(-PI, PI, 9)
    fig, axs = plt.subplots(2, 2 * len(REGIONS), figsize=(4 * 2 * len(REGIONS), 6), gridspec_kw=dict(height_ratios=[3, 1.3]))
    for ir, reg in enumerate(REGIONS):
        m, mn2 = region(lo, reg), region(nlo, reg)
        for io, obs in enumerate(("dphi_jj", "dphi_grp")):
            ax, rx = axs[0, 2 * ir + io], axs[1, 2 * ir + io]
            b, ebn = hist_norm(nlo[obs][mn2], nlo["w"][mn2], e8)
            cN, ecN, sN, esN = wmean_mod(nlo[obs][mn2], nlo["w"][mn2])
            ax.stairs(b, e8, color=COL["NLO"], lw=1.6, label=f"FxFx v2: c {cN:+.3f}+-{ecN:.3f}")
            rx.fill_between(e8, np.r_[1 - ebn / b, 1], np.r_[1 + ebn / b, 1], step="post", color=COL["NLO"], alpha=0.18, lw=0)
            for name, r in [("LO", None)] + list(rs.items()):
                w = lo["w"][m] * (1 if r is None else r[m])
                a, ea = hist_norm(lo[obs][m], w, e8)
                c, ec, s, es = wmean_mod(lo[obs][m], w)
                c2, nb = chi2(a, ea, b, ebn)
                ax.stairs(a, e8, color=COL[name], label=f"{name}: c {c:+.3f}+-{ec:.3f}, chi2 {c2:.1f}/{nb}")
                rx.plot(0.5 * (e8[1:] + e8[:-1]), b / a, "o", ms=3, color=COL[name])
                syst[f"{reg}/{obs}/{name}"] = {"c_lo": float(c), "ec_lo": float(ec), "c_nlo": float(cN), "ec_nlo": float(ecN),
                                              "s_lo": float(s), "s_nlo": float(sN), "chi2": c2, "nbins": nb,
                                              "ratio_nlo_over_lo": (b / a).tolist(), "ratio_err": (ebn / a).tolist(),
                                              "edges": e8.tolist()}
                R(f"    {reg:>4} {obs:>8} {name:>6}: c LO {c:+.4f}+-{ec:.4f}  NLO {cN:+.4f}+-{ecN:.4f}  (NLO - LO {cN - c:+.4f});"
                  f" chi2 {c2:.1f}/{nb}")
            rx.axhline(1, color="0.4", lw=0.6)
            rx.set_ylim(0.8, 1.2)
            rx.set_ylabel("NLO / LO", fontsize=7)
            rx.set_xlabel(obs, fontsize=8)
            ax.set_title(f"SM {obs}, {REGIONS[reg]}", fontsize=8)
            ax.legend(fontsize=6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "plots", f"lo_vs_nlo_shape_dphi.{ext}"), dpi=110)
    plt.close(fig)
    with open(os.path.join(OUT, "txt", "shape_syst_dphi.json"), "w") as fh:
        json.dump(syst, fh, indent=1)
    R("  wrote plots/lo_vs_nlo_shape_dphi.png, txt/shape_syst_dphi.json")
    with open(os.path.join(OUT, "txt", "build.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}/txt/build.txt")


def reco():
    """Reco-level closure: signal_paper (no PU) / signal_paper_pu x r vs fxfx_h012j_v2_{nopu,pu}, selected events
    (diphoton + >= 2 jets, all m_yy), the analysis builders of analysis/pileup_study (no PU: JVT efficiency; PU: JVT)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pileup_study as PS
    M = load()
    lines = []

    def R(s=""):
        print(s, flush=True)
        lines.append(s)
    vv = {"nj30": ("N_jets", np.arange(1.5, 7.5, 1)),
          "j1_pt": ("pT_j1 [GeV]", np.array([30, 40, 50, 60, 80, 100, 130, 170, 250, 400, 1000.])),
          "j2_pt": ("pT_j2 [GeV]", np.array([30, 40, 50, 60, 80, 100, 150, 250, 600.])),
          "pt_yy": ("pT_yy [GeV]", np.array([0, 20, 40, 60, 80, 100, 130, 170, 250, 400, 1000.])),
          "m_jj": ("m_jj [GeV]", np.array([0, 60, 120, 200, 300, 400, 600, 800, 1200, 2000, 4000.])),
          "dy_jj": ("|dy_jj|", np.linspace(0, 8, 17)),
          "dphi_jj": ("signed dphi_jj", np.linspace(-PI, PI, 13)),
          "dphi_grp": ("grouped dphi_jj", np.linspace(-PI, PI, 13))}
    table = []
    for det, lo_name, nlo_name, variant in (("nopu", LO_NAME, "fxfx_h012j_v2_nopu", "nopu_jvteff"),
                                            ("pu", LO_NAME + "_pu", "fxfx_h012j_v2_pu", "pu_jvt")):
        if PS.slim(lo_name) is None:
            R(f"reco {det}: no slim for {lo_name} yet, skipped")
            continue
        S = {}
        for tag, name, is_lo in (("LO", lo_name, True), ("NLO", nlo_name, False)):
            rng = np.random.default_rng(2929)
            a, nl, _ = PS.read(name)
            ev = PS.build(a, variant, rng)
            w = PS.weights(a, "signal" if is_lo else "bkg", BR, nl)
            ev["w"] = w["E"] if is_lo else w["B"]
            if is_lo:
                pev = particle(PS.slim(name), lo=True)
                assert len(pev["w"]) == len(ev["w"]), "particle / reco alignment"
                ev["r_binned"] = factor(M, pev, "binned")
                ev["r_ml"] = factor(M, pev, "ml")
            S[tag] = ev
        lo, nlo = S["LO"], S["NLO"]
        ml, mn = lo["pass"], nlo["pass"]
        R(f"reco {det}: LO {lo_name} {ml.sum()} selected, NLO {nlo_name} {mn.sum()} selected")
        fig, axs = plt.subplots(2, len(vv), figsize=(3.3 * len(vv), 5.2), gridspec_kw=dict(height_ratios=[3, 1.2]))
        for k, (v, (lab, e)) in enumerate(vv.items()):
            ax, rx = axs[0, k], axs[1, k]
            b, eb = hist_norm(nlo[v][mn], nlo["w"][mn], e)
            ax.stairs(b, e, color=COL["NLO"], lw=1.6, label="FxFx NLO v2")
            rx.fill_between(e, np.r_[1 - eb / np.where(b != 0, np.abs(b), 1), 1], np.r_[1 + eb / np.where(b != 0, np.abs(b), 1), 1],
                            step="post", color=COL["NLO"], alpha=0.18, lw=0)
            row = {"det": det, "var": v, "nbins": len(e) - 1}
            for name, r in (("LO", None), ("binned", lo["r_binned"]), ("ml", lo["r_ml"])):
                w = lo["w"][ml] * (1 if r is None else r[ml])
                a, ea = hist_norm(lo[v][ml], w, e)
                row[name], nb = chi2(a, ea, b, eb)
                ax.stairs(a, e, color=COL[name], label="LO (1,0)" if name == "LO" else f"LO x r_{name}")
                with np.errstate(divide="ignore", invalid="ignore"):
                    rx.plot(0.5 * (e[1:] + e[:-1]), a / b, "o", ms=2.6, color=COL[name])
            table.append(row)
            ax.text(0.97, 0.95, "\n".join(f"{n}: {row[n]:.1f}/{nb}" for n in ("LO", "binned", "ml")), transform=ax.transAxes,
                    ha="right", va="top", fontsize=6.5)
            rx.axhline(1, color="0.4", lw=0.6)
            rx.set_ylim(0.6, 1.4)
            rx.set_xlabel(lab, fontsize=8)
            if v in ("j1_pt", "j2_pt", "pt_yy", "m_jj", "nj30"):
                ax.set_yscale("log")
            if k == 0:
                ax.legend(fontsize=6.5, loc="lower left")
            R(f"  {det:>4} {v:>9}: chi2/bins LO {row['LO']:.1f}  binned {row['binned']:.1f}  ml {row['ml']:.1f}  /{nb}")
        fig.suptitle(f"Reco closure ({'no PU, JVT efficiency' if det == 'nopu' else 'PU 55 + JVT'}), diphoton + >= 2 jets, normalised", fontsize=10)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, "plots", f"closure_reco_{det}.{ext}"), dpi=110)
        plt.close(fig)
    with open(os.path.join(OUT, "txt", "closure_reco.json"), "w") as fh:
        json.dump(table, fh, indent=1)
    with open(os.path.join(OUT, "txt", "reco.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if "--lo" in sys.argv:
        use_lo(sys.argv[sys.argv.index("--lo") + 1])
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "reco":
        reco()
    else:
        print(__doc__)
