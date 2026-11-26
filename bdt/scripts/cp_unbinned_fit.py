#!/usr/bin/env python
"""Extended unbinned likelihood fit of (a_t, b_t) in the BDT categories, with its validation.

Per event x the expected density is d = a_t^2 e + a_t b_t i + b_t^2 o + theta_C c + theta_V v + h (ggF SM, interference,
CP-odd; continuum, VBF, VH + ttH). Divided by the SM density it is linear in the couplings:
    r(x) = a_t^2 g_E + a_t b_t g_I + b_t^2 g_O + theta_C g_C + theta_V g_V + g_H,
    g_E = f_S, g_I = f_S rho_I, g_O = f_S rho_O, g_k = (1 - f_S) h_k for the backgrounds,
with f_S the signal purity, rho_I = E[I/E | x], rho_O = E[O/E | x] and h_k the background composition, and
    -2 ln L = 2 nu(theta) - 2 sum_events ln r(x_i)  [+ Gaussian constraints on theta_C, theta_V].
The event sum runs over toy data or over the weighted MC (Asimov).

The ratios are learned with XGBoost, 3-fold out-of-fold: rho_I, rho_O as E-weighted regressions on the signal, f_S as a
calibrated signal/background classifier, h_k as a 3-class background classifier. Per-category closure factors make the
model reproduce the template yields exactly, and |rho_I| <= 2 sqrt(rho_O) (I^2 <= 4 E O) is enforced.

Validation: density-ratio closure, reliability of the learned functions, Asimov injections, toys fitted unbinned and
binned on the same pseudo-data, a null test (sign of I randomised) and stability under seeds, event halves and depth.

    python scripts/cp_unbinned_fit.py --run runs/<run> [--toys 1000] [--learned]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):     # single-threaded BLAS: the scans fork worker processes
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cp_constraints as CC  # noqa: E402
import cp_information as C  # noqa: E402
import oo_study as OS  # noqa: E402
import validate_cp_bdt as VB  # noqa: E402
import oo_me  # noqa: E402

PS = CC.PS
PROJECT = VB.PROJECT
LUMI0 = 300.0
NJ = 24
NPROC = 20
CLASS = OS.CLASS                     # sample -> C / V / H
EXTRA = "reco, 120$<m_{\\gamma\\gamma}<$130 GeV, stat. only"
CATTXT = "S/B-transformer" if OS.SELECTOR else "BDT"   # category label

# observables: feature columns ("l" prefix = ln(1 + x)); cats = BDT category as a feature and per-category yields
OBSU = {
    "OO1xOO2": ([oo_me.col("OO1", "reco_grp"), "l" + oo_me.col("OO2", "reco_grp"), "cat"], r"$\mathcal{O}_1\times\mathcal{O}_2$", "OO1xOO2"),
    "OO1": ([oo_me.col("OO1", "reco_grp"), "cat"], r"$\mathcal{O}_1$", "OO1"),
    "OO2": (["l" + oo_me.col("OO2", "reco_grp"), "cat"], r"$\mathcal{O}_2$", "OO2"),
    "dphi_grp": (["dphi_jj_grpfb", "cat"], r"$\Delta\phi_{jj}^{\mathrm{grp}}$", "dphi_grp"),
    "dphi": (["dphi_jj_signed", "cat"], r"$\Delta\phi_{jj}$ (signed)", "dphi"),
    "OO1xOO2_pt": ([oo_me.col("OO1", "reco_pt"), "l" + oo_me.col("OO2", "reco_pt"), "cat"], r"$\mathcal{O}_1\times\mathcal{O}_2$ ($p_{\mathrm{T}}$-ordered jets)",
                   "OO1xOO2_pt"),
    CC.CMP: ([oo_me.col("OO1", me=oo_me.OTHER), "l" + oo_me.col("OO2", me=oo_me.OTHER), "cat"],
             r"$\mathcal{O}_1\times\mathcal{O}_2$ (" + {"OL": "one-loop", "EFT": "EFT"}[oo_me.OTHER] + ")", CC.CMP),
    "OO1xOO2xdphi": ([oo_me.col("OO1", "reco_grp"), "l" + oo_me.col("OO2", "reco_grp"), "dphi_jj_grpfb", "cat"],
                     r"$(\mathcal{O}_1, \mathcal{O}_2, \Delta\phi_{jj}^{\mathrm{grp}})$", None),
    "OO1xOO2_scores": ([oo_me.col("OO1", "reco_grp"), "l" + oo_me.col("OO2", "reco_grp"), "s1", "s2"], r"$(\mathcal{O}_1, \mathcal{O}_2)$ + BDT scores (no categories)",
                       None),
}
NOMINAL = "OO1xOO2"
BINTXT = "16$\\times$12"   # binning of the nominal binned templates (set in main)
TOY_SEEDS = {"sm_300fb": 100000, "mixed_300fb": 200000, "sm_3000fb": 300000}
MAINU = ["OO1xOO2", "OO1", "dphi_grp", "dphi", "OO2"]
EXTU = ["OO1xOO2", "OO1xOO2_pt", CC.CMP, "OO1xOO2xdphi", "OO1xOO2_scores"]
# stability / null variants of the nominal (Asimov only)
VARIATIONS = {
    "seed2": dict(seed=2), "seed3": dict(seed=3), "halfA": dict(half=0), "halfB": dict(half=1),
    "depth3": dict(depth=3), "depth7": dict(depth=7), "null": dict(null=True), "null_nocal": dict(null=True, nocal=True),
    "nocal": dict(nocal=True),
}
COL = CC.COL | {"OO1xOO2xdphi": PS.C[7], "OO1xOO2_scores": PS.C[3], "null": PS.C[6], "null_nocal": PS.C[7], "nocal": PS.C[5]}
LSO = CC.LSO | {"OO1xOO2xdphi": (0, (4, 1, 1, 1, 1, 1)), "OO1xOO2_scores": (0, (6, 2))}
VLABEL = {"null": r"null test: sign of $I$ randomised (calibrated)", "null_nocal": "null test, without the score calibration",
          "nocal": r"$\mathcal{O}_1\times\mathcal{O}_2$ without the score calibration"}


TOYOBS = [NOMINAL]


def use_learned():
    """observable set of --learned (module globals)"""
    global OBSU, MAINU, EXTU, VARIATIONS, TOYOBS
    lab = {"learned_part": r"$(\rho_I, \rho_O)$ ParT (learned)", "learned_lgatr": r"$(\rho_I, \rho_O)$ L-GATr (learned)"}
    OBSU = {"OO1xOO2": OBSU["OO1xOO2"], **{n: ([f"rhoI_{n}", f"rhoO_{n}", "cat"], lb, n) for n, lb in lab.items()},
            "dphi_grp": OBSU["dphi_grp"], "OO1xOO2_scores": OBSU["OO1xOO2_scores"],
            **{f"{n}_scores": ([f"rhoI_{n}", f"rhoO_{n}", "s1", "s2"], lb + " + BDT scores (no categories)", None) for n, lb in lab.items()}}
    MAINU = ["OO1xOO2", "learned_part", "learned_lgatr", "dphi_grp"]
    EXTU = ["OO1xOO2", "OO1xOO2_scores", "learned_part", "learned_part_scores", "learned_lgatr", "learned_lgatr_scores"]
    VARIATIONS = {}          # seeds / halves / depth / null test: done for the nominal in cp_unbinned/
    TOYOBS = ["OO1xOO2", "learned_part"]
    COL.update(learned_part=PS.C[7], learned_lgatr=PS.C[5], learned_part_scores=PS.C[7], learned_lgatr_scores=PS.C[5])
    LSO.update(learned_part="--", learned_lgatr=":", learned_part_scores=(0, (6, 2)), learned_lgatr_scores=(0, (6, 2)))


def rawcols(name):
    """the binned observables of an unbinned feature list (no ln(1 + x), no category / scores)"""
    return [c[1:] if c.startswith("lOO") else c for c in OBSU[name][0] if c not in ("cat", "s1", "s2")]


def label(name):
    return OBSU[name][1] if name in OBSU else VLABEL.get(name, name)


# ------------------------------------------------------------------------------------------------------------- data
def load_inputs(rundir, cache, learned=False):
    """window events (120-130 GeV) exactly as in cp_constraints (same rows as its templates)."""
    if cache.exists():
        d = dict(np.load(cache, allow_pickle=True))
        return {k[2:]: v for k, v in d.items() if k.startswith("s_")}, {k[2:]: v for k, v in d.items() if k.startswith("b_")}
    cfg, metrics, res, oos = OS.load(rundir)
    res, oocols = OS.attach(res, oos)
    wp = metrics["best"][metrics["metric"]]
    t1, t2 = wp["t1"], wp["t2"]
    extra = ["dphi_jj_signed", "dphi_jj_grpfb"]
    sig = VB.signal_table(res, oocols + extra)
    bkg = res[(res["process"].astype(str) != "ggh") & (res["eval_weight"] > 0)].copy()
    lcols = []
    if learned:      # as cp_constraints.py --learned: signal test jobs only, x the inverse test fraction
        import cp_systematics as SY
        sig, bkg = SY.attach_learned(rundir, sig, bkg)
        hs_, e_ = sig["h_m"].to_numpy(), sig["E"].to_numpy()
        inw = (hs_ > OS.WIN[0]) & (hs_ < OS.WIN[1])
        ft = e_[inw].sum() / e_[inw & SY.learned_signal_mask(sig["job_id"].to_numpy())].sum()
        sig = SY.test_jobs_only(sig, ft)
        lcols = [f"rho{a}_{n}" for n in SY.LEARNED for a in "IO"]
        print(f"--learned: signal test jobs only ({len(sig)} rows), weights x {ft:.4f}", flush=True)
    cut_s = C.passes(sig["_x"].to_numpy(), sig["_y"].to_numpy(), t1, t2)
    cut_b = C.passes(bkg["_x"].to_numpy(), bkg["_y"].to_numpy(), t1, t2)
    s1_s, s1_b = np.nan_to_num(sig["_x"].to_numpy(), nan=-1), np.nan_to_num(bkg["_x"].to_numpy(), nan=-1)
    SEL = OS.masks(sig, bkg, cut_s, cut_b, s1_s, s1_b, *OS.WIN)
    ms, mb = SEL["nobdt"]
    cat_s = np.where(s1_s < OS.CATS[0], 1, np.where(s1_s < OS.CATS[1], 2, 3))
    cat_b = np.where(s1_b < OS.CATS[0], 1, np.where(s1_b < OS.CATS[1], 2, 3))
    cols = [c for c in oocols if c.startswith("OO") and "_reco_" in c] + extra + lcols
    S = {"E": sig["E"].to_numpy()[ms], "I": sig["I"].to_numpy()[ms], "O": sig["O"].to_numpy()[ms], "s1": s1_s[ms],
         "s2": sig["_y"].to_numpy()[ms], "cat": cat_s[ms], "wp": cut_s[ms], "event_index": sig["event_index"].to_numpy()[ms],
         "job_id": sig["job_id"].to_numpy()[ms],
         **{c: sig[c].to_numpy()[ms] for c in cols}}
    smp = bkg["sample"].astype(str).to_numpy()[mb]
    B = {"w": bkg["eval_weight"].to_numpy()[mb], "sample": smp, "cls": np.array([CLASS[s] for s in smp]), "s1": s1_b[mb],
         "s2": bkg["_y"].to_numpy()[mb], "cat": cat_b[mb], "wp": cut_b[mb], "event_index": bkg["event_index"].to_numpy()[mb],
         **{c: (bkg[c].to_numpy()[mb] if c in bkg else np.full(int(mb.sum()), np.nan)) for c in cols}}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{f"s_{k}": v for k, v in S.items()}, **{f"b_{k}": v for k, v in B.items()})
    return S, B


def feature_matrix(d, feats):
    out = []
    for f in feats:
        if f.startswith("l"):
            out.append(np.log1p(np.clip(d[f[1:]], 0, None)))
        else:
            out.append(np.asarray(d[f], float))
    return np.column_stack(out)


# ------------------------------------------------------------------------------------------------------------ models
def _xgb(kind, depth, seed, nclass=None):
    import xgboost as xgb
    p = dict(n_estimators=3000, max_depth=depth, learning_rate=0.05, subsample=0.8, min_child_weight=20, reg_lambda=1.0,
             tree_method="hist", n_jobs=NJ, random_state=seed, early_stopping_rounds=50)
    if kind == "reg":
        return xgb.XGBRegressor(objective="reg:squarederror", **p)
    if kind == "multi":
        return xgb.XGBClassifier(objective="multi:softprob", num_class=nclass, **p)
    return xgb.XGBClassifier(objective="binary:logistic", **p)


def oof(kind, X, y, w, folds, targets, depth, seed, nclass=None, extra=None):
    """3-fold out-of-fold predictions: the model of fold k is trained on folds != k (90% fit / 10% early stopping) and
    predicts the target events of fold k. targets: [(X_t, folds_t)]. extra: [X_e] (independent events) predicted with
    the average of the 3 fold models (returned after the targets)."""
    out = [None] * len(targets)
    ext = [0.0] * len(extra or [])
    iters = []
    for k in range(3):
        idx = np.flatnonzero((folds != k) & (w > 0))
        es = np.random.default_rng(1000 * seed + k).random(len(idx)) < 0.1
        ww = w / w[idx].mean()
        m = _xgb(kind, depth, seed + k, nclass)
        m.fit(X[idx[~es]], y[idx[~es]], sample_weight=ww[idx[~es]], eval_set=[(X[idx[es]], y[idx[es]])],
              sample_weight_eval_set=[ww[idx[es]]], verbose=False)
        iters.append(int(m.best_iteration))
        for t, (Xt, ft) in enumerate(targets):
            sel = ft == k
            if out[t] is None:
                out[t] = np.full((len(Xt), nclass) if kind == "multi" else len(Xt), np.nan)
            if sel.any():
                out[t][sel] = m.predict_proba(Xt[sel]) if kind == "multi" else (
                    m.predict_proba(Xt[sel])[:, 1] if kind == "clf" else m.predict(Xt[sel]))
        for t, Xe in enumerate(extra or []):
            ext[t] = ext[t] + (m.predict_proba(Xe) if kind == "multi" else (
                m.predict_proba(Xe)[:, 1] if kind == "clf" else m.predict(Xe))) / 3.0
    return (out + ext) if extra else out, iters


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def build_model(S, B, cfg):
    """per-event ratio functions g = (g_E, g_I, g_O, g_C, g_V, g_H) for all signal events followed by all background
    events (the 'mixture'), with diagnostics."""
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    feats, depth, seed = cfg["feats"], cfg["depth"], cfg["seed"]
    Xs, Xb = feature_matrix(S, feats), feature_matrix(B, feats)
    rng = np.random.default_rng(seed)
    fs, fb = rng.integers(0, 3, len(Xs)), rng.integers(0, 3, len(Xb))
    E, I, O = S["E"], S["I"], S["O"]
    if cfg.get("null"):
        I = I * np.random.default_rng(99).choice([-1.0, 1.0], len(I))
    w = B["w"]
    good = E > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        tI = np.where(good, np.clip(I / E, -50, 50), 0.0)
        tO = np.where(good, np.clip(O / E, 0, 200), 0.0)
    Ew = np.where(good, E, 0.0)
    (rI_s, rI_b), itI = oof("reg", Xs, tI, Ew, fs, [(Xs, fs), (Xb, fb)], depth, seed)
    (rO_s, rO_b), itO = oof("reg", Xs, tO, Ew, fs, [(Xs, fs), (Xb, fb)], depth, seed + 10)
    X = np.vstack([Xs, Xb])
    y = np.r_[np.ones(len(Xs)), np.zeros(len(Xb))]
    Ssum, Bsum = np.abs(E).sum(), w.sum()
    Wt = np.r_[np.abs(E) / Ssum, w / Bsum]
    folds = np.r_[fs, fb]
    (p,), itS = oof("clf", X, y, Wt, folds, [(X, folds)], depth, seed + 20)
    cal = LogisticRegression(C=1e6).fit(_logit(p)[:, None], y, sample_weight=Wt / Wt.mean())
    pc = cal.predict_proba(_logit(p)[:, None])[:, 1]
    odds = pc / np.clip(1 - pc, 1e-12, None) * (Ssum / Bsum)
    fS = odds / (1 + odds)
    # background composition C / V / H (3-class, prior restored)
    cls = B["cls"]
    lab = np.select([cls == "C", cls == "V", cls == "H"], [0, 1, 2])
    Kc = np.array([w[lab == k].sum() for k in range(3)])
    Wb = w / Kc[lab]
    (hb, hs), itH = oof("multi", Xb, lab, Wb, fb, [(Xb, fb), (Xs, fs)], depth, seed + 30, nclass=3)
    h = np.vstack([hs, hb]) * Kc[None, :]
    h /= h.sum(axis=1, keepdims=True)
    rI, rO = np.r_[rI_s, rI_b], np.r_[np.clip(rO_s, 0, None), np.clip(rO_b, 0, None)]
    mixw = np.r_[E, w]
    cat = np.r_[S["cat"], B["cat"]] if cfg["cats"] else np.ones(len(mixw), int)
    lab_all = np.r_[np.full(len(E), -1), lab]
    diag = {"best_iterations": {"rho_I": itI, "rho_O": itO, "f_S": itS, "h": itH}, "cat": {}}
    gE, gI, gO = fS.copy(), fS * rI, fS * rO
    for c in np.unique(cat):
        m = cat == c
        ms = m[:len(E)]
        Sc, Ic, Oc = E[ms].sum(), I[ms].sum(), O[ms].sum()
        kS = Sc / np.sum(mixw[m] * gE[m])                 # purity closure: sum_mixture w f_S = S
        gE[m] *= kS
        gI[m] *= kS
        gO[m] *= kS
        kO = Oc / np.sum(mixw[m] * gO[m])                 # CP-odd yield closure
        gO[m] *= kO
        delta = (Ic - np.sum(mixw[m] * gI[m])) / Sc       # interference: constant offset of rho_I (I_c is ~0)
        gI[m] += delta * gE[m]
        # rake the background composition to the class yields of this category
        Kcat = np.array([w[(lab == k) & m[len(E):]].sum() for k in range(3)])
        hh = h[m]
        for _ in range(30):
            tot = np.array([np.sum(mixw[m] * (1 - gE[m]) * hh[:, k]) for k in range(3)])
            hh = hh * (Kcat / np.maximum(tot, 1e-30))[None, :]
            hh /= hh.sum(axis=1, keepdims=True)
        h[m] = hh
        diag["cat"][int(c)] = {"S_scale": float(kS), "O_scale": float(kO), "I_offset": float(delta), "rho_I_rms": float(np.sqrt(np.sum(E[ms] * (I[ms] / np.where(good[ms], E[ms], 1)) ** 2 * good[ms]) / Sc)),
                               "S": float(Sc), "I": float(Ic), "O": float(Oc), "C": float(Kcat[0]), "V": float(Kcat[1]), "H": float(Kcat[2])}
    gE = np.clip(gE, 0, 1)
    # linear score calibration per category. Regression noise in rho makes the Asimov curvature K = sum_mix w g^2
    # larger than the information actually extracted, J = sum_signal (truth) * g (out-of-fold g), so the fit would be
    # over-confident. Scaling the learned direction by J/K makes K = J:
    #   interference: g_I -> c_I g_I;  CP-odd shape: g_O = kappa g_E + c_O (g_O - kappa g_E), kappa = O_c / S_c
    nS_ = len(E)
    K_raw = float(np.sum(mixw * gI ** 2))
    J_raw = float(np.sum(I * gI[:nS_]))
    for c in np.unique(cat):
        m = cat == c
        ms = m[:nS_]
        kap = O[ms].sum() / E[ms].sum()
        psi = gO[m] - kap * gE[m]
        KI, JI = np.sum(mixw[m] * gI[m] ** 2), np.sum(I[ms] * gI[:nS_][ms])
        KO, JO = np.sum(mixw[m] * psi ** 2), np.sum((O[ms] - kap * E[ms]) * psi[:ms.sum()])
        cI = JI / KI if KI > 0 else 0.0
        cO = JO / KO if KO > 0 else 0.0
        diag["cat"][int(c)].update({"K_I": float(KI), "J_I": float(JI), "c_I": float(cI), "K_O": float(KO), "J_O": float(JO), "c_O": float(cO)})
        if not cfg.get("nocal"):
            gI[m] = np.clip(cI, 0, None) * gI[m]
            gO[m] = kap * gE[m] + np.clip(cO, 0, None) * psi
    gO = np.clip(gO, 0, None)
    bound = 2 * np.sqrt(np.maximum(gE * gO, 0))
    clipped = float(np.mean(np.abs(gI) > bound))
    gI = np.clip(gI, -bound, bound)
    # final closure (after calibration and clipping): sum_mixture w g_O = O_c, sum_mixture w g_I = I_c per category, so
    # that the SM Asimov has its minimum exactly at the SM (sum w (r - 1) = nu - nu_SM for every theta)
    for c in np.unique(cat):
        m = cat == c
        ms = m[:nS_]
        gO[m] *= O[ms].sum() / np.sum(mixw[m] * gO[m])
        gI[m] += (I[ms].sum() - np.sum(mixw[m] * gI[m])) / E[ms].sum() * gE[m]
    gB = 1 - gE
    G = np.column_stack([gE, gI, gO, gB * h[:, 0], gB * h[:, 1], gB * h[:, 2]])
    # linear b_t information: Asimov curvature K vs the sandwich J (truth I of the signal events)
    K = float(np.sum(mixw * gI ** 2))
    J = float(np.sum(I * gI[:len(E)]))
    diag.update({"clip_fraction_rhoI": clipped, "K": K, "J": J, "K_raw": K_raw, "J_raw": J_raw,
                 "sigma_naive_raw": float(1 / np.sqrt(K_raw)) if K_raw > 0 else None,
                 "sigma_sandwich_raw": float(np.sqrt(K_raw) / abs(J_raw)) if J_raw != 0 else None, "sigma_naive": float(1 / np.sqrt(K)) if K > 0 else None,
                 "sigma_sandwich": float(np.sqrt(K) / abs(J)) if J != 0 else None, "seconds": time.time() - t0,
                 "platt": [float(cal.coef_[0, 0]), float(cal.intercept_[0])]})
    return G, cat, diag


def build_model_xh(St, Bt, Se, Be, cfg):
    """the model trained and calibrated on one sample (t) and applied unchanged to an independent sample (e): every
    constant (Platt, prior, closure factors, raking, score calibration) comes from t. Returns G_e, cat_e."""
    from sklearn.linear_model import LogisticRegression
    feats, depth, seed = cfg["feats"], cfg["depth"], cfg["seed"]
    Xs, Xb, Xse, Xbe = (feature_matrix(d, feats) for d in (St, Bt, Se, Be))
    rng = np.random.default_rng(seed)
    fs, fb = rng.integers(0, 3, len(Xs)), rng.integers(0, 3, len(Xb))
    E, I, O, w = St["E"], St["I"], St["O"], Bt["w"]
    good = E > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        tI = np.where(good, np.clip(I / E, -50, 50), 0.0)
        tO = np.where(good, np.clip(O / E, 0, 200), 0.0)
    Ew = np.where(good, E, 0.0)
    (rI_s, rI_b, rI_se, rI_be), _ = oof("reg", Xs, tI, Ew, fs, [(Xs, fs), (Xb, fb)], depth, seed, extra=[Xse, Xbe])
    (rO_s, rO_b, rO_se, rO_be), _ = oof("reg", Xs, tO, Ew, fs, [(Xs, fs), (Xb, fb)], depth, seed + 10, extra=[Xse, Xbe])
    X = np.vstack([Xs, Xb])
    y = np.r_[np.ones(len(Xs)), np.zeros(len(Xb))]
    Ssum, Bsum = np.abs(E).sum(), w.sum()
    Wt = np.r_[np.abs(E) / Ssum, w / Bsum]
    folds = np.r_[fs, fb]
    (p, pe), _ = oof("clf", X, y, Wt, folds, [(X, folds)], depth, seed + 20, extra=[np.vstack([Xse, Xbe])])
    cal = LogisticRegression(C=1e6).fit(_logit(p)[:, None], y, sample_weight=Wt / Wt.mean())

    def fsig(q):
        pc = cal.predict_proba(_logit(q)[:, None])[:, 1]
        odds = pc / np.clip(1 - pc, 1e-12, None) * (Ssum / Bsum)
        return odds / (1 + odds)
    cls = Bt["cls"]
    lab = np.select([cls == "C", cls == "V", cls == "H"], [0, 1, 2])
    Kc = np.array([w[lab == k].sum() for k in range(3)])
    (hb, hs, hse, hbe), _ = oof("multi", Xb, lab, w / Kc[lab], fb, [(Xb, fb), (Xs, fs)], depth, seed + 30, nclass=3, extra=[Xse, Xbe])
    T_, Ev = {}, {}
    for d, fS, rI, rO, h, cat in ((T_, fsig(p), np.r_[rI_s, rI_b], np.r_[rO_s, rO_b], np.vstack([hs, hb]), np.r_[St["cat"], Bt["cat"]]),
                                  (Ev, fsig(pe), np.r_[rI_se, rI_be], np.r_[rO_se, rO_be], np.vstack([hse, hbe]), np.r_[Se["cat"], Be["cat"]])):
        h = h * Kc[None, :]
        d.update(gE=fS.copy(), gI=fS * rI, gO=fS * np.clip(rO, 0, None), h=h / h.sum(axis=1, keepdims=True), cat=cat)
    mixw, nS_ = np.r_[E, w], len(E)
    t = T_
    for c in np.unique(t["cat"]):
        m, me = t["cat"] == c, Ev["cat"] == c
        ms = m[:nS_]
        Sc, Ic, Oc = E[ms].sum(), I[ms].sum(), O[ms].sum()
        kS = Sc / np.sum(mixw[m] * t["gE"][m])
        for d, mm in ((t, m), (Ev, me)):
            for k in ("gE", "gI", "gO"):
                d[k][mm] *= kS
        kO = Oc / np.sum(mixw[m] * t["gO"][m])
        delta = (Ic - np.sum(mixw[m] * t["gI"][m])) / Sc
        for d, mm in ((t, m), (Ev, me)):
            d["gO"][mm] *= kO
            d["gI"][mm] += delta * d["gE"][mm]
        Kcat = np.array([w[(lab == k) & m[nS_:]].sum() for k in range(3)])
        for _ in range(30):
            tot = np.array([np.sum(mixw[m] * (1 - t["gE"][m]) * t["h"][m][:, k]) for k in range(3)])
            fct = (Kcat / np.maximum(tot, 1e-30))[None, :]
            for d, mm in ((t, m), (Ev, me)):
                hh = d["h"][mm] * fct
                d["h"][mm] = hh / hh.sum(axis=1, keepdims=True)
    for d in (t, Ev):
        d["gE"] = np.clip(d["gE"], 0, 1)
    for c in np.unique(t["cat"]):
        m, me = t["cat"] == c, Ev["cat"] == c
        ms = m[:nS_]
        kap = O[ms].sum() / E[ms].sum()
        psi = t["gO"][m] - kap * t["gE"][m]
        cI = np.sum(I[ms] * t["gI"][:nS_][ms]) / np.sum(mixw[m] * t["gI"][m] ** 2)
        cO = np.sum((O[ms] - kap * E[ms]) * psi[:ms.sum()]) / np.sum(mixw[m] * psi ** 2)
        for d, mm in ((t, m), (Ev, me)):
            d["gI"][mm] *= max(cI, 0)
            d["gO"][mm] = kap * d["gE"][mm] + max(cO, 0) * (d["gO"][mm] - kap * d["gE"][mm])
    for d in (t, Ev):
        d["gO"] = np.clip(d["gO"], 0, None)
        bd = 2 * np.sqrt(np.maximum(d["gE"] * d["gO"], 0))
        d["gI"] = np.clip(d["gI"], -bd, bd)
    for c in np.unique(t["cat"]):
        m, me = t["cat"] == c, Ev["cat"] == c
        ms = m[:nS_]
        kO = O[ms].sum() / np.sum(mixw[m] * t["gO"][m])
        dl = (I[ms].sum() - np.sum(mixw[m] * t["gI"][m])) / E[ms].sum()
        for d, mm in ((t, m), (Ev, me)):
            d["gO"][mm] *= kO
            d["gI"][mm] += dl * d["gE"][mm]
    gB = 1 - Ev["gE"]
    return np.column_stack([Ev["gE"], Ev["gI"], Ev["gO"], gB * Ev["h"][:, 0], gB * Ev["h"][:, 1], gB * Ev["h"][:, 2]]), Ev["cat"]


def binned_templates(S, B, ed):
    """per-category E, I, O, C, V, H histograms of the nominal binning (the cp_constraints edges) from a given sample."""
    bs, nb = CC.indices([S[oo_me.col("OO1", "reco_grp")], S[oo_me.col("OO2", "reco_grp")]], ed)
    bb, _ = CC.indices([B[oo_me.col("OO1", "reco_grp")], B[oo_me.col("OO2", "reco_grp")]], ed)
    Ts = []
    for c in (1, 2, 3):
        ms, mb = (S["cat"] == c) & (bs >= 0), (B["cat"] == c) & (bb >= 0)
        T = {k: np.bincount(bs[ms], weights=S[k][ms], minlength=nb)[:nb] for k in ("E", "I", "O")}
        for k in ("C", "V", "H"):
            m = mb & (B["cls"] == k)
            T[k] = np.bincount(bb[m], weights=B["w"][m], minlength=nb)[:nb]
        T["s2"], T["VI"] = np.zeros(nb), np.zeros(nb)
        T["n_sb"] = 1.0
        Ts.append(T)
    return Ts, np.r_[bs, bb]


def crosshalf(S, B, plots, txt, ntoys, norm="model"):
    """independent-sample validation: model + binned templates from one event half, toys from the other half."""
    Tn0 = None
    ctd = txt.parent.parent / "cp_constraints"
    T0 = dict(np.load(ctd / "templates" / f"{NOMINAL}_cat1.npz"))
    ed = [T0["axis0"], T0["axis1"]]
    cfg = dict(feats=OBSU[NOMINAL][0], depth=5, seed=1, cats=True)
    out = {}
    at, bt = np.round(np.linspace(0.0, 1.5, 31), 4), np.round(np.linspace(-1.0, 1.0, 161), 4)
    allres = []
    sfx = "" if norm == "model" else "_poolnorm"
    for tr, ev, tag in ((0, 1, "AB"), (1, 0, "BA")):
        def half(h):
            ms, mb = (S["event_index"] % 2) == h, (B["event_index"] % 2) == h
            Sx = {k: v[ms] * 2.0 if k in ("E", "I", "O") else v[ms] for k, v in S.items()}
            Bx = {k: v[mb] * 2.0 if k == "w" else v[mb] for k, v in B.items()}
            return Sx, Bx
        St, Bt = half(tr)
        Se, Be = half(ev)
        t0 = time.time()
        cache = txt.parent.parent.parent.parent.parent / "data" / "oo_cache" / "bdt_v2" / "events" / txt.parent.parent.name / "unbinned" / f"crosshalf_{tag}.npz"
        if cache.exists():
            Ge, cate = np.load(cache)["G"], np.load(cache)["cat"]
        else:
            Ge, cate = build_model_xh(St, Bt, Se, Be, cfg)
            np.savez(cache, G=Ge, cat=cate)
        Ts, _ = binned_templates(St, Bt, ed)
        _, binidx_e = binned_templates(Se, Be, ed)
        tot_model = totals_of(St, Bt)
        if norm == "pool":
            # background normalisation per category and class taken from the toy sample (as the sideband fit would):
            # removes the half-to-half MC fluctuation of the background yields, keeps the shape (density) differences
            Ge = Ge.copy()
            nSe = len(Se["E"])
            for c in (1, 2, 3):
                for j, k in enumerate(("C", "V", "H")):
                    yt = Bt["w"][(Bt["cat"] == c) & (Bt["cls"] == k)].sum()
                    ye = Be["w"][(Be["cat"] == c) & (Be["cls"] == k)].sum()
                    fk = ye / yt if yt > 0 else 1.0
                    Ge[cate == c, 3 + j] *= fk
                    Ts[c - 1] = dict(Ts[c - 1])
                    Ts[c - 1][k] = Ts[c - 1][k] * fk
            tot_model = np.r_[tot_model[:3], [Be["w"][Be["cls"] == k].sum() for k in ("C", "V", "H")]]
        res = run_toys_generic(Ge, truth_weights(Se, Be, 1.0, 0.0), np.r_[Se["cat"], Be["cat"]], binidx_e, tot_model, Ts,
                               len(Se["E"]), 1.0, 0.0, ntoys, at, bt, 400000 + 1000 * tr)
        allres += res
        su, sb = toy_summary(res, "u", 0.0), toy_summary(res, "b", 0.0)
        out[tag] = {"unbinned": su, "binned": sb, "seconds": time.time() - t0}
        print(f"cross-half {tag} ({norm} normalisation): unbinned {su}; binned {sb}", flush=True)
        np.savez(txt / f"toys_crosshalf{sfx}_{tag}.npz", **{f"{w}_{k}": np.array([r[w][k] for r in res]) for w in ("u", "b")
                                                         for k in ("bt_hat", "at_hat", "q_true", "bt_68", "bt_95")})
    su, sb = toy_summary(allres, "u", 0.0), toy_summary(allres, "b", 0.0)
    out["both"] = {"unbinned": su, "binned": sb}
    nt = "background yields from the toy half" if norm == "pool" else "all yields from the model half"
    toys_plot(allres, (1.0, 0.0), 300, {"u": su["median_halfwidth68"]}, plots, f"toys_crosshalf{sfx}_300fb",
              note=f"model and templates from one event half, toys from the other (both directions; {nt})")
    toys_compare_plot(allres, (1.0, 0.0), 300, plots, f"toys_crosshalf{sfx}_300fb_binned_vs_unbinned",
                      note=f"independent halves, {nt}")
    (txt / f"crosshalf{sfx}.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------------------- likelihoods
_POOL = {}


def _qchunk(args):
    lo, hi, coef = args
    G, wt = _POOL["G"], _POOL["wt"]
    out = np.zeros(coef.shape[1])
    for i in range(lo, hi, 500):
        R = G[i:min(i + 500, hi)] @ coef
        np.maximum(R, 1e-300, out=R)
        np.log(R, out=R)
        out += wt[i:min(i + 500, hi)] @ R
    return out


def coefs(at, bt):
    A, Bt = np.meshgrid(at, bt, indexing="ij")
    a, b = A.ravel(), Bt.ravel()
    one = np.ones_like(a)
    return np.vstack([a * a, a * b, b * b, one, one, one]), A.shape


def asimov_Q(G, wt, totals, at, bt, pool):
    """2 nu - 2 sum_i wt_i ln r_i on the (a_t, b_t) grid (stats only, nuisances at 1); wt = event weights of the data."""
    coef, shape = coefs(at, bt)
    _POOL["G"], _POOL["wt"] = G, wt
    n = len(G)
    edges = np.linspace(0, n, 4 * NPROC + 1).astype(int)
    with mp.get_context("fork").Pool(NPROC) as pool:          # forked after _POOL is set
        S = sum(pool.map(_qchunk, [(edges[i], edges[i + 1], coef) for i in range(len(edges) - 1)]))
    nu = coef.T @ totals
    return (2 * nu - 2 * S).reshape(shape)


def totals_of(S, B, truth=(1.0, 0.0), I=None):
    I = S["I"] if I is None else I
    a, b = truth
    return np.array([S["E"].sum(), I.sum(), S["O"].sum(), B["w"][B["cls"] == "C"].sum(), B["w"][B["cls"] == "V"].sum(),
                     B["w"][B["cls"] == "H"].sum()])


def truth_weights(S, B, a, b, I=None):
    I = S["I"] if I is None else I
    return np.r_[np.clip(a * a * S["E"] + a * b * I + b * b * S["O"], 0, None), B["w"]]


def parab(x, y, i):
    """vertex of the parabola through points i-1, i, i+1 (uniform grid); falls back to the grid point."""
    if i <= 0 or i >= len(y) - 1:
        return x[i], y[i]
    d = y[i - 1] - 2 * y[i] + y[i + 1]
    if d <= 0:
        return x[i], y[i]
    h = x[1] - x[0]
    return x[i] + 0.5 * h * (y[i - 1] - y[i + 1]) / d, y[i] - (y[i - 1] - y[i + 1]) ** 2 / (8 * d)


def analyse(Q, at, bt, b_true=0.0):
    """a_t-profiled b_t profile (parabolic refinement), best fit, intervals, q at the truth, pure CP-odd."""
    prof = np.empty(len(bt))
    ahat = np.empty(len(bt))
    for j in range(len(bt)):
        i = int(np.argmin(Q[:, j]))
        ahat[j], prof[j] = parab(at, Q[:, j], i)
    j = int(np.argmin(prof))
    bhat, qmin = parab(bt, prof, j)
    qmin = min(qmin, prof.min())
    p = prof - qmin
    out = {"bt_hat": float(bhat), "at_hat": float(ahat[j]), "bt_68": list(CC.VB_interval(bt, p, 1.0)),
           "bt_95": list(CC.VB_interval(bt, p, 3.84)), "q_true": float(np.interp(b_true, bt, p))}
    pa = np.array([parab(bt, Q[i], int(np.argmin(Q[i])))[1] for i in range(len(at))]) - qmin
    out["at_68"] = list(CC.VB_interval(at, pa, 1.0))
    if at[0] == 0.0:
        out["q_pure_odd"] = float(Q[0].min() - qmin)
    return out, p


def binned_Q(Ts, at, bt, ns=None):
    """Poisson binned -2 ln L (cp_constraints.qgrid 'nll') summed over the categories; ns = data histograms."""
    q = 0
    for k, T in enumerate(Ts):
        q = q + CC.qgrid(T, at, bt, "nll", None if ns is None else ns[k])
    return q


# ---------------------------------------------------------------------------------------------------- nuisances
def _scan_outward(bts, fit, starts):
    """profile over a b_t grid, scanned from b_t = 0 outwards in both directions; at every point the best of several
    starting values (the neighbour's solution and the given starts) is kept (the rate ring has two branches)."""
    j0 = int(np.argmin(np.abs(bts)))
    vals = np.full(len(bts), np.nan)
    sols = [None] * len(bts)
    for order in (range(j0, len(bts)), range(j0, -1, -1)):
        prev = None
        for j in order:
            cands = [s(bts[j]) for s in starts] + ([prev] if prev is not None else [])
            best = min((fit(c, bts[j]) for c in cands), key=lambda r: r.fun)
            if not np.isfinite(vals[j]) or best.fun < vals[j]:
                vals[j], sols[j] = best.fun, best.x
            prev = sols[j]
    return vals, sols


def profile_with_nuisances(G, cat, wt, cattot, at_start, bts, s_C, s_V=0.2, fixed=False):
    """b_t profile with a_t and per-category theta_C, theta_V profiled (L-BFGS-B, analytic gradient)."""
    from scipy.optimize import minimize
    cats = sorted(cattot)
    ci = np.searchsorted(cats, cat)
    nc = len(cats)
    tot = np.array([cattot[c] for c in cats])          # columns E, I, O, C, V, H
    gE, gI, gO, gC, gV, gH = G.T

    def f(p, b):
        a, tC, tV = p[0], p[1:1 + nc], p[1 + nc:]
        if fixed:
            tC, tV = np.ones(nc), np.ones(nc)
        r = a * a * gE + a * b * gI + b * b * gO + tC[ci] * gC + tV[ci] * gV + gH
        r = np.maximum(r, 1e-300)
        nu = np.sum(a * a * tot[:, 0] + a * b * tot[:, 1] + b * b * tot[:, 2] + tC * tot[:, 3] + tV * tot[:, 4] + tot[:, 5])
        val = 2 * nu - 2 * np.sum(wt * np.log(r)) + np.sum(((tC - 1) / s_C) ** 2) + np.sum(((tV - 1) / s_V) ** 2)
        u = wt / r
        ga = 2 * np.sum(2 * a * tot[:, 0] + b * tot[:, 1]) - 2 * np.sum(u * (2 * a * gE + b * gI))
        gC_ = 2 * tot[:, 3] - 2 * np.bincount(ci, u * gC, nc) + 2 * (tC - 1) / s_C ** 2
        gV_ = 2 * tot[:, 4] - 2 * np.bincount(ci, u * gV, nc) + 2 * (tV - 1) / s_V ** 2
        if fixed:
            gC_, gV_ = np.zeros(nc), np.zeros(nc)
        return val, np.r_[ga, gC_, gV_]
    def fit(p0, b):
        return minimize(f, p0, args=(b,), jac=True, method="L-BFGS-B",
                        bounds=[(0, 2)] + [(0.5, 1.5)] * (2 * nc), options=dict(maxiter=300, ftol=1e-14, gtol=1e-9))
    starts = [lambda b: np.r_[at_start, np.ones(2 * nc)], lambda b: np.r_[np.sqrt(max(1 - 2.18 * b * b, 0.01)), np.ones(2 * nc)]]
    prof, sols = _scan_outward(bts, fit, starts)
    j = int(np.argmin(prof))
    return prof - prof.min(), (prof[j], bts[j], sols[j])


def binned_profile_with_nuisances(Ts, bts, s_C, s_V=0.2, fixed=False):
    """binned Poisson analogue (same nuisances, no template MC-statistics term); fixed: nuisances at 1."""
    from scipy.optimize import minimize
    nc = len(Ts)
    n = [T["E"] + T["V"] + T["H"] + T["C"] for T in Ts]

    def f(p, b):
        a, tC, tV = p[0], p[1:1 + nc], p[1 + nc:]
        if fixed:
            tC, tV = np.ones(nc), np.ones(nc)
        v = np.sum(((tC - 1) / s_C) ** 2) + np.sum(((tV - 1) / s_V) ** 2)
        for k, T in enumerate(Ts):
            nu = np.maximum(a * a * T["E"] + a * b * T["I"] + b * b * T["O"] + tC[k] * T["C"] + tV[k] * T["V"] + T["H"], 1e-300)
            v += 2 * np.sum(nu - n[k] + np.where(n[k] > 0, n[k] * np.log(np.where(n[k] > 0, n[k], 1) / nu), 0))
        return v
    def fit(p0, b):
        return minimize(f, p0, args=(b,), method="L-BFGS-B", bounds=[(0, 2)] + [(0.5, 1.5)] * (2 * nc),
                        options=dict(maxiter=500, ftol=1e-15))
    starts = [lambda b: np.r_[1.0, np.ones(2 * nc)], lambda b: np.r_[np.sqrt(max(1 - 2.18 * b * b, 0.01)), np.ones(2 * nc)]]
    prof, _ = _scan_outward(bts, fit, starts)
    return prof - prof.min()


# ------------------------------------------------------------------------------------------------------------- toys
_T = {}


def _toy(seed):
    """one pseudo-experiment (Poisson number of events per category and component, events drawn from the MC with the
    truth weights), fitted unbinned and binned on identical data."""
    rng = np.random.default_rng(seed)
    T = _T
    idx = []
    for cdf, ids, tot in T["pools"]:
        n = rng.poisson(tot)
        idx.append(ids[np.searchsorted(cdf, rng.random(n) * cdf[-1])])
    idx = np.concatenate(idx)
    G = T["G"][idx]
    at, bt = T["at"], T["bt"]
    coef, shape = coefs(at, bt)
    S = np.zeros(coef.shape[1])
    for i in range(0, len(G), 3000):
        R = G[i:i + 3000] @ coef
        np.maximum(R, 1e-300, out=R)
        np.log(R, out=R)
        S += R.sum(axis=0)
    Qu = (2 * (coef.T @ T["totals"]) - 2 * S).reshape(shape)
    ru, _ = analyse(Qu, at, bt, T["b_true"])
    ns = []
    for k in range(len(T["Ts"])):
        bi = T["bin"][idx]
        cm = T["cat"][idx] == k + 1
        ns.append(np.bincount(bi[cm & (bi >= 0)], minlength=len(T["Ts"][k]["E"]))[:len(T["Ts"][k]["E"])].astype(float))
    Qb = binned_Q(T["Ts"], at, bt, ns)
    rb, _ = analyse(Qb, at, bt, T["b_true"])
    return {"n": int(len(idx)), "u": ru, "b": rb}


def run_toys(G, S, B, Ts, binidx, cat, truth, lumi, ntoys, at, bt, seed0):
    return run_toys_generic(G, truth_weights(S, B, *truth), cat, binidx, totals_of(S, B), Ts, len(S["E"]), lumi / LUMI0,
                            truth[1], ntoys, at, bt, seed0)


def run_toys_generic(G, wt0, cat, binidx, totals, Ts, nS, f, b_true, ntoys, at, bt, seed0):
    """toys drawn from the events (G, weights wt0 at the truth, categories, bins) with the model totals / templates."""
    wt = wt0 * f
    pools = []
    for c in (1, 2, 3):
        for comp in (np.arange(nS), nS + np.arange(len(wt) - nS)):
            ids = comp[cat[comp] == c]
            cdf = np.cumsum(wt[ids])
            pools.append((cdf, ids, cdf[-1]))
    _T.clear()
    _T.update({"G": G, "pools": pools, "at": at, "bt": bt, "totals": totals * f, "b_true": b_true,
               "Ts": [CC.scale(T, f) for T in Ts], "bin": binidx, "cat": cat})
    with mp.get_context("fork").Pool(NPROC) as pool:
        res = pool.map(_toy, [seed0 + i for i in range(ntoys)], chunksize=2)
    return res


def toy_summary(res, which, truth_b):
    bh = np.array([r[which]["bt_hat"] for r in res])
    q = np.array([r[which]["q_true"] for r in res])
    w68 = np.array([0.5 * (r[which]["bt_68"][1] - r[which]["bt_68"][0]) for r in res])
    lo = np.array([r[which]["bt_68"][0] for r in res])
    hi = np.array([r[which]["bt_68"][1] for r in res])
    sig = np.where(bh > truth_b, bh - lo, hi - bh)
    pull = (bh - truth_b) / np.where(sig > 0, sig, np.nan)
    return {"mean": float(bh.mean()), "std": float(bh.std()), "median_halfwidth68": float(np.median(w68)),
            "coverage68": float(np.mean(q < 1.0)), "coverage95": float(np.mean(q < 3.84)),
            "q68": float(np.quantile(q, 0.6827)), "q95": float(np.quantile(q, 0.95)),
            "pull_mean": float(np.nanmean(pull)), "pull_std": float(np.nanstd(pull)), "n": len(res)}


# ------------------------------------------------------------------------------------------------------------ plots
def closure_plots(S, B, G, plots, extra):
    """density-ratio closure: truth (MC) yields of the SM signal, interference and CP-odd components in the observables
    and in variables that are not model inputs, against the model prediction sum_mixture w g_k."""
    import matplotlib.pyplot as plt
    nS = len(S["E"])
    mixw = np.r_[S["E"], B["w"]]
    learned = NOMINAL.startswith("learned_")
    VARS = ([(f"rhoI_{NOMINAL}", r"learned $\hat\rho_I$", None, np.linspace(-3, 3, 31), "model input"),
             (f"rhoO_{NOMINAL}", r"learned $\hat\rho_O$", None, np.linspace(0, 9, 31), "model input")] if learned else []) + [
            (oo_me.col("OO1", "reco_grp"), r"$\mathcal{O}_1$", None, np.linspace(-1.5, 1.5, 31), "not a model input" if learned else "model input"),
            (oo_me.col("OO2", "reco_grp"), r"$\mathcal{O}_2$", None, np.linspace(0, 6, 31), "not a model input" if learned else "model input"),
            ("dphi_jj_grpfb", r"$\Delta\phi_{jj}^{\mathrm{grp}}$", "rad", np.linspace(-np.pi, np.pi, 25), "not a model input"),
            (("s1", r"S/B transformer $D_{\mathrm{sym}}$", None, np.linspace(0, 0.4, 33), "input: category only") if OS.SELECTOR else
             ("s1", r"BDT stage-1 score $s_1$", None, np.linspace(0, 1, 26), "input: category only"))]
    comps = (("signal", "E", 0, r"ggF SM signal ($E$)", "Expected events / bin"),
             ("interference", "I", 1, r"ggF interference ($I$, coefficient of $a_t b_t$)", "Expected events / bin"),
             ("cpodd", "O", 2, r"ggF CP-odd ($O$, coefficient of $b_t^2$)", "Expected events / bin"))
    for tag, key, col, title, ylab in comps:
        fig, axes = plt.subplots(2, len(VARS), figsize=(4 * len(VARS), 5.6), sharex="col", gridspec_kw=dict(height_ratios=(2.6, 1.3), hspace=0.05))
        for c_, (v, xl, unit, e, note) in enumerate(VARS):
            ax, rx = axes[0, c_], axes[1, c_]
            ax.set_title(note, fontsize=9, color="0.3")
            xs = S[v]
            xm = np.r_[S[v], B[v]]
            t, dt = PS.hist(xs, S[key], e)
            mdl, dm = PS.hist(xm, mixw * G[:, col], e)
            PS.points(ax, e, t, dt, label="MC truth (signal events, weight %s)" % key)
            PS.step(ax, e, mdl, color=PS.C[0], label=r"unbinned model $\sum_{\mathrm{all\ events}} w\, g_{%s}(x)$" % key)
            if key == "I":
                ax.axhline(0, color="0.6", lw=0.6)
                with np.errstate(divide="ignore", invalid="ignore"):
                    pull = (mdl - t) / np.where(dt > 0, dt, np.nan)
                PS.step(rx, e, pull, color=PS.C[0])
                rx.axhspan(-1, 1, color="0.85", lw=0)
                rx.axhline(0, color=PS.C_REF, lw=0.8)
                rx.set_ylim(-4, 4)
                if c_ == 0:
                    rx.set_ylabel("(model$-$truth)/$\\sigma_{\\mathrm{MC}}$", fontsize=9)
            else:
                PS.ref_band(rx, e, t, dt, label="MC stat. of the truth")
                PS.ratio(rx, e, mdl, dm, t, dt, color=PS.C[0])
                rx.set_ylim(0.8, 1.2)
                if c_ == 0:
                    rx.set_ylabel("model / truth")
            if v == "s1":
                for b_ in OS.CATS:
                    ax.axvline(b_, color="0.5", ls=":", lw=0.8)
                    rx.axvline(b_, color="0.5", ls=":", lw=0.8)
            ax.set_xlim(e[0], e[-1])
            PS.axis_label(rx, xl, unit)
            if key != "I":
                ax.set_yscale("log") if v == "s1" else None
                PS.headroom(ax, v == "s1", 20, 1.45)
            else:
                lo_, hi_ = ax.get_ylim()
                ax.set_ylim(lo_ * 1.3, hi_ * 1.6)
            if c_ == 0:
                ax.set_ylabel(ylab)
                ax.legend(fontsize=7.6, loc="upper left")
        fig.suptitle(PS.label_text(f"{title}, all 3 {CATTXT} categories, {LUMI0:.0f} fb$^{{-1}}$, {EXTRA.replace(', stat. only', '')}"),
                     fontsize=8, x=0.04, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        PS.save(fig, plots, f"model_closure_{tag}")


def reliability_plot(S, B, G, cat, plots):
    """learned functions against the MC truth in quantiles of the prediction."""
    import matplotlib.pyplot as plt
    nS = len(S["E"])
    E = S["E"]
    with np.errstate(divide="ignore", invalid="ignore"):
        rI = np.where(G[:nS, 0] > 0, G[:nS, 1] / G[:nS, 0], 0)
        rO = np.where(G[:nS, 0] > 0, G[:nS, 2] / G[:nS, 0], 0)
        tI = np.where(E > 0, S["I"] / E, 0)
        tO = np.where(E > 0, S["O"] / E, 0)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))

    def rel(ax, pred, truth_num, wts, lab, title, lims=None):
        q = np.quantile(pred, np.linspace(0, 1, 26))
        b = np.clip(np.searchsorted(q, pred, side="right") - 1, 0, 24)
        x = np.array([np.average(pred[b == k], weights=wts[b == k]) for k in range(25)])
        y = np.array([np.average(truth_num[b == k], weights=wts[b == k]) for k in range(25)])
        dy = np.array([np.sqrt(np.sum((wts[b == k] * (truth_num[b == k] - y[k])) ** 2)) / wts[b == k].sum() for k in range(25)])
        ax.errorbar(x, y, yerr=dy, fmt="o", ms=3.5, color=PS.C_REF, label="MC truth in 25 quantiles of the prediction")
        lo, hi = (min(x.min(), y.min()), max(x.max(), y.max())) if lims is None else lims
        ax.plot([lo, hi], [lo, hi], color=PS.C[0], ls="--", label="perfect calibration")
        ax.set_xlabel(f"predicted {lab}")
        ax.set_ylabel(f"true {lab}")
        ax.set_title(title, fontsize=9.5)
        ax.legend(fontsize=7.6, loc="upper left")
    good = E > 0
    rel(axes[0], rI[good], tI[good], E[good], r"$\rho_I = \langle I/E\rangle_x$", "interference / SM (signal events)")
    rel(axes[1], rO[good], tO[good], E[good], r"$\rho_O = \langle O/E\rangle_x$", "CP-odd / SM (signal events)")
    mixw = np.r_[np.abs(E), B["w"]]
    issig = np.r_[np.ones(nS), np.zeros(len(B["w"]))]
    rel(axes[2], G[:, 0], issig, mixw, r"$f_S = e/(e+b)$", "signal purity (all events)", (0, 1))
    isC = np.r_[np.zeros(nS), (B["cls"] == "C").astype(float)]
    gB = 1 - G[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        hC = np.where(gB > 0, G[:, 3] / gB, 0)
    mb = np.r_[np.zeros(nS, bool), np.ones(len(B["w"]), bool)]
    rel(axes[3], hC[mb], isC[mb], B["w"], r"$h_C = c/b$", "continuum fraction of the background", (0, 1))
    fig.suptitle(PS.label_text(f"unbinned model {label(NOMINAL)}, out-of-fold predictions, {EXTRA.replace(', stat. only', '')}"),
                 fontsize=8, x=0.04, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    PS.save(fig, plots, "model_reliability")


def profiles_plot(curves, names, lumi, plots, name, binned=None, lim=0.9, ylim=10.5):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    for o in names:
        if o not in curves:
            continue
        bt, p = curves[o]
        ax.plot(bt, p, color=COL[o], ls="-", label=f"{label(o)}, unbinned")
        if binned and o in binned:
            ax.plot(*binned[o], color=COL[o], ls=":", lw=1.3, label=f"{label(o)}, binned")
    for lev, lab in ((1.0, "68% CL"), (3.84, "95% CL")):
        ax.axhline(lev, color="0.5", lw=0.8, ls=":")
        ax.text(lim * 0.98, lev + 0.1, lab, ha="right", fontsize=8, color="0.4")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(0, ylim)
    PS.axis_label(ax, r"$b_t$")
    ax.set_ylabel(r"$-2\,\Delta\ln L$ ($a_t$ profiled)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.4, ncol=2, frameon=False)
    fig.subplots_adjust(bottom=0.32 if len(ax.get_legend().get_texts()) > 4 else 0.25)
    PS.process_label(ax, f"3 {CATTXT} categories, {lumi:.0f} fb$^{{-1}}$, Asimov SM, {EXTRA}", fontsize=6.4)
    PS.save(fig, plots, name)


def contour_plot(Qs, lumi, plots, name, lim_b, lim_a):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    for (lab, (Q, at, bt), col, ls) in Qs:
        ax.contour(bt, at, Q, levels=[2.30], colors=[col], linestyles=[ls], linewidths=1.7)
        ax.contour(bt, at, Q, levels=[5.99], colors=[col], linestyles=[ls], linewidths=0.9, alpha=0.65)
        ax.plot([], [], color=col, ls=ls, label=lab)
    tt = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.sin(tt) / np.sqrt(2.18), np.cos(tt), color="0.6", lw=0.8, ls=":")
    ax.plot([], [], color="0.6", lw=0.8, ls=":", label=r"SM rate: $a_t^2 + 2.18\,b_t^2 = 1$")
    ax.plot(0, 1, marker="*", ms=12, color="k", ls="none", label="SM (Asimov data)")
    ax.set_xlim(-lim_b, lim_b)
    ax.set_ylim(*lim_a)
    PS.axis_label(ax, r"$b_t$")
    PS.axis_label(ax, r"$a_t$", axis="y")
    ax.legend(loc="lower center", fontsize=7.4, ncol=2)
    ax.text(0.02, 0.97, "thick: 68% CL, thin: 95% CL (2 d.o.f.)", transform=ax.transAxes, fontsize=7.5, va="top")
    PS.process_label(ax, f"3 {CATTXT} categories, {lumi:.0f} fb$^{{-1}}$, {EXTRA}", fontsize=6.4)
    PS.save(fig, plots, name)


def toys_plot(res, truth, lumi, asimov, plots, name, note="identical pseudo-data for both fits"):
    import matplotlib.pyplot as plt
    from scipy.stats import chi2, norm
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    b0 = truth[1]
    su, sb = toy_summary(res, "u", b0), toy_summary(res, "b", b0)
    bu = np.array([r["u"]["bt_hat"] for r in res])
    bb = np.array([r["b"]["bt_hat"] for r in res])
    w = asimov["u"]
    e = np.linspace(b0 - 4 * w, b0 + 4 * w, 41)
    for arr, s, col, ls, lab in ((bu, su, PS.C[0], "-", "unbinned"), (bb, sb, PS.C[1], "--", f"binned {BINTXT}")):
        n, _ = np.histogram(np.clip(arr, e[0], e[-1] - 1e-9), e)
        PS.step(axes[0], e, n, color=col, ls=ls, label=f"{lab}: mean {s['mean']:+.3f}, std {s['std']:.3f}")
    cen = 0.5 * (e[1:] + e[:-1])
    axes[0].plot(cen, len(bu) * np.diff(e)[0] * norm.pdf(cen, b0, w), color=PS.C_REF, ls=":",
                 label=f"Gaussian, unbinned Asimov half width {w:.3f}")
    axes[0].axvline(b0, color="0.5", lw=0.7)
    PS.axis_label(axes[0], r"best-fit $b_t$ ($a_t$ profiled)")
    axes[0].set_ylabel("Toys / bin")
    PS.headroom(axes[0], False, 1.6)
    axes[0].legend(fontsize=7.4, loc="upper left")
    e2 = np.linspace(0, 10, 41)
    for key, s, col, ls, lab in (("u", su, PS.C[0], "-", "unbinned"), ("b", sb, PS.C[1], "--", "binned")):
        q = np.array([r[key]["q_true"] for r in res])
        n, _ = np.histogram(np.clip(q, 0, 10 - 1e-9), e2)
        PS.step(axes[1], e2, n, color=col, ls=ls,
                label=f"{lab}: coverage 68% {s['coverage68']:.3f}, 95% {s['coverage95']:.3f}")
    x = np.linspace(0.02, 10, 300)
    axes[1].plot(x, chi2.pdf(x, 1) * len(res) * np.diff(e2)[0], color=PS.C_REF, ls=":", label=r"$\chi^2_1$ (Wilks)")
    axes[1].axvline(su["q68"], color=PS.C[0], lw=0.8, ls="-.")
    axes[1].axvline(su["q95"], color=PS.C[0], lw=0.8, ls="-.", label=f"toy 68%/95% quantiles (unbinned): {su['q68']:.2f} / {su['q95']:.2f}")
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.5, len(res) * 2)
    PS.axis_label(axes[1], r"$-2\,\Delta\ln L$ at the true $b_t$")
    axes[1].set_ylabel("Toys / bin")
    axes[1].legend(fontsize=7.2, loc="upper right")
    e3 = np.linspace(-4, 4, 33)
    for key, s, col, ls, lab in (("u", su, PS.C[0], "-", "unbinned"), ("b", sb, PS.C[1], "--", "binned")):
        bh = np.array([r[key]["bt_hat"] for r in res])
        lo = np.array([r[key]["bt_68"][0] for r in res])
        hi = np.array([r[key]["bt_68"][1] for r in res])
        sg = np.where(bh > b0, bh - lo, hi - bh)
        pull = (bh - b0) / np.where(sg > 0, sg, np.nan)
        n, _ = np.histogram(np.clip(pull[np.isfinite(pull)], -4, 4 - 1e-9), e3)
        PS.step(axes[2], e3, n, color=col, ls=ls, label=f"{lab}: mean {s['pull_mean']:+.3f}, width {s['pull_std']:.3f}")
    c3 = 0.5 * (e3[1:] + e3[:-1])
    axes[2].plot(c3, len(res) * np.diff(e3)[0] * norm.pdf(c3), color=PS.C_REF, ls=":", label=r"$\mathcal{N}(0, 1)$")
    PS.axis_label(axes[2], r"pull $(\hat{b}_t - b_t^{\mathrm{true}})/\sigma$ (asymmetric 68% errors)")
    axes[2].set_ylabel("Toys / bin")
    PS.headroom(axes[2], False, 1.6)
    axes[2].legend(fontsize=7.4, loc="upper left")
    fig.suptitle(PS.label_text(f"{label(NOMINAL)}, 3 {CATTXT} categories, {lumi:.0f} fb$^{{-1}}$, truth $(a_t, b_t) = ({truth[0]}, {truth[1]})$, "
                               f"{len(res)} toys, {note}, {EXTRA}"), fontsize=7.6, x=0.04, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    PS.save(fig, plots, name)
    return su, sb


def toys_compare_plot(res, truth, lumi, plots, name, note=""):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    bu = np.array([r["u"]["bt_hat"] for r in res])
    bb = np.array([r["b"]["bt_hat"] for r in res])
    rho = np.corrcoef(bu, bb)[0, 1]
    axes[0].plot(bb, bu, "o", ms=2.2, color=PS.C[0], alpha=0.5, label=f"toys (correlation {rho:.3f})")
    lim = np.quantile(np.abs(np.r_[bu, bb] - truth[1]), 0.995) * 1.1
    lo, hi = truth[1] - lim, truth[1] + lim
    axes[0].plot([lo, hi], [lo, hi], color=PS.C_REF, ls="--", lw=0.9, label="equal")
    axes[0].set_xlim(lo, hi)
    axes[0].set_ylim(lo, hi)
    PS.axis_label(axes[0], f"binned best-fit $b_t$ ({BINTXT} templates)")
    PS.axis_label(axes[0], r"unbinned best-fit $b_t$", axis="y")
    axes[0].legend(fontsize=8, loc="upper left")
    wu = np.array([0.5 * (r["u"]["bt_68"][1] - r["u"]["bt_68"][0]) for r in res])
    wb = np.array([0.5 * (r["b"]["bt_68"][1] - r["b"]["bt_68"][0]) for r in res])
    e = np.linspace(min(wu.min(), wb.min()) * 0.9, max(wu.max(), wb.max()) * 1.05, 41)
    for arr, col, ls, lab in ((wu, PS.C[0], "-", "unbinned"), (wb, PS.C[1], "--", "binned")):
        n, _ = np.histogram(arr, e)
        PS.step(axes[1], e, n, color=col, ls=ls, label=f"{lab}: median {np.median(arr):.3f}")
    PS.axis_label(axes[1], r"per-toy 68% CL half width on $b_t$")
    axes[1].set_ylabel("Toys / bin")
    PS.headroom(axes[1], False, 1.5)
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].text(0.03, 0.95, f"unbinned narrower in {np.mean(wu < wb) * 100:.0f}% of the toys", transform=axes[1].transAxes,
                 fontsize=8, va="top")
    fig.suptitle(PS.label_text(f"{label(NOMINAL)}, 3 {CATTXT} categories, {lumi:.0f} fb$^{{-1}}$, truth $({truth[0]}, {truth[1]})$, {len(res)} toys, {note + ', ' if note else ''}{EXTRA}"),
                 fontsize=7.6, x=0.04, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    PS.save(fig, plots, name)
    return float(rho)


def stability_plot(rows, binned_w, toy_std, plots):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    y = np.arange(len(rows))[::-1]
    for yy, (lab, w68, w95) in zip(y, rows):
        ax.plot(w68, yy, "o", color=PS.C[0], ms=6)
        ax.plot(w95 / 1.96, yy, "s", color=PS.C[1], ms=5, mfc="none")
    ax.plot([], [], "o", color=PS.C[0], label="68% CL half width (Asimov)")
    ax.plot([], [], "s", color=PS.C[1], mfc="none", label="95% CL half width / 1.96 (Asimov)")
    ax.axvline(binned_w, color=PS.C_REF, ls="--", lw=1, label=f"binned {BINTXT} (68%): {binned_w:.3f}")
    if toy_std:
        ax.axvline(toy_std, color=PS.C[2], ls="-.", lw=1, label=f"std of the unbinned toy fits: {toy_std:.3f}")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    PS.axis_label(ax, r"half width on $b_t$ ($a_t$ profiled)")
    lo = min(min(r[1] for r in rows), binned_w) * 0.85
    hi = max(max(r[2] / 1.96 for r in rows), max(r[1] for r in rows), binned_w) * 1.25
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.8, len(rows) + 1.6)
    ax.legend(fontsize=7.6, loc="upper right")
    PS.process_label(ax, f"{label(NOMINAL)} unbinned, 3 {CATTXT} categories, {LUMI0:.0f} fb$^{{-1}}$, {EXTRA}", fontsize=6.4)
    PS.save(fig, plots, "stability")


def summary_bars(table, plots):
    import matplotlib.pyplot as plt
    names = [o for o in OBSU if o in table]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    x = np.arange(len(names))
    hb = [table[o].get("binned_68", np.nan) for o in names]
    hu = [table[o]["unbinned_68"] for o in names]
    ax.bar(x - 0.2, hb, width=0.38, color=PS.C[1], label="binned (cp_constraints nominal binning)")
    ax.bar(x + 0.2, hu, width=0.38, color=PS.C[0], label="unbinned likelihood")
    for xx, v in zip(x, hu):
        ax.text(xx + 0.2, v + 0.005, f"{v:.3f}", ha="center", fontsize=6.8)
    for xx, v in zip(x, hb):
        if np.isfinite(v):
            ax.text(xx - 0.2, v + 0.005, f"{v:.3f}", ha="center", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([label(o) for o in names], rotation=28, ha="right", fontsize=7.8)
    ax.set_ylabel(r"68% CL half width on $b_t$ ($a_t$ profiled)")
    PS.headroom(ax, False, 1.35)
    ax.legend(fontsize=8.2, loc="upper left")
    PS.process_label(ax, f"3 {CATTXT} categories, {LUMI0:.0f} fb$^{{-1}}$, Asimov SM, {EXTRA}", fontsize=6.4)
    fig.tight_layout()
    PS.save(fig, plots, "binned_vs_unbinned")


def nuisance_plot(curves, lumi, plots):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    sty = {"unbinned, stat. only": (PS.C[0], "-"), "unbinned, continuum + VBF norm. profiled": (PS.C[0], "--"),
           "binned, stat. only": (PS.C[1], "-"), "binned, continuum + VBF norm. profiled": (PS.C[1], "--"),
           "binned, + template MC stat. (Gaussian)": (PS.C[2], "-.")}
    for k, (bt, p) in curves.items():
        col, ls = sty[k]
        ax.plot(bt, p, color=col, ls=ls, label=k)
    lim = 0.9 if lumi == 300 else 0.35
    for lev, lab in ((1.0, "68% CL"), (3.84, "95% CL")):
        ax.axhline(lev, color="0.5", lw=0.8, ls=":")
        ax.text(lim * 0.98, lev + 0.1, lab, ha="right", fontsize=8, color="0.4")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(0, 10.5)
    PS.axis_label(ax, r"$b_t$")
    ax.set_ylabel(r"$-2\,\Delta\ln L$ ($a_t$ and nuisances profiled)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.4, ncol=2, frameon=False)
    fig.subplots_adjust(bottom=0.27)
    PS.process_label(ax, f"{label(NOMINAL)}, 3 {CATTXT} categories, {lumi:.0f} fb$^{{-1}}$, Asimov SM, reco, 120$<m_{{\\gamma\\gamma}}<$130 GeV",
                     fontsize=6.4)
    PS.save(fig, plots, f"nuisances_{lumi:.0f}fb")


def injection_plot(Qs, plots):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for k, ((a0, b0), (Q, at, bt, best)) in enumerate(Qs.items()):
        ax.contour(bt, at, Q, levels=[2.30, 5.99], colors=[PS.C[k]], linewidths=[1.6, 0.9])
        ax.plot(b0, a0, marker="*", ms=13, color=PS.C[k], mec="k", ls="none",
                label=f"injected ({a0}, {b0}); best fit ({best[0]:.3f}, {best[1]:+.3f})")
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1.5)
    PS.axis_label(ax, r"$b_t$")
    PS.axis_label(ax, r"$a_t$", axis="y")
    ax.legend(fontsize=7.5, loc="lower center")
    ax.text(0.02, 0.97, "unbinned Asimov fits; 68% / 95% CL (2 d.o.f.)", transform=ax.transAxes, fontsize=7.5, va="top")
    PS.process_label(ax, f"{label(NOMINAL)}, 3 {CATTXT} categories, {LUMI0:.0f} fb$^{{-1}}$, {EXTRA}", fontsize=6.4)
    PS.save(fig, plots, "closure_injection")


# -------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--toys", type=int, default=1000)
    ap.add_argument("--toys3000", type=int, default=300)
    ap.add_argument("--toys-mixed", type=int, default=500)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="observables/variations to (re)build (default: all)")
    ap.add_argument("--skip-toys", action="store_true")
    ap.add_argument("--skip-nuisances", action="store_true")
    ap.add_argument("--replot", action="store_true", help="remake the plots from the cached scans (no fits)")
    ap.add_argument("--crosshalf", type=int, default=0, help="only run the independent-half toy validation with N toys per direction")
    ap.add_argument("--crosshalf-norm", default="model", choices=["model", "pool"])
    ap.add_argument("--smoke", type=int, default=0, help="random subsample per class (pipeline test; separate output dir)")
    ap.add_argument("--learned", action="store_true", help="learned multi-jet OOs vs OO1 x OO2")
    ap.add_argument("--tag", default="", help="suffix of the output dir, the input/model cache and the binned "
                    "cp_constraints dir (with --learned: cp_constraints_learned_16x8_<tag>); set "
                    "CPHJJ_SELECTOR / CPHJJ_LEARNED as for that cp_constraints run")
    ap.add_argument("--nominal", default=None, help="observable used for injection, nuisances, validation and toys")
    ap.add_argument("--variations", action="store_true", help="with --learned: also build the stability variations "
                    "(fold seeds, event halves, tree depth, no calibration, null test) of the nominal")
    ap.add_argument("--toy-setups", nargs="+", default=None, choices=["sm_300fb", "mixed_300fb", "sm_3000fb"],
                    help="run only these toy setups; the other stored toy results are kept (summary merged)")
    ap.add_argument("--obs", nargs="+", default=None, help="restrict the observables (models, scans, plots)")
    args = ap.parse_args()
    PS.style()
    global NOMINAL, OBSU, MAINU, EXTU, TOYOBS
    global VARIATIONS
    _var_saved = dict(VARIATIONS)
    if args.learned:
        use_learned()
        if args.variations:
            VARIATIONS = _var_saved
            VLABEL["nocal"] = "nominal without the score calibration"
    if args.nominal:
        NOMINAL = args.nominal
        TOYOBS = [NOMINAL]
    if args.obs:
        assert NOMINAL in args.obs, "--obs must contain the nominal"
        OBSU = {k: v for k, v in OBSU.items() if k in args.obs}
        MAINU = [o for o in MAINU if o in OBSU]
        EXTU = [o for o in EXTU if o in OBSU]
        TOYOBS = [o for o in TOYOBS if o in OBSU]
    rundir = Path(args.run).resolve()
    out = PROJECT / "validation" / "bdt_cp" / rundir.name / (("cp_unbinned" + ("_learned" if args.learned else ""))
                                                            + (f"_{args.tag}" if args.tag else "") + ("_smoke" if args.smoke else ""))
    plots, txt = out / "plots", out / "txt"
    for d in (plots, txt):
        d.mkdir(parents=True, exist_ok=True)
    big = PROJECT / "data" / "oo_cache" / "bdt_v2" / "events" / rundir.name / "unbinned"
    if args.learned:
        big = big / "learned"
    if args.tag:
        big = big / args.tag
    big.mkdir(parents=True, exist_ok=True)
    S, B = load_inputs(rundir, big / "inputs.npz", learned=args.learned)
    if args.smoke:
        rng = np.random.default_rng(5)
        for d, wk in ((S, ("E", "I", "O")), (B, ("w",))):
            n = len(d[wk[0]])
            keep = np.sort(rng.choice(n, min(n, args.smoke), replace=False))
            f = n / len(keep)
            for k in list(d):
                d[k] = d[k][keep] * (f if k in wk else 1) if k in wk else d[k][keep]
        big = big / "smoke"
        big.mkdir(exist_ok=True)
    nS = len(S["E"])
    print(f"signal events {nS}, background events {len(B['w'])}, S {S['E'].sum():.1f}, B {B['w'].sum():.1f}", flush=True)
    ctd = PROJECT / "validation" / "bdt_cp" / rundir.name / (("cp_constraints_learned_16x8" if args.learned else "cp_constraints")
                                                            + (f"_{args.tag}" if args.tag else ""))
    Tbin = {o: [dict(np.load(ctd / "templates" / f"{OBSU[o][2]}_cat{k}.npz")) for k in (1, 2, 3)] for o in OBSU if OBSU[o][2]}
    # consistency: the inputs reproduce the binned templates' yields
    for k in (1, 2, 3):
        T = Tbin[NOMINAL][k - 1]
        ms, mb = S["cat"] == k, B["cat"] == k
        for key, val in (("E", S["E"][ms].sum()), ("O", S["O"][ms].sum()), ("C", B["w"][mb & (B["cls"] == "C")].sum()),
                         ("V", B["w"][mb & (B["cls"] == "V")].sum()), ("H", B["w"][mb & (B["cls"] == "H")].sum())):
            assert args.smoke or abs(T[key].sum() - val) < 1e-6 * max(1, abs(val)), (k, key, T[key].sum(), val)
    print("inputs reproduce the binned template yields", flush=True)
    global BINTXT
    BINTXT = f"{len(Tbin[NOMINAL][0]['axis0']) - 1}$\\times${len(Tbin[NOMINAL][0]['axis1']) - 1}"
    if args.crosshalf:
        crosshalf(S, B, plots, txt, args.crosshalf, args.crosshalf_norm)
        return

    # ---- models
    configs = {o: dict(feats=OBSU[o][0], depth=5, seed=1, cats=("cat" in OBSU[o][0])) for o in OBSU}
    for v, mod in VARIATIONS.items():
        configs[v] = dict(feats=OBSU[NOMINAL][0], depth=5, seed=1, cats=True) | mod
    models, diags = {}, {}
    for name, cfg in configs.items():
        f = big / f"model_{name}.npz"
        if f.exists() and not args.retrain and not (args.only and name in args.only):
            d = np.load(f, allow_pickle=True)
            models[name] = (d["G"], d["cat"], d["keep_s"], d["keep_b"])
            diags[name] = json.loads(str(d["diag"]))
            continue
        if args.only and name not in args.only:
            continue
        if cfg.get("half") is not None:
            hs, hb = (S["event_index"] % 2) == cfg["half"], (B["event_index"] % 2) == cfg["half"]
        else:
            hs, hb = np.ones(nS, bool), np.ones(len(B["w"]), bool)
        fh = 2.0 if cfg.get("half") is not None else 1.0
        Sx = {k: v[hs] * fh if k in ("E", "I", "O") else v[hs] for k, v in S.items()}
        Bx = {k: v[hb] * fh if k == "w" else v[hb] for k, v in B.items()}
        print(f"training {name}: {cfg}", flush=True)
        G, cat, diag = build_model(Sx, Bx, cfg)
        np.savez(f, G=G, cat=cat, keep_s=hs, keep_b=hb, diag=json.dumps(diag))
        models[name] = (G, cat, hs, hb)
        diags[name] = diag
        print(f"  {name}: {diag['seconds']:.0f} s; before calibration K {diag['K_raw']:.2f} J {diag['J_raw']:.2f}; after K {diag['K']:.2f} "
              f"J {diag['J']:.2f}; c_I " + ", ".join(f"{v['c_I']:.3f}" for v in diag["cat"].values()) + "; c_O "
              + ", ".join(f"{v['c_O']:.3f}" for v in diag["cat"].values()) + "; S scale "
              + ", ".join(f"{v['S_scale']:.3f}" for v in diag["cat"].values()) + f"; clip {diag['clip_fraction_rhoI']:.4f}", flush=True)
    (txt / "model_diagnostics.json").write_text(json.dumps(diags, indent=1))

    def sub(name):
        G, cat, hs, hb = models[name]
        Sx = {k: v[hs] for k, v in S.items()}
        Bx = {k: v[hb] for k, v in B.items()}
        f = 2.0 if configs[name].get("half") is not None else 1.0
        for k in ("E", "I", "O"):
            Sx[k] = Sx[k] * f
        Bx["w"] = Bx["w"] * f
        if configs[name].get("null"):
            Sx["I"] = S["I"] * np.random.default_rng(99).choice([-1.0, 1.0], nS)
        return G, cat, Sx, Bx

    # ---- Asimov scans (SM), 300 and 3000 fb-1; Asimov q scales exactly with the luminosity
    grids = {300: (np.round(np.linspace(0.0, 1.5, 76), 4), np.round(np.linspace(-1.0, 1.0, 401), 4)),
             3000: (np.round(np.linspace(0.6, 1.4, 81), 4), np.round(np.linspace(-0.4, 0.4, 321), 4))}
    table, curves, Qstore = {}, {300: {}, 3000: {}}, {300: {}, 3000: {}}
    summ_prev = json.loads((ctd / "txt" / "summary.json").read_text())["constraints"]
    pool = None
    cache_scans = big / "asimov_scans.pkl"
    if args.replot:
        import pickle
        with open(cache_scans, "rb") as fh_:
            table, curves, Qstore, inj, nuis, nuis_curves = pickle.load(fh_)
    if not args.replot:
        for name in configs:
            if name not in models:
                continue
            G, cat, Sx, Bx = sub(name)
            wt = truth_weights(Sx, Bx, 1.0, 0.0, I=Sx["I"])
            tot = totals_of(Sx, Bx, I=Sx["I"])
            table[name] = {}
            for lumi, (at, bt) in grids.items():
                if lumi == 3000 and name not in OBSU and name not in ("null", "null_nocal"):
                    continue
                f = lumi / LUMI0
                Q = asimov_Q(G, wt, tot, at, bt, pool) * f
                r, p = analyse(Q, at, bt)
                table[name][str(lumi)] = r
                curves[lumi][name] = (bt, p)
                Qstore[lumi][name] = (Q - Q.min(), at, bt)
            r = table[name]["300"]
            table[name]["unbinned_68"] = 0.5 * (r["bt_68"][1] - r["bt_68"][0])
            if name in OBSU and OBSU[name][2]:
                bp = summ_prev[OBSU[name][2]]["3cat"]["300"]["nll"]["bt_68"]
                table[name]["binned_68"] = 0.5 * (bp[1] - bp[0])
                table[name]["binned_95_300"] = summ_prev[OBSU[name][2]]["3cat"]["300"]["nll"]["bt_95"]
                table[name]["binned_68_3000"] = summ_prev[OBSU[name][2]]["3cat"]["3000"]["nll"]["bt_68"]
            print(f"{name:16s} 300: bt 68% [{r['bt_68'][0]:+.3f},{r['bt_68'][1]:+.3f}] 95% [{r['bt_95'][0]:+.3f},{r['bt_95'][1]:+.3f}] "
                  f"q(pure odd) {r.get('q_pure_odd', float('nan')):.2f}  3000: 68% {table[name].get('3000', {}).get('bt_68')}  "
                  f"binned 68% half width {table[name].get('binned_68', float('nan')):.3f}", flush=True)

        # ---- injection closure (unbinned Asimov at non-SM points, nominal)
        G, cat, Sx, Bx = sub(NOMINAL)
        tot = totals_of(Sx, Bx)
        at, bt = grids[300]
        inj = {}
        for a0, b0 in ((1.0, 0.3), (0.9, -0.3), (0.8, 0.45)):
            Q = asimov_Q(G, truth_weights(Sx, Bx, a0, b0), tot, at, bt, pool)
            Q = Q - Q.min()
            i, j = np.unravel_index(np.argmin(Q), Q.shape)
            bh, _ = parab(bt, Q[i], j)
            ah, _ = parab(at, Q[:, j], i)
            inj[(a0, b0)] = (Q, at, bt, (float(ah), float(bh)))
            print(f"injection ({a0}, {b0}) -> best fit ({ah:.3f}, {bh:+.3f})", flush=True)
    injection_plot(inj, plots)

    # ---- nuisances (nominal): continuum and VBF normalisations per category, as the binned 'gauss' fit
    if not args.replot:
        nuis, nuis_curves = {}, {}
    Tn = Tbin[NOMINAL]
    G, cat, Sx, Bx = sub(NOMINAL)
    wt = truth_weights(Sx, Bx, 1.0, 0.0)
    for lumi in ((300, 3000) if not (args.skip_nuisances or args.replot) else ()):
        f = lumi / LUMI0
        s_C = np.array([np.sqrt(1 / max(T["n_sb"] * f, 1) + 0.01 ** 2) for T in Tn])
        cattot = {}
        for c in (1, 2, 3):
            ms, mb = Sx["cat"] == c, Bx["cat"] == c
            cattot[c] = f * np.array([Sx["E"][ms].sum(), Sx["I"][ms].sum(), Sx["O"][ms].sum(), Bx["w"][mb & (Bx["cls"] == "C")].sum(),
                                      Bx["w"][mb & (Bx["cls"] == "V")].sum(), Bx["w"][mb & (Bx["cls"] == "H")].sum()])
        bts = np.round(np.linspace(-0.9, 0.9, 61), 4) if lumi == 300 else np.round(np.linspace(-0.35, 0.35, 41), 4)
        p_nuis, best = profile_with_nuisances(G, cat, wt * f, cattot, 1.0, bts, s_C)
        Tl = [CC.scale(T, f) for T in Tn]
        pb_stat = binned_profile_with_nuisances(Tl, bts, s_C, fixed=True)
        pb_nuis = binned_profile_with_nuisances(Tl, bts, s_C)
        atg, btg = CC.grids(lumi)
        qg = CC.combined_q(Tl, atg, btg, "gauss")
        _, pg, _ = CC.intervals(qg, atg, btg)
        cur = {"unbinned, stat. only": curves[lumi][NOMINAL], "unbinned, continuum + VBF norm. profiled": (bts, p_nuis),
               "binned, stat. only": (bts, pb_stat), "binned, continuum + VBF norm. profiled": (bts, pb_nuis),
               "binned, + template MC stat. (Gaussian)": (btg, pg)}
        nuis_curves[lumi] = cur
        nuis[str(lumi)] = {k: {"bt_68": list(CC.VB_interval(x, y, 1.0)), "bt_95": list(CC.VB_interval(x, y, 3.84))} for k, (x, y) in cur.items()}
        print(f"nuisances {lumi}: " + "; ".join(f"{k}: {v['bt_68'][0]:+.3f},{v['bt_68'][1]:+.3f}" for k, v in nuis[str(lumi)].items()), flush=True)
    for lumi, cur in nuis_curves.items():
        nuisance_plot(cur, lumi, plots)
    if not args.replot:
        import pickle
        with open(cache_scans, "wb") as fh_:
            pickle.dump((table, curves, Qstore, inj, nuis, nuis_curves), fh_)

    # ---- model validation plots (nominal)
    G, cat, Sx, Bx = sub(NOMINAL)
    closure_plots(Sx, Bx, G, plots, EXTRA)
    reliability_plot(Sx, Bx, G, cat, plots)

    # ---- profiles / contours / bars
    for lumi in (300, 3000):
        lim = 0.9 if lumi == 300 else 0.3
        bin_curves = {}
        for o in MAINU + EXTU:
            if o in Tbin:
                Tl = [CC.scale(T, lumi / LUMI0) for T in Tbin[o]]
                at, bt = CC.grids(lumi)
                _, pb, _ = CC.intervals(CC.combined_q(Tl, at, bt), at, bt)
                bin_curves[o] = (bt, pb)
        profiles_plot(curves[lumi], MAINU, lumi, plots, f"profile_bt_{lumi}fb", bin_curves, lim)
        profiles_plot(curves[lumi], EXTU, lumi, plots, f"profile_bt_{lumi}fb_variants", {NOMINAL: bin_curves[NOMINAL]}, lim)
        if "null" in curves[lumi]:
            ref_o = "OO2" if "OO2" in curves[lumi] else NOMINAL       # learned mode: no OO2-only model; compare with the nominal
            profiles_plot(curves[lumi], [NOMINAL, "null", "null_nocal", ref_o], lumi, plots, f"null_test_{lumi}fb",
                          {ref_o: bin_curves[ref_o]} if ref_o in bin_curves else None, lim)
        at, bt = CC.grids(lumi)
        Tl = [CC.scale(T, lumi / LUMI0) for T in Tbin[NOMINAL]]
        Qb = CC.combined_q(Tl, at, bt)
        nb0, nb1 = len(Tbin[NOMINAL][0]["axis0"]) - 1, len(Tbin[NOMINAL][0]["axis1"]) - 1
        Qs = [(f"{label(NOMINAL)}, unbinned", Qstore[lumi][NOMINAL], COL[NOMINAL], "-"),
              (f"{label(NOMINAL)}, binned {nb0}$\\times${nb1}", (Qb, at, bt), PS.C_REF, "--")]
        Qs += [(f"{label(o)}, unbinned", Qstore[lumi][o], COL[o], ls) for o, ls in
               zip([o for o in (["OO1xOO2", "learned_part", "learned_lgatr"] if args.learned else ["OO1", "dphi_grp"])
                    if o in Qstore[lumi] and o != NOMINAL][:2], ["-.", ":"])]
        contour_plot(Qs, lumi, plots, f"contours_{lumi}fb", 1.0 if lumi == 300 else 0.3, (0.0, 1.5) if lumi == 300 else (0.8, 1.1))
    summary_bars({o: table[o] for o in OBSU if o in table}, plots)

    # ---- toys
    toys = {}
    if args.toy_setups and not (args.skip_toys or args.replot):   # keep the stored results of the setups not rerun
        prev = txt / "summary.json"
        if prev.exists():
            toys = {k: v for k, v in json.loads(prev.read_text()).get("toys", {}).items()
                    if not any(k == t or k.startswith(t + "_") for t in args.toy_setups)}
    if args.skip_toys or args.replot:          # keep the stored toy results (plots are remade from the saved arrays)
        prev = txt / "summary.json"
        if prev.exists():
            toys = json.loads(prev.read_text()).get("toys", {})
        for tag in toys:
            d = np.load(txt / f"toys_{tag}.npz")
            res = [{w: {k: (d[f"{w}_{k}"][i].tolist() if d[f"{w}_{k}"].ndim > 1 else float(d[f"{w}_{k}"][i]))
                        for k in ("bt_hat", "at_hat", "q_true", "bt_68", "bt_95")} for w in ("u", "b")} for i in range(len(d["n_events"]))]
            lumi, truth, o = toys[tag]["lumi"], tuple(toys[tag]["truth"]), toys[tag].get("obs", NOMINAL)
            asim = {"u": 0.5 * (table[o][str(lumi)]["bt_68"][1] - table[o][str(lumi)]["bt_68"][0])}
            toys_plot(res, truth, lumi, asim, plots, f"toys_{tag}")
            toys_compare_plot(res, truth, lumi, plots, f"toys_{tag}_binned_vs_unbinned")
    for tobs in (TOYOBS if not (args.skip_toys or args.replot) else []):
        G, cat, Sx, Bx = sub(tobs)
        Tn = Tbin[tobs]
        ed = [Tn[0]["axis0"], Tn[0]["axis1"]]
        rc = rawcols(tobs)
        bi_s, nb = CC.indices([Sx[rc[0]], Sx[rc[1]]], ed)
        bi_b, _ = CC.indices([Bx[rc[0]], Bx[rc[1]]], ed)
        binidx = np.r_[bi_s, bi_b]
        for k in (1, 2, 3):   # the per-event bins reproduce the templates
            m = Sx["cat"] == k
            assert args.smoke or np.allclose(np.bincount(bi_s[m & (bi_s >= 0)], weights=Sx["E"][m & (bi_s >= 0)], minlength=nb), Tn[k - 1]["E"])
        cat_all = np.r_[Sx["cat"], Bx["cat"]]
        setups = [("sm_300fb", (1.0, 0.0), 300, args.toys, (np.round(np.linspace(0.0, 1.5, 31), 4), np.round(np.linspace(-1.0, 1.0, 161), 4))),
                  ("mixed_300fb", (1.0, 0.3), 300, args.toys_mixed, (np.round(np.linspace(0.0, 1.5, 31), 4), np.round(np.linspace(-1.0, 1.0, 161), 4))),
                  ("sm_3000fb", (1.0, 0.0), 3000, args.toys3000, (np.round(np.linspace(0.7, 1.3, 25), 4), np.round(np.linspace(-0.3, 0.3, 81), 4)))]
        for tag0, truth, lumi, n, (at, bt) in setups:
            if args.toy_setups and tag0 not in args.toy_setups:
                continue
            tag = tag0 if tobs == NOMINAL else f"{tag0}_{tobs}"
            t0 = time.time()
            res = run_toys(G, Sx, Bx, Tn, binidx, cat_all, truth, lumi, n, at, bt, seed0=TOY_SEEDS[tag0])
            asim = {"u": 0.5 * (table[tobs][str(lumi)]["bt_68"][1] - table[tobs][str(lumi)]["bt_68"][0])}
            su, sb = toys_plot(res, truth, lumi, asim, plots, f"toys_{tag}")
            rho = toys_compare_plot(res, truth, lumi, plots, f"toys_{tag}_binned_vs_unbinned")
            toys[tag] = {"obs": tobs, "truth": truth, "lumi": lumi, "unbinned": su, "binned": sb, "correlation_bt_hat": rho,
                         "frac_unbinned_narrower": float(np.mean([(r["u"]["bt_68"][1] - r["u"]["bt_68"][0]) < (r["b"]["bt_68"][1] - r["b"]["bt_68"][0]) for r in res])),
                         "seconds": time.time() - t0}
            np.savez(txt / f"toys_{tag}.npz", **{f"{w}_{k}": np.array([r[w][k] for r in res]) for w in ("u", "b")
                                                for k in ("bt_hat", "at_hat", "q_true", "bt_68", "bt_95")},
                     n_events=np.array([r["n"] for r in res]))
            print(f"toys {tag}: unbinned {su}; binned {sb}; corr {rho:.3f}; {time.time() - t0:.0f} s", flush=True)
    if not (args.skip_toys or args.replot):
        # toy-calibrated thresholds -> calibrated Asimov intervals (SM)
        for tag, lumi in (("sm_300fb", 300), ("sm_3000fb", 3000)):
            bt, p = curves[lumi][NOMINAL]
            t = toys[tag]["unbinned"]
            toys[tag]["calibrated_bt_68"] = list(CC.VB_interval(bt, p, t["q68"]))
            toys[tag]["calibrated_bt_95"] = list(CC.VB_interval(bt, p, t["q95"]))
    # ---- stability
    rows = []
    for name, lab in ((NOMINAL, "nominal (fold seed 1, depth 5)"), ("seed2", "fold seed 2"), ("seed3", "fold seed 3"),
                      ("halfA", "event half A only (weights x2)"), ("halfB", "event half B only (weights x2)"),
                      ("depth3", "tree depth 3"), ("depth7", "tree depth 7"), ("nocal", "without the score calibration")):
        if name in table:
            r = table[name]["300"]
            rows.append((lab, 0.5 * (r["bt_68"][1] - r["bt_68"][0]), 0.5 * (r["bt_95"][1] - r["bt_95"][0])))
    stability_plot(rows, table[NOMINAL]["binned_68"], toys.get("sm_300fb", {}).get("unbinned", {}).get("std"), plots)

    summary = {"run": str(rundir), "observables": {k: v[0] for k, v in OBSU.items()}, "asimov": table, "nuisances": nuis,
               "injection": {f"{a},{b}": v[3] for (a, b), v in inj.items()}, "toys": toys,
               "diagnostics": {k: {kk: vv for kk, vv in v.items() if kk != "best_iterations"} for k, v in diags.items()}}
    (txt / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    lines = [f"{'observable':16s}{'bt 68% 300':>20s}{'bt 95% 300':>20s}{'bt 68% 3000':>20s}{'binned 68% hw':>15s}{'q pure odd 300':>16s}"
             f"{'sigma naive':>12s}{'sandwich':>10s}"]
    f2 = lambda iv: f"[{iv[0]:+.3f},{iv[1]:+.3f}]"  # noqa: E731
    for name, r in table.items():
        d = diags[name]
        lines.append(f"{name:16s}{f2(r['300']['bt_68']):>20s}{f2(r['300']['bt_95']):>20s}{(f2(r['3000']['bt_68']) if '3000' in r else '-'):>20s}"
                     f"{r.get('binned_68', float('nan')):15.3f}{r['300'].get('q_pure_odd', float('nan')):16.2f}"
                     f"{(d['sigma_naive'] or float('nan')):12.3f}{(d['sigma_sandwich'] or float('nan')):10.3f}")
    for k, v in nuis.items():
        for kk, vv in v.items():
            lines.append(f"nuisances {k} fb-1, {kk}: 68% {f2(vv['bt_68'])}, 95% {f2(vv['bt_95'])}")
    for (a, b), v in inj.items():
        lines.append(f"injection ({a}, {b}) -> best fit ({v[3][0]:.3f}, {v[3][1]:+.3f})")
    for k, v in toys.items():
        lines.append(f"toys {k}: unbinned {json.dumps(v['unbinned'])}")
        lines.append(f"toys {k}: binned   {json.dumps(v['binned'])}")
        lines.append(f"toys {k}: correlation of b_t hat {v['correlation_bt_hat']:.3f}, unbinned narrower in {v['frac_unbinned_narrower']:.3f}"
                     + (f"; toy-calibrated Asimov 68% {f2(v['calibrated_bt_68'])}, 95% {f2(v['calibrated_bt_95'])}" if "calibrated_bt_68" in v else ""))
    (txt / "unbinned_fit.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
