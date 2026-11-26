#!/usr/bin/env python
"""(a_t, b_t) fit with systematic uncertainties: method A's binned Poisson likelihood (cp_constraints.py) plus nuisances.

Per category c and bin i:  nu = sum_p T_p(theta) N_p(theta) [mu_C,c for p = C],  p in {E, I, O, V, H, C}
  T_p  shape variations, piecewise linear in theta (theta = +-1 <-> up / down templates), in every category
  N_p  normalisation nuisances (1 + delta)^theta
  mu_C continuum normalisation per category, constrained by its sideband count (sigma = sqrt(1/n_sb + 0.01^2))
Gaussian constraints on every theta, SM Asimov data, a_t and all nuisances profiled.

Nuisances: JES/JER (runs <run>_jes_up/_jes_down/_jer), photon efficiency, energy scale and resolution, luminosity;
ggF cross section, jet-bin migration, NLO kinematic reweighting and azimuthal modulation (dilution); VBF/VH/ttH
normalisation; continuum normalisation, Sherpa shape, fake fraction, EW yy jj; optionally the continuum z-asymmetry
(--zsym) and the ggF close-jet-pair rate (--closepair). --alpha scans the mixing angle tan(alpha_t) = b_t/a_t instead,
with kappa profiled.

    python scripts/cp_systematics.py --run runs/<run> [--window 122 128 --tag win122_128]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cp_information as C  # noqa: E402
import oo_study as OS  # noqa: E402
import validate_cp_bdt as VB  # noqa: E402
import oo_me  # noqa: E402

PS = C.PS
PROJECT = VB.PROJECT
WF = Path(__file__).resolve().parents[1] / "inputs" / "weight_factors"
PROCS = ("E", "I", "O", "V", "H", "C")
OBS = {"OO1xOO2": ((oo_me.col("OO1"), oo_me.col("OO2")), r"$\mathcal{O}_1\times\mathcal{O}_2$"),
       "dphi": (("dphi_jj_signed",), r"$\Delta\phi_{jj}$ (signed)"),
       "dphi_grp": (("dphi_jj_grpfb",), r"$\Delta\phi_{jj}^{\mathrm{grp}}$"),
       "OO1": ((oo_me.col("OO1"),), r"$\mathcal{O}_1$")}
LUMIS = (300.0, 3000.0)
LUMI0 = 300.0
FAKE_UNC = 0.25           # gamma-jet fake-fraction uncertainty; main() takes "unc" from <run>/fake_scale.json if present
SHAPE_CLIP = 5.0           # |up - nominal| per bin limited to SHAPE_CLIP x nominal (guards empty-bin noise)

# normalisation nuisances: name -> {process: relative size (up, down)}
NORMS = {
    "lumi": {p: (0.02, -0.02) for p in ("E", "I", "O", "V", "H")},
    "photon_eff": {p: (0.03, -0.03) for p in ("E", "I", "O", "V", "H")},
    "ggf_xs_scale": {p: (0.046, -0.067) for p in ("E", "I", "O")},
    "ggf_xs_pdf": {p: (0.032, -0.032) for p in ("E", "I", "O")},
    "vbf_norm": {"V": (0.20, -0.20)},
    "vh_tth_norm": {"H": (0.07, -0.07)},
}
GROUPS = {
    "jet energy scale and resolution": ["jes", "jer"],
    "photons and luminosity": ["photon_eff", "photon_scale", "photon_res", "lumi"],
    "ggF cross section": ["ggf_xs_scale", "ggf_xs_pdf"],
    "ggF jet-bin migration": ["ggf_jetbin"],
    "NLO kinematic reweighting": ["nlo_rw"],
    "NLO azimuthal modulation": ["nlo_dilution"],
    "VBF, VH, ttH normalisation": ["vbf_norm", "vh_tth_norm"],
    "continuum normalisation": ["mu_C"],
    "continuum shape and composition": ["bkg_sherpa", "fake_frac", "ew_norm"],
    "continuum z-asymmetry": ["bkg_zsym"],
    "ggF close jet pairs": ["ggf_closepair"],
}


# learned OOs (--learned): ParT / L-GATr predictions on every sample of the run and its variants; the networks were trained
# on signal jobs with job_id % 5 != 4, so all signal templates use the test jobs, scaled by the inverse test fraction
FIT_PRED = PROJECT / "validation" / "ml_multijet" / "preds" / "fit"
LEARNED = {"learned_part": ("part_reco", r"$(\rho_I, \rho_O)$ ParT (learned)"),
           "learned_lgatr": ("lgatr_reco", r"$(\rho_I, \rho_O)$ L-GATr (learned)")}


def learned_from_env(default):
    """CPHJJ_LEARNED="name=prefix[,...]" replaces the default ParT / L-GATr predictions (preds/fit[/variant]/<prefix>_<sample>.npz)."""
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


def attach_learned(rundir, sig, bkg, variant=None):
    import pandas as pd
    d = FIT_PRED / variant if variant else FIT_PRED
    scores = pd.read_pickle(rundir / "scores.pkl")
    ssamp = scores["sample"].astype(str).to_numpy()
    pos = np.full(len(scores), -1)
    pos[bkg.index.to_numpy()] = np.arange(len(bkg))
    bsamp = bkg["sample"].astype(str).to_numpy()
    sk = sig["job_id"].to_numpy().astype(np.int64) * 10 ** 9 + sig["event_index"].to_numpy()
    for name, (o, lab) in LEARNED.items():
        cI, cO = np.full(len(bkg), np.nan), np.full(len(bkg), np.nan)
        for smp in np.unique(bsamp):
            z = np.load(d / f"{o}_{smp}.npz")
            rows = np.flatnonzero(ssamp == smp)
            if not np.array_equal(scores["job_id"].to_numpy()[rows], z["job_id"]):
                raise RuntimeError(f"{variant} {o} {smp}: rows do not match scores.pkl")
            p = pos[rows]
            k = p >= 0
            cI[p[k]], cO[p[k]] = z["rhoI"][k], z["rhoO"][k]
        bkg[f"rhoI_{name}"], bkg[f"rhoO_{name}"] = cI, cO
        z = np.load(d / f"{o}_ggh_at1bt0.npz")
        zk = z["job_id"].astype(np.int64) * 10 ** 9 + z["event_index"]
        oz = np.argsort(zk)
        q = np.clip(np.searchsorted(zk[oz], sk), 0, len(zk) - 1)
        hit = zk[oz][q] == sk
        sig[f"rhoI_{name}"] = np.where(hit, z["rhoI"][oz][q], np.nan)
        sig[f"rhoO_{name}"] = np.where(hit, z["rhoO"][oz][q], np.nan)
        OBS[name] = ((f"rhoI_{name}", f"rhoO_{name}"), lab)
    return sig, bkg


def learned_signal_mask(job_id):
    """Signal rows usable with the learned OOs: the test jobs (job_id % 5 == 4), or all jobs for cross-fitted predictions
    (CPHJJ_LEARNED_ALLFOLDS=1)."""
    job_id = np.asarray(job_id)
    if os.environ.get("CPHJJ_LEARNED_ALLFOLDS") == "1":
        return np.ones(len(job_id), bool)
    return job_id % 5 == 4


def test_jobs_only(sig, ft):
    sig = sig[learned_signal_mask(sig["job_id"].to_numpy())].copy()
    for k in [c for c in sig.columns if c in ("E", "I", "O") or c.startswith("w")]:
        sig[k] = sig[k] * ft
    return sig


# --------------------------------------------------------------------------------------------------- event tables
def load_tables(rundir: Path):
    cfg, metrics, res, oos = OS.load(rundir)
    res, oocols = OS.attach(res, oos)
    sig = VB.signal_table(res, oocols + ["dphi_jj_signed", "dphi_jj_grpfb", "N_j", "deta_j1j2"])
    bkg = res[(res["process"].astype(str) != "ggh") & (res["eval_weight"] > 0)].copy()
    return sig, bkg


def indices(df, cols, edges):
    if len(cols) == 1:
        x = df[cols[0]].to_numpy()
        i = np.digitize(x, edges[0]) - 1
        ok = np.isfinite(x) & (i >= 0) & (i < len(edges[0]) - 1)
        return np.where(ok, i, -1), len(edges[0]) - 1
    x, y = df[cols[0]].to_numpy(), df[cols[1]].to_numpy()
    n1, n2 = len(edges[0]) - 1, len(edges[1]) - 1
    i = np.digitize(x, edges[0]) - 1
    j = np.digitize(y, edges[1]) - 1
    ok = np.isfinite(x) & np.isfinite(y) & (i >= 0) & (i < n1) & (j >= 0) & (j < n2)
    return np.where(ok, i * n2 + j, -1), n1 * n2


def templates(sig, bkg, obs, edges, win, sw=None, bw=None):
    """Per category {E, I, O, V, H, C, n_sb, myy_s}; sw / bw override the signal E/I/O and background weights.
    Same conventions as OS.cpscan_templates."""
    cols = OBS[obs][0]
    idx_s, nb = indices(sig, cols, edges)
    idx_b, _ = indices(bkg, cols, edges)
    s1_s = np.nan_to_num(sig["_x"].to_numpy(), nan=-1)
    s1_b = np.nan_to_num(bkg["_x"].to_numpy(), nan=-1)
    hs, hb = sig["h_m"].to_numpy(), bkg["h_m"].to_numpy()
    ws = (hs > win[0]) & (hs < win[1])
    wb = (hb > win[0]) & (hb < win[1])
    smp = bkg["sample"].astype(str).to_numpy()
    sw = sw or {k: sig[k].to_numpy() for k in ("E", "I", "O")}
    bw = bkg["eval_weight"].to_numpy() if bw is None else bw
    cls = np.array([OS.CLASS.get(s, "?") for s in smp])
    sbm = OS.sb_mask(hb) & (cls == "C")
    out = []
    for lo, hi in OS.cat_ranges():
        ms = ws & (s1_s >= lo) & (s1_s < hi) & (idx_s >= 0)
        mb = wb & (s1_b >= lo) & (s1_b < hi)
        T = {}
        for k in ("E", "I", "O"):
            T[k] = np.bincount(idx_s[ms], weights=sw[k][ms], minlength=nb)[:nb]
        for c in ("V", "H", "C"):
            T[c] = np.zeros(nb)
        for name in np.unique(smp[mb]):
            m = mb & (smp == name)
            have = m & (idx_b >= 0)
            tot = bw[m].sum()
            if not have.any():
                continue
            hh = np.bincount(idx_b[have], weights=bw[have], minlength=nb)[:nb] * (tot / bw[have].sum())
            T[OS.CLASS[name]] += hh
        T["n_sb"] = float(bw[sbm & (s1_b >= lo) & (s1_b < hi)].sum())
        T["myy_s"] = (hs[ws & (s1_s >= lo) & (s1_s < hi)], sw["E"][ws & (s1_s >= lo) & (s1_s < hi)])
        out.append(T)
    return out


def saved_edges(rundir: Path, obs, tag):
    d = PROJECT / "validation" / "bdt_cp" / rundir.name / ("cp_constraints" + (f"_{tag}" if tag else "")) / "templates"
    z = np.load(d / f"{obs}_cat1.npz")
    ed = [z["axis0"]] + ([z["axis1"]] if "axis1" in z.files else [])
    return ed, [dict(np.load(d / f"{obs}_cat{k}.npz")) for k in (1, 2, 3)]


# ---------------------------------------------------------------------------------------------- weight variations
def by_entry(npz, key, entries):
    with np.load(npz) as z:
        return np.asarray(z[key], dtype=np.float64)[entries]


def dilute(E, I, O, dphi, deta, sel, delta, nbin=16, dy_edges=(0, 1, 2, 3, 4, 9), delta_int=None):
    """NLO dilution on event weights: per |deta_jj| bin the dphi_jj distributions of E and O are pulled towards their mean
    by delta, the interference is scaled by delta_int (default delta); rates unchanged."""
    if delta_int is None:
        delta_int = delta
    E, I, O = E.copy(), I.copy(), O.copy()
    e = np.linspace(-np.pi, np.pi, nbin + 1)
    ok = np.isfinite(dphi)
    for lo, hi in zip(dy_edges[:-1], dy_edges[1:]):
        m = ok & (deta > lo) & (deta <= hi)
        ms = m & sel
        ib = np.clip(np.digitize(dphi[m], e) - 1, 0, nbin - 1)
        for X in (E, O):
            f = np.histogram(dphi[ms], e, weights=X[ms])[0]
            if f.sum() <= 0:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                fac = np.clip(np.where(f > 0, delta + (1 - delta) * f.mean() / f, 1.0), 0.25, 4.0)
            X[m] = X[m] * fac[ib]
        I[m] = I[m] * delta_int
    return E, I, O


CLOSEPAIR = 9.0 / 13.4    # fraction of jet pairs with dR_jj < 1: FxFx NLO 9.0% vs LO MLM 13.4%


def dr_jj(df):
    """dR of the two leading jets."""
    return np.hypot(df["deta_j1j2"].to_numpy(dtype=float), df["dphi_jj_signed"].to_numpy(dtype=float))


def weight_variations(sig, bkg, win, zsym=False, closepair=False, dilution=0.8, dilution_int=None, jetbin=0.20):
    """name -> (up, down) as (sig weight dict, bkg weights); None = the nominal. Shape-only variations keep the total
    in-window yield of the affected process."""
    E, I, O = (sig[k].to_numpy() for k in ("E", "I", "O"))
    bw = bkg["eval_weight"].to_numpy()
    smp = bkg["sample"].astype(str).to_numpy()
    hs, hb = sig["h_m"].to_numpy(), bkg["h_m"].to_numpy()
    ws = (hs > win[0]) & (hs < win[1])
    wb = (hb > win[0]) & (hb < win[1])
    out = {}
    # ggF jet-bin migration: >= 3 jets +-jetbin, 2 jets compensating (in-window ggF yield unchanged)
    nj = sig["N_j"].to_numpy()
    three = nj >= 3
    f3 = E[ws & three].sum() / E[ws].sum()
    for sgn, key in ((1, "up"), (-1, "down")):
        fac = np.where(three, 1 + sgn * jetbin, 1 - sgn * jetbin * f3 / (1 - f3))
        out.setdefault("ggf_jetbin", {})[key] = ({"E": E * fac, "I": I * fac, "O": O * fac}, None)
    # NLO kinematic reweighting off (r_ml -> 1), shape only; one-sided, mirrored
    r = by_entry(WF / "signal_h0123j_nlo.npz", "r_ml", sig["entry"].to_numpy())
    Eu, Iu, Ou = E / r, I / r, O / r
    k = E[ws].sum() / Eu[ws].sum()
    out["nlo_rw"] = {"up": ({"E": Eu * k, "I": Iu * k, "O": Ou * k}, None), "down": "mirror"}
    # NLO azimuthal modulation (one-sided, mirrored)
    Ed, Id, Od = dilute(E, I, O, sig["dphi_jj_signed"].to_numpy(), np.abs(sig["deta_j1j2"].to_numpy()), ws, dilution,
                        delta_int=dilution_int)
    out["nlo_dilution"] = {"up": ({"E": Ed, "I": Id, "O": Od}, None), "down": "mirror"}
    # continuum shape: Sherpa reweighting off (r_sherpa -> 1) for gamma gamma jj, shape only (total continuum unchanged)
    rs = np.ones(len(bkg))
    for name, f in (("aajj", "bkg_aajj_sherpa.npz"), ("aajj_b2", "bkg_aajj_b2_sherpa.npz"), ("aajj_b3", "bkg_aajj_b3_sherpa.npz")):
        m = smp == name
        rs[m] = by_entry(WF / f, "r_sherpa", bkg["entry"].to_numpy()[m])
    aa = np.isin(smp, ["aajj", "aajj_b2", "aajj_b3"])
    bu = np.where(aa, bw / rs, bw)
    bu = np.where(aa, bu * bw[aa & wb].sum() / bu[aa & wb].sum(), bu)
    out["bkg_sherpa"] = {"up": (None, bu), "down": "mirror"}
    # continuum z-asymmetry (--zsym): the z-odd part of the Sherpa reweighting is removed, r -> (r(x) + r(x mirrored)) / 2.
    # Events keep their kinematics and OOs; no template is symmetrised. Shape only, one-sided, mirrored.
    # ggF close jet pairs (--closepair): the LO signal has more dR_jj < 1 pairs than FxFx NLO; ggF x 9.0/13.4 for
    # dR_jj < 1, shape only, one-sided, mirrored.
    if closepair:
        close = dr_jj(sig) < 1.0
        fac = np.where(close, CLOSEPAIR, 1.0)
        k = E[ws].sum() / (E * fac)[ws].sum()
        out["ggf_closepair"] = {"up": ({"E": E * fac * k, "I": I * fac * k, "O": O * fac * k}, None), "down": "mirror"}
    if zsym:
        rm = np.ones(len(bkg))
        for name, f in (("aajj", "bkg_aajj_sherpa_zmirror.npz"), ("aajj_b2", "bkg_aajj_b2_sherpa_zmirror.npz"),
                        ("aajj_b3", "bkg_aajj_b3_sherpa_zmirror.npz")):
            m = smp == name
            rm[m] = by_entry(WF / f, "r_sherpa", bkg["entry"].to_numpy()[m])
        bz = np.where(aa, bw * 0.5 * (rs + rm) / rs, bw)
        bz = np.where(aa, bz * bw[aa & wb].sum() / bz[aa & wb].sum(), bz)
        out["bkg_zsym"] = {"up": (None, bz), "down": "mirror"}
    # fake fraction +-FAKE_UNC, EW yy jj +-20% (the continuum normalisation floats, so these change its composition)
    fk = np.isin(smp, ["fakes", "fakes_b2"])
    out["fake_frac"] = {"up": (None, np.where(fk, bw * (1 + FAKE_UNC), bw)), "down": (None, np.where(fk, bw * (1 - FAKE_UNC), bw))}
    ew = smp == "aajj_ew"
    out["ew_norm"] = {"up": (None, np.where(ew, bw * 1.2, bw)), "down": (None, np.where(ew, bw * 0.8, bw))}
    return out


def window_eff_norms(sig, win):
    """photon energy scale (0.3%) and resolution (10%) as ggF window-acceptance changes per category."""
    hs = sig["h_m"].to_numpy()
    E = sig["E"].to_numpy()
    s1 = np.nan_to_num(sig["_x"].to_numpy(), nan=-1)
    mH = 125.09
    var = {"photon_scale": (hs * 1.003, hs * 0.997), "photon_res": (mH + (hs - mH) * 1.10, mH + (hs - mH) * 0.90)}
    out = {}
    for name, (up, dn) in var.items():
        out[name] = []
        for lo, hi in OS.cat_ranges():
            c = (s1 >= lo) & (s1 < hi)
            n0 = E[c & (hs > win[0]) & (hs < win[1])].sum()
            out[name].append(tuple(E[c & (h > win[0]) & (h < win[1])].sum() / n0 - 1 for h in (up, dn)))
    return out


# ---------------------------------------------------------------------------------------------------- the model
class Model:
    """Likelihood over the concatenated bins of all categories, with an analytic gradient.
    X(theta) = (X0 + sum_k [theta_k > 0] theta_k Du_Xk - [theta_k < 0] theta_k Dd_Xk) * exp(sum_k theta_k kappa_Xk(sign))
    for X in E, I, O, V, H, C; the continuum also carries mu_c per category (Gaussian sideband constraint)."""

    def __init__(self, nominal, shapes, cat_norms, lumi):
        f = lumi / LUMI0
        self.ncat = len(nominal)
        nb = len(nominal[0]["E"])
        self.cat = np.repeat(np.arange(self.ncat), nb)
        self.T0 = {p: np.concatenate([nominal[c][p] for c in range(self.ncat)]) * f for p in PROCS}
        self.s_mu = np.array([np.sqrt(1.0 / max(nominal[c]["n_sb"] * f, 1.0) + 0.01 ** 2) for c in range(self.ncat)])
        self.shape_names = list(shapes)
        self.names = self.shape_names + list(NORMS) + list(cat_norms)
        K = len(self.names)
        self.Du = {p: np.zeros((K, len(self.cat))) for p in PROCS}
        self.Dd = {p: np.zeros((K, len(self.cat))) for p in PROCS}
        for k, name in enumerate(self.shape_names):
            up, dn = shapes[name]
            for p in PROCS:
                t0 = self.T0[p]
                lim = SHAPE_CLIP * np.abs(t0) + 1e-12
                self.Du[p][k] = np.clip(np.concatenate([up[c][p] for c in range(self.ncat)]) * f - t0, -lim, lim)
                self.Dd[p][k] = np.clip(np.concatenate([dn[c][p] for c in range(self.ncat)]) * f - t0, -lim, lim)
        # log-normal factors: kappa_up / kappa_down per nuisance, process (per bin for the category-dependent ones)
        self.Ku = {p: np.zeros((K, len(self.cat))) for p in PROCS}
        self.Kd = {p: np.zeros((K, len(self.cat))) for p in PROCS}
        for k, name in enumerate(self.names):
            if name in NORMS:
                for p, (u, d) in NORMS[name].items():
                    self.Ku[p][k] = np.log1p(u)
                    self.Kd[p][k] = -np.log1p(d)        # factor for theta < 0: exp(theta * Kd) = (1 + d)^(-theta)
            elif name in cat_norms:
                for p in ("E", "I", "O", "V", "H"):
                    self.Ku[p][k] = np.log1p(np.array([cat_norms[name][c][0] for c in self.cat]))
                    self.Kd[p][k] = -np.log1p(np.array([cat_norms[name][c][1] for c in self.cat]))
        self.K = K
        self.data = self.nu(1.0, 0.0, np.zeros(K), np.ones(self.ncat))[0]

    def _proc(self, p, th):
        pos, neg = np.maximum(th, 0), np.minimum(th, 0)
        t = self.T0[p] + pos @ self.Du[p] - neg @ self.Dd[p]
        lf = pos @ self.Ku[p] + neg @ self.Kd[p]
        F = np.exp(lf)
        # derivatives wrt theta_k: d t/d th = Du (th>0) or -Dd (th<0); d F/d th = F * (Ku or Kd)
        sel = th[:, None] > 0
        dt = np.where(sel, self.Du[p], -self.Dd[p])
        dl = np.where(sel, self.Ku[p], self.Kd[p])
        X = t * F
        dX = dt * F + X * dl
        return X, dX

    def nu(self, a, b, th, mus):
        E, dE = self._proc("E", th)
        I, dI = self._proc("I", th)
        O, dO = self._proc("O", th)
        V, dV = self._proc("V", th)
        H, dH = self._proc("H", th)
        C, dC = self._proc("C", th)
        m = mus[self.cat]
        nu = a * a * E + a * b * I + b * b * O + V + H + m * C
        d_a = 2 * a * E + b * I
        d_th = a * a * dE + a * b * dI + b * b * dO + dV + dH + m * dC
        d_mu = np.stack([np.where(self.cat == c, C, 0.0) for c in range(self.ncat)])
        return nu, d_a, d_th, d_mu

    def f_and_grad(self, x, b, active, free_mu):
        th = np.zeros(self.K)
        th[active] = x[1:1 + len(active)]
        mus = x[1 + len(active):] if free_mu else np.ones(self.ncat)
        nu, d_a, d_th, d_mu = self.nu(x[0], b, th, mus)
        nu_c = np.maximum(nu, 1e-12)
        n = self.data
        q = 2 * np.sum(nu_c - n + np.where(n > 0, n * np.log(np.where(n > 0, n, 1) / nu_c), 0))
        g = 2 * (1 - n / nu_c)
        q += np.sum(th[active] ** 2)
        grad = [np.sum(g * d_a)]
        grad += list(d_th[active] @ g + 2 * th[active])
        if free_mu:
            q += np.sum(((mus - 1) / self.s_mu) ** 2)
            grad += list(d_mu @ g + 2 * (mus - 1) / self.s_mu ** 2)
        return q, np.array(grad)

    def profile_fixed_a(self, a, b, active_names, free_mu=True):
        """min over the nuisances at fixed (a_t, b_t) (2D contours)."""
        active = [self.names.index(n) for n in active_names]
        nm = self.ncat if free_mu else 0
        if not active and not nm:
            return self.f_and_grad(np.array([a]), b, [], False)[0]

        def f(x):
            q, g = self.f_and_grad(np.r_[a, x], b, active, free_mu)
            return q, g[1:]
        x = np.r_[np.zeros(len(active)), np.ones(nm)]
        bounds = [(-5, 5)] * len(active) + [(0.3, 2.0)] * nm
        r = minimize(f, x, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 5000, "ftol": 1e-13, "gtol": 1e-9})
        return r.fun

    def profile(self, b, active_names, free_mu=True, x0=None):
        active = [self.names.index(n) for n in active_names]
        nm = self.ncat if free_mu else 0
        bounds = [(0.0, 3.0)] + [(-5, 5)] * len(active) + [(0.3, 2.0)] * nm
        best = None
        starts = [1.0, max(1e-3, np.sqrt(max(1 - 2.18 * b * b, 0)))]
        for a0 in starts:
            x = np.r_[a0, np.zeros(len(active)), np.ones(nm)] if x0 is None else x0
            r = minimize(self.f_and_grad, x, args=(b, active, free_mu), jac=True, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": 5000, "ftol": 1e-13, "gtol": 1e-9})
            if best is None or r.fun < best.fun:
                best = r
        return best, best.x

    def f_alpha(self, x, alpha, active, free_mu):
        """q and gradient for x = (kappa, theta_active, mu) at fixed mixing angle alpha (a = kappa cos, b = kappa sin)."""
        ca, sa = np.cos(alpha), np.sin(alpha)
        k = x[0]
        th = np.zeros(self.K)
        th[active] = x[1:1 + len(active)]
        mus = x[1 + len(active):] if free_mu else np.ones(self.ncat)
        a, b = k * ca, k * sa
        nu, d_a, d_th, d_mu = self.nu(a, b, th, mus)
        E, _ = self._proc("E", th)
        I, _ = self._proc("I", th)
        O, _ = self._proc("O", th)
        d_k = 2 * k * (ca * ca * E + ca * sa * I + sa * sa * O)
        nu_c = np.maximum(nu, 1e-12)
        n = self.data
        q = 2 * np.sum(nu_c - n + np.where(n > 0, n * np.log(np.where(n > 0, n, 1) / nu_c), 0))
        g = 2 * (1 - n / nu_c)
        q += np.sum(th[active] ** 2)
        grad = [np.sum(g * d_k)]
        grad += list(d_th[active] @ g + 2 * th[active])
        if free_mu:
            q += np.sum(((mus - 1) / self.s_mu) ** 2)
            grad += list(d_mu @ g + 2 * (mus - 1) / self.s_mu ** 2)
        return q, np.array(grad)

    def profile_alpha(self, alpha, active_names, free_mu=True):
        active = [self.names.index(n) for n in active_names]
        nm = self.ncat if free_mu else 0
        bounds = [(0.0, 3.0)] + [(-5, 5)] * len(active) + [(0.3, 2.0)] * nm
        best = None
        for k0 in (1.0, 0.7, 1.3):
            x = np.r_[k0, np.zeros(len(active)), np.ones(nm)]
            r = minimize(self.f_alpha, x, args=(alpha, active, free_mu), jac=True, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": 5000, "ftol": 1e-13, "gtol": 1e-9})
            if best is None or r.fun < best.fun:
                best = r
        return best


_M = {}


def _pt_alpha(args):
    al, active, free_mu = args
    r = _M["model"].profile_alpha(al, active, free_mu)
    return r.fun, r.x[0]


def scan_alpha(model, alphas, active, free_mu, nproc=1):
    _M["model"] = model
    res = pmap(_pt_alpha, [(al, active, free_mu) for al in alphas], nproc)
    q = np.array([r[0] for r in res])
    return q - q.min(), np.array([r[1] for r in res])


def _pt(args):
    b, active, free_mu, a_fix = args
    m = _M["model"]
    if a_fix is None:
        return m.profile(b, active, free_mu)[0].fun
    return m.profile_fixed_a(a_fix, b, active, free_mu)


def pmap(fn, items, nproc):
    if nproc <= 1:
        return [fn(x) for x in items]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(nproc) as pool:
        return pool.map(fn, items, chunksize=max(1, len(items) // (4 * nproc)))


def scan(model, bts, active, free_mu, nproc=1):
    _M["model"] = model
    q = np.array(pmap(_pt, [(b, active, free_mu, None) for b in bts], nproc))
    return q - q.min()


def scan2d(model, ats, bts, active, free_mu, nproc=1):
    _M["model"] = model
    items = [(b, active, free_mu, a) for a in ats for b in bts]
    q = np.array(pmap(_pt, items, nproc)).reshape(len(ats), len(bts))
    return q - q.min()


def interval(bts, q, level):
    ok = q <= level
    if not ok.any():
        return (np.nan, np.nan)
    i = np.flatnonzero(ok)
    lo, hi = i[0], i[-1]

    def cross(k0, k1):
        return bts[k0] + (level - q[k0]) * (bts[k1] - bts[k0]) / (q[k1] - q[k0])
    lo_v = cross(lo - 1, lo) if lo > 0 else bts[0]
    hi_v = cross(hi, hi + 1) if hi < len(bts) - 1 else bts[-1]
    return (float(lo_v), float(hi_v))


# --------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--window", type=float, nargs=2, default=list(OS.WIN))
    ap.add_argument("--tag", default="", help="cp_constraints output tag of the binning (e.g. win122_128), also the output tag")
    ap.add_argument("--obs", nargs="*", default=list(OBS))
    ap.add_argument("--no-jet", action="store_true", help="skip the JES/JER runs (if not yet available)")
    ap.add_argument("--npts", type=int, default=81)
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--contours", nargs="*", default=["OO1xOO2", "dphi"], help="observables with 2D (b_t, a_t) scans")
    ap.add_argument("--zsym", action="store_true", help="add the continuum z-asymmetry nuisance bkg_zsym (output suffix _zsym)")
    ap.add_argument("--closepair", action="store_true",
                    help="add the ggF close-jet-pair nuisance ggf_closepair (dR_jj < 1 x 9.0/13.4; output suffix _closepair)")
    ap.add_argument("--dilution-int", type=float, default=None,
                    help="interference factor of the NLO-modulation nuisance if different from --dilution (output"
                         " suffix _int<100 D>)")
    ap.add_argument("--dilution", type=float, default=0.8,
                    help="NLO modulation factor of the nuisance and of the fixed alternative model (output suffix _dil<100 D> if != 0.8)")
    ap.add_argument("--jetbin", type=float, default=0.20,
                    help="size of the ggF >= 3-jet migration nuisance (output suffix _jb<100 J> if != 0.20)")
    ap.add_argument("--learned", action="store_true",
                    help="add the learned OOs (learned_part, learned_lgatr) and use the signal test jobs for every observable "
                         "(as cp_constraints.py --learned; use --tag learned_16x8 for its binning)")
    ap.add_argument("--alpha", action="store_true",
                    help="alpha_t scan with kappa profiled instead of the b_t scans (output suffix _alpha, txt/alpha.json)")
    args = ap.parse_args()
    PS.style()
    rundir = Path(args.run).resolve()
    global FAKE_UNC
    if (rundir / "fake_scale.json").exists():      # derived run with rescaled fakes
        FAKE_UNC = float(json.loads((rundir / "fake_scale.json").read_text())["unc"])
    print(f"fake-fraction uncertainty {FAKE_UNC:.2f}", flush=True)
    win = tuple(args.window)
    out = PROJECT / "validation" / "bdt_cp" / rundir.name / ("cp_systematics" + (f"_{args.tag}" if args.tag else "")
                                                              + ("_zsym" if args.zsym else "") + ("_closepair" if args.closepair else "")
                                                              + (f"_dil{round(100 * args.dilution):03d}" if args.dilution != 0.8 else "")
                                                              + (f"_int{round(100 * args.dilution_int):03d}" if args.dilution_int is not None else "")
                                                              + (f"_jb{round(100 * args.jetbin):03d}" if abs(args.jetbin - 0.20) > 1e-9 else "")
                                                              + ("_alpha" if args.alpha else ""))
    if not args.zsym:
        GROUPS.pop("continuum z-asymmetry")
    if not args.closepair:
        GROUPS.pop("ggF close jet pairs")
    for d in ("txt", "plots", "templates"):
        (out / d).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sig, bkg = load_tables(rundir)
    if args.learned:
        sig, bkg = attach_learned(rundir, sig, bkg)
        hs_ = sig["h_m"].to_numpy()
        inw = (hs_ > win[0]) & (hs_ < win[1])
        ft = sig["E"].to_numpy()[inw].sum() / sig["E"].to_numpy()[inw & learned_signal_mask(sig["job_id"].to_numpy())].sum()
        sig = test_jobs_only(sig, ft)
        print(f"--learned: signal test jobs only ({len(sig)} rows), weights x {ft:.4f}", flush=True)
        if not args.obs or args.obs == list(OBS)[:4]:
            args.obs = ["OO1xOO2", "learned_part", "learned_lgatr", "dphi_grp"]
    jet_tabs = {}
    if not args.no_jet:
        for m in ("jes_up", "jes_down", "jer"):
            jr = rundir.parent / f"{rundir.name}_{m}"
            jet_tabs[m] = load_tables(jr)
            if args.learned:
                js, jb = attach_learned(jr.resolve(), *jet_tabs[m], variant=m)
                jet_tabs[m] = (test_jobs_only(js, ft), jb)
    print(f"tables loaded ({time.time() - t0:.0f}s)", flush=True)
    wv = weight_variations(sig, bkg, win, zsym=args.zsym, closepair=args.closepair, dilution=args.dilution,
                           dilution_int=args.dilution_int, jetbin=args.jetbin)
    cat_norms = window_eff_norms(sig, win)
    results = {"window": win, "dilution": args.dilution, "dilution_int": args.dilution_int, "obs": {}}
    for obs in args.obs:
        edges, saved = saved_edges(rundir, obs, args.tag)
        nom = templates(sig, bkg, obs, edges, win)
        # closure against cp_constraints' saved templates
        clos = max(float(np.max(np.abs(nom[c][p] - saved[c][p]) / (np.abs(saved[c][p]).sum() / len(saved[c][p]) + 1e-30)))
                   for c in range(3) for p in PROCS)
        shapes = {}
        for name, d in wv.items():
            ups = templates(sig, bkg, obs, edges, win, *(d["up"]))
            if d["down"] == "mirror":
                dns = [{p: 2 * nom[c][p] - ups[c][p] for p in PROCS} for c in range(3)]
            else:
                dns = templates(sig, bkg, obs, edges, win, *(d["down"]))
            shapes[name] = (ups, dns)
        if jet_tabs:
            ju = templates(*jet_tabs["jes_up"], obs, edges, win)
            jd = templates(*jet_tabs["jes_down"], obs, edges, win)
            jr = templates(*jet_tabs["jer"], obs, edges, win)
            shapes["jes"] = (ju, jd)
            shapes["jer"] = (jr, [{p: 2 * nom[c][p] - jr[c][p] for p in PROCS} for c in range(3)])
        np.savez(out / "templates" / f"{obs}.npz", **{f"{n}_{s}_cat{c + 1}_{p}": shapes[n][si][c][p]
                                                      for n in shapes for si, s in enumerate(("up", "down"))
                                                      for c in range(3) for p in PROCS},
                 **{f"nominal_cat{c + 1}_{p}": nom[c][p] for c in range(3) for p in PROCS})
        res_obs = {"closure_vs_cp_constraints": clos, "lumi": {}}
        # relative yield change of each variation, summed over categories
        eff = {}
        for name, (ups, dns) in shapes.items():
            eff[name] = {p: [float(sum(ups[c][p].sum() for c in range(3)) / max(sum(nom[c][p].sum() for c in range(3)), 1e-30) - 1),
                             float(sum(dns[c][p].sum() for c in range(3)) / max(sum(nom[c][p].sum() for c in range(3)), 1e-30) - 1)]
                         for p in ("E", "O", "V", "C")}
        res_obs["variation_yields"] = eff
        for lumi in LUMIS:
            model = Model(nom, shapes, cat_norms, lumi)
            all_th = [n for n in model.names]
            if args.alpha:
                # 2 deg steps over the full range at 300 fb-1 (intervals interpolated), 0.5 deg within +-30 deg at 3000 fb-1
                al = np.radians(np.linspace(-90.0, 90.0, 91) if lumi == 300 else np.linspace(-30.0, 30.0, 121))
                ent = {"alpha_deg": np.degrees(al).tolist()}
                alt_nom = [dict(nom[c], **{p: shapes["nlo_dilution"][0][c][p] for p in PROCS}) for c in range(3)]
                for lab, (mdl, act, fm) in {"stat": (model, [], False), "syst": (model, all_th, True),
                                            "dilution_stat": (Model(alt_nom, {}, {}, lumi), [], False)}.items():
                    q, kap = scan_alpha(mdl, al, act, fm, args.nproc)
                    ad = np.degrees(al)
                    ent[lab] = {"68": interval(ad, q, 1.0), "95": interval(ad, q, 3.84), "q": q.tolist(), "kappa": kap.tolist(),
                                "q_at_90": float(max(q[0], q[-1]))}
                    print(f"{obs:9s} {lumi:5.0f} alpha {lab:13s} 68% [{ent[lab]['68'][0]:+.1f}, {ent[lab]['68'][1]:+.1f}]  95% "
                          f"[{ent[lab]['95'][0]:+.1f}, {ent[lab]['95'][1]:+.1f}] deg  q(90) {ent[lab]['q_at_90']:.2f}  "
                          f"({time.time() - t0:.0f}s)", flush=True)
                res_obs["lumi"][str(int(lumi))] = ent
                continue
            half = 0.6 if lumi == 300 else 0.25
            bts = np.linspace(-half, half, args.npts)
            q_stat = scan(model, bts, [], free_mu=False, nproc=args.nproc)
            q_syst = scan(model, bts, all_th, free_mu=True, nproc=args.nproc)
            entry = {"stat": {"68": interval(bts, q_stat, 1.0), "95": interval(bts, q_stat, 3.84)},
                     "syst": {"68": interval(bts, q_syst, 1.0), "95": interval(bts, q_syst, 3.84)},
                     "profile": {"bt": bts.tolist(), "q_stat": q_stat.tolist(), "q_syst": q_syst.tolist()}}
            w_all = 0.5 * (entry["syst"]["68"][1] - entry["syst"]["68"][0])
            w_stat = 0.5 * (entry["stat"]["68"][1] - entry["stat"]["68"][0])
            imp = {}
            for g, members in GROUPS.items():
                act = [n for n in all_th if n not in members]
                q_g = scan(model, bts, act, free_mu=("mu_C" not in members), nproc=args.nproc)
                iv = interval(bts, q_g, 1.0)
                w_g = 0.5 * (iv[1] - iv[0])
                imp[g] = float(np.sqrt(max(w_all ** 2 - w_g ** 2, 0.0)))
            entry["impacts_68"] = imp
            entry["width68_stat"], entry["width68_syst"] = w_stat, w_all
            entry["syst_only_68"] = float(np.sqrt(max(w_all ** 2 - w_stat ** 2, 0.0)))
            # alternative signal model: the NLO modulation diluted by args.dilution (the dilution template as nominal), stat only
            alt_nom = [dict(nom[c], **{p: shapes["nlo_dilution"][0][c][p] for p in PROCS}) for c in range(3)]
            m_alt = Model(alt_nom, {}, {}, lumi)
            q_alt = scan(m_alt, bts, [], free_mu=False, nproc=args.nproc)
            entry["dilution08_stat"] = {"68": interval(bts, q_alt, 1.0), "95": interval(bts, q_alt, 3.84)}
            entry["profile"]["q_dil08"] = q_alt.tolist()
            if obs in args.contours:
                ats = np.linspace(0.0, 1.35, 55) if lumi == 300 else np.linspace(0.75, 1.2, 46)
                b2 = np.linspace(-0.85, 0.85, 69) if lumi == 300 else np.linspace(-0.32, 0.32, 65)
                entry["contour"] = {"at": ats.tolist(), "bt": b2.tolist(),
                                    "q_stat": scan2d(model, ats, b2, [], False, args.nproc).tolist(),
                                    "q_syst": scan2d(model, ats, b2, all_th, True, args.nproc).tolist()}
            res_obs["lumi"][str(int(lumi))] = entry
            print(f"{obs:9s} {lumi:5.0f} fb-1  stat {w_stat:.4f}  stat+syst {w_all:.4f}  " +
                  "  ".join(f"{g.split()[0]}:{v:.3f}" for g, v in imp.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
        results["obs"][obs] = res_obs
        (out / "txt" / (f"alpha_{'_'.join(args.obs)}.json" if args.alpha else "systematics.json")).write_text(json.dumps(results, indent=1))
    results["cat_norms"] = {k: [list(x) for x in v] for k, v in cat_norms.items()}
    results["jet_variations"] = bool(jet_tabs)
    (out / "txt" / (f"alpha_{'_'.join(args.obs)}.json" if args.alpha else "systematics.json")).write_text(json.dumps(results, indent=1))
    print(out)


if __name__ == "__main__":
    main()
