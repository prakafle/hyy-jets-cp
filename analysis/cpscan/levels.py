"""Event builders for the (a_t, b_t) scans at reco (no pile-up / pile-up), particle and parton level.

Each builder returns {sample key: event dict} with dphi, dphi_grp, OO1/OO2 (OL and EFT; nan outside the m_yy window),
dy_jj, win / sb masks, the slim entry of each event, and weights in fb: E, I, O (morphing basis) for the signal,
w otherwise. At parton level the jets are the hard-process partons and the photons stay at particle level; VH and
ttH stay at particle level. The truth levels subsample each sample by FRACTION to save OO evaluations.
"""
import os
import sys

import awkward as ak
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "common"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "generation"))
import event_vars as EV  # noqa: E402
import optimal_observables as OO  # noqa: E402
import pileup_study as PS  # noqa: E402
import samples  # noqa: E402

BASE = {"signal": "signal_paper", "aajj": "bkg_aajj", "vbf": "bkg_vbf", "vh": "bkg_vh", "tth": "bkg_tth"}
DEFAULT_SIGNAL = "signal_paper"


def set_signal(name):
    """LO ggF signal sample (also CPHJJ_LO at import). Backgrounds keep the random draws they get with the default
    signal, so their cached OOs stay aligned (_bkg_rng)."""
    BASE["signal"] = name


set_signal(os.environ.get("CPHJJ_LO", DEFAULT_SIGNAL))


OO_MODE = "boost"      # optimal_observables.psp mode


def set_oo_mode(mode):
    global OO_MODE
    OO_MODE = mode


def _bkg_rng(seed, draws):
    """Generator for the backgrounds, advanced by the draws the default signal would have taken."""
    rng = np.random.default_rng(seed)
    if BASE["signal"] != DEFAULT_SIGNAL:
        n = draws()
        if n:
            rng.random(n)
    return rng
WIN = (121.0, 129.0)
SB = ((105.0, 120.0), (130.0, 160.0))
FRACTION = {"signal": 0.35, "aajj": 1.0, "vbf": 0.25, "vh": 0.5, "tth": 1.0}
TRUTH_BR = ["job_id", "ptcl_stage", "ptcl_ph_pt", "ptcl_ph_eta", "ptcl_ph_phi", "ptcl_jet_pt", "ptcl_jet_eta", "ptcl_jet_phi",
            "ptcl_jet_m", "ptcl_jet_y", "hs_pid", "hs_status", "hs_px", "hs_py", "hs_pz", "hs_e", "w_nominal",
            "w_at1bt0", "w_at0bt1", "w_at1bt1"]


def _masks(ev, m_yy, sel):
    ev["win"] = sel & (m_yy > WIN[0]) & (m_yy < WIN[1])
    ev["sb"] = sel & (((m_yy > SB[0][0]) & (m_yy < SB[0][1])) | ((m_yy > SB[1][0]) & (m_yy < SB[1][1])))


def _finish(ev, key, a, nl, oo_cache, tag, workers):
    """weights, OO in the window (cached), observables."""
    w = PS.weights(a, key, samples.get(BASE[key])["br"], nl)
    if key == "signal":
        ev.update(E=w["E"], I=w["I"], O=w["O"])
    else:
        ev["w"] = w["B"]
    m = ev["win"] & np.isfinite(ev["j2_pt"]) & np.isfinite(ev["y2_pt"])
    r = OO.compute(ev, tag, oo_cache, mask=m, mode=OO_MODE, workers=workers, chunk=4000)
    for k in ("OO1_OL", "OO2_OL", "OO1_EFT", "OO2_EFT"):
        ev[k] = np.where(m, r[k], np.nan)
    ev["dphi"] = ev["dphi_jj"]
    ev["dphi_grp"] = np.where(np.isfinite(ev["dphi_grp"]), ev["dphi_grp"], ev["dphi_jj"])
    return ev


def reco(det, oo_cache, workers=8, keys=None):
    """det: 'nopu' or 'pu' (pileup_study variants nopu_jvteff / pu_jvt). keys: only these samples."""
    variant, suf = {"nopu": ("nopu_jvteff", ""), "pu": ("pu_jvt", "_pu")}[det]
    rng = np.random.default_rng(2929)

    def draws():                               # JVT draws of the default signal: one per reco jet
        import uproot
        p = PS.slim(DEFAULT_SIGNAL + suf)
        return 0 if p is None else int(ak.sum(ak.num(uproot.open(p)["Events"]["reco_jet_pt"].array())))
    out = {}
    for key, base in BASE.items():
        name = base + suf
        if keys is not None and key not in keys:
            continue
        if key != "signal" and BASE["signal"] != DEFAULT_SIGNAL and "_bkg" not in out:
            rng = out["_bkg"] = _bkg_rng(2929, draws)
        if PS.slim(name) is None:
            continue
        a, nl, _ = PS.read(name)
        ev = PS.build(a, variant, rng)
        ev["entry"] = np.arange(len(ev["m_yy"]))   # PS.read keeps every entry (all jobs): aligned with the slim
        _masks(ev, ev["m_yy"], ev["pass"])
        out[key] = _finish(ev, key, a, nl, oo_cache, f"{key}_{variant}_n{len(ev['m_yy'])}", workers)
        print(f"  reco_{det}: {key}: {int(ev['win'].sum())} window events", flush=True)
    out.pop("_bkg", None)
    return out


def _truth_events(a, level, key, rng):
    """event variables at particle or parton level from the slim arrays a (awkward)."""
    pad = lambda x, n: ak.to_numpy(ak.fill_none(ak.pad_none(x, n, clip=True), np.nan))  # noqa: E731
    P = [pad(a[f"ptcl_ph_{v}"], 2) for v in ("pt", "eta", "phi")]
    g1 = dict(pt=P[0][:, 0], eta=P[1][:, 0], phi=P[2][:, 0])
    g2 = dict(pt=P[0][:, 1], eta=P[1][:, 1], phi=P[2][:, 1])
    if level == "parton" and key in ("signal", "aajj", "vbf"):
        st, pid = a["hs_status"], abs(a["hs_pid"])
        part = (st == 23) & ((pid <= 5) | (pid == 21))
        px, py, pz, e = (a[f"hs_{c}"][part] for c in ("px", "py", "pz", "e"))
        jpt = np.hypot(px, py)
        jphi = np.arctan2(py, px)
        jeta = np.arcsinh(pz / np.maximum(jpt, 1e-9))
        jy = 0.5 * np.log((e + pz) / np.maximum(e - pz, 1e-9))
        jm = np.sqrt(np.maximum(e ** 2 - px ** 2 - py ** 2 - pz ** 2, 0))
        order = ak.argsort(jpt, ascending=False)
        jpt, jeta, jphi, jm, jy = (x[order] for x in (jpt, jeta, jphi, jm, jy))
    else:
        jpt, jeta, jphi, jm, jy = (a[f"ptcl_jet_{v}"] for v in ("pt", "eta", "phi", "m", "y"))
    keep = (jpt > 30) & (abs(jy) < 4.4)
    for g in (g1, g2):
        keep = keep & ~(np.hypot(jeta - g["eta"], (jphi - g["phi"] + np.pi) % (2 * np.pi) - np.pi) < 0.4)
    jpt, jeta, jphi, jm, jy = (x[keep] for x in (jpt, jeta, jphi, jm, jy))

    def lead(x, k):
        return ak.to_numpy(ak.fill_none(ak.pad_none(x, 3, clip=True), np.nan)[:, k])
    nj = ak.to_numpy(ak.num(jpt))
    ev = EV.compute(g1, g2, [dict(pt=lead(jpt, k), eta=lead(jeta, k), phi=lead(jphi, k), m=lead(jm, k)) for k in (0, 1)],
                    nj, ak.to_numpy(ak.sum(jpt, axis=1)), np.full(len(nj), np.nan), lead(jpt, 2))
    fw, bw = jy > ev["y_yy"], jy < ev["y_yy"]
    sx = lambda m: ak.to_numpy(ak.sum((jpt * np.cos(jphi))[m], axis=1))  # noqa: E731
    sy = lambda m: ak.to_numpy(ak.sum((jpt * np.sin(jphi))[m], axis=1))  # noqa: E731
    both = (ak.to_numpy(ak.sum(fw, axis=1)) > 0) & (ak.to_numpy(ak.sum(bw, axis=1)) > 0)
    ev["dphi_grp"] = np.where(both, EV.wrap(np.arctan2(sy(fw), sx(fw)) - np.arctan2(sy(bw), sx(bw))), np.nan)
    sel = (ak.to_numpy(a["ptcl_stage"]) >= 1) & (nj >= 2)
    _masks(ev, ev["m_yy"], sel)
    if "hs_status" in a.fields:     # the true number of outgoing hard partons (2 or 3 for the MLM samples)
        ev["n_parton"] = ak.to_numpy(ak.sum((a["hs_status"] == 23) & ((abs(a["hs_pid"]) <= 5) | (a["hs_pid"] == 21)), axis=1))
    return ev


def truth(level, oo_cache, workers=8, seed=1818, keys=None):
    """level: 'particle' or 'parton'. keys: only these samples (see reco)."""
    import uproot
    out = {}
    rng = np.random.default_rng(seed)

    def draws():                               # subsampling draws of the default signal: one per slim entry
        import uproot
        p = PS.slim(DEFAULT_SIGNAL)
        return 0 if (p is None or FRACTION["signal"] >= 1) else uproot.open(p)["Events"].num_entries
    for key, base in BASE.items():
        if keys is not None and key not in keys:
            continue
        if key != "signal" and BASE["signal"] != DEFAULT_SIGNAL and "_bkg" not in out:
            rng = out["_bkg"] = _bkg_rng(seed, draws)
        path = PS.slim(base)
        if path is None:
            continue
        f = uproot.open(path)
        t = f["Events"]
        br = [b for b in TRUTH_BR if b in t.keys()]
        a = t.arrays(br, library="ak")
        nl = int(f["Metadata"].arrays(["n_lhe"], library="np")["n_lhe"].sum())
        frac = FRACTION[key]
        entry = np.arange(len(a))
        if frac < 1:
            keep = rng.random(len(a)) < frac
            a, entry = a[keep], entry[keep]
            nl = int(round(nl * frac))           # weights / fraction: equivalent to N_LHE x fraction
        ev = _truth_events(a, level, key, rng)
        ev["entry"] = entry
        out[key] = _finish(ev, key, a, nl, oo_cache, f"{level}_{key}_n{len(ev['m_yy'])}_f{frac}", workers)
        print(f"  {level}: {key}: {int(ev['win'].sum())} window events (fraction {frac})", flush=True)
    out.pop("_bkg", None)
    return out
