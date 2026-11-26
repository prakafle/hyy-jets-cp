"""JES / JER (and pile-up twin) variations of FilterH_v2 slim chunks.

The reco jets are rescaled or smeared and every jet-derived slim quantity is recomputed as FilterH_v2.C does.
Photons are unchanged; only the 6 stored jets can be varied.

Uncertainties follow the public ATLAS PFlow numbers (arXiv:2007.02645):
  JES  delta = sqrt(0.01^2 + (1 GeV / pT)^2), plus 2% in quadrature for |eta| > 2.5; pT and mass scaled by (1 +- delta),
       fully correlated.
  JER  extra smearing sqrt((s + ds)^2 - s^2), s = the Delphes card resolution sqrt((N/pT)^2 + S^2/pT + C^2)
       (N = 3/5 GeV central/forward, S = 0.73, C = 0.03), ds = sqrt(0.005^2 + (0.28 GeV / pT)^2). The Gaussian numbers
       are a hash of (job_id, event_index, jet index, seed), so the loader and compute_oos.py smear identically.

Config: jet_syst: {mode: jes_up | jes_down | jer, seed: 1}  (absent = nominal).
"""
from typing import Dict

import awkward as ak
import numpy as np

MODES = ("jes_up", "jes_down", "jer", "identity", "pu")   # identity: closure test of the recomputation
JET_KEYS = ("pt", "eta", "y", "phi", "m")


def jes_delta(pt, eta):
    d = np.sqrt(0.01 ** 2 + (1.0 / np.maximum(pt, 1.0)) ** 2)
    return np.where(np.abs(eta) > 2.5, np.sqrt(d ** 2 + 0.02 ** 2), d)


def jer_extra(pt, eta):
    n = np.where(np.abs(eta) > 2.5, 5.0, 3.0)
    p = np.maximum(pt, 1.0)
    s = np.sqrt((n / p) ** 2 + 0.73 ** 2 / p + 0.03 ** 2)
    ds = np.sqrt(0.005 ** 2 + (0.28 / p) ** 2)
    return np.sqrt((s + ds) ** 2 - s ** 2)


def _splitmix(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return x ^ (x >> np.uint64(31))


def _gauss(job, evt, k, seed):
    """standard normal numbers from (job_id, event_index, jet index, seed), Box-Muller on two hashed uniforms."""
    with np.errstate(over="ignore"):
        key = (job.astype(np.uint64) * np.uint64(1000003) + evt.astype(np.uint64)) * np.uint64(97) + k.astype(np.uint64)
        key = key + np.uint64(seed) * np.uint64(0x632BE59BD9B4E019)
        h1 = _splitmix(key)
        h2 = _splitmix(h1 ^ np.uint64(0xD1B54A32D192ED03))
    u1 = ((h1 >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
    u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _first(a, k, fill=np.nan):
    return ak.to_numpy(ak.fill_none(ak.pad_none(a, k + 1, clip=True)[:, k], fill)).astype(np.float64)


def apply(chunk: Dict[str, ak.Array], jcfg: dict, path: str = "") -> Dict[str, ak.Array]:
    mode = jcfg["mode"]
    if mode == "pu":
        return apply_pu(chunk, jcfg, path)
    if mode not in MODES:
        raise ValueError(f"jet_syst.mode must be one of {MODES}, got {mode}")
    seed = int(jcfg.get("seed", 1))
    out = dict(chunk)
    pt, eta, phi, m = (chunk[f"reco_jet_{f}"] for f in ("pt", "eta", "phi", "m"))
    counts = ak.to_numpy(ak.num(pt))
    fpt, feta = ak.to_numpy(ak.flatten(pt)).astype(np.float64), ak.to_numpy(ak.flatten(eta)).astype(np.float64)
    if mode == "jer":
        job = np.repeat(ak.to_numpy(chunk["job_id"]).astype(np.int64), counts)
        evt = np.repeat(ak.to_numpy(chunk["event_index"]).astype(np.int64), counts)
        k = ak.to_numpy(ak.flatten(ak.local_index(pt)))
        fac = 1.0 + jer_extra(fpt, feta) * _gauss(job, evt, k, seed)
        fac = np.maximum(fac, 0.0)
    elif mode == "identity":
        fac = np.ones_like(fpt)
    else:
        sgn = 1.0 if mode == "jes_up" else -1.0
        fac = 1.0 + sgn * jes_delta(fpt, feta)
    fac = ak.unflatten(fac, counts)
    pt2, m2 = pt * fac, m * fac
    # rapidity from (pT, eta, m): E = sqrt(m^2 + pT^2 cosh^2 eta), pz = pT sinh eta
    E = np.sqrt(m2 ** 2 + (pt2 * np.cosh(eta)) ** 2)
    pz = pt2 * np.sinh(eta)
    y2 = 0.5 * np.log((E + pz) / np.maximum(E - pz, 1e-12))
    order = ak.argsort(pt2, axis=1, ascending=False)
    for f in chunk:
        if f.startswith("reco_jet_"):
            out[f] = chunk[f][order]
    out["reco_jet_pt"], out["reco_jet_m"], out["reco_jet_y"] = pt2[order], m2[order], y2[order]
    if "reco_nj30" in chunk:      # prompt-photon samples; the gamma + jets fake chunks (io/fakes.py) rebuild everything from the jets
        _recompute_hl(out, chunk)
    return out


def _recompute_hl(out, nom):
    pt, eta, y, phi, m = (out[f"reco_jet_{f}"] for f in JET_KEYS)
    ay = np.abs(y)
    in_y = ay < 4.4
    j30 = in_y & (pt > 30)
    n30_stored_nom = ak.to_numpy(ak.sum((np.abs(nom["reco_jet_y"]) < 4.4) & (nom["reco_jet_pt"] > 30), axis=1))
    n25_stored_nom = ak.to_numpy(ak.sum((np.abs(nom["reco_jet_y"]) < 4.4) & (nom["reco_jet_pt"] > 25), axis=1))
    n30 = ak.to_numpy(ak.sum(j30, axis=1))
    n25 = ak.to_numpy(ak.sum(in_y & (pt > 25), axis=1))
    nj30_nom = ak.to_numpy(nom["reco_nj30"]).astype(np.int64)
    nj25_nom = ak.to_numpy(nom["reco_nj25"]).astype(np.int64)
    nj30 = n30 + np.maximum(nj30_nom - n30_stored_nom, 0)       # jets beyond the 6 stored ones: unchanged
    nj25 = n25 + np.maximum(nj25_nom - n25_stored_nom, 0)
    jpt, jeta, jphi, jy, jm = pt[j30], eta[j30], phi[j30], y[j30], m[j30]
    ht30 = ak.to_numpy(ak.sum(jpt, axis=1)).astype(np.float64)
    # photons (massless, the two leading acceptance photons)
    gpt, geta, gphi = (out[f"reco_ph_{f}"] for f in ("pt", "eta", "phi"))
    g = [[_first(a, k) for a in (gpt, geta, gphi)] for k in (0, 1)]
    # min dR(j30, photon)
    dr = []
    for (p_, e_, f_) in g:
        dr.append(ak.min(np.sqrt((jeta - e_) ** 2 + _wrap(jphi - f_) ** 2), axis=1))
    min_dr = np.minimum(ak.to_numpy(ak.fill_none(dr[0], 999.0)), ak.to_numpy(ak.fill_none(dr[1], 999.0)))
    min_dr = np.where(nj30 >= 1, min_dr, -999.0)

    def p4(ptv, etav, phiv, mv):
        return (np.sqrt(mv ** 2 + (ptv * np.cosh(etav)) ** 2), ptv * np.cos(phiv), ptv * np.sin(phiv), ptv * np.sinh(etav))

    a = p4(_first(jpt, 0), _first(jeta, 0), _first(jphi, 0), _first(jm, 0))
    b = p4(_first(jpt, 1), _first(jeta, 1), _first(jphi, 1), _first(jm, 1))
    ya, yb = _first(jy, 0), _first(jy, 1)
    phia, phib = _first(jphi, 0), _first(jphi, 1)
    jj = [a[i] + b[i] for i in range(4)]
    yy = [0.0, 0.0, 0.0, 0.0]
    for (p_, e_, f_) in g:
        q = p4(p_, e_, f_, 0.0)
        yy = [yy[i] + q[i] for i in range(4)]

    def mass(v):
        return np.sqrt(np.maximum(v[0] ** 2 - v[1] ** 2 - v[2] ** 2 - v[3] ** 2, 0.0))

    two = nj30 >= 2
    with np.errstate(invalid="ignore", divide="ignore"):
        m_jj = mass(jj)
        dy_jj = np.abs(ya - yb)
        deta_jj = np.abs(_first(jeta, 0) - _first(jeta, 1))
        dphi_jj = np.where(ya > yb, _wrap(phia - phib), _wrap(phib - phia))
        y_yy = ak.to_numpy(out["reco_y_yy"]).astype(np.float64)
        fwd = jy > y_yy
        bwd = jy < y_yy
        fx, fy = ak.to_numpy(ak.sum((jpt * np.cos(jphi))[fwd], axis=1)), ak.to_numpy(ak.sum((jpt * np.sin(jphi))[fwd], axis=1))
        bx, by = ak.to_numpy(ak.sum((jpt * np.cos(jphi))[bwd], axis=1)), ak.to_numpy(ak.sum((jpt * np.sin(jphi))[bwd], axis=1))
        nf, nb = ak.to_numpy(ak.sum(fwd, axis=1)), ak.to_numpy(ak.sum(bwd, axis=1))
        both = (nf > 0) & (nb > 0)
        grp = np.where(both, _wrap(np.arctan2(fy, fx) - np.arctan2(by, bx)), -999.0)
        grpfb = np.where(both, grp, dphi_jj)
        dphi_yy_jj = np.abs(_wrap(np.arctan2(yy[2], yy[1]) - np.arctan2(jj[2], jj[1])))
        tot = [yy[i] + jj[i] for i in range(4)]
        pt_yyjj = np.hypot(tot[1], tot[2])
        m_yyjj = mass(tot)
        zepp = y_yy - 0.5 * (ya + yb)
        y3 = _first(jy, 2)
        j3_pt = np.where(nj30 >= 3, _first(jpt, 2), -999.0)
        j3_zepp = np.where(nj30 >= 3, (y3 - 0.5 * (ya + yb)) / np.maximum(dy_jj, 1e-6), -999.0)
    for name, val in (("m_jj", m_jj), ("dy_jj", dy_jj), ("deta_jj", deta_jj), ("dphi_jj", dphi_jj),
                      ("dphi_jj_grp", grp), ("dphi_jj_grpfb", grpfb), ("dphi_yy_jj", dphi_yy_jj), ("pt_yyjj", pt_yyjj),
                      ("m_yyjj", m_yyjj), ("zepp", zepp)):
        if f"reco_{name}" in out:
            out[f"reco_{name}"] = np.where(two, val, -999.0).astype(np.float32)
    for name, val in (("nj_fwd", nf), ("nj_bwd", nb)):
        if f"reco_{name}" in out:
            out[f"reco_{name}"] = np.where(two, val, -1).astype(np.int32)
    # events with more than the 6 stored jets above 30 GeV: add the unstored jets' H_T; the quantities that need every
    # jet (grouped dphi, forward/backward counts, min dR) keep their nominal value (0.03-0.14% of the selected events)
    extra = nj30_nom > n30_stored_nom
    if extra.any():
        ht_stored_nom = ak.to_numpy(ak.sum(nom["reco_jet_pt"][(np.abs(nom["reco_jet_y"]) < 4.4) & (nom["reco_jet_pt"] > 30)],
                                           axis=1)).astype(np.float64)
        ht30 = np.where(extra, ht30 + ak.to_numpy(nom["reco_ht30"]).astype(np.float64) - ht_stored_nom, ht30)
        min_dr = np.where(extra, ak.to_numpy(nom["reco_min_dr_yj"]).astype(np.float64), min_dr)
        for name in ("dphi_jj_grp", "dphi_jj_grpfb", "nj_fwd", "nj_bwd"):
            if f"reco_{name}" in out:
                out[f"reco_{name}"] = np.where(extra, ak.to_numpy(nom[f"reco_{name}"]), out[f"reco_{name}"])
    out["reco_j3_pt"] = j3_pt.astype(np.float32)
    out["reco_j3_zepp"] = j3_zepp.astype(np.float32)
    out["reco_ht30"] = ht30.astype(np.float32)
    out["reco_min_dr_yj"] = min_dr.astype(np.float32)
    out["reco_nj30"] = nj30.astype(np.int32)
    out["reco_nj25"] = nj25.astype(np.int32)
    stage = ak.to_numpy(out["reco_stage"]).astype(np.int32)
    stage = np.where(stage >= 3, np.where(nj30 >= 2, 4, 3), stage)
    out["reco_stage"] = stage
    out["pass_reco"] = stage == 4


# ------------------------------------------------------------------------------------------------ pile-up
# mode "pu": the reco jets of an event are replaced by those of its pile-up twin (the *_pu samples re-shower the same LHE
# events with the same Pythia seeds), re-pointed from the hard-scatter vertex (analysis/vertex_correction.py) and
# JVT / fJVT filtered (central: ChargedEnergyFraction > 0.080; forward: truth-labelled hard-scatter / pile-up jets kept
# with probability 0.85 / 0.40). The photons stay those of the no-pile-up event, since the pile-up card double-counts
# pile-up energy on top of the tuned photon resolution. Events without a twin get reco_stage 0, so weights must be
# rescaled by N_LHE(all jobs) / N_LHE(twin jobs).  jet_syst: {mode: pu, twins: {nominal_file: pu_file}, self: [pu_file]}
# Files listed in `self` (pile-up samples without a twin) keep their own re-pointed, JVT-filtered jets and photons.
# Twin jets within dR < 0.4 of the no-pile-up photons are removed: the pile-up slim only cleans jets around photons
# that pass its own selection, so otherwise photons can show up as jets.
_PU_CACHE = {}
_JVT_CUT, _CEN_ETA, _CEN_PT, _FWD_ETA0, _FWD_ETA1, _FWD_PT = 0.080, 2.4, 60.0, 2.5, 4.5, 120.0
_FJVT_HS, _FJVT_PU = 0.85, 0.40


def _pu_table(pu_path):
    if pu_path in _PU_CACHE:
        return _PU_CACHE[pu_path]
    import uproot
    br = (["job_id", "event_index", "reco_ph_eta", "reco_ph_phi", "ptcl_ph_eta", "ptcl_ph_phi",
           "gen_jet_pt", "gen_jet_eta", "gen_jet_phi"] + [f"reco_jet_{f}" for f in _jet_fields()])
    with uproot.open(pu_path) as fh:
        a = fh["Events"].arrays(br, library="ak")
    key = ak.to_numpy(a["job_id"]).astype(np.int64) * 10_000_000 + ak.to_numpy(a["event_index"]).astype(np.int64)
    order = np.argsort(key)
    _PU_CACHE[pu_path] = (key[order], a[order])
    return _PU_CACHE[pu_path]


def _jet_fields():
    from .v2 import JET_FIELDS
    return JET_FIELDS


def _pu_jets(a, job, evt, seed):
    """vertex-corrected, JVT-filtered jets of the pile-up events `a` (awkward record array) -> dict of jagged arrays."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "analysis"))
    import vertex_correction as VC
    _, jeta_pv, _ = VC.correct(a)
    pt, eta_det, phi, m = a["reco_jet_pt"], a["reco_jet_eta"], a["reco_jet_phi"], a["reco_jet_m"]
    # truth label: pile-up = no GenJet with pT > 4 GeV within dR < 0.6 (GenJets point from the true vertex)
    gsel = a["gen_jet_pt"] > 4.0
    pairs = ak.cartesian([ak.zip({"e": jeta_pv, "p": phi}), ak.zip({"e": a["gen_jet_eta"][gsel], "p": a["gen_jet_phi"][gsel]})],
                         nested=True)
    d = np.hypot(pairs["0"]["e"] - pairs["1"]["e"], (pairs["0"]["p"] - pairs["1"]["p"] + np.pi) % (2 * np.pi) - np.pi)
    is_pu = ak.fill_none(ak.min(d, axis=2), 9.0) > 0.6
    aeta = abs(eta_det)
    cen = (aeta < _CEN_ETA) & (pt < _CEN_PT)
    fwd = (aeta > _FWD_ETA0) & (aeta < _FWD_ETA1) & (pt < _FWD_PT)
    counts = ak.to_numpy(ak.num(pt))
    k = ak.to_numpy(ak.flatten(ak.local_index(pt)))
    g = _gauss(np.repeat(job, counts), np.repeat(evt, counts), k, seed + 7)
    u = ak.unflatten(0.5 * (1.0 + _erf(g / np.sqrt(2.0))), counts)            # uniform from the hashed normal
    keep = (~cen | (a["reco_jet_cef"] > _JVT_CUT)) & (~fwd | (u < ak.where(is_pu, _FJVT_PU, _FJVT_HS)))
    out = {f: a[f"reco_jet_{f}"][keep] for f in _jet_fields()}
    out["eta"] = jeta_pv[keep]
    E = np.sqrt(out["m"] ** 2 + (out["pt"] * np.cosh(out["eta"])) ** 2)
    pz = out["pt"] * np.sinh(out["eta"])
    out["y"] = 0.5 * np.log((E + pz) / np.maximum(E - pz, 1e-12))
    return out


def _erf(x):
    from scipy.special import erf
    return erf(x)


PU_SELF_BRANCHES = ("ptcl_ph_eta", "ptcl_ph_phi", "gen_jet_pt", "gen_jet_eta", "gen_jet_phi")
PU_TWIN_BRANCHES = ("reco_ph_eta", "reco_ph_phi")     # the no-pile-up photons, for the overlap removal of the twin jets
_OR_DR = 0.4


def extra_branches(jcfg, path):
    """branches the loader must read in addition for this file (the self-corrected pile-up samples)."""
    import os
    if jcfg and jcfg.get("mode") == "pu":
        if os.path.basename(path) in jcfg.get("self", []):
            return list(PU_SELF_BRANCHES)
        return list(PU_TWIN_BRANCHES)
    return []


def _overlap_remove(jets, ph_eta, ph_phi):
    """drop the jets within dR < 0.4 of either of the two leading photons (ph_*: jagged per-event photon arrays)."""
    geta = ak.fill_none(ak.pad_none(ph_eta, 2, clip=True), 99.0)
    gphi = ak.fill_none(ak.pad_none(ph_phi, 2, clip=True), 0.0)
    keep = None
    for i in (0, 1):
        d = np.hypot(jets["eta"] - geta[:, i], (jets["phi"] - gphi[:, i] + np.pi) % (2 * np.pi) - np.pi)
        keep = (d > _OR_DR) if keep is None else (keep & (d > _OR_DR))
    return {f: v[keep] for f, v in jets.items()}


def apply_pu(chunk, jcfg, path):
    import os
    base = os.path.basename(path)
    seed = int(jcfg.get("seed", 1))
    out = dict(chunk)
    job = ak.to_numpy(chunk["job_id"]).astype(np.int64)
    evt = ak.to_numpy(chunk["event_index"]).astype(np.int64)
    if base in jcfg.get("self", []):
        a = ak.zip({k: chunk[k] for k in chunk if k.startswith(("reco_jet_", "reco_ph_", "ptcl_ph_", "gen_jet_"))},
                   depth_limit=1)
        jets = _pu_jets(a, job, evt, seed)
    else:
        pu_file = jcfg["twins"].get(base)
        if pu_file is None:
            return chunk
        keys, a = _pu_table(os.path.join(os.path.dirname(path), pu_file))
        k = job * 10_000_000 + evt
        pos = np.clip(np.searchsorted(keys, k), 0, len(keys) - 1)
        found = keys[pos] == k
        a = a[pos]
        jets = _overlap_remove(_pu_jets(a, job, evt, seed), chunk["reco_ph_eta"], chunk["reco_ph_phi"])
        stage = ak.to_numpy(chunk["reco_stage"]).astype(np.int32)
        out["reco_stage"] = np.where(found, stage, 0)
    order = ak.argsort(jets["pt"], axis=1, ascending=False)
    for f in _jet_fields():
        out[f"reco_jet_{f}"] = jets[f][order]
    nom = dict(out)
    # every stored pile-up jet is used (pT > 20 GeV, |eta| < 5): no 'beyond the 6 stored jets' correction
    nom["reco_nj30"] = ak.to_numpy(ak.sum((np.abs(out["reco_jet_y"]) < 4.4) & (out["reco_jet_pt"] > 30), axis=1))
    nom["reco_nj25"] = ak.to_numpy(ak.sum((np.abs(out["reco_jet_y"]) < 4.4) & (out["reco_jet_pt"] > 25), axis=1))
    _recompute_hl(out, nom)
    if base not in jcfg.get("self", []):
        out["reco_stage"] = np.where(found, out["reco_stage"], 0)
        out["pass_reco"] = out["reco_stage"] == 4
    return out
