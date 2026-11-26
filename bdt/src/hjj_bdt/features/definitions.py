"""Analysis features. A feature is a function of an EventView decorated with @feature("name");
generator-level quantities carry truth=True."""
from __future__ import annotations

import awkward as ak
import numpy as np

from ..physics import kinematics as kin
from .registry import PAD, V2, feature, register

LEGACY = ("legacy",)

# --------------------------------------------------------------------------
# Diphoton (Higgs candidate)
# --------------------------------------------------------------------------
for _name, _key in [("h_e", "e"), ("h_eta", "eta"), ("h_phi", "phi"), ("h_pT", "pt"), ("h_m", "m")]:
    register(_name, (lambda k: lambda ev: ev.h[k])(_key), description=f"diphoton {_key}")

# --------------------------------------------------------------------------
# Photons and jets (leading two after ordering)
# --------------------------------------------------------------------------
for _obj, _label, _fields in [
    ("a1", "phot1", {"pT": "pt", "eta": "eta", "phi": "phi", "e": "e"}),
    ("a2", "phot2", {"pT": "pt", "eta": "eta", "phi": "phi", "e": "e"}),
    ("j1", "j1", {"pT": "pt", "eta": "eta", "phi": "phi", "m": "m", "e": "e"}),
    ("j2", "j2", {"pT": "pt", "eta": "eta", "phi": "phi", "m": "m", "e": "e"}),
]:
    for _suffix, _key in _fields.items():
        register(f"{_label}_{_suffix}", (lambda o, k: lambda ev: getattr(ev, o)[k])(_obj, _key))


@feature("N_j", description="number of selected jets")
def N_j(ev):
    return ev.flat("N_j")


# --------------------------------------------------------------------------
# Photon relations
# --------------------------------------------------------------------------
@feature("deta_a1a2")
def deta_a1a2(ev):
    return ev.a1["eta"] - ev.a2["eta"]


@feature("dphi_a1a2")
def dphi_a1a2(ev):
    return kin.delta_phi(ev.a1["phi"], ev.a2["phi"])


@feature("phot1_pT_by_phot2_pT")
def phot1_pT_by_phot2_pT(ev):
    return ev.a1["pt"] / ev.a2["pt"]


@feature("relpT_a1", description="pT(a1) / m_yy")
def relpT_a1(ev):
    return ev.a1["pt"] / ev.h["m"]


@feature("relpT_a2", description="pT(a2) / m_yy")
def relpT_a2(ev):
    return ev.a2["pt"] / ev.h["m"]


# --------------------------------------------------------------------------
# Jet, photon-jet and jet-Higgs relations
# --------------------------------------------------------------------------
def _deta(o1, o2):
    return lambda ev: getattr(ev, o1)["eta"] - getattr(ev, o2)["eta"]


def _dphi(o1, o2):
    return lambda ev: kin.delta_phi(getattr(ev, o1)["phi"], getattr(ev, o2)["phi"])


for _o1, _o2 in [("j1", "j2"), ("j1", "a1"), ("j1", "a2"), ("j2", "a1"), ("j2", "a2"), ("j1", "h"), ("j2", "h")]:
    register(f"deta_{_o1}{_o2}", _deta(_o1, _o2))
    register(f"dphi_{_o1}{_o2}", _dphi(_o1, _o2))


@feature("deltaR_j1j2")
def deltaR_j1j2(ev):
    return kin.delta_r(ev.j1["eta"], ev.j1["phi"], ev.j2["eta"], ev.j2["phi"])


@feature("min_deltaR_aj", description="min DeltaR between the leading two photons and the leading two jets")
def min_deltaR_aj(ev):
    drs = [kin.delta_r(a["eta"], a["phi"], j["eta"], j["phi"]) for a in (ev.a1, ev.a2) for j in (ev.j1, ev.j2)]
    return np.minimum.reduce(drs)


@feature("zeppenfeld_var", description="y_H - (eta_j1 + eta_j2)/2")
def zeppenfeld_var(ev):
    return ev.h["eta"] - 0.5 * (ev.j1["eta"] + ev.j2["eta"])


@feature("m_jj")
def m_jj(ev):
    return ev.jj["m"]


@feature("dphi_jj_h", description="Delta phi between the dijet and diphoton systems")
def dphi_jj_h(ev):
    return kin.delta_phi(ev.jj["phi"], ev.h["phi"])


@feature("pTt_yy")
def pTt_yy(ev):
    return kin.pTt(ev.a1["pt"], ev.a1["phi"], ev.a2["pt"], ev.a2["phi"])


@feature("rel_pTt_yy")
def rel_pTt_yy(ev):
    return pTt_yy(ev) / ev.h["m"]


@feature("cosTS_yy_jj", description="cos(theta*) of the diphoton in the (yy + jj) rest frame")
def cosTS_yy_jj(ev):
    h, jj = ev.h, ev.jj
    return kin.cos_theta_star(h["px"], h["py"], h["pz"], h["e"], jj["px"], jj["py"], jj["pz"], jj["e"])


@feature("dphi_jj_signed_eta",
         description="signed Delta phi (forward - backward jet) using the most forward/backward selected jets")
def dphi_jj_signed_eta(ev):
    eta, phi = ev.data["jet_eta"], ev.data["jet_phi"]
    order = ak.argsort(eta, axis=1)
    eta_s, phi_s = eta[order], phi[order]
    return kin.signed_dphi_eta_ordered(
        ak.to_numpy(eta_s[:, 0]), ak.to_numpy(phi_s[:, 0]),
        ak.to_numpy(eta_s[:, -1]), ak.to_numpy(phi_s[:, -1]),
    )


# --------------------------------------------------------------------------
# Truth-level (spectators only; never training inputs)
# --------------------------------------------------------------------------
_TRUTH_COLLECTIONS = {
    "incoming": ("pid", "pt", "eta", "phi"),
    "hsjet": ("pid", "pt", "eta", "phi", "m"),
    "hphot": ("pid", "pt", "eta", "phi", "e"),
}
for _coll, _fields in _TRUTH_COLLECTIONS.items():
    for _f in _fields:
        for _i in (0, 1):
            register(f"{_coll}_{_f}{_i + 1}",
                     (lambda c, f, i: lambda ev: ev.nth(f"{c}_{f}", i, pad=PAD))(_coll, _f, _i),
                     truth=True, formats=LEGACY)

for _f in ("pid", "pt", "eta", "phi", "m"):
    register(f"higgs_{_f}", (lambda f: lambda ev: ev.flat(f"higgs_{f}"))(_f), truth=True, formats=LEGACY)


@feature("hs_dphi_jj", truth=True, formats=LEGACY, description="Delta phi between the two hard-scatter partons")
def hs_dphi_jj(ev):
    return kin.delta_phi(ev.nth("hsjet_phi", 0, PAD), ev.nth("hsjet_phi", 1, PAD))


@feature("hs_dphi_jj_signed_eta", truth=True, formats=LEGACY,
         description="signed Delta phi (forward - backward) of hard-scatter partons")
def hs_dphi_jj_signed_eta(ev):
    return kin.signed_dphi_eta_ordered(
        ev.nth("hsjet_eta", 0, PAD), ev.nth("hsjet_phi", 0, PAD),
        ev.nth("hsjet_eta", 1, PAD), ev.nth("hsjet_phi", 1, PAD),
    )


# --------------------------------------------------------------------------
# FilterH_v2 only (input.format: v2)
# --------------------------------------------------------------------------
# Jet substructure of the two leading analysis jets. Reco values come from Delphes:
#   ncharged / nneutral: charged / neutral particle-flow constituents (no tracks beyond |eta| 2.5)
#   cef: charged energy fraction; ptd = sqrt(sum pT^2) / sum pT; girth = Delphes MeanSqDeltaR
#   (pT^2-weighted <dR^2>); fracpt<k>: pT fraction in the ring 0.1k < dR < 0.1(k+1).
# ptd, girth and fracpt need the PileUpJetID module in the Delphes card; productions without it
# have them == 0 for every jet (the loader warns about constant training features).
_SUBSTRUCTURE = {
    "ncharged": "number of charged constituents",
    "nneutral": "number of neutral constituents",
    "ptd": "pT_D = sqrt(sum pT^2) / sum pT of the constituents",
    "girth": "pT^2-weighted mean dR^2 of the constituents (Delphes MeanSqDeltaR)",
    "cef": "charged energy fraction",
    "btag": "Delphes b-tag bit",
    **{f"fracpt{k}": f"pT fraction in the ring {0.1 * k:.1f} < dR < {0.1 * (k + 1):.1f}" for k in range(5)},
}
for _i in (0, 1):
    for _f, _d in _SUBSTRUCTURE.items():
        register(f"j{_i + 1}_{_f}", (lambda f, i: lambda ev: ev.nth(f"jet_{f}", i).astype(np.float64))(_f, _i),
                 description=f"leading jet {_i + 1}: {_d}", formats=V2)
    register(f"j{_i + 1}_flavor", (lambda i: lambda ev: ev.nth("jet_flavor", i).astype(np.float64))(_i), truth=True,
             description=f"leading jet {_i + 1}: truth flavour label (Delphes JetFlavorAssociation)", formats=V2)

# FilterH_v2 high-level reco variables (identical definitions at reco and particle level)
for _name, _branch, _d in [
    ("j3_pT", "reco_j3_pt", "pT of the third analysis jet (-999 if none)"),
    ("j3_zepp", "reco_j3_zepp", "(y_j3 - (y_j1 + y_j2)/2) / |dy_jj| (-999 if none)"),
    ("HT30", "reco_ht30", "scalar sum of analysis-jet pT"),
    ("pT_yyjj", "reco_pt_yyjj", "pT of the diphoton + dijet system"),
    ("m_yyjj", "reco_m_yyjj", "mass of the diphoton + dijet system"),
    ("dy_jj", "reco_dy_jj", "|y_j1 - y_j2|"),
    ("zepp_y", "reco_zepp", "y_yy - (y_j1 + y_j2)/2 (rapidity-based Zeppenfeld)"),
    ("costs_CS", "reco_costs_yy", "|cos theta*| of the diphoton, Collins-Soper frame (HGam)"),
    ("pTt_yy_v2", "reco_ptt_yy", "diphoton pT_t (HGam definition)"),
    ("dphi_jj_signed", "reco_dphi_jj",
     "signed Delta phi_jj: two leading-pT jets ordered in rapidity, phi(forward) - phi(backward) (paper)"),
]:
    register(_name, (lambda b: lambda ev: ev.flat(b).astype(np.float64))(_branch), description=_d, formats=V2)

def _grouped_jets(ev):
    """Grouped jet system: forward (y > y_yy) and backward (y < y_yy) jets as vector pT sums.
    Returns (pT_fwd, px_fwd, py_fwd, pT_bwd, px_bwd, py_bwd, has_both) — all as numpy arrays.
    Only 6 jets per event are stored, so for events with many jets the FilterH_v2 branch is exact and this is not."""
    pt, y, phi = ev.data["jet_pt"], ev.data["jet_y"], ev.data["jet_phi"]
    yh = ak.Array(ev.flat("reco_y_yy"))

    def side_vectors(m):
        px = ak.to_numpy(ak.sum(ak.where(m, pt * np.cos(phi), 0), axis=1))
        py = ak.to_numpy(ak.sum(ak.where(m, pt * np.sin(phi), 0), axis=1))
        pt_sum = np.hypot(px, py)
        has_jets = ak.to_numpy(ak.sum(m, axis=1)) > 0
        return pt_sum, px, py, has_jets

    pt_f, px_f, py_f, hf = side_vectors(y > yh)
    pt_b, px_b, py_b, hb = side_vectors(y < yh)
    both = hf & hb

    return pt_f, px_f, py_f, pt_b, px_b, py_b, both


def _grouped_dphi(ev):
    """Grouped signed dphi_jj from the analysis jets (FilterH_v2 HighLevel definition): jets with y > y_yy vs
    y < y_yy, phi of the vector pT sums. Returns (dphi or NaN, has a jet on each side). Only 6 jets per event
    are stored, so for events with more jets the FilterH_v2 branch is exact and this is not."""
    pt_f, px_f, py_f, pt_b, px_b, py_b, both = _grouped_jets(ev)
    pf = np.arctan2(py_f, px_f)
    pb = np.arctan2(py_b, px_b)
    return np.where(both, (pf - pb + np.pi) % (2 * np.pi) - np.pi, np.nan), both


@feature("dphi_jj_grp", formats=V2, description="grouped signed Delta phi_jj: vector pT sums of the jets forward / "
         "backward of y_yy (Klaemke-Zeppenfeld); -999 without a jet on each side (reco_dphi_jj_grp, else from jets)")
def dphi_jj_grp(ev):
    if "reco_dphi_jj_grp" in ev.data:
        return ev.flat("reco_dphi_jj_grp").astype(np.float64)
    g, both = _grouped_dphi(ev)
    return np.where(both, g, PAD)


@feature("dphi_jj_grpfb", formats=V2, description="grouped signed Delta phi_jj, falling back to the two-leading-jet "
         "definition without a jet on each side of y_yy (reco_dphi_jj_grpfb, else from jets)")
def dphi_jj_grpfb(ev):
    if "reco_dphi_jj_grpfb" in ev.data:
        return ev.flat("reco_dphi_jj_grpfb").astype(np.float64)
    g, both = _grouped_dphi(ev)
    return np.where(both, g, ev.flat("reco_dphi_jj").astype(np.float64))


@feature("m_jj_grp", formats=V2, description="invariant mass of the grouped jet systems (forward and backward pT "
         "sums relative to y_yy); -999 if fewer than 1 jet on each side")
def m_jj_grp(ev):
    """Invariant mass from forward + backward jet system 4-vectors."""
    pt_f, px_f, py_f, pt_b, px_b, py_b, both = _grouped_jets(ev)
    # pz of each group from its pT-weighted mean eta
    if "jet_eta" in ev.data:
        eta, y = ev.data["jet_eta"], ev.data["jet_y"]
        yh = ak.Array(ev.flat("reco_y_yy"))
        def pz_sum(m):
            pt_sum, _ = ak.to_numpy(ak.sum(ak.where(m, ev.data["jet_pt"], 0), axis=1)), 0
            eta_mean = ak.to_numpy(ak.sum(ak.where(m, ev.data["jet_eta"] * ev.data["jet_pt"], 0), axis=1))
            eta_mean = np.divide(eta_mean, pt_sum, where=(pt_sum > 0), out=np.zeros_like(pt_sum))
            pz = pt_sum * np.sinh(eta_mean)
            return pz
        pz_f = pz_sum(y > yh)
        pz_b = pz_sum(y < yh)
        px_sum = px_f + px_b
        py_sum = py_f + py_b
        pt_sum = np.hypot(px_sum, py_sum)
        pz_sum = pz_f + pz_b
        e_sum = np.hypot(np.hypot(px_sum, py_sum), pz_sum)
        m2 = e_sum**2 - px_sum**2 - py_sum**2 - pz_sum**2
        m = np.sqrt(np.maximum(m2, 0))
        return np.where(both, m, PAD)
    else:
        # no jet eta: transverse mass
        px_sum = px_f + px_b
        py_sum = py_f + py_b
        pt_sum = np.hypot(px_sum, py_sum)
        m_t2 = (pt_f + pt_b)**2 - pt_sum**2
        return np.where(both, np.sqrt(np.maximum(m_t2, 0)), PAD)


@feature("pt_jj_grp", formats=V2, description="pT of the grouped jet system (vector pT sum of forward + backward jets); "
         "-999 if fewer than 1 jet on each side")
def pt_jj_grp(ev):
    """pT of the combined grouped jet system."""
    pt_f, px_f, py_f, pt_b, px_b, py_b, both = _grouped_jets(ev)
    px_sum = px_f + px_b
    py_sum = py_f + py_b
    pt_sum = np.hypot(px_sum, py_sum)
    return np.where(both, pt_sum, PAD)


# --------------------------------------------------------------------------
# Topology
# --------------------------------------------------------------------------

@feature("asymmetry_jj", formats=V2, description="pT asymmetry (|pT_j1 - pT_j2| / (pT_j1 + pT_j2)); "
         "high for unbalanced jets (background-like)")
def asymmetry_jj(ev):
    """pT asymmetry between the two leading jets."""
    j1_pt = ev.nth("reco_jet_pt", 0)
    j2_pt = ev.nth("reco_jet_pt", 1)
    pt_sum = j1_pt + j2_pt
    return np.abs(j1_pt - j2_pt) / np.maximum(pt_sum, 1e-6)


@feature("pt_balance_yyjj", formats=V2, description="pT balance: pT_jj / (pT_yy + pT_jj); "
         "high imbalance (near 0 or 1) suggests unbalanced production")
def pt_balance_yyjj(ev):
    """Kept for old models only: reads the diphoton pTt where pT_yyjj was meant, so it is NaN for most
    events. Use pt_balance_yyjj_fixed."""
    pt_yy = ev.flat("reco_pt_yy")
    pt_yyjj = ev.flat("reco_ptt_yy")  # transverse pT of H + jj
    pt_jj = np.sqrt(pt_yyjj**2 - pt_yy**2 + 1e-6)  # approximate pT_jj
    pt_total = pt_yy + pt_jj
    return np.minimum(pt_jj, pt_yy) / np.maximum(pt_total, 1e-6)


@feature("centrality_yy", formats=V2, description="rapidity distance |y_yy - (y_j1 + y_j2)/2|; "
         "small = photons central w.r.t. jets (ggF-like), large = forward photons (VBF-like)")
def centrality_yy(ev):
    """How central are the photons relative to the jets in rapidity."""
    y_yy = ev.flat("reco_y_yy")
    y_j1 = ev.nth("reco_jet_y", 0)
    y_j2 = ev.nth("reco_jet_y", 1)
    y_j_avg = 0.5 * (y_j1 + y_j2)
    return np.abs(y_yy - y_j_avg)


@feature("has_jet3", formats=V2, description="binary: event has >= 3 analysis jets (pT > 30, |y| < 4.4)")
def has_jet3(ev):
    """Extra jet activity; background has more jets."""
    nj = ev.flat("reco_nj30")
    return (nj >= 3).astype(np.float64)


@feature("pt_ratio_j1j2", formats=V2, description="min(pT_j1, pT_j2) / max(pT_j1, pT_j2); "
         "close to 1 = balanced jets, near 0 = one jet dominates")
def pt_ratio_j1j2(ev):
    """pT ratio of the two leading jets."""
    j1_pt = ev.nth("reco_jet_pt", 0)
    j2_pt = ev.nth("reco_jet_pt", 1)
    return np.minimum(j1_pt, j2_pt) / np.maximum(j1_pt, j2_pt + 1e-6)


@feature("eta_spread_j", formats=V2, description="|eta_j1 - eta_j2|; "
         "forward-backward jets (VBF) have large spread")
def eta_spread_j(ev):
    """Pseudo-rapidity spread between the two leading jets."""
    j1_eta = ev.nth("reco_jet_eta", 0)
    j2_eta = ev.nth("reco_jet_eta", 1)
    return np.abs(j1_eta - j2_eta)


@feature("activity_ratio", formats=V2, description="HT30 / pT_yyjj; "
         "high = soft activity, low = collimated (ggF-like)")
def activity_ratio(ev):
    """Kept for old models only: the denominator is the diphoton pTt, not pT_yyjj. Use activity_ratio_fixed."""
    ht30 = ev.flat("reco_ht30")
    pt_yyjj = ev.flat("reco_ptt_yy")
    return ht30 / np.maximum(pt_yyjj, 1e-6)


# truth / generator level (spectators only)
for _name, _branch, _d in [
    ("ptcl_dphi_jj", "ptcl_dphi_jj", "particle-level signed Delta phi_jj (paper convention; -999 if not defined)"),
    ("oo1_rwgt", "oo1_rwgt", "LO truth optimal observable w_int / w_even (signal slims only)"),
    ("oo2_rwgt", "oo2_rwgt", "LO truth optimal observable w_odd / w_even (signal slims only)"),
    ("lhe_npartons", "lhe_npartons", "number of outgoing status-23 partons"),
]:
    register(_name, (lambda b: lambda ev: ev.flat_or_pad(b).astype(np.float64))(_branch), truth=True,
             description=_d, formats=V2)


@feature("hs_dphi_jj_signed", truth=True, formats=V2,
         description="signed Delta phi of the two leading status-23 partons, ordered in rapidity")
def hs_dphi_jj_signed(ev):
    need = ("hs_pid", "hs_status", "hs_px", "hs_py", "hs_pz", "hs_e")
    if any(k not in ev.data for k in need):
        return np.full(len(ev), PAD)
    d = ev.data
    parton = (d["hs_status"] == 23) & ((np.abs(d["hs_pid"]) <= 5) | (d["hs_pid"] == 21))
    px, py, pz, e = (d[k][parton] for k in ("hs_px", "hs_py", "hs_pz", "hs_e"))
    pt = np.sqrt(px ** 2 + py ** 2)
    order = ak.argsort(pt, axis=1, ascending=False)
    phi, y = np.arctan2(py, px)[order], (0.5 * np.log((e + pz) / (e - pz)))[order]

    def lead(a, i):
        return ak.to_numpy(ak.fill_none(ak.pad_none(a, 2)[:, i], np.nan)).astype(np.float64)

    y1, y2, p1, p2 = lead(y, 0), lead(y, 1), lead(phi, 0), lead(phi, 1)
    out = np.where(y1 > y2, kin.delta_phi(p1, p2), kin.delta_phi(p2, p1))
    return np.where(np.isfinite(out), out, PAD)


# --------------------------------------------------------------------------
# Corrected pt_balance_yyjj / activity_ratio
# --------------------------------------------------------------------------
@feature("pt_balance_yyjj_fixed", formats=V2, description="min(pT_yy, pT_jj) / (pT_yy + pT_jj) with pT_jj = |pT(j1 + j2)|; "
         "0.5 = balanced photon and dijet systems, small = one system much harder")
def pt_balance_yyjj_fixed(ev):
    pt_yy = ev.h["pt"]
    pt_jj = np.hypot(ev.jj["px"], ev.jj["py"])
    return np.minimum(pt_jj, pt_yy) / np.maximum(pt_yy + pt_jj, 1e-6)


@feature("activity_ratio_fixed", formats=V2, description="HT30 / max(pT_yyjj, 1 GeV); "
         "high = jet activity not balanced by the yy+jj recoil")
def activity_ratio_fixed(ev):
    return ev.flat("reco_ht30") / np.maximum(ev.flat("reco_pt_yyjj"), 1.0)
