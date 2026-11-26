"""Event selection (config-driven port of the legacy `apply_event_selection`)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import awkward as ak
import numpy as np

PHOTON_FIELDS = ("pt", "eta", "phi", "e")
JET_FIELDS = ("pt", "eta", "phi", "m")

DEFAULT_SELECTION = {
    "photon": {"min_pt": 25.0, "max_abs_eta": 4.5, "min_count": 2},
    "jet": {"min_pt": 25.0, "max_abs_eta": 4.5, "min_count": 2},
    "diphoton_mass": [110.0, 140.0],
    "jet_ordering": "pt",
}

Cutflow = List[Tuple[str, int, float]]


def _clean_and_sort(data, prefix, fields, cuts, order_by="pt"):
    mask = (data[f"{prefix}_pt"] >= cuts["min_pt"]) & (np.abs(data[f"{prefix}_eta"]) <= cuts["max_abs_eta"])
    objs = {f: data[f"{prefix}_{f}"][mask] for f in fields}
    order = ak.argsort(objs[order_by], axis=1, ascending=False)
    return {f: objs[f][order] for f in fields}


def _cutflow_entry(name, weights) -> Tuple[str, int, float]:
    return (name, int(len(weights)), float(ak.sum(weights)) if len(weights) else 0.0)


def apply_event_selection(data: Dict[str, ak.Array], sel: dict = None) -> Tuple[Dict[str, ak.Array], Cutflow]:
    """Apply object cuts, pT ordering, >=N photons/jets and the diphoton-mass window.

    Returns the filtered dict (all input keys masked; photon/jet collections replaced by
    the cleaned, ordered ones; plus `diphoton_mass` and `N_j`) and a cutflow list of
    (step, n_events, sum_of_weights)."""
    sel = DEFAULT_SELECTION if sel is None else sel
    pc, jc = sel["photon"], sel["jet"]
    m_lo, m_hi = sel["diphoton_mass"]
    jet_order = sel.get("jet_ordering", "pt")
    if jet_order not in ("pt", "eta"):
        raise ValueError(f"jet_ordering must be pt|eta, got {jet_order}")

    w = data["event_weight"]
    cutflow: Cutflow = [_cutflow_entry("all", w)]

    phot = _clean_and_sort(data, "phot", PHOTON_FIELDS, pc, "pt")
    jet = _clean_and_sort(data, "jet", JET_FIELDS, jc, "pt" if jet_order == "pt" else "eta")

    basic = (ak.num(phot["pt"]) >= pc["min_count"]) & (ak.num(jet["pt"]) >= jc["min_count"])
    phot = {f: v[basic] for f, v in phot.items()}
    jet = {f: v[basic] for f, v in jet.items()}
    filtered = {k: v[basic] for k, v in data.items()}
    cutflow.append(_cutflow_entry(f">={pc['min_count']}photons & >={jc['min_count']}jets", filtered["event_weight"]))

    # diphoton mass from the two leading photons (E, p as in the legacy code)
    px1 = phot["pt"][:, 0] * np.cos(phot["phi"][:, 0])
    py1 = phot["pt"][:, 0] * np.sin(phot["phi"][:, 0])
    pz1 = phot["pt"][:, 0] * np.sinh(phot["eta"][:, 0])
    px2 = phot["pt"][:, 1] * np.cos(phot["phi"][:, 1])
    py2 = phot["pt"][:, 1] * np.sin(phot["phi"][:, 1])
    pz2 = phot["pt"][:, 1] * np.sinh(phot["eta"][:, 1])
    e = phot["e"][:, 0] + phot["e"][:, 1]
    m_yy = np.sqrt(e ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2)

    window = (m_yy > m_lo) & (m_yy < m_hi)
    filtered = {k: v[window] for k, v in filtered.items()}
    for f in PHOTON_FIELDS:
        filtered[f"phot_{f}"] = phot[f][window]
    for f in JET_FIELDS:
        filtered[f"jet_{f}"] = jet[f][window]
    filtered["diphoton_mass"] = m_yy[window]
    filtered["N_j"] = ak.num(filtered["jet_pt"], axis=1)
    cutflow.append(_cutflow_entry(f"{m_lo:g} < m_yy < {m_hi:g}", filtered["event_weight"]))
    return filtered, cutflow


def merge_cutflows(a: Cutflow, b: Cutflow) -> Cutflow:
    if not a:
        return list(b)
    return [(n1, c1 + c2, w1 + w2) for (n1, c1, w1), (_, c2, w2) in zip(a, b)]


# --------------------------------------------------------------------------
# FilterH_v2 slims (input.format: v2)
# --------------------------------------------------------------------------
DEFAULT_SELECTION_V2 = {
    "require": "pass_reco",           # HGam-like reco selection of FilterH_v2 (reco_stage == 4)
    "diphoton_mass": [105.0, 160.0],  # on reco_m_yy; exclusive, like the legacy window
    "jet": {"min_pt": 30.0, "max_abs_y": 4.4, "min_count": 2},
}


def apply_event_selection_v2(data: Dict[str, ak.Array], sel: dict = None) -> Tuple[Dict[str, ak.Array], Cutflow]:
    """pass_reco, m_yy window, and the analysis jets (pT > 30, |y| < 4.4; FilterH_v2 stores jets from
    20 GeV and |eta| < 5, already overlap-removed against the photons and pT-ordered).

    Returns the masked input dict plus the collections the features use:
    phot_{pt,eta,phi,e} (the two reco photons), jet_<field> (analysis jets, every stored field),
    diphoton_mass (= reco_m_yy) and N_j (= reco_nj30, not capped by the 6 stored jets)."""
    from ..io.v2 import JET_FIELDS

    sel = DEFAULT_SELECTION_V2 if sel is None else {**DEFAULT_SELECTION_V2, **sel}
    jc = {**DEFAULT_SELECTION_V2["jet"], **sel.get("jet", {})}
    m_lo, m_hi = sel["diphoton_mass"]
    w = data["event_weight"]
    cutflow: Cutflow = [_cutflow_entry("all", w)]

    keep = np.ones(len(w), dtype=bool)
    req = sel.get("require", "pass_reco")
    if req:
        keep = ak.to_numpy(data[req]).astype(bool)
        cutflow.append(_cutflow_entry(req, w[keep]))
    myy = ak.to_numpy(data["reco_m_yy"])
    keep &= (myy > m_lo) & (myy < m_hi)
    cutflow.append(_cutflow_entry(f"{m_lo:g} < m_yy < {m_hi:g}", w[keep]))
    out = {k: v[keep] for k, v in data.items()}

    jmask = (out["reco_jet_pt"] > jc["min_pt"]) & (np.abs(out["reco_jet_y"]) < jc["max_abs_y"])
    for f in JET_FIELDS:
        out[f"jet_{f}"] = out[f"reco_jet_{f}"][jmask]
    for f in PHOTON_FIELDS:
        out[f"phot_{f}"] = out[f"reco_ph_{f}"]
    enough = ak.to_numpy((ak.num(out["jet_pt"], axis=1) >= jc["min_count"])
                         & (ak.num(out["phot_pt"], axis=1) >= 2))
    out = {k: v[enough] for k, v in out.items()}
    cutflow.append(_cutflow_entry(f">={jc['min_count']} jets pT>{jc['min_pt']:g} |y|<{jc['max_abs_y']:g}",
                                  out["event_weight"]))
    out["diphoton_mass"] = out["reco_m_yy"]
    # reco_nj30 counts all jets (only 6 are stored); it matches only the default jet definition
    default_jets = float(jc["min_pt"]) == 30.0 and float(jc["max_abs_y"]) == 4.4
    out["N_j"] = out["reco_nj30"] if default_jets else ak.num(out["jet_pt"], axis=1)
    return out, cutflow
