"""gamma-jet fakes for the BDT: the analysis/fake_photons.py emulation, rebuilt as full FilterH_v2-like collections.

From a gamma + jets slim every reco jet with |eta| < 2.37 (outside 1.37-1.52) and r x pT_jet > 20 GeV is in turn promoted
to a photon (pT = r x pT_jet) and paired with the leading real photon; the other jets with dR > 0.4 to both photons are
the analysis jets. One row per (event, candidate), weight w_nominal x eps(pT_jet). The normalisation is fixed by the
loader (samples key `normalise_to`). No JVT; pass_reco is recomputed as FilterH_v2 does for prompt photons."""
from __future__ import annotations

from typing import Dict

import awkward as ak
import numpy as np

from .v2 import JET_FIELDS

FAKE_BRANCHES = (["job_id", "event_index", "w_nominal"] + [f"reco_ph_{f}" for f in ("pt", "eta", "phi")]
                 + [f"reco_jet_{f}" for f in JET_FIELDS])


def _acc(eta):
    a = np.abs(eta)
    return (a < 2.37) & ~((a > 1.37) & (a < 1.52))


def _event_vars():
    """analysis/event_vars.py of the repository."""
    import importlib
    import os
    import sys
    ana = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4, "analysis"))
    if ana not in sys.path:
        sys.path.insert(0, ana)
    return importlib.import_module("event_vars")


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def build(arrays: Dict[str, ak.Array], r: float = 0.9, eps: str = "flat") -> Dict[str, ak.Array]:
    """One chunk of a gamma + jets slim -> one FilterH_v2-like chunk of fake-photon candidates."""
    a = ak.zip({k: arrays[k] for k in FAKE_BRANCHES}, depth_limit=1)
    a = a[ak.num(a["reco_ph_pt"]) >= 1]
    jidx = ak.local_index(a["reco_jet_pt"])
    cand = _acc(a["reco_jet_eta"]) & (a["reco_jet_pt"] * r > 20)
    ev_of = ak.to_numpy(ak.flatten(ak.broadcast_arrays(ak.local_index(a["w_nominal"], axis=0), jidx)[0][cand]))
    cj = ak.to_numpy(ak.flatten(jidx[cand]))
    b = a[ev_of]
    is_c = ak.local_index(b["reco_jet_pt"]) == cj
    fpt = ak.to_numpy(ak.firsts(b["reco_jet_pt"][is_c])) * r
    feta = ak.to_numpy(ak.firsts(b["reco_jet_eta"][is_c]))
    fphi = ak.to_numpy(ak.firsts(b["reco_jet_phi"][is_c]))
    rpt, reta, rphi = (ak.to_numpy(b[f"reco_ph_{v}"][:, 0]) for v in ("pt", "eta", "phi"))
    lead_real = rpt >= fpt
    p1 = [np.where(lead_real, x, y).astype(np.float64) for x, y in ((rpt, fpt), (reta, feta), (rphi, fphi))]
    p2 = [np.where(lead_real, y, x).astype(np.float64) for x, y in ((rpt, fpt), (reta, feta), (rphi, fphi))]
    n = len(fpt)
    ph = {k: ak.unflatten(np.column_stack([p1[i], p2[i]]).ravel(), np.full(n, 2))
          for i, k in enumerate(("pt", "eta", "phi"))}
    ph["e"] = ph["pt"] * np.cosh(ph["eta"])

    jeta, jphi = b["reco_jet_eta"], b["reco_jet_phi"]
    dr = lambda e, p: np.hypot(jeta - e, _wrap(jphi - p))  # noqa: E731
    keep = (ak.local_index(b["reco_jet_pt"]) != cj) & (dr(p1[1], p1[2]) > 0.4) & (dr(p2[1], p2[2]) > 0.4)
    jets = {f: b[f"reco_jet_{f}"][keep] for f in JET_FIELDS}

    # event variables with the project's single definition (analysis/event_vars.compute, as fake_photons.py and the CP fit)
    ev_ = _event_vars()
    ana = (jets["pt"] > 30) & (np.abs(jets["y"]) < 4.4)
    nj30 = ak.to_numpy(ak.sum(ana, axis=1))
    apt, aeta, aphi, am = (jets[f][ana] for f in ("pt", "eta", "phi", "m"))

    def lead(x, k):
        return ak.to_numpy(ak.fill_none(ak.pad_none(x, 3, clip=True), np.nan)[:, k]).astype(np.float64)
    g1 = dict(pt=p1[0], eta=p1[1], phi=p1[2])
    g2 = dict(pt=p2[0], eta=p2[1], phi=p2[2])
    ht30 = ak.to_numpy(ak.sum(apt, axis=1)).astype(np.float64)
    E = ev_.compute(g1, g2, [dict(pt=lead(apt, k), eta=lead(aeta, k), phi=lead(aphi, k), m=lead(am, k)) for k in (0, 1)],
                    nj30, ht30, np.full(n, np.nan), lead(apt, 2))
    m_yy = E["m_yy"]
    pass_reco = (_acc(p1[1]) & _acc(p2[1]) & (E["x1"] > 0.35) & (E["x2"] > 0.25) & (m_yy > 105) & (m_yy < 160)
                 & (nj30 >= 2))
    two = nj30 >= 2
    y3 = ev_.rapidity(ev_.p4(lead(apt, 2), lead(aeta, 2), lead(aphi, 2), lead(am, 2)))
    with np.errstate(divide="ignore", invalid="ignore"):
        j3_zepp = np.where(nj30 >= 3, (y3 - 0.5 * (E["j1_y"] + E["j2_y"])) / E["dy_jj"], -999.0)
    fe = np.ones(n) if eps == "flat" else np.exp(-fpt / r / 40.0)
    out = {
        "job_id": b["job_id"], "event_index": b["event_index"],
        "pass_reco": pass_reco, "reco_stage": np.where(pass_reco, 4, 0),
        "w_nominal": ak.to_numpy(b["w_nominal"]).astype(np.float64) * fe,
        "reco_m_yy": m_yy, "reco_pt_yy": E["pt_yy"], "reco_y_yy": E["y_yy"], "reco_nj30": nj30,
        "reco_ptt_yy": E["ptt_yy"], "reco_costs_yy": E["costs_yy"], "reco_ht30": ht30,
        "reco_j3_pt": np.where(nj30 >= 3, E["j3_pt"], -999.0), "reco_j3_zepp": j3_zepp,
        "reco_dphi_jj": np.where(two, E["dphi_jj"], np.nan), "reco_dy_jj": np.where(two, E["dy_jj"], np.nan),
        "reco_m_yyjj": np.where(two, E["m_yyjj"], np.nan), "reco_pt_yyjj": np.where(two, E["pt_yyjj"], np.nan),
        "reco_zepp": np.where(two, E["zepp"], np.nan), "fake_is_leading": ~lead_real,
    }
    for k in ("pt", "eta", "phi", "e"):
        out[f"reco_ph_{k}"] = ph[k]
    for f in JET_FIELDS:
        out[f"reco_jet_{f}"] = jets[f]
    return out
