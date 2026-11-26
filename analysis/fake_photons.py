#!/usr/bin/env python3
"""gamma-jet fake component of the diphoton background, emulated from the gamma + jets MC (bkg_ajj slims).

Each reco jet in the photon acceptance is promoted in turn to a photon with pT_fake = r pT_jet (r = 0.9 nominal)
and weight w_event x eps(pT_jet) (eps flat, or exp(-pT/40 GeV) as a variation); the diphoton and jet selections
then follow the prompt sample. Only shapes come from here: the normalisation is fixed to the published
gamma-jet / gamma-gamma ratio (arXiv:1802.04146, 18.6% / 78.7%).

candidates(slim_path, r=0.9, eps="flat") -> dict of numpy arrays (event variables, 'pass', 'w_rel').
"""
import os
import sys

import awkward as ak
import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import event_vars as EV  # noqa: E402
from jvt_emulation import JVT_ETA_MAX, JVT_PT_MAX, FJVT_ETA_MIN, FJVT_ETA_MAX, FJVT_PT_MAX, JVT_EFF_HS, FJVT_EFF_HS  # noqa: E402

PUBLISHED_GJ_OVER_GG = 18.6 / 78.7


def _acc(eta):
    a = abs(eta)
    return (a < 2.37) & ~((a > 1.37) & (a < 1.52))


def candidates(slim_path, r=0.9, eps="flat", seed=77, max_events=None):
    t = uproot.open(slim_path)["Events"]
    a = t.arrays(["reco_ph_pt", "reco_ph_eta", "reco_ph_phi", "reco_jet_pt", "reco_jet_eta", "reco_jet_phi",
                  "reco_jet_m", "w_nominal"], entry_stop=max_events, library="ak")
    has_ph = ak.num(a["reco_ph_pt"]) >= 1
    a = a[has_ph]
    # one row per (event, candidate jet)
    jidx = ak.local_index(a["reco_jet_pt"])
    cand = _acc(a["reco_jet_eta"]) & (a["reco_jet_pt"] * r > 20)
    ev_of = ak.flatten(ak.broadcast_arrays(ak.local_index(a["w_nominal"], axis=0), jidx)[0][cand])
    cj = ak.flatten(jidx[cand])
    ev_of, cj = ak.to_numpy(ev_of), ak.to_numpy(cj)
    b = a[ev_of]
    # the fake photon and the real (leading) photon
    is_c = ak.local_index(b["reco_jet_pt"]) == cj
    fpt = ak.to_numpy(ak.firsts(b["reco_jet_pt"][is_c])) * r
    feta = ak.to_numpy(ak.firsts(b["reco_jet_eta"][is_c]))
    fphi = ak.to_numpy(ak.firsts(b["reco_jet_phi"][is_c]))
    rpt, reta, rphi = (ak.to_numpy(b[f"reco_ph_{v}"][:, 0]) for v in ("pt", "eta", "phi"))
    lead_real = rpt >= fpt
    g1 = dict(pt=np.where(lead_real, rpt, fpt), eta=np.where(lead_real, reta, feta), phi=np.where(lead_real, rphi, fphi))
    g2 = dict(pt=np.where(lead_real, fpt, rpt), eta=np.where(lead_real, feta, reta), phi=np.where(lead_real, fphi, rphi))
    # analysis jets: all other jets, dR > 0.4 from both photons, pT > 30, |y| < 4.4, JVT efficiency
    jpt, jeta, jphi, jm = b["reco_jet_pt"], b["reco_jet_eta"], b["reco_jet_phi"], b["reco_jet_m"]
    others = ak.local_index(jpt) != cj
    dr = lambda e, p: np.hypot(jeta - e, (jphi - p + np.pi) % (2 * np.pi) - np.pi)  # noqa: E731
    je = np.sqrt((jpt * np.cosh(jeta)) ** 2 + jm ** 2)
    jy = 0.5 * np.log((je + jpt * np.sinh(jeta)) / (je - jpt * np.sinh(jeta)))
    keep = others & (dr(g1["eta"], g1["phi"]) > 0.4) & (dr(g2["eta"], g2["phi"]) > 0.4) & (jpt > 30) & (abs(jy) < 4.4)
    rng = np.random.default_rng(seed)
    counts = ak.num(jpt)
    u = ak.unflatten(rng.random(int(ak.sum(counts))), counts)
    aeta = abs(jeta)
    p = ak.where((aeta < JVT_ETA_MAX) & (jpt < JVT_PT_MAX), JVT_EFF_HS,
                 ak.where((aeta > FJVT_ETA_MIN) & (aeta < FJVT_ETA_MAX) & (jpt < FJVT_PT_MAX), FJVT_EFF_HS, 1.0))
    keep = keep & (u < p)
    jpt, jeta, jphi, jm = jpt[keep], jeta[keep], jphi[keep], jm[keep]

    def lead(x, k):
        return ak.to_numpy(ak.fill_none(ak.pad_none(x, 3, clip=True), np.nan)[:, k])
    nj = ak.to_numpy(ak.num(jpt))
    ev = EV.compute(g1, g2, [dict(pt=lead(jpt, k), eta=lead(jeta, k), phi=lead(jphi, k), m=lead(jm, k)) for k in (0, 1)],
                    nj, ak.to_numpy(ak.sum(jpt, axis=1)), np.full(len(nj), np.nan), lead(jpt, 2))
    m = ev["m_yy"]
    ev["pass"] = ((m > 105) & (m < 160) & (ev["x1"] > 0.35) & (ev["x2"] > 0.25) & (nj >= 2))
    fe = np.ones(len(fpt)) if eps == "flat" else np.exp(-fpt / r / 40.0)
    ev["w_rel"] = ak.to_numpy(b["w_nominal"]).astype(float) * fe   # relative weights: normalised later
    ev["fake_is_leading"] = ~lead_real
    return ev


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("slim")
    ap.add_argument("--max-events", type=int, default=20000)
    args = ap.parse_args()
    ev = candidates(args.slim, max_events=args.max_events)
    p = ev["pass"]
    print(f"candidates {len(p)}, passing the diphoton + >= 2 jets selection {int(p.sum())}, "
          f"fake photon leading in {np.mean(ev['fake_is_leading'][p]):.2f} of them; mean m_yy {np.nanmean(ev['m_yy'][p]):.1f}")
