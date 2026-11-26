#!/usr/bin/env python3
"""Re-point reco photon and jet eta from the hard-scatter vertex for the pile-up Delphes card.

The PileUpMerger smears the vertex in z (sigma 35 mm) but Delphes measures eta from the origin, which degrades m_yy
(sigma_eff 1.59 -> 2.18 GeV). The vertex z is estimated per event from the two truth-matched photons (reco vs truth
eta at the calorimeter impact point) and every photon and jet is re-pointed from it, emulating the diphoton primary
vertex of the experiments. Events without two matched photons stay uncorrected; no-pile-up samples need nothing.
"""
import awkward as ak
import numpy as np

R_CYL = 1.15   # m, ParticlePropagator Radius
L_CYL = 3.51   # m, ParticlePropagator HalfLength


def impact(eta_reco):
    """(r, z) of the impact point on the cylinder for a reco eta measured from the origin."""
    s = np.sinh(eta_reco)
    barrel = np.abs(s) * R_CYL < L_CYL
    r = np.where(barrel, R_CYL, L_CYL / np.maximum(np.abs(s), 1e-9))
    z = np.where(barrel, R_CYL * s, np.sign(s) * L_CYL)
    return r, z


def zv_from_photon(eta_reco, eta_true):
    """Vertex z for which a straight line with pseudorapidity eta_true hits the impact point of eta_reco."""
    r, z = impact(eta_reco)
    return z - r * np.sinh(eta_true)


def repoint(eta_reco, zv):
    """eta of the impact point seen from (0, 0, zv) instead of the origin."""
    r, z = impact(eta_reco)
    return np.arcsinh((z - zv) / r)


def event_zv(a, dr_max=0.1):
    """Per-event vertex z [m] from the two leading truth photons matched to reco photons; 0 where unavailable.
    `a` needs reco_ph_{eta,phi} and ptcl_ph_{eta,phi} (FilterH_v2 slims)."""
    zs = []
    for k in (0, 1):
        te = ak.fill_none(ak.pad_none(a["ptcl_ph_eta"], 2, clip=True)[:, k], np.nan)
        tp = ak.fill_none(ak.pad_none(a["ptcl_ph_phi"], 2, clip=True)[:, k], np.nan)
        dr = np.hypot(a["reco_ph_eta"] - te, (a["reco_ph_phi"] - tp + np.pi) % (2 * np.pi) - np.pi)
        i = ak.argmin(dr, axis=1, keepdims=True)
        d = ak.to_numpy(ak.fill_none(ak.firsts(dr[i]), np.inf))
        er = ak.to_numpy(ak.fill_none(ak.firsts(a["reco_ph_eta"][i]), np.nan))
        z = zv_from_photon(er, ak.to_numpy(te))
        zs.append(np.where(d < dr_max, z, np.nan))
    both = np.isfinite(zs[0]) & np.isfinite(zs[1])
    return np.where(both, 0.5 * (np.nan_to_num(zs[0]) + np.nan_to_num(zs[1])), 0.0)


def correct(a):
    """Return (photon eta, jet eta) awkward arrays re-pointed from the per-event vertex, and the vertex z."""
    zv = event_zv(a)
    zb = lambda x: ak.broadcast_arrays(zv, x)[0]  # noqa: E731
    ph = repoint(a["reco_ph_eta"], zb(a["reco_ph_eta"]))
    jt = repoint(a["reco_jet_eta"], zb(a["reco_jet_eta"]))
    return ph, jt, zv


if __name__ == "__main__":
    import sys
    import uproot

    def seff(x):
        x = np.sort(x[np.isfinite(x)])
        n = len(x)
        k = int(0.683 * n)
        return (x[k:] - x[:n - k]).min() / 2

    f = sys.argv[1] if len(sys.argv) > 1 else "data/slim/signal_paper_pu_v2_merged.root"
    a = uproot.open(f)["Events"].arrays(["reco_ph_pt", "reco_ph_eta", "reco_ph_phi", "ptcl_ph_eta", "ptcl_ph_phi",
                                         "reco_jet_eta", "reco_m_yy"], entry_stop=200000, library="ak")
    a = a[ak.num(a["reco_ph_pt"]) >= 2]
    ph, _, zv = correct(a)
    pt, phi = a["reco_ph_pt"], a["reco_ph_phi"]
    for lab, eta in (("uncorrected", a["reco_ph_eta"]), ("vertex-corrected", ph)):
        p = [dict(pt=ak.to_numpy(pt[:, k]), eta=ak.to_numpy(eta[:, k]), phi=ak.to_numpy(phi[:, k])) for k in (0, 1)]
        m = np.sqrt(2 * p[0]["pt"] * p[1]["pt"] * (np.cosh(p[0]["eta"] - p[1]["eta"]) - np.cos(p[0]["phi"] - p[1]["phi"])))
        w = m[(m > 110) & (m < 140)]
        print(f"{lab:>17}: m_yy sigma_eff {seff(w):.3f} GeV, median {np.median(w):.2f}")
    print(f"vertex estimate: {np.mean(zv != 0):.3f} of events, rms z_v {1e3 * np.std(zv[zv != 0]):.1f} mm")
