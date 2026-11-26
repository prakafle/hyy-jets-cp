"""Offline emulation of JVT / forward-JVT pile-up jet suppression for Delphes jets (pile-up card).

Truth labels: hard-scatter = a GenJet with pT > 10 GeV and > 0.5 pT(reco) within dR < 0.3; pile-up = no GenJet with
pT > 4 GeV within dR < 0.6; ambiguous jets are treated as hard-scatter.
  central (|eta| < 2.4, pT < 60 GeV): cut on Jet.ChargedEnergyFraction (~ RpT for charged-hadron-subtracted
      particle flow), tuned to keep 97% of hard-scatter jets (arXiv:2007.02645).
  forward (2.5 < |eta| < 4.5, pT < 120 GeV): keep hard-scatter jets with probability 0.85, pile-up jets with 0.40
      (arXiv:1705.02211).
For no-pile-up samples jvt_eff_mask() only applies the hard-scatter efficiencies (0.97 central, 0.85 forward).
"""
import numpy as np

DISCRIMINANT = "Jet.ChargedEnergyFraction"
CUT = 0.080             # 97% hard-scatter efficiency on H + jj with the pile-up card
JVT_PT_MAX, JVT_ETA_MAX = 60.0, 2.4
FJVT_PT_MAX, FJVT_ETA_MIN, FJVT_ETA_MAX = 120.0, 2.5, 4.5
JVT_EFF_HS = 0.97
FJVT_EFF_HS, FJVT_EFF_PU = 0.85, 0.40


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _min_dr(jeta, jphi, geta, gphi, gpt, ptmin):
    sel = gpt > ptmin
    if len(jeta) == 0 or not np.any(sel):
        return np.full(len(jeta), 9.0)
    dr = np.hypot(jeta[:, None] - geta[None, sel], wrap(jphi[:, None] - gphi[None, sel]))
    return dr.min(axis=1)


def labels(jpt, jeta, jphi, geta, gphi, gpt):
    """(is_hs, is_pu) boolean arrays."""
    if len(jeta) and len(geta):
        dr = np.hypot(jeta[:, None] - geta[None, :], wrap(jphi[:, None] - gphi[None, :]))
        hs = np.any((dr < 0.3) & (gpt[None, :] > 10.0) & (gpt[None, :] > 0.5 * jpt[:, None]), axis=1)
    else:
        hs = np.zeros(len(jeta), dtype=bool)
    pu = _min_dr(jeta, jphi, geta, gphi, gpt, 4.0) > 0.6
    return hs, pu


def jvt_mask(jpt, jeta, jphi, disc, gpt, geta, gphi, rng, cut=CUT):
    """Boolean mask of jets that survive the JVT/fJVT emulation."""
    keep = np.ones(len(jpt), dtype=bool)
    central = (np.abs(jeta) < JVT_ETA_MAX) & (jpt < JVT_PT_MAX)
    keep &= ~central | (disc > cut)
    fwd = (np.abs(jeta) > FJVT_ETA_MIN) & (np.abs(jeta) < FJVT_ETA_MAX) & (jpt < FJVT_PT_MAX)
    if np.any(fwd):
        _, pu = labels(jpt, jeta, jphi, geta, gphi, gpt)
        p = np.where(pu, FJVT_EFF_PU, FJVT_EFF_HS)
        keep &= ~fwd | (rng.random(len(jpt)) < p)
    return keep


def jvt_eff_mask(jpt, jeta, rng):
    """Boolean mask of jets that survive JVT/fJVT in a no-pile-up sample (hard-scatter efficiency only)."""
    aeta = np.abs(jeta)
    p = np.ones(len(jpt))
    p[(aeta < JVT_ETA_MAX) & (jpt < JVT_PT_MAX)] = JVT_EFF_HS
    p[(aeta > FJVT_ETA_MIN) & (aeta < FJVT_ETA_MAX) & (jpt < FJVT_PT_MAX)] = FJVT_EFF_HS
    return rng.random(len(jpt)) < p


def tune_cut(disc_hs, target=0.97):
    """Cut that keeps the fraction `target` of central HS jets (20 < pT < 60 GeV)."""
    return float(np.quantile(disc_hs, 1.0 - target))
