"""Kinematic helpers (numpy, element-wise on awkward arrays). Formulas follow the legacy notebooks exactly."""
from __future__ import annotations

import numpy as np


def delta_phi(phi1, phi2):
    """Delta phi wrapped to [-pi, pi]."""
    return np.arctan2(np.sin(phi1 - phi2), np.cos(phi1 - phi2))


def delta_r(eta1, phi1, eta2, phi2):
    return np.sqrt((eta1 - eta2) ** 2 + delta_phi(phi1, phi2) ** 2)


def wrap_phi(dphi):
    """Wrap an angle difference to [-pi, pi) (legacy `(x + pi) % 2pi - pi`)."""
    return (dphi + np.pi) % (2 * np.pi) - np.pi


def pxpypz(pt, eta, phi):
    return pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)


def energy_from_ptetaphim(pt, eta, phi, m):
    """Legacy `compute_jet_e`."""
    px, py, pz = pxpypz(pt, eta, phi)
    return np.sqrt(px ** 2 + py ** 2 + pz ** 2 + m ** 2)


def invariant_mass(e, px, py, pz):
    return np.sqrt(e ** 2 - px ** 2 - py ** 2 - pz ** 2)


def rapidity(e, pz):
    """Legacy `h_eta` (this is the rapidity, not the pseudorapidity)."""
    return 0.5 * np.log((e + pz) / (e - pz))


def pTt(pt1, phi1, pt2, phi2):
    """pTt of a two-body system: |pT1 x pT2| / |pT1 - pT2| (2D vectors)."""
    px1, py1 = pt1 * np.cos(phi1), pt1 * np.sin(phi1)
    px2, py2 = pt2 * np.cos(phi2), pt2 * np.sin(phi2)
    cross_mag = np.abs(px1 * py2 - py1 * px2)
    diff_mag = np.hypot(px1 - px2, py1 - py2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(diff_mag == 0, 0.0, cross_mag / diff_mag)


def cos_theta_star(px1, py1, pz1, e1, px2, py2, pz2, e2):
    """cos(theta*) of particle 1 in the rest frame of (1 + 2), measured w.r.t. the z axis.
    Explicit Lorentz boost, as in the legacy `compute_costhetastar`."""
    px1, py1, pz1, e1 = map(np.asarray, (px1, py1, pz1, e1))
    px2, py2, pz2, e2 = map(np.asarray, (px2, py2, pz2, e2))

    Ppx, Ppy, Ppz, PE = px1 + px2, py1 + py2, pz1 + pz2, e1 + e2
    with np.errstate(divide="ignore", invalid="ignore"):
        bx = np.where(PE == 0, 0.0, Ppx / PE)
        by = np.where(PE == 0, 0.0, Ppy / PE)
        bz = np.where(PE == 0, 0.0, Ppz / PE)
        b2 = bx ** 2 + by ** 2 + bz ** 2
        b2 = np.where(b2 >= 1.0, 1.0 - 1e-12, b2)
        gamma = 1.0 / np.sqrt(1.0 - b2)

        bdotp = bx * px1 + by * py1 + bz * pz1
        par_x = np.where(b2 == 0, 0.0, (bdotp / b2) * bx)
        par_y = np.where(b2 == 0, 0.0, (bdotp / b2) * by)
        par_z = np.where(b2 == 0, 0.0, (bdotp / b2) * bz)

        perp_x, perp_y, perp_z = px1 - par_x, py1 - par_y, pz1 - par_z
        rest_x = perp_x + gamma * (par_x - bx * e1)
        rest_y = perp_y + gamma * (par_y - by * e1)
        rest_z = perp_z + gamma * (par_z - bz * e1)

        mag = np.sqrt(rest_x ** 2 + rest_y ** 2 + rest_z ** 2)
        return np.where(mag == 0, 1.0, rest_z / mag)


def signed_dphi_eta_ordered(eta1, phi1, eta2, phi2):
    """phi(forward) - phi(backward), wrapped: the CP-sensitive signed Delta phi_jj
    (legacy `delta_phi_eta_ordered`)."""
    return wrap_phi(np.where(eta1 > eta2, phi1 - phi2, phi2 - phi1))
