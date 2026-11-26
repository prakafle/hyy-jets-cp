#!/usr/bin/env python3
"""Signed Delta-phi_jj and its CP asymmetry from Delphes output.

  python signed_dphi_jj.py --label at1bt0 run1/tag_1_delphes_events.root [more.root ...]
      [--mjj-min 0 --dyjj-min 0 --out dphi_at1bt0.npz --jvt]

Selection: >= 2 photons with pT/myy > 0.35/0.25, |eta| < 2.37 excl. 1.37-1.52, 105 < myy < 160 GeV; >= 2 anti-kT 0.4
jets with pT > 30 GeV, |y| < 4.4, dR(j, y) > 0.4. --jvt applies the JVT efficiency emulation before the jet cuts.
Signed Delta-phi_jj: the two leading jets ordered in rapidity (y_a > y_b), phi_a - phi_b wrapped into (-pi, pi].
Fit: dN/ddphi = N [1 + A cos(2 (dphi - phi0))]; A_CP = [N(sin 2dphi > 0) - N(sin 2dphi < 0)] / N.
Pythia forces BR(H->yy) = 1: multiply the MG5 matched cross section by 2.27e-3.
"""
import argparse
import os
import sys
import numpy as np
import uproot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jvt_emulation import jvt_eff_mask  # noqa: E402

JVT_SEED = 12345

BRANCHES = [
    "Photon.PT", "Photon.Eta", "Photon.Phi",
    "Jet.PT", "Jet.Eta", "Jet.Phi", "Jet.Mass",
    "Event.Weight",
]


def wrap(dphi):
    return (dphi + np.pi) % (2 * np.pi) - np.pi


def rapidity(pt, eta, m):
    pz = pt * np.sinh(eta)
    e = np.sqrt((pt * np.cosh(eta)) ** 2 + m ** 2)
    return 0.5 * np.log((e + pz) / (e - pz))


def four_vec(pt, eta, phi, m):
    return np.array([np.sqrt((pt * np.cosh(eta)) ** 2 + m ** 2),
                     pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)])


def minv(p):
    return np.sqrt(max(p[0] ** 2 - p[1] ** 2 - p[2] ** 2 - p[3] ** 2, 0.0))


def grouped_dphi(jpt, jphi, jy, y_h, dphi_std):
    """Grouped signed dphi_jj: jets split at y_H into forward and backward groups,
    dphi = phi(sum pT fwd) - phi(sum pT bwd). Returns (dphi_grp, dphi_grpfb, n_fwd, n_bwd); dphi_grp is NaN
    without a jet on each side, where dphi_grpfb falls back to dphi_std. Same definition as FilterH_v2."""
    fwd = jy > y_h
    bwd = jy < y_h
    nf, nb = int(fwd.sum()), int(bwd.sum())
    if nf == 0 or nb == 0:
        return np.nan, dphi_std, nf, nb
    pf = np.arctan2(np.sum(jpt[fwd] * np.sin(jphi[fwd])), np.sum(jpt[fwd] * np.cos(jphi[fwd])))
    pb = np.arctan2(np.sum(jpt[bwd] * np.sin(jphi[bwd])), np.sum(jpt[bwd] * np.cos(jphi[bwd])))
    d = wrap(pf - pb)
    return d, d, nf, nb


def four_vec_rapidity(p):
    """Rapidity of a four_vec array (E, px, py, pz)."""
    return 0.5 * np.log((p[0] + p[3]) / (p[0] - p[3]))


def select_event(ev, mjj_min, dyjj_min, rng=None):
    """rng: a numpy Generator to apply the JVT emulation (jvt_eff_mask); None = no JVT."""
    gpt, geta, gphi = ev["Photon.PT"], ev["Photon.Eta"], ev["Photon.Phi"]
    ok = (np.abs(geta) < 2.37) & ~((np.abs(geta) > 1.37) & (np.abs(geta) < 1.52))
    gpt, geta, gphi = gpt[ok], geta[ok], gphi[ok]
    if len(gpt) < 2:
        return None
    order = np.argsort(-gpt)[:2]
    gpt, geta, gphi = gpt[order], geta[order], gphi[order]
    myy = minv(four_vec(gpt[0], geta[0], gphi[0], 0.0) + four_vec(gpt[1], geta[1], gphi[1], 0.0))
    if not (105.0 < myy < 160.0) or gpt[0] / myy < 0.35 or gpt[1] / myy < 0.25:
        return None

    jpt, jeta, jphi, jm = ev["Jet.PT"], ev["Jet.Eta"], ev["Jet.Phi"], ev["Jet.Mass"]
    jy = rapidity(jpt, jeta, jm)
    keep = (jpt > 30.0) & (np.abs(jy) < 4.4)
    if rng is not None:
        keep &= jvt_eff_mask(jpt, jeta, rng)
    for k in range(2):
        dr = np.hypot(jeta - geta[k], wrap(jphi - gphi[k]))
        keep &= dr > 0.4
    jpt, jeta, jphi, jm, jy = jpt[keep], jeta[keep], jphi[keep], jm[keep], jy[keep]
    if len(jpt) < 2:
        return None
    lead = np.argsort(-jpt)[:2]
    jpt, jeta, jphi, jm, jy = jpt[lead], jeta[lead], jphi[lead], jm[lead], jy[lead]

    mjj = minv(four_vec(jpt[0], jeta[0], jphi[0], jm[0]) + four_vec(jpt[1], jeta[1], jphi[1], jm[1]))
    dyjj = abs(jy[0] - jy[1])
    if mjj < mjj_min or dyjj < dyjj_min:
        return None

    a, b = (0, 1) if jy[0] > jy[1] else (1, 0)
    return wrap(jphi[a] - jphi[b]), mjj, dyjj


def fit_modulation(dphi, w):
    """Linear least squares for 1 + c cos2x + s sin2x -> A, phi0 (moment method)."""
    sw = w.sum()
    c = 2.0 * np.sum(w * np.cos(2 * dphi)) / sw
    s = 2.0 * np.sum(w * np.sin(2 * dphi)) / sw
    A = np.hypot(c, s)
    phi0 = 0.5 * np.arctan2(s, c)
    # statistical errors on the moments (unweighted approximation)
    n_eff = sw ** 2 / np.sum(w ** 2)
    ec = es = np.sqrt(2.0 / n_eff)
    return A, phi0, c, s, ec, es


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--label", default="sample")
    ap.add_argument("--mjj-min", type=float, default=0.0)
    ap.add_argument("--dyjj-min", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--jvt", action="store_true", help="apply the JVT/fJVT efficiency (no-PU samples)")
    args = ap.parse_args()

    rng = np.random.default_rng(JVT_SEED) if args.jvt else None
    dphis, mjjs, dyjjs, ws = [], [], [], []
    n_tot = 0
    for fname in args.files:
        tree = uproot.open(fname)["Delphes"]
        arrs = tree.arrays(filter_name=BRANCHES, library="np")
        n = len(arrs["Jet.PT"])
        n_tot += n
        for i in range(n):
            ev = {k: arrs[k][i] for k in BRANCHES}
            res = select_event(ev, args.mjj_min, args.dyjj_min, rng)
            if res is None:
                continue
            dphis.append(res[0]); mjjs.append(res[1]); dyjjs.append(res[2])
            wt = ev["Event.Weight"]
            ws.append(float(wt[0]) if len(wt) else 1.0)

    dphi = np.array(dphis); w = np.array(ws)
    print(f"[{args.label}] events read: {n_tot}, selected: {len(dphi)}" + (" (JVT on)" if args.jvt else ""))
    if len(dphi) == 0:
        return

    A, phi0, c, s, ec, es = fit_modulation(dphi, w)
    npos = w[np.sin(2 * dphi) > 0].sum(); nneg = w[np.sin(2 * dphi) < 0].sum()
    acp = (npos - nneg) / (npos + nneg)
    n_eff = w.sum() ** 2 / np.sum(w ** 2)
    print(f"  cos2dphi coeff c = {c:+.3f} +- {ec:.3f}   (CP-even > 0, CP-odd < 0)")
    print(f"  sin2dphi coeff s = {s:+.3f} +- {es:.3f}   (nonzero only for CP mixing)")
    print(f"  A = {A:.3f}, phi0 = {phi0:+.3f} rad ({np.degrees(phi0):+.1f} deg)")
    print(f"  A_CP (sin2dphi sign asymmetry) = {acp:+.4f} +- {1/np.sqrt(n_eff):.4f}")

    hist, edges = np.histogram(dphi, bins=np.linspace(-np.pi, np.pi, 17), weights=w)
    norm = hist / hist.sum() * len(hist)
    print("  normalised signed dphi_jj histogram (16 bins, -pi..pi):")
    for lo, hi, v in zip(edges[:-1], edges[1:], norm):
        print(f"    [{lo:+.2f},{hi:+.2f}) {v:6.3f} " + "#" * int(round(20 * v)))

    if args.out:
        np.savez(args.out, dphi=dphi, mjj=np.array(mjjs), dyjj=np.array(dyjjs), w=w)
        print(f"  saved {args.out}")


if __name__ == "__main__":
    main()
