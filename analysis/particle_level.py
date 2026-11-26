"""Particle-level (HGam-like) selection on the Delphes Particle + GenJet branches; same definition as FilterH_v2.C.

  photons: the Higgs decay photons (without a Higgs: the two leading status-23 photons), final copies; isolated if
           sum pT of stable visible particles within dR < 0.2 is < 0.05 pT
  fiducial: |eta| < 2.37 excl. 1.37-1.52, pT/myy > 0.35 / 0.25, 105 < myy < 160 GeV
  jets: GenJet anti-kT 0.4, pT > 30 GeV, |y| < 4.4, removed if dR(j, photon) < 0.4
"""
import numpy as np

from signed_dphi_jj import wrap, rapidity, four_vec, minv, grouped_dphi, four_vec_rapidity

BR_YY = 2.27e-3
VISIBLE_EXCL = {12, 14, 16}  # neutrinos excluded from isolation
MG_BRANCHES = ["Particle.PID", "Particle.Status", "Particle.D1", "Particle.D2",
               "Particle.PT", "Particle.Eta", "Particle.Phi", "Particle.Mass",
               "GenJet.PT", "GenJet.Eta", "GenJet.Phi", "GenJet.Mass"]


def final_copy(i, pid, st, d1, d2):
    """Follow single-daughter copies of particle i down to its final (status 1) copy."""
    for _ in range(50):
        if st[i] == 1:
            return i
        a, b = d1[i], d2[i]
        if a < 0:
            return i
        nxt = [k for k in range(a, (b if b >= a else a) + 1) if 0 <= k < len(pid) and pid[k] == pid[i]]
        if not nxt:
            return i
        i = nxt[0]
    return i


def higgs_photons(pid, st, d1, d2):
    for i in np.where(pid == 25)[0]:
        a, b = d1[i], d2[i]
        if a < 0:
            continue
        ds = [k for k in range(a, (b if b >= a else a) + 1) if 0 <= k < len(pid)]
        if len(ds) == 2 and all(pid[k] == 22 for k in ds):
            return [final_copy(k, pid, st, d1, d2) for k in ds]
    return None


def hard_photons(pid, st, d1, d2, ppt):
    """(photon indices, source): source 1 = Higgs daughters, 2 = hard-process (status 23) photons."""
    ph = higgs_photons(pid, st, d1, d2)
    if ph is not None:
        return ph, 1
    cand = [k for k in np.where((pid == 22) & (st == 23))[0]]
    if len(cand) >= 2:
        cand = sorted(cand, key=lambda k: -ppt[k])[:2]
        return [final_copy(k, pid, st, d1, d2) for k in cand], 2
    return None, 0


def process_mg_event(ev):
    pid, st = ev["Particle.PID"], ev["Particle.Status"]
    d1, d2 = ev["Particle.D1"], ev["Particle.D2"]
    ppt, peta, pphi = ev["Particle.PT"], ev["Particle.Eta"], ev["Particle.Phi"]
    out = {"fid": False}
    ph, src = hard_photons(pid, st, d1, d2, ppt)
    out["ph_source"] = src
    if ph is None:
        return out
    ph = sorted(ph, key=lambda k: -ppt[k])
    gpt, geta, gphi = ppt[ph], peta[ph], pphi[ph]
    p1, p2 = four_vec(gpt[0], geta[0], gphi[0], 0.0), four_vec(gpt[1], geta[1], gphi[1], 0.0)
    pyy = p1 + p2
    myy = minv(pyy)
    acc = all(abs(e) < 2.37 and not (1.37 < abs(e) < 1.52) for e in geta)
    kin = acc and gpt[0] / myy > 0.35 and gpt[1] / myy > 0.25 and 105.0 < myy < 160.0
    if not kin:
        return out
    stable = (st == 1) & ~np.isin(np.abs(pid), list(VISIBLE_EXCL))
    stable[ph] = False
    for k in range(2):
        dr = np.hypot(peta[stable] - geta[k], wrap(pphi[stable] - gphi[k]))
        if ppt[stable][dr < 0.2].sum() >= 0.05 * gpt[k]:
            return out
    out["fid"] = True
    out["m_yy"] = myy
    out["pT_yy"] = np.hypot(pyy[1], pyy[2])
    pz, e = pyy[3], pyy[0]
    out["yAbs_yy"] = abs(0.5 * np.log((e + pz) / (e - pz)))

    jpt, jeta, jphi, jm = ev["GenJet.PT"], ev["GenJet.Eta"], ev["GenJet.Phi"], ev["GenJet.Mass"]
    jy = rapidity(jpt, jeta, jm)
    keep = (jpt > 30.0) & (np.abs(jy) < 4.4)
    for k in range(2):
        keep &= np.hypot(jeta - geta[k], wrap(jphi - gphi[k])) >= 0.4
    order = np.argsort(-jpt[keep])
    jpt, jeta, jphi, jm, jy = (x[keep][order] for x in (jpt, jeta, jphi, jm, jy))
    nj = len(jpt)
    out["N_j"] = nj
    jets = [four_vec(jpt[i], jeta[i], jphi[i], jm[i]) for i in range(min(nj, 3))]
    if nj >= 1:
        out["pT_j1"], out["yAbs_j1"] = jpt[0], abs(jy[0])
        s = pyy + jets[0]
        out["pT_yyj"] = np.hypot(s[1], s[2])
    if nj >= 2:
        out["pT_j2"] = jpt[1]
        out["m_jj"] = minv(jets[0] + jets[1])
        out["Dy_jj"] = abs(jy[0] - jy[1])
        out["dphi_jj"] = wrap(jphi[0] - jphi[1]) if jy[0] > jy[1] else wrap(jphi[1] - jphi[0])
        g, gfb, nf, nb = grouped_dphi(jpt, jphi, jy, four_vec_rapidity(pyy), out["dphi_jj"])
        out.update(dphi_jj_grp=g, dphi_jj_grpfb=gfb, nj_fwd=nf, nj_bwd=nb)
        s = pyy + jets[0] + jets[1]
        out["pT_yyjj"] = np.hypot(s[1], s[2])
    if nj >= 3:
        out["pT_j3"] = jpt[2]
    return out
