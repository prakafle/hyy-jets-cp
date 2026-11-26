"""Optimal observables OO1 = Re(interference)/|M_at|^2 and OO2 = |M_bt|^2/|M_at|^2 of g g -> H g g.

The matrix elements (one-loop and heavy-top) come from the external evalpsp program in $OO_LIB/build.
Phase-space point: H = diphoton (mass kept), outgoing gluons = the two leading jets made massless; the incoming
gluons follow from momentum conservation. Default mode "boost" first boosts the final state transversely to zero
total pT; "getoo" skips the boost, "getoo_eta" also orders the jets forward/backward (without the boost the result
depends on the order). Results are cached per sample in <cache_dir>/oo_<tag>_<mode>.npz (nan without two jets).
"""
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np


LIB = os.environ.get("OO_LIB", "")
EVALPSP = os.path.join(LIB, "build", "evalpsp")


def _p4(pt, eta, phi, m):
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    return np.stack([np.sqrt(px ** 2 + py ** 2 + pz ** 2 + m ** 2), px, py, pz], axis=-1)


def psp(ev, mode="boost"):
    """(N, 5, 4) array of (E, px, py, pz) in the order g g -> H g g; rows with nan for events without 2 jets."""
    H = _p4(ev["y1_pt"], ev["eta_y1"], ev["y1_phi"], 0.0) + _p4(ev["y2_pt"], ev["eta_y2"], ev["y2_phi"], 0.0)
    j1 = _p4(ev["j1_pt"], ev["j1_eta"], ev["j1_phi"], 0.0)
    j2 = _p4(ev["j2_pt"], ev["j2_eta"], ev["j2_phi"], 0.0)
    return psp_vectors(H, j1, j2, mode)


def massless(p3):
    """(N, 3) momenta -> (N, 4) massless four-vectors (E = |p|)."""
    p3 = np.asarray(p3, float)
    return np.column_stack([np.sqrt(np.sum(p3 ** 2, axis=1)), p3])


def psp_vectors(H, j1, j2, mode="boost"):
    """(N, 5, 4) phase-space points from the Higgs (diphoton) and the two outgoing massless gluons (E, px, py, pz)."""
    fs = [np.asarray(H, float), np.asarray(j1, float), np.asarray(j2, float)]
    if mode == "getoo_eta":
        # jets ordered forward/backward in pseudorapidity
        def _eta(v):
            pt = np.hypot(v[:, 1], v[:, 2])
            return np.arcsinh(v[:, 3] / np.maximum(pt, 1e-12))
        sw = (_eta(fs[1]) < _eta(fs[2]))[:, None]
        fs = [fs[0], np.where(sw, fs[2], fs[1]), np.where(sw, fs[1], fs[2])]
    if mode == "boost":
        P = H + j1 + j2
        bx, by = P[:, 1] / P[:, 0], P[:, 2] / P[:, 0]
        b2 = bx ** 2 + by ** 2
        gam = 1.0 / np.sqrt(np.maximum(1 - b2, 1e-12))
        out = []
        for v in fs:
            bp = bx * v[:, 1] + by * v[:, 2]
            g2 = np.where(b2 > 0, (gam - 1) / np.maximum(b2, 1e-30), 0.0)
            e = gam * (v[:, 0] - bp)
            px = v[:, 1] + g2 * bp * bx - gam * bx * v[:, 0]
            py = v[:, 2] + g2 * bp * by - gam * by * v[:, 0]
            out.append(np.stack([e, px, py, v[:, 3]], axis=-1))
        fs = out
    P = fs[0] + fs[1] + fs[2]
    ep, em = 0.5 * (P[:, 0] + P[:, 3]), 0.5 * (P[:, 0] - P[:, 3])
    z = np.zeros(len(P))
    k0 = np.stack([ep, z, z, ep], axis=-1)
    k1 = np.stack([em, z, z, -em], axis=-1)
    return np.stack([k0, k1] + fs, axis=1)


def _write(path, P, idx):
    Q = P[idx].reshape(-1, 4)
    m = np.sqrt(np.maximum(Q[:, 0] ** 2 - Q[:, 1] ** 2 - Q[:, 2] ** 2 - Q[:, 3] ** 2, 0.0))
    ie = np.repeat(np.arange(len(idx)), 5)
    np.savetxt(path, np.column_stack([ie, Q, m]), fmt=["%d"] + ["%.10e"] * 5)


def _run_chunk(args):
    P, idx, wd, k = args
    inp, out = os.path.join(wd, f"psp_{k}.dat"), os.path.join(wd, f"res_{k}.dat")
    _write(inp, P, idx)
    subprocess.run([EVALPSP, inp, out], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    oo = os.path.splitext(out)[0] + "_OO.dat"
    a = np.loadtxt(oo, comments="#", ndmin=2)
    os.remove(inp)
    return k, a[:, 1:5]


def compute(ev, tag, cache_dir, mask=None, mode="boost", workers=4, chunk=20000, refresh=False):
    """OO for every event of ev (dict of arrays) with mask (default: events with two jets). Cached by tag."""
    ok = np.isfinite(ev["j2_pt"]) & np.isfinite(ev["y2_pt"])
    if mask is not None:
        ok &= mask
    return compute_psp(lambda: psp(ev, mode), len(ev["m_yy"]), ok, f"{tag}_{mode}", cache_dir, workers, chunk, refresh)


def compute_psp(P, n, ok, tag, cache_dir, workers=4, chunk=20000, refresh=False):
    """OO for a phase-space array P (N, 5, 4), or a callable returning it (built only if needed); nan where not ok.
    Cached in <cache_dir>/oo_<tag>.npz; an existing cache of the same length is completed."""
    path = os.path.join(cache_dir, f"oo_{tag}.npz")
    os.makedirs(cache_dir, exist_ok=True)
    ok = np.asarray(ok, bool).copy()
    res = np.full((n, 4), np.nan)
    if os.path.exists(path) and not refresh:
        c = dict(np.load(path))
        if len(c["OO1_OL"]) == n:
            res = np.column_stack([c["OO1_OL"], c["OO2_OL"], c["OO1_EFT"], c["OO2_EFT"]])
            ok &= ~np.isfinite(res[:, 0])      # compute only the events not yet in the cache
            if not ok.any():
                return c
    if callable(P):
        P = P()
    idx = np.nonzero(ok)[0]
    with tempfile.TemporaryDirectory(dir=cache_dir) as wd:
        jobs = [(P, idx[i:i + chunk], wd, k) for k, i in enumerate(range(0, len(idx), chunk))]
        with ThreadPoolExecutor(workers) as ex:
            for k, a in ex.map(_run_chunk, jobs):
                res[jobs[k][1]] = a
    out = {"OO1_OL": res[:, 0], "OO2_OL": res[:, 1], "OO1_EFT": res[:, 2], "OO2_EFT": res[:, 3]}
    np.savez(path, **out)
    print(f"cached {path} ({len(idx)} events)")
    return out
