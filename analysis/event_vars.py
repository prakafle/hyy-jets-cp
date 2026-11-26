"""Event variables from the two photons and the leading jets, shared by data and MC.

Definitions as in slimming/FilterH_v2.C: photons massless, x_i = pT_i / m_yy, ptt_yy = pT(yy) perpendicular to the
thrust axis (pT1 - pT2), |cos theta*| in the Collins-Soper frame, signed dphi_jj = phi(forward) - phi(backward) of
the two leading jets ordered in rapidity. Inputs are numpy arrays (nan for a missing jet), momenta in GeV.
"""
import numpy as np


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def p4(pt, eta, phi, m):
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    e = np.sqrt(px ** 2 + py ** 2 + pz ** 2 + m ** 2)
    return np.stack([e, px, py, pz])


def mass(v):
    return np.sqrt(np.maximum(v[0] ** 2 - v[1] ** 2 - v[2] ** 2 - v[3] ** 2, 0))


def pt(v):
    return np.hypot(v[1], v[2])


def rapidity(v):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * np.log((v[0] + v[3]) / (v[0] - v[3]))


def phi(v):
    return np.arctan2(v[2], v[1])


def compute(g1, g2, jets, nj30, ht30, min_dr_yj, j3_pt):
    """g1, g2: dicts pt/eta/phi of the leading / subleading photon; jets: list of two dicts pt/eta/phi/m
    (leading, subleading jet; nan if missing). Returns a dict of event variables."""
    a = p4(g1["pt"], g1["eta"], g1["phi"], 0.0)
    b = p4(g2["pt"], g2["eta"], g2["phi"], 0.0)
    yy = a + b
    out = {}
    m_yy = mass(yy)
    out["m_yy"] = m_yy
    out["pt_yy"] = pt(yy)
    out["y_yy"] = rapidity(yy)
    out["absy_yy"] = np.abs(out["y_yy"])
    # raw kinematics of the photons and the leading two jets (inputs of the optimal observables)
    out["y1_pt"], out["y1_phi"], out["y2_pt"], out["y2_phi"] = g1["pt"], g1["phi"], g2["pt"], g2["phi"]
    out["j1_phi"], out["j2_phi"], out["j1_m"], out["j2_m"] = jets[0]["phi"], jets[1]["phi"], jets[0]["m"], jets[1]["m"]
    out["x1"] = g1["pt"] / m_yy
    out["x2"] = g2["pt"] / m_yy
    out["eta_y1"], out["eta_y2"] = g1["eta"], g2["eta"]
    tx, ty = a[1] - b[1], a[2] - b[2]
    tn = np.hypot(tx, ty)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ptt_yy"] = np.where(tn > 0, np.abs(yy[1] * ty - yy[2] * tx) / tn, 0.0)
    num = (a[0] + a[3]) * (b[0] - b[3]) - (a[0] - a[3]) * (b[0] + b[3])
    out["costs_yy"] = np.abs(num) / (m_yy * np.sqrt(m_yy ** 2 + out["pt_yy"] ** 2))

    out["nj30"] = nj30.astype(float)
    out["ht30"] = ht30
    out["min_dr_yj"] = min_dr_yj
    out["j3_pt"] = j3_pt
    j1 = p4(jets[0]["pt"], jets[0]["eta"], jets[0]["phi"], jets[0]["m"])
    j2 = p4(jets[1]["pt"], jets[1]["eta"], jets[1]["phi"], jets[1]["m"])
    out["j1_pt"], out["j2_pt"] = jets[0]["pt"], jets[1]["pt"]
    out["j1_eta"], out["j2_eta"] = jets[0]["eta"], jets[1]["eta"]
    y1, y2 = rapidity(j1), rapidity(j2)
    out["j1_y"], out["j2_y"] = y1, y2
    jj = j1 + j2
    out["m_jj"] = mass(jj)
    out["dy_jj"] = np.abs(y1 - y2)
    out["deta_jj"] = np.abs(jets[0]["eta"] - jets[1]["eta"])
    out["dphi_jj"] = np.where(y1 > y2, wrap(jets[0]["phi"] - jets[1]["phi"]), wrap(jets[1]["phi"] - jets[0]["phi"]))
    out["dphi_yy_jj"] = np.abs(wrap(phi(yy) - phi(jj)))
    out["pt_yyjj"] = pt(yy + jj)
    out["m_yyjj"] = mass(yy + jj)
    out["zepp"] = out["y_yy"] - 0.5 * (y1 + y2)
    # HGam-style Zeppenfeld variable with pseudorapidities
    with np.errstate(divide="ignore", invalid="ignore"):
        eta_yy = np.arcsinh(yy[3] / out["pt_yy"])
    out["zepp_eta"] = eta_yy - 0.5 * (jets[0]["eta"] + jets[1]["eta"])
    return out


def categories(ev, cfg):
    """Integer category per event, in the order of cfg['categories'] (first match wins); -1 = none."""
    names = list(cfg["categories"])
    cat = np.full(len(ev["m_yy"]), -1, dtype=int)
    env = {k: v for k, v in ev.items() if isinstance(v, np.ndarray)}
    for i, n in enumerate(names):
        m = eval(cfg["categories"][n], {"__builtins__": {}}, env) & (cat < 0)
        cat[m] = i
    return names, cat
