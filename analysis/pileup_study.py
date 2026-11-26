#!/usr/bin/env python3
"""Pile-up (<mu> = 55) vs no pile-up on identical LHE events: rates, jet composition, m_yy resolution and the
expected sigma(bt) from the signed / grouped dphi_jj and OO1 shapes (Fisher information, statistics only).

Variants: nopu_jvteff (JVT hard-scatter efficiency only), pu_nojvt, pu_jvt (JVT + fJVT emulation), and the
mitigations *_fwd50 (forward jets need pT > 50 GeV) and *_cen (|eta| < 2.5 jets only).

  python3 analysis/pileup_study.py [--lumi 300] [--no-oo]
"""
import argparse
import json
import os
import sys

import awkward as ak
import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "generation"))
sys.path.insert(0, HERE)
import paths  # noqa: E402
import samples  # noqa: E402
import event_vars as EV  # noqa: E402
from jvt_emulation import CUT as JVT_CUT, JVT_ETA_MAX, JVT_PT_MAX, FJVT_ETA_MIN, FJVT_ETA_MAX, FJVT_PT_MAX  # noqa: E402
from jvt_emulation import JVT_EFF_HS, FJVT_EFF_HS, FJVT_EFF_PU  # noqa: E402
from rwgt_weights import cap_basis  # noqa: E402
import vertex_correction as VC  # noqa: E402
import optimal_observables as OO  # noqa: E402

OUT = os.path.join(paths.VALIDATION, "pileup_study")
PAIRS = {"signal": "signal_paper", "aajj": "bkg_aajj", "vbf": "bkg_vbf", "vh": "bkg_vh", "tth": "bkg_tth"}
BRANCHES = ["job_id", "reco_stage", "reco_ph_pt", "reco_ph_eta", "reco_ph_phi", "reco_jet_pt", "reco_jet_eta",
            "reco_jet_phi", "reco_jet_m", "reco_jet_cef", "gen_jet_pt", "gen_jet_eta", "gen_jet_phi", "w_nominal",
            "ptcl_ph_eta", "ptcl_ph_phi"]
SIGW = ["w_at1bt0", "w_at0bt1", "w_at1bt1"]
VARIANTS = ["nopu_jvteff", "nopu_fwd50", "nopu_cen", "pu_nojvt", "pu_jvt", "pu_jvt_fwd50", "pu_jvt_cen"]
WIN = (121.0, 129.0)
OO_VARIANTS = ["nopu_jvteff", "nopu_fwd50", "pu_nojvt", "pu_jvt", "pu_jvt_fwd50"]


def slim(name):
    m = os.path.join(paths.DATA_SLIM, f"{name}_v2_merged.root")
    return m if os.path.exists(m) else None


def read(name, jobs=None):
    """Events of a slim restricted to the job_ids `jobs`; N_LHE of those jobs from the Metadata tree."""
    u = uproot.open(slim(name))
    t = u["Events"]
    br = [b for b in BRANCHES + SIGW if b in t.keys()]
    a = t.arrays(br, library="ak")
    md = u["Metadata"].arrays(["job_id", "n_lhe"], library="np")
    if jobs is None:
        jobs = set(np.unique(md["job_id"]).tolist())
    keep = np.isin(ak.to_numpy(a["job_id"]), list(jobs))
    nl = int(md["n_lhe"][np.isin(md["job_id"], list(jobs))].sum())
    return a[keep], nl, set(jobs)


def is_pileup(jeta, jphi, a):
    """Truth label per reco jet: no GenJet with pT > 4 GeV within dR < 0.6."""
    if "gen_jet_pt" not in a.fields:
        return ak.zeros_like(jeta, dtype=bool)
    gsel = a["gen_jet_pt"] > 4.0
    ge, gp = a["gen_jet_eta"][gsel], a["gen_jet_phi"][gsel]
    pairs = ak.cartesian([ak.zip({"e": jeta, "p": jphi}), ak.zip({"e": ge, "p": gp})], nested=True)
    d = np.hypot(pairs["0"]["e"] - pairs["1"]["e"], (pairs["0"]["p"] - pairs["1"]["p"] + np.pi) % (2 * np.pi) - np.pi)
    dmin = ak.fill_none(ak.min(d, axis=2), 9.0)
    return dmin > 0.6


def build(a, variant, rng):
    """Event variables (event_vars.compute) for one variant; returns dict of numpy arrays incl. selection and labels."""
    jpt, jeta, jphi, jm = a["reco_jet_pt"], a["reco_jet_eta"], a["reco_jet_phi"], a["reco_jet_m"]
    ph_eta = a["reco_ph_eta"]
    if variant.startswith("pu"):
        # re-point photons and jets from the smeared hard-scatter vertex; JVT regions and forward cuts keep the
        # detector eta
        ph_eta, jeta_pv, _ = VC.correct(a)
    else:
        jeta_pv = jeta
    je = np.sqrt((jpt * np.cosh(jeta_pv)) ** 2 + jm ** 2)
    jpz = jpt * np.sinh(jeta_pv)
    jy = 0.5 * np.log((je + jpz) / (je - jpz))
    pu = is_pileup(jeta_pv, jphi, a)   # GenJets point from the true vertex
    keep = (jpt > 30) & (abs(jy) < 4.4)
    aeta = abs(jeta)
    cen = (aeta < JVT_ETA_MAX) & (jpt < JVT_PT_MAX)
    fwd = (aeta > FJVT_ETA_MIN) & (aeta < FJVT_ETA_MAX) & (jpt < FJVT_PT_MAX)
    counts = ak.num(jpt)
    u = ak.unflatten(rng.random(int(ak.sum(counts))), counts)
    if variant.startswith("nopu"):
        # hard-scatter efficiency only (as jvt_emulation.jvt_eff_mask)
        p = ak.where(cen, JVT_EFF_HS, ak.where(fwd, FJVT_EFF_HS, 1.0))
        keep = keep & (u < p)
    elif variant.startswith("pu_jvt"):
        keep = keep & (~cen | (a["reco_jet_cef"] > JVT_CUT))
        # "fwdkeep" (stress test): no fJVT rejection of forward pile-up jets
        p = ak.where(pu, 1.0 if "fwdkeep" in variant else FJVT_EFF_PU, FJVT_EFF_HS)
        keep = keep & (~fwd | (u < p))
    if variant.endswith("fwd50"):
        keep = keep & ((aeta <= 2.5) | (jpt > 50))
    if variant.endswith("cen"):
        keep = keep & (aeta < 2.5)
    jpt, jeta, jphi, jm, jy, pu = (x[keep] for x in (jpt, jeta_pv, jphi, jm, jy, pu))

    def lead(x, k, fill=np.nan):
        return ak.to_numpy(ak.fill_none(ak.pad_none(x, 3, clip=True), fill)[:, k])
    ph = [ak.to_numpy(ak.fill_none(ak.pad_none(x, 2, clip=True), np.nan))
          for x in (a["reco_ph_pt"], ph_eta, a["reco_ph_phi"])]
    g1 = dict(pt=ph[0][:, 0], eta=ph[1][:, 0], phi=ph[2][:, 0])
    g2 = dict(pt=ph[0][:, 1], eta=ph[1][:, 1], phi=ph[2][:, 1])
    nj = ak.to_numpy(ak.num(jpt))
    ev = EV.compute(g1, g2, [dict(pt=lead(jpt, k), eta=lead(jeta, k), phi=lead(jphi, k), m=lead(jm, k)) for k in (0, 1)],
                    nj, ak.to_numpy(ak.sum(jpt, axis=1)), np.full(len(nj), np.nan), lead(jpt, 2))
    ev["pass"] = (ak.to_numpy(a["reco_stage"]) >= 3) & (nj >= 2)
    ev["diphoton"] = ak.to_numpy(a["reco_stage"]) >= 3
    ev["pu_lead2"] = (lead(pu, 0, False).astype(bool) | lead(pu, 1, False).astype(bool)) & (nj >= 2)
    ev["nfwd_lead2"] = (np.abs(ev["j1_eta"]) > 2.5).astype(int) + (np.abs(ev["j2_eta"]) > 2.5).astype(int)
    # grouped dphi_jj: jets split by y > y_yy / y < y_yy, dphi between the vector pT sums (as FilterH_v2)
    yyy = ev["y_yy"]
    fw = jy > yyy
    bw = jy < yyy
    sx = lambda m: ak.to_numpy(ak.sum((jpt * np.cos(jphi))[m], axis=1))  # noqa: E731
    sy = lambda m: ak.to_numpy(ak.sum((jpt * np.sin(jphi))[m], axis=1))  # noqa: E731
    ok = (ak.to_numpy(ak.sum(fw, axis=1)) > 0) & (ak.to_numpy(ak.sum(bw, axis=1)) > 0)
    ev["dphi_grp"] = np.where(ok, EV.wrap(np.arctan2(sy(fw), sx(fw)) - np.arctan2(sy(bw), sx(bw))), np.nan)
    ev["jet_eta_all"] = ak.to_numpy(ak.flatten(jeta[ak.num(jeta) >= 0]))
    ev["jet_pu_all"] = ak.to_numpy(ak.flatten(pu))
    ev["jet_evt_pass"] = np.repeat(ev["pass"], nj)
    return ev


def weights(a, key, br, nlhe):
    """fb per event: background w_nominal; signal (1,0), (0,1), interference (capped basis)."""
    f = br * 1e3 / nlhe
    if key == "signal":
        w10, w01, wi, _ = cap_basis(ak.to_numpy(a["w_at1bt0"]), ak.to_numpy(a["w_at0bt1"]), ak.to_numpy(a["w_at1bt1"]))
        return {"E": w10 * f, "O": w01 * f, "I": wi * f}
    return {"B": ak.to_numpy(a["w_nominal"]) * f}


def sigma_eff(x, w, frac=0.683):
    o = np.argsort(x)
    x, w = x[o], np.abs(w[o])
    c = np.cumsum(w) / w.sum()
    best = np.inf
    j = 0
    for i in range(len(x)):
        while j < len(x) - 1 and c[j] - c[i] < frac:
            j += 1
        if c[j] - c[i] < frac:
            break
        best = min(best, x[j] - x[i])
    return best / 2


def modulation(x, w):
    """<cos 2x>, <sin 2x> x 2 (the coefficients of 1 + c cos 2x + s sin 2x)."""
    ok = np.isfinite(x)
    x, w = x[ok], w[ok]
    return 2 * np.sum(w * np.cos(2 * x)) / np.sum(w), 2 * np.sum(w * np.sin(2 * x)) / np.sum(w)


def fisher_sigma(x, sig, bkg_x, bkg_w, lumi, nb=16, edges=None):
    """sigma(bt) from the shape of x (standard dphi or grouped): I = sum I_i^2 / (E_i + B_i) (a_t = 1, bt = 0)."""
    e = np.linspace(-np.pi, np.pi, nb + 1) if edges is None else edges
    E = np.histogram(x["s"], e, weights=sig["E"])[0] * lumi
    I = np.histogram(x["s"], e, weights=sig["I"])[0] * lumi
    I2 = np.histogram(x["s"], e, weights=sig["I"] ** 2)[0] * lumi ** 2
    B = sum(np.histogram(bx, e, weights=bw)[0] for bx, bw in zip(bkg_x, bkg_w)) * lumi
    # subtract the MC noise of the template (<I_i^2> = I_true^2 + sum w^2) so that samples of different size compare
    info = np.sum(np.maximum(I ** 2 - I2, 0) / np.maximum(E + B, 1e-12))
    return 1 / np.sqrt(info) if info > 0 else np.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lumi", type=float, default=300.0)
    ap.add_argument("--no-oo", action="store_true", help="skip the OO1 sensitivity (evalpsp, a few minutes)")
    args = ap.parse_args()
    for d in ("txt", "plots"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(2929)

    data = {}
    for key, base in PAIRS.items():
        if slim(f"{base}_pu") is None or slim(base) is None:
            print(f"warning: {key}: slim missing, skipped")
            continue
        apu, nl_pu, jobs = read(f"{base}_pu")
        anp, nl_np, _ = read(base, jobs)
        br = samples.get(base)["br"]
        data[key] = {}
        for v in VARIANTS:
            a, nl = (anp, nl_np) if v.startswith("nopu") else (apu, nl_pu)
            ev = build(a, v, rng)
            ev["w"] = weights(a, key, br, nl)
            ev["nlhe"] = nl
            data[key][v] = ev
        print(f"{key}: jobs {sorted(jobs)[:3]}.. ({len(jobs)}), N_LHE {nl_pu} (PU) / {nl_np} (noPU)")

    r_lines = []

    def R(s=""):
        print(s)
        r_lines.append(s)

    R(f"Pile-up study (<mu> = 55, delphes_card_ATLAS_Run3_PU_prod.tcl) vs no pile-up, same LHE events; L = {args.lumi} fb-1 for sigma(bt)")
    R("variants: " + ", ".join(VARIANTS))
    summary = {}
    for key, D in data.items():
        R("")
        R(f"=== {key}")
        R(f"{'variant':>13} {'sigma_reco [fb]':>16} {'rel. to nopu':>12} {'<N_j>':>6} {'f(>=1 fwd lead jet)':>20} {'f(PU jet in lead 2)':>20} {'2-photon eff':>13}")
        ref = None
        for v, ev in D.items():
            wmain = ev["w"]["E"] if key == "signal" else ev["w"]["B"]
            m = ev["pass"]
            s = wmain[m].sum()
            ref = s if v == "nopu_jvteff" else ref
            fw = np.average(ev["nfwd_lead2"][m] > 0, weights=np.abs(wmain[m]))
            fp = np.average(ev["pu_lead2"][m], weights=np.abs(wmain[m]))
            eff = np.abs(wmain[ev["diphoton"]]).sum() / np.abs(wmain).sum()
            R(f"{v:>13} {s:16.4g} {s / ref:12.3f} {np.average(ev['nj30'][m], weights=np.abs(wmain[m])):6.2f} {fw:20.3f} {fp:20.3f} {eff:13.3f}")
            summary.setdefault(key, {})[v] = dict(sigma=s, rel=s / ref, fwd=fw, pu=fp, eff=eff)
        if key == "signal":
            for v in ("nopu_jvteff", "pu_jvt"):
                ev = D[v]
                m = ev["pass"] & (ev["m_yy"] > 110) & (ev["m_yy"] < 140)
                R(f"   m_yy sigma_eff ({v}): {sigma_eff(ev['m_yy'][m], ev['w']['E'][m]):.3f} GeV")
            for v in VARIANTS:
                ev = D[v]
                m = ev["pass"] & (ev["dy_jj"] > 2) & (ev["m_yy"] > WIN[0]) & (ev["m_yy"] < WIN[1])
                c10, _ = modulation(ev["dphi_jj"][m], ev["w"]["E"][m])
                # interference sin(2dphi) per unit SM: <sin 2dphi>_I / sigma_E
                si = 2 * np.sum(ev["w"]["I"][m] * np.sin(2 * ev["dphi_jj"][m])) / np.sum(ev["w"]["E"][m])
                R(f"   |dy|>2 window, {v:>13}: SM cos(2dphi) coefficient c = {c10:+.4f}; interference sin(2dphi) per SM = {si:+.4f}")
                summary["signal"][v].update(c=c10, s_int=si)

    # expected sigma(bt) from the dphi_jj shape, with all backgrounds (LO), standard and grouped dphi
    if "signal" in data:
        R("")
        R(f"expected sigma(bt) at {args.lumi} fb-1 (Fisher, dphi_jj shape, signal + LO backgrounds, window {WIN}; statistics only)")
        R(f"{'variant':>13} " + " ".join(f"{c:>16}" for c in ("std, all", "std, |dy|>2", "grouped, all", "grouped, |dy|>2")))
        for v in VARIANTS:
            cells = []
            for var, dyc in (("dphi_jj", 0), ("dphi_jj", 2), ("dphi_grp", 0), ("dphi_grp", 2)):
                def sel(ev):
                    return ev["pass"] & (ev["dy_jj"] > dyc) & (ev["m_yy"] > WIN[0]) & (ev["m_yy"] < WIN[1]) & np.isfinite(ev[var])
                s = data["signal"][v]
                ms = sel(s)
                bx = [data[k][v][var][sel(data[k][v])] for k in data if k != "signal"]
                bw = [data[k][v]["w"]["B"][sel(data[k][v])] for k in data if k != "signal"]
                sig = {q: s["w"][q][ms] for q in ("E", "I")}
                cells.append(fisher_sigma({"s": s[var][ms]}, sig, bx, bw, args.lumi))
            R(f"{v:>13} " + " ".join(f"{c:16.3f}" for c in cells))
            summary["signal"][v]["sigma_bt"] = cells

    # the same with reco OO1 (Re interference / |M_at|^2 of g g -> H g g, analysis/optimal_observables.py) as the observable
    if "signal" in data and not args.no_oo:
        R("")
        R(f"expected sigma(bt) at {args.lumi} fb-1 from the reco OO1 shape (one-loop ME; 16 bins, equal no-PU SM signal; window {WIN})")
        R(f"{'variant':>13} " + " ".join(f"{c:>16}" for c in ("OO1, all", "OO1, |dy|>2", "std dphi, all", "gain OO1/dphi")))
        oo_cache = os.path.join(OUT, "cache")
        for key, D in data.items():
            for v in OO_VARIANTS:
                ev = D[v]
                m = ev["pass"] & (ev["m_yy"] > WIN[0]) & (ev["m_yy"] < WIN[1]) & np.isfinite(ev["j2_pt"])
                r_ = OO.compute(ev, f"{key}_{v}_n{len(m)}", oo_cache, mask=m, workers=8, chunk=4000)
                ev["OO1"] = np.where(m, r_["OO1_OL"], np.nan)
        s0 = data["signal"]["nopu_jvteff"]
        m0 = np.isfinite(s0["OO1"])
        q = np.clip(s0["OO1"][m0], *np.quantile(s0["OO1"][m0], [0.001, 0.999]))
        edges = np.quantile(q, np.linspace(0, 1, 17))
        edges[0], edges[-1] = -np.inf, np.inf
        for v in OO_VARIANTS:
            cells = []
            for dyc in (0, 2):
                def sel(ev):
                    return np.isfinite(ev["OO1"]) & (ev["dy_jj"] > dyc)
                s = data["signal"][v]
                ms = sel(s)
                bx = [data[k][v]["OO1"][sel(data[k][v])] for k in data if k != "signal"]
                bw = [data[k][v]["w"]["B"][sel(data[k][v])] for k in data if k != "signal"]
                sig = {q_: s["w"][q_][ms] for q_ in ("E", "I")}
                cells.append(fisher_sigma({"s": s["OO1"][ms]}, sig, bx, bw, args.lumi, edges=edges))
            std = summary["signal"][v]["sigma_bt"][0]
            cells += [std, (std / cells[0]) ** 2]
            R(f"{v:>13} " + " ".join(f"{c:16.3f}" for c in cells))
            summary["signal"][v]["sigma_bt_oo1"] = cells[:2]

    with open(os.path.join(OUT, "txt", "pileup_study.txt"), "w") as f:
        f.write("\n".join(r_lines) + "\n")
    json.dump(summary, open(os.path.join(OUT, "txt", "pileup_study.json"), "w"), indent=1, default=float)

    # plots: jet eta (all selected-event jets, and j2), pile-up fraction vs eta, dphi shapes
    for key in data:
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        e = np.linspace(-4.5, 4.5, 46)
        for v, col in (("nopu_jvteff", "k"), ("pu_nojvt", "#d62728"), ("pu_jvt", "#1f5aa6"), ("pu_jvt_fwd50", "#19a979")):
            ev = data[key][v]
            wm = ev["w"]["E"] if key == "signal" else ev["w"]["B"]
            m = ev["pass"]
            axs[0].hist(ev["j2_eta"][m], e, weights=np.abs(wm[m]), histtype="step", color=col, label=v, density=True)
            axs[2].hist(ev["dphi_jj"][m], np.linspace(-np.pi, np.pi, 17), weights=np.abs(wm[m]), histtype="step", color=col, density=True, label=v)
            if v.startswith("pu"):
                jm = ev["jet_evt_pass"]
                h_all, _ = np.histogram(ev["jet_eta_all"][jm], e)
                h_pu, _ = np.histogram(ev["jet_eta_all"][jm & ev["jet_pu_all"]], e)
                with np.errstate(divide="ignore", invalid="ignore"):
                    axs[1].step(0.5 * (e[1:] + e[:-1]), h_pu / h_all, where="mid", color=col, label=v)
        axs[0].set_xlabel(r"$\eta$ of the subleading jet")
        axs[0].legend(fontsize=7)
        axs[1].set_xlabel(r"jet $\eta$")
        axs[1].set_ylabel("fraction of pile-up jets (truth)")
        axs[1].legend(fontsize=7)
        axs[2].set_xlabel(r"signed $\Delta\phi_{jj}$")
        fig.suptitle(f"{key}: pile-up vs no pile-up (same LHE events)", fontsize=10)
        fig.savefig(os.path.join(OUT, "plots", f"pileup_{key}.png"), dpi=130)
        plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
