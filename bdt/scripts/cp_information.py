#!/usr/bin/env python
"""How much CP information on b_t survives a BDT selection (from a finished run's scores.pkl).

The ggH copies give E = w(1,0), O = w(0,1), I = w(1,1) - E - O per event. Near the SM N(bt) = E + bt I + bt^2 O, so a
binned observable has F_I = sum_b I_b^2 / (E_b + B_b) and sigma(bt) = 1/sqrt(F_I). The CP-even/odd shape separation is
D_quad = sum_b (O~_b - E_b)^2 / (E_b + B_b), O~ = O scaled to the SM yield. MC noise inflates I_b^2, so F_I subtracts
the MC variance V_b = sum_i I_i^2 of each bin; selections and categories need >= MIN_MC MC events.

    python scripts/cp_information.py --run runs/<run>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from hjj_bdt.evaluation.significance import asimov_z
from hjj_bdt.utils.rundir import repo_root

sys.path.insert(0, str(repo_root().parent / "analysis"))
import plot_style as PS  # noqa: E402

MIN_MC = 20
CP = {"ggh_at1bt0": (1, 0), "ggh_at0bt1": (0, 1), "ggh_at1bt1": (1, 1), "ggh_at1btm1": (1, -1)}
CP_LABEL = {(1, 0): r"$(a_t, b_t) = (1, 0)$, SM", (0, 1): r"$(0, 1)$, CP-odd", (1, 1): r"$(1, 1)$",
            (1, -1): r"$(1, -1)$"}
OBS = {"dphi_jj_signed": (r"$\Delta\phi_{jj}$ (signed)", "rad", np.linspace(-np.pi, np.pi, 25), True),
       "dphi_jj_grpfb": (r"$\Delta\phi_{jj}^{\mathrm{grp}}$ (grouped, fallback signed)", "rad",
                         np.linspace(-np.pi, np.pi, 25), True),
       "oo1_rwgt": (r"$\mathcal{O}_1$ (parton level, signal only)", None, None, False)}


def selection_vars(res: pd.DataFrame, metrics: dict):
    if metrics["strategy"] == "multiclass":
        p = res["pA_ggh"].to_numpy()
        if metrics["strategy_state"].get("mode", "two_cut") == "two_cut":
            with np.errstate(invalid="ignore", divide="ignore"):
                return p, p / (p + res["pA_vbf"].to_numpy())
        f = metrics["strategy_state"]["f_aajj"]
        with np.errstate(invalid="ignore", divide="ignore"):
            return p / (p + f * res["pA_aajj"].to_numpy() + (1 - f) * res["pA_vbf"].to_numpy()), None
    return res["pB_s1"].to_numpy(), res["pB_s2"].to_numpy()


def passes(x, y, t1, t2):
    m = np.nan_to_num(x, nan=-1.0) >= t1
    if y is not None and t2 is not None:
        m &= np.nan_to_num(y, nan=-1.0) >= t2
    return m


def build(rundir: Path, override=None, extra_cols=()):
    cfg = yaml.safe_load((rundir / "config.yaml").read_text())
    metrics = json.loads((rundir / "metrics.json").read_text())
    if override:
        metrics = {**metrics, "strategy_state": {**metrics["strategy_state"], **override}}
    res = pd.read_pickle(rundir / "scores.pkl")
    lo, hi = cfg["evaluation"]["mass_window"]
    x, y = selection_vars(res, metrics)
    res = res.assign(_x=x, _y=y if y is not None else np.nan)
    inwin = res["h_m"].between(lo, hi) & (res["eval_weight"] > 0)
    res = res[inwin]
    sample = res["sample"].astype(str)
    cols = list(dict.fromkeys(["job_id", "event_index", "_x", "_y"] + [c for c in OBS if c in res]
                              + [c for c in extra_cols if c in res]))
    sig = None
    for name, cp in CP.items():
        d = res.loc[sample == name, cols + ["eval_weight"]].rename(columns={"eval_weight": f"w{cp[0]}{cp[1]}"})
        sig = d if sig is None else sig.merge(d[["job_id", "event_index", f"w{cp[0]}{cp[1]}"]],
                                              on=["job_id", "event_index"], how="outer")
    sig = sig.fillna({c: 0.0 for c in sig if c.startswith("w")})
    sig["E"], sig["O"] = sig["w10"], sig["w01"]
    sig["I"] = sig["w11"] - sig["E"] - sig["O"]
    closure = float(abs((sig["E"] + sig["O"] - sig["I"]).sum() - sig["w1-1"].sum()) / sig["w1-1"].sum())
    bkg = res[res["process"].astype(str) != "ggh"]
    return cfg, metrics, sig, bkg, closure


def info(sig, bkg, msig, mbkg, var, edges):
    xs = sig[var].to_numpy()
    E = np.histogram(xs[msig], edges, weights=sig["E"].to_numpy()[msig])[0]
    O = np.histogram(xs[msig], edges, weights=sig["O"].to_numpy()[msig])[0]
    wi = sig["I"].to_numpy()[msig]
    I = np.histogram(xs[msig], edges, weights=wi)[0]
    V = np.histogram(xs[msig], edges, weights=wi ** 2)[0]
    B = np.histogram(bkg[var].to_numpy()[mbkg], edges, weights=bkg["eval_weight"].to_numpy()[mbkg])[0]
    den = E + B
    ok = den > 0
    Ot = O * (E.sum() / O.sum()) if O.sum() > 0 else O
    return {"F_I": float(np.sum((I[ok] ** 2 - V[ok]) / den[ok])), "F_I_raw": float(np.sum(I[ok] ** 2 / den[ok])),
            "D_quad": float(np.sum((Ot - E)[ok] ** 2 / den[ok])),
            "F_I_sigonly": float(np.sum((I[E > 0] ** 2 - V[E > 0]) / E[E > 0])), "S": float(E.sum()), "B": float(B.sum())}


def oo_edges(sig, msig):
    v = sig["oo1_rwgt"].to_numpy()[msig]
    v = v[v > -900]
    q = np.nanpercentile(v, [1, 99])
    lim = float(max(abs(q[0]), abs(q[1])))
    return np.linspace(-lim, lim, 25)


def grid_hists(sig, bkg, use_y, nx=50, ny=50):
    """E, O, I, B histogrammed in (x bin, y bin, signed-Delta-phi bin); x, y on [0, 1] in steps of 1/nx, 1/ny.
    Cut sums for x >= t1, y >= t2 are reverse cumulative sums, so the 2D WP scan and the category scan are fast."""
    edges = OBS["dphi_jj_signed"][2]
    nb = len(edges) - 1

    def h3(x, y, d, w):
        ix = np.clip((np.nan_to_num(x, nan=-1.0) * nx).astype(int), -1, nx - 1)
        iy = np.clip((np.nan_to_num(y, nan=-1.0) * ny).astype(int), -1, ny - 1) if use_y else np.zeros(len(x), int)
        idd = np.clip(np.digitize(d, edges) - 1, 0, nb - 1)
        ok = (ix >= 0) & (iy >= 0)
        flat = (ix[ok] * ny + iy[ok]) * nb + idd[ok]
        return np.bincount(flat, weights=w[ok], minlength=nx * ny * nb).reshape(nx, ny, nb)
    xs, ys, ds = sig["_x"].to_numpy(), sig["_y"].to_numpy(), sig["dphi_jj_signed"].to_numpy()
    H = {k: h3(xs, ys, ds, sig[k].to_numpy()) for k in ("E", "O", "I")}
    H["V"] = h3(xs, ys, ds, sig["I"].to_numpy() ** 2)
    H["nS"] = h3(xs, ys, ds, np.ones(len(sig)))
    bx, by, bd = bkg["_x"].to_numpy(), bkg["_y"].to_numpy(), bkg["dphi_jj_signed"].to_numpy()
    H["B"] = h3(bx, by, bd, bkg["eval_weight"].to_numpy())
    H["nB"] = h3(bx, by, bd, np.ones(len(bkg)))
    return H


def fisher_of(E, I, B, V):
    den = E + B
    return np.where(den > 0, (I ** 2 - V) / np.where(den > 0, den, 1.0), 0.0).sum(axis=-1)


def scan_2d(H):
    """F_I and Asimov Z for every (t1, t2) cut on the grid (cuts with < MIN_MC MC events: F_I = -inf)."""
    cum = {k: v[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1] for k, v in H.items()}
    F = fisher_of(cum["E"], cum["I"], cum["B"], cum["V"])
    F = np.where((cum["nS"].sum(-1) >= MIN_MC) & (cum["nB"].sum(-1) >= MIN_MC), F, -np.inf)
    S, B = cum["E"].sum(-1), cum["B"].sum(-1)
    Z = np.vectorize(lambda s, b: float(asimov_z(s, b)) if b > 0 else 0.0)(S, B)
    return F, Z, S, B


def _cat_F(H):
    h = {k: v.sum(axis=1) for k, v in H.items()}  # (x bin, dphi bin)
    c = {k: np.vstack([np.zeros((1, v.shape[1])), v.cumsum(0)]) for k, v in h.items()}

    def F(a, b):
        if c["nS"][b].sum() - c["nS"][a].sum() < MIN_MC or c["nB"][b].sum() - c["nB"][a].sum() < MIN_MC:
            return -np.inf
        return float(fisher_of(c["E"][b] - c["E"][a], c["I"][b] - c["I"][a], c["B"][b] - c["B"][a],
                               c["V"][b] - c["V"][a]))
    return F, h["E"].shape[0]


def categories(H_opt, H_eval, ncat):
    """Split of the x score (all y) into ncat categories, F_I summed over categories (each with its own Delta-phi
    template). The boundaries are chosen on H_opt and F_I is evaluated on H_eval (independent events), so the
    optimisation does not pick up MC fluctuations; the 1-category value is the no-BDT information."""
    Fo, nx = _cat_F(H_opt)
    Fe, _ = _cat_F(H_eval)
    splits = [[]]
    if ncat >= 2:
        splits += [[i] for i in range(1, nx)]
    if ncat >= 3:
        splits += [[i, j] for i in range(1, nx - 1) for j in range(i + 1, nx)]

    def total(F, b):
        e = [0] + b + [nx]
        return sum(F(e[k], e[k + 1]) for k in range(len(e) - 1))
    best = max(splits, key=lambda b: total(Fo, b))
    return best, total(Fe, best)


def summarise(sig, bkg, msig, mbkg):
    out = {"S_SM": float(sig["E"].to_numpy()[msig].sum()), "B": float(bkg["eval_weight"].to_numpy()[mbkg].sum())}
    out["asimov_z"] = float(asimov_z(out["S_SM"], out["B"]))
    for cp in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        out[f"S{cp}"] = float(sig[f"w{cp[0]}{cp[1]}"].to_numpy()[msig].sum())
    for var, (_, _, edges, with_b) in OBS.items():
        if var not in sig:
            continue
        e = oo_edges(sig, msig) if edges is None else edges
        m = msig & (sig[var].to_numpy() > -900)
        r = info(sig, bkg, m, mbkg, var, e)
        out[var] = r if with_b else {"F_I_sigonly": r["F_I_sigonly"]}
    return out


def shape_plot(sig, msig, title, outdir, name, extra):
    edges = OBS["dphi_jj_signed"][2]
    fig, ax, rx = PS.ratio_figure(figsize=(6.2, 5.8))
    xs = sig["dphi_jj_signed"].to_numpy()
    h = {}
    for k, cp in enumerate([(1, 0), (0, 1), (1, 1), (1, -1)]):
        w = sig[f"w{cp[0]}{cp[1]}"].to_numpy()
        n, dn = PS.hist(xs[msig], w[msig], edges)
        tot = n.sum()
        n, dn = n / tot / np.diff(edges), dn / tot / np.diff(edges)
        h[cp] = (n, dn)
        PS.step(ax, edges, n, color=PS.C[k], ls=PS.LS[k], label=CP_LABEL[cp])
        PS.band(ax, edges, n, dn, PS.C[k])
    for k, cp in enumerate([(0, 1), (1, 1), (1, -1)], start=1):
        PS.ratio(rx, edges, h[cp][0], h[cp][1], h[(1, 0)][0], h[(1, 0)][1], color=PS.C[k], ls=PS.LS[k])
    PS.ref_band(rx, edges, h[(1, 0)][0], h[(1, 0)][1])
    ax.set_ylabel(r"$(1/N)\,\mathrm{d}N/\mathrm{d}\Delta\phi_{jj}$ [1/rad]")
    rx.set_ylabel("Shape / SM")
    PS.axis_label(rx, r"$\Delta\phi_{jj}$ (signed)", "rad")
    rx.set_xlim(edges[0], edges[-1])
    rx.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    rx.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    PS.auto_ratio_limits(rx)
    ax.set_ylim(0, None)
    PS.headroom(ax, False, factor_lin=1.45)
    ax.legend(loc="upper center", ncol=2, title=title, fontsize=8.5, title_fontsize=9)
    PS.process_label(ax, f"reco, ggF signal, {extra}", fontsize=7)
    PS.save(fig, outdir, name)


def scan_plot(rows, base, best_t1, fbest_t1, xlabel, outdir, extra):
    import matplotlib.pyplot as plt
    t = np.array([r["t1"] for r in rows])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.2, 6.4), sharex=True,
                                 gridspec_kw=dict(height_ratios=(1.4, 1), hspace=0.05))
    curves = [("S_SM", r"signal efficiency, SM"), ("B", "background efficiency"),
              ("F_I", r"$F_{b_t}$ (signed $\Delta\phi_{jj}$) retained"), ("D_quad", r"CP-even/odd shape separation retained")]
    top = 1.0
    for k, (key, lab) in enumerate(curves):
        v = np.array([r[key] if key in ("S_SM", "B") else r["dphi_jj_signed"][key] for r in rows])
        b0 = base[key] if key in ("S_SM", "B") else base["dphi_jj_signed"][key]
        ax.plot(t, v / b0, color=PS.C[k], ls=PS.LS[k], label=lab)
        top = max(top, float(np.nanmax(v / b0)))
    ax.set_ylabel("Fraction of no-BDT value")
    ax.set_ylim(0, 1.55 * top)
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    sig_bt = np.array([1 / np.sqrt(r["dphi_jj_signed"]["F_I"]) if r["dphi_jj_signed"]["F_I"] > 0 else np.nan
                       for r in rows])
    bx.plot(t, sig_bt, color=PS.C_REF, label=r"expected $\sigma(b_t)$, signed $\Delta\phi_{jj}$ with background")
    bx.set_ylabel(r"expected $\sigma(b_t)$")
    lo_, hi_ = np.nanmin(sig_bt), np.nanmax(sig_bt)
    bx.set_ylim(lo_ - 0.05 * (hi_ - lo_), hi_ + 0.75 * (hi_ - lo_))
    for a in (ax, bx):
        a.axvline(best_t1, color=PS.C[4], ls=":", lw=1.2)
        a.axvline(fbest_t1, color=PS.C[5], ls="--", lw=1.2)
    bx.plot([], [], color=PS.C[4], ls=":", label="WP of the run (max Asimov Z)")
    bx.plot([], [], color=PS.C[5], ls="--", label=r"min $\sigma(b_t)$ along this scan")
    bx.legend(loc="upper left", fontsize=8)
    PS.axis_label(bx, xlabel)
    PS.process_label(ax, f"reco, {extra}", fontsize=7)
    PS.save(fig, outdir, "scan_cp_information")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--metric", default=None, help="which best WP of metrics.json (default: the run's metric)")
    ap.add_argument("--f-aajj", type=float, default=None,
                    help="multiclass only: select on D = p(ggH)/(p(ggH) + f p(yyjj) + (1-f) p(VBF)) instead of the run's "
                         "selection (f = 1: ggH vs continuum only); the WP is then the max-Z point of the D scan")
    ap.add_argument("--tag", default="", help="suffix of the output directory")
    args = ap.parse_args()
    PS.style()
    rundir = Path(args.run).resolve()
    out = rundir / ("cp_information" + (f"_{args.tag}" if args.tag else ""))
    override = None
    if args.f_aajj is not None:
        override = {"mode": "discriminant", "f_aajj": args.f_aajj}
    cfg, metrics, sig, bkg, closure = build(rundir, override)
    metric = args.metric or metrics["metric"]
    wp = metrics["best"][metric]
    t1, t2 = wp["t1"], wp["t2"]
    if override:
        t2 = None
        zs = []
        for tt in np.round(np.arange(0.0, 0.99, 0.01), 3):
            ms = passes(sig["_x"].to_numpy(), None, tt, None)
            mb = passes(bkg["_x"].to_numpy(), None, tt, None)
            if mb.sum() < MIN_MC or ms.sum() < MIN_MC:
                break
            z = asimov_z(sig["E"].to_numpy()[ms].sum(), bkg["eval_weight"].to_numpy()[mb].sum())
            zs.append((float(z), float(tt)))
        t1 = max(zs)[1]
    lumi_fb = cfg["weights"]["luminosity"] / 1000.0
    extra = f"{lumi_fb:.0f} fb$^{{-1}}$, {cfg['evaluation']['mass_window'][0]:.0f}" \
            f"$<m_{{\\gamma\\gamma}}<${cfg['evaluation']['mass_window'][1]:.0f} GeV, {cfg.get('name')}"

    msig_all = np.ones(len(sig), bool)
    mbkg_all = np.ones(len(bkg), bool)
    msig_wp = passes(sig["_x"].to_numpy(), sig["_y"].to_numpy() if t2 is not None else None, t1, t2)
    has_y = not np.all(np.isnan(bkg["_y"].to_numpy())) and t2 is not None
    mbkg_wp = passes(bkg["_x"].to_numpy(), bkg["_y"].to_numpy() if has_y else None, t1, t2)
    nocut, atwp = summarise(sig, bkg, msig_all, mbkg_all), summarise(sig, bkg, msig_wp, mbkg_wp)

    rows = []
    for tt in np.round(np.arange(0.0, 0.96, 0.02), 3):
        ms = passes(sig["_x"].to_numpy(), sig["_y"].to_numpy() if has_y else None, tt, t2 if has_y else None)
        mb = passes(bkg["_x"].to_numpy(), bkg["_y"].to_numpy() if has_y else None, tt, t2 if has_y else None)
        if ms.sum() < 200 or mb.sum() < 20:
            break
        r = summarise(sig, bkg, ms, mb)
        r["t1"] = float(tt)
        rows.append(r)
    best_f = max(rows, key=lambda r: r["dphi_jj_signed"]["F_I"])

    def retention(a):
        return {v: a[v]["F_I"] / nocut[v]["F_I"] for v in ("dphi_jj_signed", "dphi_jj_grpfb") if v in a}

    report = {"run": str(rundir), "metric": metric, "wp": {"t1": t1, "t2": t2}, "morph_closure_1m1": closure,
              "no_cut": nocut, "at_wp": atwp, "retention_at_wp": retention(atwp),
              "eps_ratio_odd_over_sm_at_wp": atwp["S(0, 1)"] / nocut["S(0, 1)"] / (atwp["S(1, 0)"] / nocut["S(1, 0)"]),
              "best_fisher_along_t1_scan": {"t1": best_f["t1"], "t2": t2, "asimov_z": best_f["asimov_z"],
                                            "sigma_bt": 1 / np.sqrt(best_f["dphi_jj_signed"]["F_I"])},
              "scan": rows}
    for k in ("no_cut", "at_wp"):
        report[k]["sigma_bt_dphi"] = 1 / np.sqrt(report[k]["dphi_jj_signed"]["F_I"])
    # optimise on one half of the events (event_index parity), evaluate on the other, both ways; x2 for the full yield
    halves, halves_x = [], []
    for par in (0, 1):
        ms_, mb_ = (sig["event_index"].to_numpy() % 2 == par), (bkg["event_index"].to_numpy() % 2 == par)
        halves.append(grid_hists(sig[ms_], bkg[mb_], has_y))
        halves_x.append(grid_hists(sig[ms_], bkg[mb_], False, ny=1))  # categories in x only: every event counts
    best2d, cats = [], {n: [] for n in (1, 2, 3)}
    for a, b in ((0, 1), (1, 0)):
        Fa, _, _, _ = scan_2d(halves[a])
        Fb, Zb, Sb, Bb = scan_2d(halves[b])
        i, j = np.unravel_index(np.argmax(Fa), Fa.shape)
        best2d.append({"t1": i / Fa.shape[0], "t2": (j / Fa.shape[1]) if has_y else None, "F_I": 2 * float(Fb[i, j]),
                       "asimov_z_half": float(Zb[i, j])})
        for n in cats:
            bnd, f = categories(halves_x[a], halves_x[b], n)
            cats[n].append({"boundaries": [x / halves_x[a]["E"].shape[0] for x in bnd], "F_I": 2 * f})

    def sig_bt(f):
        return float(1 / np.sqrt(f)) if f > 0 else None
    report["best_fisher_2d_heldout"] = [{**d, "sigma_bt": sig_bt(d["F_I"])} for d in best2d]
    report["categories_heldout"] = {f"{n}cat": [{**d, "sigma_bt": sig_bt(d["F_I"])} for d in v] for n, v in cats.items()}
    out.mkdir(exist_ok=True)
    (out / "cp_information.json").write_text(json.dumps(report, indent=2, default=float))

    shape_plot(sig, msig_all, "before BDT selection", out, "dphi_shapes_before", extra)
    shape_plot(sig, msig_wp, f"after BDT selection ($t_1$={t1}" + (f", $t_2$={t2})" if t2 is not None else ")"), out,
               "dphi_shapes_after", extra)
    xlabel = {"multiclass": r"threshold $t_1$ on $p(\mathrm{ggH})$", "chained": r"threshold $t_1$ on stage-1 score"}
    if override:
        xlabel["multiclass"] = (r"threshold on $p(\mathrm{ggH})/[p(\mathrm{ggH})+p(\gamma\gamma jj)]$" if args.f_aajj == 1.0
                                else rf"threshold on $D$ ($f_{{\gamma\gamma jj}}$ = {args.f_aajj})")
    scan_plot(rows, nocut, t1, best_f["t1"],
              xlabel.get(metrics["strategy"], "t1") + (f" ($t_2$ = {t2})" if t2 is not None else ""), out, extra)

    print(f"run {rundir.name}: morph closure (1,-1) {closure:.1e}")
    print(f"{'':14s}{'S_SM':>9s}{'B':>10s}{'Z_A':>7s}{'F_I(dphi)':>11s}{'sigma(bt)':>10s}{'D_quad':>9s}{'F_I sig-only OO1':>18s}")
    for lab, a in (("no BDT", nocut), ("at WP", atwp)):
        print(f"{lab:14s}{a['S_SM']:9.1f}{a['B']:10.0f}{a['asimov_z']:7.2f}{a['dphi_jj_signed']['F_I']:11.2f}"
              f"{a['sigma_bt_dphi']:10.3f}{a['dphi_jj_signed']['D_quad']:9.2f}"
              f"{a.get('oo1_rwgt', {}).get('F_I_sigonly', np.nan):18.1f}")
    print("F_I retention at WP:", {k: round(v, 3) for k, v in report["retention_at_wp"].items()},
          " eps(0,1)/eps(1,0):", round(report["eps_ratio_odd_over_sm_at_wp"], 3))
    print("best sigma(bt) along t1 scan:", report["best_fisher_along_t1_scan"])
    print("best (t1, t2) for sigma(bt), chosen on one half, sigma on the other:",
          [(d["t1"], d["t2"], round(d["sigma_bt"], 3) if d["sigma_bt"] else None) for d in report["best_fisher_2d_heldout"]])
    print("score categories, held out (boundaries, sigma(bt)):",
          {k: [(d["boundaries"], round(d["sigma_bt"], 3) if d["sigma_bt"] else None) for d in v]
           for k, v in report["categories_heldout"].items()})
    print(out)


if __name__ == "__main__":
    main()
