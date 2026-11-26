#!/usr/bin/env python
"""BDT categories / working point chosen by the expected sigma(b_t) of the CP fit instead of a significance.

Figure of merit: the Fisher information on b_t of the CP observable (binning of cp_constraints.py) summed over
categories, F = sum (I^2 - V_I) / (E + B), with the MC noise of I subtracted; sigma(b_t) = 1/sqrt(F).
  1. Stage-1 score categories: for N = 1..--max-cat the boundaries maximising F, found exactly by dynamic programming
     on a grid of signal-s1 quantiles. To control overfitting the boundaries are chosen on one event half and F is
     evaluated on the other.
  2. A single working point chosen by sigma(b_t) in the same way, next to the max-Z one.
  3. Method A 68% CL half widths for the current and the optimised categories.

    python scripts/optimize_cp_categories.py --run runs/<run>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cp_constraints as CC  # noqa: E402
import cp_information as C  # noqa: E402
import oo_study as OS  # noqa: E402
import validate_cp_bdt as VB  # noqa: E402

PS = C.PS
PROJECT = VB.PROJECT
T2_GRID = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
ADD = ("E", "I", "O", "V", "H", "C", "VI", "s2", "nS", "nB")


def fisher(T):
    return CC.fisher([T])


def tsum(Ts):
    return {k: sum(T[k] for T in Ts) for k in ADD}


class Ctx:
    """signal / background in the mass window with the bin index of the observable and the BDT scores."""

    def __init__(self, rundir, obs, nb, win):
        cfg, metrics, res, oos = OS.load(rundir)
        res, oocols = OS.attach(res, oos)
        self.metrics = metrics
        sig = VB.signal_table(res, oocols)
        bkg = res[(res["process"].astype(str) != "ggh") & (res["eval_weight"] > 0)]
        hs, hb = sig["h_m"].to_numpy(), bkg["h_m"].to_numpy()
        sig = sig[(hs > win[0]) & (hs < win[1])].reset_index(drop=True)
        bkg = bkg[(hb > win[0]) & (hb < win[1])].reset_index(drop=True)
        cols, kind = CC.OBS[obs][0], CC.OBS[obs][1]
        vs = [sig[c].to_numpy() for c in cols]
        vb = [bkg[c].to_numpy() if c in bkg else np.full(len(bkg), np.nan) for c in cols]
        ok = np.all([np.isfinite(v) for v in vs], axis=0)
        self.edges = CC.edges_for(kind, [v[ok] for v in vs], nb)
        self.idx_s, self.nb = CC.indices(vs, self.edges)
        self.idx_b, _ = CC.indices(vb, self.edges)
        self.sig, self.bkg = sig, bkg
        self.s1_s = np.nan_to_num(sig["_x"].to_numpy(), nan=-1.0)
        self.s1_b = np.nan_to_num(bkg["_x"].to_numpy(), nan=-1.0)
        self.s2_s, self.s2_b = sig["_y"].to_numpy(), bkg["_y"].to_numpy()
        self.half_s = [sig["event_index"].to_numpy() % 2 == p for p in (0, 1)]
        self.half_b = [bkg["event_index"].to_numpy() % 2 == p for p in (0, 1)]
        self.no_sb = np.zeros(len(bkg), bool)

    def templates(self, ms, mb, half=None):
        if half is not None:
            ms, mb = ms & self.half_s[half], mb & self.half_b[half]
        T = CC.build(self.sig, self.bkg, self.idx_s, self.idx_b, self.nb, ms, mb, self.no_sb)
        if half is not None:
            T = CC.scale(T, 2.0)         # VI x 4
        return T

    def cat_masks(self, bounds, t2=None):
        e = [-np.inf] + list(bounds) + [np.inf]
        ys = np.ones(len(self.sig), bool) if t2 is None else C.passes(self.s1_s, self.s2_s, -np.inf, t2)
        yb = np.ones(len(self.bkg), bool) if t2 is None else C.passes(self.s1_b, self.s2_b, -np.inf, t2)
        return [((self.s1_s >= e[k]) & (self.s1_s < e[k + 1]) & ys, (self.s1_b >= e[k]) & (self.s1_b < e[k + 1]) & yb)
                for k in range(len(e) - 1)]

    def cat_templates(self, bounds, half=None):
        return [self.templates(ms, mb, half) for ms, mb in self.cat_masks(bounds)]


def valid(T, min_bkg, min_sig):
    return T["nB"].sum() >= min_bkg and T["nS"].sum() >= min_sig


def dp_best(slices, nmax, min_bkg, min_sig):
    """exact best split of the ordered slices into n contiguous categories, n = 1..nmax (max sum of F)."""
    K = len(slices)
    cum = {k: np.vstack([np.zeros_like(slices[0][k])[None], np.cumsum([s[k] for s in slices], axis=0)]) for k in ADD}
    F = np.full((K + 1, K + 1), -np.inf)
    for a in range(K):
        for b in range(a + 1, K + 1):
            T = {k: cum[k][b] - cum[k][a] for k in ADD}
            if valid(T, min_bkg, min_sig):
                F[a, b] = fisher(T)
    best = np.full((nmax + 1, K + 1), -np.inf)
    arg = np.zeros((nmax + 1, K + 1), int)
    best[0, 0] = 0.0
    for n in range(1, nmax + 1):
        for b in range(1, K + 1):
            v = best[n - 1, :b] + F[:b, b]
            arg[n, b] = int(np.argmax(v))
            best[n, b] = v[arg[n, b]]
    out = {}
    for n in range(1, nmax + 1):
        if not np.isfinite(best[n, K]):
            continue
        cuts, b = [], K
        for m in range(n, 0, -1):
            a = arg[m, b]
            cuts.append(a)
            b = a
        out[n] = sorted(cuts)[1:]          # slice indices of the inner boundaries
    return out


def sig_of(F):
    return VB.sigma(F)


def method_a(Ts, lumi):
    Tl = [CC.scale(T, lumi / CC.LUMI0) for T in Ts]
    at, bt = CC.grids(lumi)
    iv, _, _ = CC.intervals(CC.combined_q(Tl, at, bt), at, bt)
    return {"hw68": 0.5 * (iv["bt_68"][1] - iv["bt_68"][0]), "hw95": 0.5 * (iv["bt_95"][1] - iv["bt_95"][0]),
            "bt_68": iv["bt_68"], "bt_95": iv["bt_95"]}


# ------------------------------------------------------------------------------------------------------------ plots
def ncat_plot(rows, current, outdir, extra):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    n = np.array([r["ncat"] for r in rows])
    ho = np.array([[r["sigma_heldout"][0], r["sigma_heldout"][1]] for r in rows])
    ax.fill_between(n, ho.min(1), ho.max(1), color=PS.C[0], alpha=0.25, lw=0)
    ax.plot(n, ho.mean(1), color=PS.C[0], marker="o", ms=4,
            label=r"Fisher $\sigma(b_t)$, boundaries from the other event half (band: the two halves)")
    ax.plot(n, [r["sigma_full"] for r in rows], color=PS.C[1], ls="--", marker="s", ms=4,
            label=r"Fisher $\sigma(b_t)$, boundaries from all events")
    ax.plot(n, [r["methodA"]["300"]["hw68"] for r in rows], color=PS.C[2], ls="-.", marker="^", ms=4,
            label=r"method A 68% CL half width (all events)")
    ax.axhline(current["methodA"]["300"]["hw68"], color=PS.C_REF, ls=":", lw=1.2,
               label=rf"current 3 categories ({current['bounds'][0]}, {current['bounds'][1]}), method A")
    ax.set_xticks(n)
    PS.axis_label(ax, "number of stage-1 score categories")
    PS.axis_label(ax, r"expected $\sigma(b_t)$", axis="y")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.6 * (hi - lo))
    ax.legend(loc="upper right", fontsize=7.2)
    PS.process_label(ax, rf"$\mathcal{{O}}_1\times\mathcal{{O}}_2$, {extra}", fontsize=6.8)
    PS.save(fig, outdir, "sigma_bt_vs_ncat")


def wp_plot(scan, wp_z, wp_best, outdir, extra):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for k, t2 in enumerate(T2_GRID):
        r = [x for x in scan if x["t2"] == t2 and x["sigma"] is not None]
        if r:
            ax.plot([x["t1"] for x in r], [x["sigma"] for x in r], color=PS.C[k], ls=PS.LS[k], label=rf"$t_2$ = {t2}")
    ax.plot(wp_z["t1"], wp_z["sigma"], marker="*", ms=13, color=PS.C_REF, ls="none",
            label=rf"max-$Z_A$ WP ($t_1$={wp_z['t1']}, $t_2$={wp_z['t2']})")
    ax.plot(wp_best["t1"], wp_best["sigma"], marker="P", ms=10, color=PS.C[7], mec="k", ls="none",
            label=rf"min-$\sigma(b_t)$ WP ($t_1$={wp_best['t1']:.2f}, $t_2$={wp_best['t2']})")
    PS.axis_label(ax, r"threshold $t_1$ on the stage-1 score ($s_1 \geq t_1$, $s_2 \geq t_2$)")
    ax.text(0.98, 0.04, r"$s_2$ exists only for $s_1 \geq t_1^{\mathrm{train}}$ = 0.65", transform=ax.transAxes, ha="right", fontsize=7.4)
    PS.axis_label(ax, r"expected Fisher $\sigma(b_t)$, one selection", axis="y")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.55 * (hi - lo))
    ax.legend(loc="upper left", fontsize=7.4, ncol=2)
    PS.process_label(ax, rf"$\mathcal{{O}}_1\times\mathcal{{O}}_2$, {extra}", fontsize=6.8)
    PS.save(fig, outdir, "sigma_bt_vs_wp")


def boundaries_plot(ctx, rows, current, outdir, extra):
    """signal / background s1 distributions with the category boundaries of each N."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    e = np.linspace(0, 1, 51)
    ns, dns = PS.hist(ctx.s1_s, ctx.sig["E"].to_numpy(), e)
    nbk, dnb = PS.hist(ctx.s1_b, ctx.bkg["eval_weight"].to_numpy(), e)
    PS.step(ax, e, ns / ns.sum(), color=PS.C[0], label="ggF signal, SM (unit area)")
    PS.band(ax, e, ns / ns.sum(), dns / ns.sum(), PS.C[0])
    PS.step(ax, e, nbk / nbk.sum(), color=PS.C[1], ls="--", label=r"all backgrounds (unit area)")
    PS.band(ax, e, nbk / nbk.sum(), dnb / nbk.sum(), PS.C[1])
    ax.set_yscale("log")
    ymin, ymax = 1e-4, 30
    ax.set_ylim(ymin, ymax)
    for k, r in enumerate(rows[1:], start=1):
        for b in r["bounds"]:
            ax.plot([b, b], [ymin, ymin * 3 ** (k + 1)], color=PS.C[(k + 1) % 8], lw=1.4)
        ax.plot([], [], color=PS.C[(k + 1) % 8], lw=1.4, label=f"{r['ncat']} categories: " + ", ".join(f"{b:.3f}" for b in r["bounds"]))
    for b in current["bounds"]:
        ax.axvline(b, color=PS.C_REF, ls=":", lw=1.2)
    ax.plot([], [], color=PS.C_REF, ls=":", label="current boundaries")
    PS.axis_label(ax, "stage-1 BDT score $s_1$")
    PS.axis_label(ax, "fraction of events / 0.02", axis="y")
    ax.legend(loc="upper left", fontsize=6.6, ncol=2)
    PS.process_label(ax, extra, fontsize=6.8)
    PS.save(fig, outdir, "category_boundaries")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--obs", default="OO1xOO2")
    ap.add_argument("--nbins", default=None, help="binning of the observable (default: the run's cp_constraints nominal)")
    ap.add_argument("--max-cat", type=int, default=6)
    ap.add_argument("--grid", type=int, default=40, help="candidate boundaries: quantiles of the SM-signal s1")
    ap.add_argument("--min-bkg-mc", type=int, default=1000, help="background MC events per category")
    ap.add_argument("--min-sig-mc", type=int, default=200, help="signal MC events per category")
    ap.add_argument("--window", type=float, nargs=2, default=list(OS.WIN), metavar=("LO", "HI"))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    PS.style()
    rundir = Path(args.run).resolve()
    vdir = PROJECT / "validation" / "bdt_cp" / rundir.name
    out = vdir / ("cp_selection_opt" + (f"_{args.tag}" if args.tag else ""))
    plots, txt = out / "plots", out / "txt"
    for d in (plots, txt):
        d.mkdir(parents=True, exist_ok=True)
    if args.nbins:
        nb = tuple(int(x) for x in args.nbins.split(",")) if "," in args.nbins else int(args.nbins)
    else:
        nb = eval(json.loads((vdir / "cp_constraints" / "txt" / "summary.json").read_text())["nominal_binning"][args.obs])
    ctx = Ctx(rundir, args.obs, nb, tuple(args.window))
    lim = dict(min_bkg=args.min_bkg_mc, min_sig=args.min_sig_mc)
    extra = (f"{args.window[0]:.0f}$<m_{{\\gamma\\gamma}}<${args.window[1]:.0f} GeV, {CC.LUMI0:.0f} fb$^{{-1}}$, stat. only, "
             f"{rundir.name.split('_', 2)[-1]}")
    print(f"{rundir.name}: {args.obs} binning {nb}, {len(ctx.sig)} signal / {len(ctx.bkg)} background MC events in the window")

    # candidate boundaries and per-slice templates (all events, each half)
    q = np.quantile(ctx.s1_s[ctx.s1_s >= 0], np.linspace(0, 1, args.grid + 1)[1:-1])
    grid = np.unique(np.round(q, 3))
    slices = {h: [ctx.templates(ms, mb, h) for ms, mb in ctx.cat_masks(grid)] for h in (None, 0, 1)}

    # 1. categories
    current = {"bounds": list(OS.CATS)}
    Tc = ctx.cat_templates(current["bounds"])
    current.update({"sigma_full": sig_of(CC.fisher(Tc)),
                    "sigma_halves": [sig_of(CC.fisher(ctx.cat_templates(current["bounds"], h))) for h in (0, 1)],
                    "methodA": {f"{L:.0f}": method_a(Tc, L) for L in CC.LUMIS},
                    "mc": [[float(T["nS"].sum()), float(T["nB"].sum())] for T in Tc]})
    opt = {h: dp_best(slices[h], args.max_cat, **lim) for h in (None, 0, 1)}
    rows = []
    for n in range(1, args.max_cat + 1):
        if n not in opt[None] or n not in opt[0] or n not in opt[1]:
            continue
        held = []
        for a, b in ((0, 1), (1, 0)):
            bounds = [float(grid[i - 1]) for i in opt[a][n]]
            held.append(sig_of(CC.fisher(ctx.cat_templates(bounds, b))))
        bounds = [float(grid[i - 1]) for i in opt[None][n]]
        Ts = ctx.cat_templates(bounds)
        rows.append({"ncat": n, "bounds": bounds,
                     "bounds_halves": [[float(grid[i - 1]) for i in opt[h][n]] for h in (0, 1)],
                     "sigma_heldout": held, "sigma_full": sig_of(CC.fisher(Ts)),
                     "methodA": {f"{L:.0f}": method_a(Ts, L) for L in CC.LUMIS},
                     "mc": [[float(T["nS"].sum()), float(T["nB"].sum())] for T in Ts],
                     "min_bkg_mc_per_bin": float(min(T["nB"][(T["V"] + T["H"] + T["C"]) > 0].min() for T in Ts))})
        r = rows[-1]
        print(f"N={n}: bounds {', '.join(f'{b:.3f}' for b in bounds)}  held-out sigma {held[0]:.3f}/{held[1]:.3f}  "
              f"all-events {r['sigma_full']:.3f}  method A 300 {r['methodA']['300']['hw68']:.3f} 3000 "
              f"{r['methodA']['3000']['hw68']:.3f}", flush=True)

    # 2. single working point by sigma(b_t), held out; next to the run's max-Z WP
    wpz = ctx.metrics["best"][ctx.metrics["metric"]]
    # chained BDT: s2 exists only for s1 >= t1_train (NaN fails s2 >= t2), so only t1 >= t1_train gives distinct selections
    t1_train = float(ctx.metrics.get("strategy_state", {}).get("t1_train", -np.inf))
    cands = [(t2, float(t1)) for t2 in T2_GRID for t1 in grid if t1 >= t1_train]
    scan = []
    tops = {}
    for h in (None, 0, 1):
        for t2 in T2_GRID:
            sl = [ctx.templates(ms, mb, h) for ms, mb in ctx.cat_masks(grid, t2=t2)]
            for i in range(len(grid)):        # s1 >= grid[i]: slices i+1 .. end
                T = tsum(sl[i + 1:])
                tops[(h, t2, float(grid[i]))] = fisher(T) if valid(T, **lim) else -np.inf
    for t2, t1 in cands:
        F = tops[(None, t2, t1)]
        scan.append({"t1": t1, "t2": t2, "sigma": sig_of(F) if np.isfinite(F) else None})
    wp_held = []
    for a, b in ((0, 1), (1, 0)):
        t2, t1 = max(cands, key=lambda k: tops[(a, k[0], k[1])])
        wp_held.append({"t1": t1, "t2": t2, "sigma_other_half": sig_of(tops[(b, t2, t1)])})
    t2b, t1b = max(cands, key=lambda k: tops[(None, k[0], k[1])])

    def wp_eval(t1, t2):
        ms = C.passes(ctx.s1_s, ctx.s2_s, t1, t2)
        mb = C.passes(ctx.s1_b, ctx.s2_b, t1, t2)
        T = ctx.templates(ms, mb)
        return {"t1": t1, "t2": t2, "sigma": sig_of(fisher(T)), "S": float(T["E"].sum()),
                "B": float((T["V"] + T["H"] + T["C"]).sum()), "methodA": {f"{L:.0f}": method_a([T], L) for L in CC.LUMIS}}
    wp_z = wp_eval(wpz["t1"], wpz["t2"])
    wp_best = wp_eval(t1b, t2b)
    wp_plot(scan, wp_z, wp_best, plots, extra)
    ncat_plot(rows, current, plots, extra)
    boundaries_plot(ctx, rows, current, plots, extra)

    summary = {"run": str(rundir), "observable": args.obs, "binning": str(nb), "window": args.window,
               "limits": lim, "grid": grid.tolist(), "current": current, "categories": rows,
               "wp_max_z": wp_z, "wp_min_sigma": wp_best, "wp_min_sigma_heldout": wp_held, "wp_scan": scan}
    (txt / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    L = [f"run {rundir.name}; {args.obs} {nb}; {args.window[0]:.0f}-{args.window[1]:.0f} GeV; stat. only",
         f"min MC per category: background {lim['min_bkg']}, signal {lim['min_sig']}; boundary grid {len(grid)} signal-s1 quantiles",
         "",
         f"{'categories':12s}{'boundaries (s1)':34s}{'held-out F':>14s}{'all F':>8s}{'A 300':>8s}{'A 3000':>8s}{'min bkg MC/bin':>16s}",
         f"{'current 3':12s}{', '.join(f'{b:.3f}' for b in current['bounds']):34s}"
         f"{np.mean(current['sigma_halves']):14.3f}{current['sigma_full']:8.3f}{current['methodA']['300']['hw68']:8.3f}"
         f"{current['methodA']['3000']['hw68']:8.3f}{'':>16s}"]
    for r in rows:
        L.append(f"{r['ncat']:<12d}{', '.join(f'{b:.3f}' for b in r['bounds']):34s}{np.mean(r['sigma_heldout']):14.3f}"
                 f"{r['sigma_full']:8.3f}{r['methodA']['300']['hw68']:8.3f}{r['methodA']['3000']['hw68']:8.3f}{r['min_bkg_mc_per_bin']:16.0f}")
    L += ["", "held-out F = Fisher sigma(b_t) with boundaries chosen on one event half, evaluated on the other (mean of both ways);",
          "all F = boundaries and sigma from all events; A = method A 68% CL half width on b_t (Asimov SM, a_t profiled).",
          "", "single working point (s1 >= t1, s2 >= t2):"]
    for lab, w in (("max Z_A (run)", wp_z), ("min sigma(b_t)", wp_best)):
        L.append(f"  {lab:16s} t1 {w['t1']:.3f} t2 {w['t2']}: S {w['S']:.0f} B {w['B']:.0f} Fisher sigma {w['sigma']:.3f} "
                 f"method A 300 {w['methodA']['300']['hw68']:.3f} 3000 {w['methodA']['3000']['hw68']:.3f}")
    L.append("  held out: " + "; ".join(f"t1 {w['t1']:.3f} t2 {w['t2']} -> {w['sigma_other_half']:.3f}" for w in wp_held))
    (txt / "table.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(out)


if __name__ == "__main__":
    main()
