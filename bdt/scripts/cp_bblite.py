#!/usr/bin/env python
"""Method C: Barlow-Beeston-lite treatment of the template MC statistics in the binned (a_t, b_t) fit, compared with
method A (cp_constraints.py: templates taken as exact) and method B (cp_mcstat_bootstrap.py: MC-event bootstrap).

Model per BDT category and OO1 x OO2 bin b:
    nu_b(theta, gamma_b) = gamma_b * mu_b(theta),   mu_b = a_t^2 E + a_t b_t I + b_t^2 O + C + V + H,
    -2 ln L = sum_b 2 [nu_b - n_b + n_b ln(n_b / nu_b)] + (gamma_b - 1)^2 / sigma_b^2,
    sigma_b^2 = (sum w^2 of the background MC + sum E^2 of the signal MC) / mu_SM,b^2   (relative MC variance, fixed),
one nuisance gamma_b per bin for the total template (Conway's "lite" version, arXiv:1103.0354), profiled analytically:
    gamma_b solves gamma^2 / sigma^2 + gamma (mu - 1/sigma^2) - n = 0.
The relative MC uncertainty does not scale with the luminosity, so its weight grows with the data.

Validation:
  1. sigma_b -> 0 reproduces method A.
  2. Coverage: the nominal full-MC templates are the truth, each Poisson(1) replica of the MC events plays "our MC
     sample", pseudo-data are drawn from the truth. C should cover; A undercovers.
  3. Cross-half: templates from one event half, pseudo-data from the other half, both directions.
  4. Extra background MC needed for (MC / data) variance <= 0.1, from method B's summary.

    python scripts/cp_bblite.py --run <run name> [--nrep 200] [--ntoys 3] [--nxh 300]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cp_constraints as CC  # noqa: E402
import cp_mcstat_bootstrap as MB  # noqa: E402
import cp_unbinned_fit as U  # noqa: E402
import oo_me  # noqa: E402

PS = CC.PS
PROJECT = U.PROJECT
LUMIS = MB.LUMIS
EXTRA = MB.EXTRA


# ------------------------------------------------------------------------------------------------------- templates
class Builder(MB.Builder):
    """method B's template builder plus the per-bin MC variance sum w^2 of the SM prediction (background + signal E)."""

    def templates(self, fs=None, fb=None):
        Ts = super().templates(fs, fb)
        for c, T in zip((1, 2, 3), Ts):
            m = self.ms[c - 1]
            ws = self.S["E"][m] * (1 if fs is None else fs[m])
            s2 = np.bincount(self.bs[m], weights=ws * ws, minlength=self.nb)[:self.nb]
            for k in "CVH":
                mm = self.mb[(c, k)]
                wb = self.B["w"][mm] * (1 if fb is None else fb[mm])
                s2 = s2 + np.bincount(self.bb[mm], weights=wb * wb, minlength=self.nb)[:self.nb]
            T["mc2"] = s2
        return Ts


def half_templates(Bd, h):
    """templates of one event half (event_index parity), weights x 2 (so sum w^2 x 4)."""
    fs = np.where((Bd.S["event_index"] % 2) == h, 2.0, 0.0)
    fb = np.where((Bd.B["event_index"] % 2) == h, 2.0, 0.0)
    return Bd.templates(fs, fb)


def mu_sm(T):
    return T["E"] + T["C"] + T["V"] + T["H"]


# ------------------------------------------------------------------------------------------------------ likelihood
def q_bb(T, at, bt, n, f, mcstat=True):
    """-2 ln L on the (a_t, b_t) grid for one category; templates T at 300 fb-1 scaled by f; data n (already scaled).
    mcstat=False is the plain Poisson likelihood of method A."""
    A, Bt = np.meshgrid(at, bt, indexing="ij")
    A, Bt = A[..., None], Bt[..., None]
    mu = f * (A * A * T["E"] + A * Bt * T["I"] + Bt * Bt * T["O"] + T["V"] + T["H"] + T["C"])
    mu = np.maximum(mu, 1e-12)
    nlog = np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0)), 0.0)
    if not mcstat:
        return 2 * np.sum(mu - n - n * np.log(mu) + nlog, axis=-1)
    m0 = mu_sm(T)
    rel2 = np.where(m0 > 0, T["mc2"] / np.maximum(m0, 1e-300) ** 2, 0.0)
    k = np.where(rel2 > 0, 1.0 / np.maximum(rel2, 1e-300), np.inf)          # 1 / sigma^2
    fin = np.isfinite(k)
    kk = np.where(fin, k, 1.0)
    b = mu - kk
    D = np.sqrt(b * b + 4 * kk * n)
    g = np.where(b >= 0, 2 * n / np.maximum(b + D, 1e-300), (D - b) / (2 * kk))  # stable root of k g^2 + (mu-k) g - n = 0
    g = np.where(fin, g, 1.0)
    g = np.maximum(g, 1e-12)
    nu = g * mu
    pen = np.where(fin, kk * (g - 1) ** 2, 0.0)
    return np.sum(2 * (nu - n - n * np.log(nu) + nlog) + pen, axis=-1)


def fit(Ts, ns, lumi, mcstat, b_true=0.0):
    """a_t-profiled b_t fit; Ts at 300 fb-1, ns = data per category at this lumi (None = own Asimov)."""
    f = lumi / 300.0
    at, bt = CC.grids(lumi)
    if ns is None:
        ns = [f * mu_sm(T) for T in Ts]
    Q = sum(q_bb(T, at, bt, n, f, mcstat) for T, n in zip(Ts, ns))
    r, p = U.analyse(Q, at, bt, b_true)
    r["hw68"] = 0.5 * (r["bt_68"][1] - r["bt_68"][0])
    r["hw95"] = 0.5 * (r["bt_95"][1] - r["bt_95"][0])
    return r, p


# -------------------------------------------------------------------------------------------------------- workers
_G = {}


def rep_worker(k):
    """one MC replica (our 'MC sample' drawn from the truth = nominal), ntoys Poisson pseudo-data from the truth."""
    Bd, nom, seed, ntoys = _G["B"], _G["nom"], _G["seed"], _G["ntoys"]
    rng = np.random.default_rng([seed, 7, k])
    Tk = Bd.templates(rng.poisson(1.0, Bd.nS).astype(float), rng.poisson(1.0, Bd.nB).astype(float))
    out = []
    for L in LUMIS:
        f = L / 300.0
        for t in range(ntoys):
            ns = [rng.poisson(f * mu_sm(T)).astype(float) for T in nom]
            row = {"lumi": L}
            for tag, ms in (("A", False), ("C", True)):
                r, _ = fit(Tk, ns, L, ms)
                row[tag] = {q: r[q] for q in ("bt_hat", "at_hat", "q_true", "hw68", "hw95")}
            out.append(row)
    return out


def xh_worker(args):
    tag, i = args
    Tm, Td, seed = _G["xh"][tag][0], _G["xh"][tag][1], _G["seed"]
    rng = np.random.default_rng([seed, 11, 0 if tag == "AB" else 1, i])
    out = []
    for L in LUMIS:
        f = L / 300.0
        ns = [rng.poisson(f * mu_sm(T)).astype(float) for T in Td]
        row = {"lumi": L, "dir": tag}
        # Cb: the pseudo-data generator (the other half) has MC noise of its own, so model and generator differ by the
        # MC variance of both halves; Cb gives C that combined variance
        Tb = [dict(T, mc2=T["mc2"] + Te["mc2"]) for T, Te in zip(Tm, Td)]
        for mtag, ms, TT in (("A", False, Tm), ("C", True, Tm), ("Cb", True, Tb)):
            r, _ = fit(TT, ns, L, ms)
            row[mtag] = {q: r[q] for q in ("bt_hat", "at_hat", "q_true", "hw68", "hw95")}
        out.append(row)
    return out


def coverage(rows, L, m):
    q = np.array([r[m]["q_true"] for r in rows if r["lumi"] == L])
    b = np.array([r[m]["bt_hat"] for r in rows if r["lumi"] == L])
    hw = np.array([r[m]["hw68"] for r in rows if r["lumi"] == L])
    n = len(q)
    c68, c95 = np.mean(q <= 1.0), np.mean(q <= 3.84)
    return {"n": n, "cov68": c68, "cov68_err": np.sqrt(c68 * (1 - c68) / n), "cov95": c95,
            "cov95_err": np.sqrt(c95 * (1 - c95) / n), "bt_hat_mean": b.mean(), "bt_hat_std": b.std(),
            "median_hw68": float(np.median(hw)), "pull_std": float(np.std(b / hw))}


# ---------------------------------------------------------------------------------------------------------- plots
MCOL = {"A": PS.C_REF, "B": PS.C[0], "C": PS.C[2]}
MLAB = {"A": "A: templates exact (data stat.)", "B": r"B: bootstrap, data $\oplus$ MC stat.",
        "C": "C: Barlow–Beeston-lite (MC stat. in the fit)", "Cb": "C, MC variance of both halves (cross-half)"}
MCOL["Cb"] = PS.C[3]


def plot_compare(widths, plots):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    rows = ["A", "B", "C"]
    for ax, L in zip(axes, LUMIS):
        for i, k in enumerate(rows):
            yv = len(rows) - 1 - i
            h68, h95 = widths[L][k]
            ax.plot([-h95, h95], [yv, yv], color=MCOL[k], lw=1.4, ls=":")
            ax.plot([-h68, h68], [yv, yv], color=MCOL[k], lw=5, solid_capstyle="butt")
            ax.text(h95 * 1.04, yv, f"68%: $\\pm${h68:.3f}\n95%: $\\pm${h95:.3f}", va="center", fontsize=7.5)
        ax.set_yticks(range(len(rows))[::-1], [MLAB[k] for k in rows], fontsize=8.5)
        if L != LUMIS[0]:
            ax.tick_params(labelleft=False)
        ax.axvline(0, color="0.6", lw=0.6)
        m = max(widths[L][k][1] for k in rows)
        ax.set_xlim(-1.1 * m, 1.75 * m)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        PS.axis_label(ax, r"expected $b_t$ interval (68% CL bar, 95% CL dotted)")
        ax.set_title(f"{L} fb$^{{-1}}$")
    MB.top_label(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    PS.save(fig, plots, "compare_A_B_C")


def plot_coverage(cov, plots):
    import matplotlib.pyplot as plt
    tests = [("boot", 300, "MC replicas\n300 fb$^{-1}$"), ("boot", 3000, "MC replicas\n3000 fb$^{-1}$"),
             ("xh", 300, "cross-half\n300 fb$^{-1}$"), ("xh", 3000, "cross-half\n3000 fb$^{-1}$")]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    for ax, (cl, nomv) in zip(axes, (("68", 0.683), ("95", 0.954))):
        x = np.arange(len(tests))
        for j, m in enumerate(("A", "C", "Cb")):
            ii = [i for i, (t, L, _) in enumerate(tests) if m in cov[t][str(L)]]
            y = [cov[tests[i][0]][str(tests[i][1])][m][f"cov{cl}"] for i in ii]
            e = [cov[tests[i][0]][str(tests[i][1])][m][f"cov{cl}_err"] for i in ii]
            ax.errorbar(x[ii] + (j - 1) * 0.2, y, yerr=e, fmt=("o", "s", "D")[j], color=MCOL[m], ms=6, capsize=2,
                        label=MLAB[m])
        ax.axhline(nomv, color="0.4", ls="--", lw=1.0, label="nominal coverage")
        ax.axvline(1.5, color="0.7", lw=0.8)
        ax.text(0.5, 1.12, "coverage test\n(200 MC replicas)", ha="center", va="center", fontsize=8.5, color="0.3")
        ax.text(2.5, 1.12, "one MC split only:\nnot a coverage test", ha="center", va="center", fontsize=8.5, color="0.3")
        ax.set_xticks(x, [t[2] for t in tests], fontsize=9)
        ax.set_xlim(-0.5, len(tests) - 0.5)
        ax.set_ylim(-0.02, 1.25)
        ax.set_ylabel(f"coverage of the {cl}% CL interval")
        ax.set_title(f"{cl}% CL")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    MB.top_label(fig, EXTRA + r", truth $b_t = 0$")
    fig.tight_layout(rect=(0, 0.13, 1, 0.88))
    PS.save(fig, plots, "coverage_A_vs_C")


def plot_profiles(prof, plots):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for ax, L in zip(axes, LUMIS):
        bt = CC.grids(L)[1]
        for m, ls in (("A", "--"), ("C", "-")):
            ax.plot(bt, prof[L][m], color=MCOL[m], ls=ls, lw=1.6, label=MLAB[m])
        hw = 0.5 * np.subtract(*CC.VB_interval(bt, prof[L]["C"], 3.84)[::-1])
        ax.set_xlim(-1.6 * hw, 1.6 * hw)
        ax.set_ylim(0, 6)
        for lev, t in ((1.0, "68% CL"), (3.84, "95% CL")):
            ax.axhline(lev, color="0.5", lw=0.7, ls=":")
            ax.text(-1.55 * hw, lev, t, fontsize=8, va="bottom", color="0.4")
        PS.axis_label(ax, r"$b_t$ (CP-odd top–Higgs coupling)")
        ax.set_ylabel(r"$-2\,\Delta\ln L$ ($a_t$ profiled)")
        ax.set_title(f"{L} fb$^{{-1}}$, SM Asimov data")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    MB.top_label(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 0.9))
    PS.save(fig, plots, "profiles_A_vs_C")


def plot_bthat(rows_b, plots):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for ax, L in zip(axes, LUMIS):
        hw = {m: np.median([r[m]["hw68"] for r in rows_b if r["lumi"] == L]) for m in ("A", "C")}
        b = {m: np.array([r[m]["bt_hat"] for r in rows_b if r["lumi"] == L]) for m in ("A", "C")}
        lim = 4 * max(b["A"].std(), hw["C"])
        e = np.linspace(-lim, lim, 41)
        for m, ls in (("A", "--"), ("C", "-")):
            n, _ = np.histogram(np.clip(b[m], e[0], e[-1]), e)
            ax.stairs(n, e, color=MCOL[m], ls=ls, lw=1.6, label=f"{MLAB[m]}: std {b[m].std():.3f}")
            ax.axvspan(-hw[m], hw[m], color=MCOL[m], alpha=0.10, lw=0)
        ax.set_xlim(e[0], e[-1])
        PS.axis_label(ax, r"best-fit $b_t$ (truth $b_t = 0$)")
        ax.set_ylabel(f"Pseudo-experiments / {e[1] - e[0]:.3f}")
        PS.headroom(ax, False, factor_lin=1.6)
        ax.legend(loc="upper left", fontsize=7.5)
        ax.set_title(f"{L} fb$^{{-1}}$")
        ax.text(0.97, 0.75, "shaded: median quoted\n68% CL interval", transform=ax.transAxes, ha="right", va="top", fontsize=8,
                color="0.35")
    MB.top_label(fig, EXTRA + "; MC replica templates fitted to Poisson pseudo-data from the nominal templates")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    PS.save(fig, plots, "bthat_toys_A_vs_C")


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name")
    ap.add_argument("--nrep", type=int, default=200)
    ap.add_argument("--ntoys", type=int, default=3)
    ap.add_argument("--nxh", type=int, default=300, help="cross-half pseudo-experiments per direction")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--nproc", type=int, default=20)
    ap.add_argument("--replot", action="store_true", help="only remake the plots from txt/summary.json + txt/toys.npz")
    args = ap.parse_args()
    PS.style()
    out = PROJECT / "validation" / "bdt_cp" / args.run / "mcstat_bblite"
    plots, txt = out / "plots", out / "txt"
    plots.mkdir(parents=True, exist_ok=True)
    txt.mkdir(parents=True, exist_ok=True)
    if args.replot:
        summ = json.loads((txt / "summary.json").read_text())
        z = np.load(txt / "toys.npz")
        widths = {L: {m: (summ["lumis"][str(L)][m]["hw68"], summ["lumis"][str(L)][m]["hw95"]) for m in "ABC"} for L in LUMIS}
        prof = {L: {m: z[f"prof_{L}_{m}"] for m in "AC"} for L in LUMIS}
        rows_b = [{"lumi": L, **{m: {"bt_hat": z[f"boot_{L}_{m}_bt_hat"][i], "hw68": z[f"boot_{L}_{m}_hw68"][i]} for m in "AC"}}
                  for L in LUMIS for i in range(len(z[f"boot_{L}_A_bt_hat"]))]
        plot_all(widths, summ["coverage"], prof, rows_b, plots)
        return
    t0 = time.time()

    S, B, ed = MB.load(args.run)
    Bd = Builder(S, B, ed)
    nom = Bd.templates()

    # 1. expected widths: A, C; sigma -> 0 closure
    widths, prof, summ = {}, {}, {"run": args.run, "nrep": args.nrep, "ntoys": args.ntoys, "nxh": args.nxh, "lumis": {}}
    bsum = json.loads((PROJECT / "validation" / "bdt_cp" / args.run / "mcstat_bootstrap" / "txt" / "summary.json").read_text())
    for L in LUMIS:
        rA, pA = fit(nom, None, L, False)
        rC, pC = fit(nom, None, L, True)
        r0, _ = fit([dict(T, mc2=T["mc2"] * 1e-12) for T in nom], None, L, True)
        assert abs(r0["hw68"] - rA["hw68"]) < 1e-3 * rA["hw68"], (r0["hw68"], rA["hw68"])
        Bm = bsum["lumis"][str(L)]["B_raw"]
        widths[L] = {"A": (rA["hw68"], rA["hw95"]), "B": (Bm["total_hw68"], Bm["total_hw95"]), "C": (rC["hw68"], rC["hw95"])}
        prof[L] = {"A": pA, "C": pC}
        summ["lumis"][str(L)] = {"A": {k: rA[k] for k in ("bt_68", "bt_95", "hw68", "hw95")},
                                 "B": {"hw68": Bm["total_hw68"], "hw95": Bm["total_hw95"]},
                                 "C": {k: rC[k] for k in ("bt_68", "bt_95", "hw68", "hw95")},
                                 "closure_sigma0_hw68": r0["hw68"]}
        print(f"{L} fb-1: A +-{rA['hw68']:.4f}/{rA['hw95']:.4f}  B +-{Bm['total_hw68']:.4f}/{Bm['total_hw95']:.4f}  "
              f"C +-{rC['hw68']:.4f}/{rC['hw95']:.4f}  (C with sigma->0: {r0['hw68']:.4f})", flush=True)
    # relative MC uncertainty per bin
    rel = np.concatenate([np.sqrt(T["mc2"]) / np.maximum(mu_sm(T), 1e-300) for T in nom])
    w = np.concatenate([mu_sm(T) for T in nom])
    summ["rel_mc_unc"] = {"median": float(np.median(rel)), "yield_weighted_mean": float(np.sum(rel * w) / w.sum()),
                          "max": float(rel.max())}

    # 2. coverage with replica MC, 3. cross-half
    _G.update(B=Bd, nom=nom, seed=args.seed, ntoys=args.ntoys,
              xh={"AB": (half_templates(Bd, 0), half_templates(Bd, 1)), "BA": (half_templates(Bd, 1), half_templates(Bd, 0))})
    with mp.get_context("fork").Pool(args.nproc) as pool:
        rows_b = [r for rs in pool.imap_unordered(rep_worker, range(args.nrep)) for r in rs]
        print(f"replica toys done, {time.time() - t0:.0f} s", flush=True)
        rows_x = [r for rs in pool.imap_unordered(xh_worker, [(d, i) for d in ("AB", "BA") for i in range(args.nxh)])
                  for r in rs]
        print(f"cross-half toys done, {time.time() - t0:.0f} s", flush=True)
    cov = {"boot": {}, "xh": {}, "xh_AB": {}, "xh_BA": {}}
    for L in LUMIS:
        for m in ("A", "C"):
            cov["boot"].setdefault(str(L), {})[m] = coverage(rows_b, L, m)
        for m in ("A", "C", "Cb"):
            cov["xh"].setdefault(str(L), {})[m] = coverage(rows_x, L, m)
            for d in ("AB", "BA"):
                cov[f"xh_{d}"].setdefault(str(L), {})[m] = coverage([r for r in rows_x if r["dir"] == d], L, m)
    summ["coverage"] = cov

    # 4. MC needed for (MC / data) variance <= 0.1, from method B
    summ["mc_needed"] = {}
    for L in LUMIS:
        v = bsum["lumis"][str(L)]["B_raw"]["mc_over_data_var"]
        summ["mc_needed"][str(L)] = {"mc_over_data_var_now": v, "factor_for_0.1": max(1.0, v / 0.1)}
    bd = bsum["breakdown_300"]
    tot = bd["all"]["bias_std"] ** 2
    summ["mc_needed"]["share_of_mc_variance"] = {g: bd[g]["bias_std"] ** 2 / tot for g in ("aajj", "fakes", "other", "signal")}
    summ["seconds"] = time.time() - t0

    def conv(x):
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        return float(x) if isinstance(x, (np.floating, float, np.integer)) else x
    (txt / "summary.json").write_text(json.dumps(conv(summ), indent=1))
    np.savez(txt / "toys.npz", **{f"{s}_{L}_{m}_{q}": np.array([r[m][q] for r in rows if r["lumi"] == L])
                                  for s, rows in (("boot", rows_b), ("xh", rows_x)) for L in LUMIS
                                  for m in (("A", "C") if s == "boot" else ("A", "C", "Cb")) for q in ("bt_hat", "q_true", "hw68")},
             **{f"prof_{L}_{m}": prof[L][m] for L in LUMIS for m in ("A", "C")})

    lines = [f"Barlow-Beeston-lite (method C) vs A and B, run {args.run}; OO1xOO2 (nominal cp_constraints binning, {oo_me.SHORT} OOs), 3 BDT categories, stat. only",
             f"relative MC uncertainty per bin: median {summ['rel_mc_unc']['median']:.4f}, yield-weighted "
             f"{summ['rel_mc_unc']['yield_weighted_mean']:.4f}, max {summ['rel_mc_unc']['max']:.3f}",
             f"{'lumi':>5s} {'method':4s} {'68% hw':>8s} {'95% hw':>8s} | {'replica cov68':>14s} {'cov95':>12s} "
             f"{'bt_hat std':>10s} | {'cross-half cov68':>16s} {'cov95':>12s} {'bt_hat mean AB/BA':>18s}"]
    for L in LUMIS:
        for m in ("A", "B", "C"):
            h68, h95 = widths[L][m]
            if m == "B":
                lines.append(f"{L:5d} {m:4s} {h68:8.4f} {h95:8.4f} |   (bootstrap: no toys of its own)")
                continue
            cb, cx = cov["boot"][str(L)][m], cov["xh"][str(L)][m]
            lines.append(f"{L:5d} {m:4s} {h68:8.4f} {h95:8.4f} | {cb['cov68']:8.3f}+-{cb['cov68_err']:.3f} "
                         f"{cb['cov95']:6.3f}+-{cb['cov95_err']:.3f} {cb['bt_hat_std']:10.4f} | "
                         f"{cx['cov68']:10.3f}+-{cx['cov68_err']:.3f} {cx['cov95']:6.3f}+-{cx['cov95_err']:.3f} "
                         f"{cov['xh_AB'][str(L)][m]['bt_hat_mean']:+8.3f}/{cov['xh_BA'][str(L)][m]['bt_hat_mean']:+.3f}")
    for L in LUMIS:
        cx = cov["xh"][str(L)]["Cb"]
        lines.append(f"{L:5d} {'Cb':4s} cross-half, C with the MC variance of both halves: cov68 {cx['cov68']:.3f}+-{cx['cov68_err']:.3f} "
                     f"cov95 {cx['cov95']:.3f}+-{cx['cov95_err']:.3f}, bt_hat mean AB/BA "
                     f"{cov['xh_AB'][str(L)]['Cb']['bt_hat_mean']:+.3f}/{cov['xh_BA'][str(L)]['Cb']['bt_hat_mean']:+.3f}")
    for L in LUMIS:
        mn = summ["mc_needed"][str(L)]
        lines.append(f"MC needed {L} fb-1: (MC/data) variance now {mn['mc_over_data_var_now']:.3f} -> x{mn['factor_for_0.1']:.1f} "
                     f"background MC for <= 0.1")
    lines.append("share of the MC variance: " + ", ".join(f"{g} {v:.2f}" for g, v in summ["mc_needed"]["share_of_mc_variance"].items()))
    (txt / "bblite.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    plot_all(widths, json.loads(json.dumps(conv(cov))), prof, rows_b, plots)


def plot_all(widths, cov, prof, rows_b, plots):
    plot_compare(widths, plots)
    plot_coverage(cov, plots)
    plot_profiles(prof, plots)
    plot_bthat(rows_b, plots)


if __name__ == "__main__":
    main()
