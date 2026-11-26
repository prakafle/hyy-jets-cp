#!/usr/bin/env python
"""MC-statistics bootstrap of the expected (a_t, b_t) constraints (method B).

Method A (cp_constraints.py) fits the full-MC templates to Asimov data made from the same templates, so their MC noise
cancels: the expected sensitivity for infinite MC. Here every MC event gets a Poisson(1) weight (signal and background
independently), giving template replicas T_k:
  bias   T_k fitted to the nominal Asimov data: the spread of b_t hat is the fake b_t from template MC noise;
  width  T_k fitted to its own Asimov data: the spread of the half-widths is the MC uncertainty of the expected limit.
B's expected half-width is A's (+) the bias spread. A breakdown resamples one sample group at a time.
Diagnostic only: the same with the background templates symmetrised in OO1, to show that the fake b_t is the odd part
of the background MC. Real data cannot be symmetrised, so this is never used for results.

    python scripts/cp_mcstat_bootstrap.py --run <run name> [--nboot 200] [--seed 1] [--replot]
Needs the cp_unbinned_fit.py inputs and the cp_constraints.py binning of the run.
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
import cp_unbinned_fit as U  # noqa: E402
import oo_me  # noqa: E402

PS = CC.PS
PROJECT = U.PROJECT
LUMIS = (300, 3000)
GROUPS = {"aajj": ("aajj", "aajj_b2", "aajj_b3", "aajj_ew"), "fakes": ("fakes", "fakes_b2"), "other": ("vbf", "vh", "tth")}
GLABEL = {"all": "all samples", "signal": r"ggF signal ($E, I, O$)", "aajj": r"$\gamma\gamma jj$ (QCD + EW)",
          "fakes": r"$\gamma j$ fakes", "other": r"VBF, VH, $t\bar{t}H$"}
EXTRA = r"reco, 120$<m_{\gamma\gamma}<$130 GeV, 3 BDT categories, stat. only"
# --tag/--obs: any observable of a cp_constraints_learned_16x8_<tag> run; the defaults use OO1xOO2 of cp_constraints
OBS = "OO1xOO2"
MIRLAB = r"$\mathcal{O}_1$"


def obs_cols(obs):
    if obs == "OO1xOO2":
        return [oo_me.col("OO1"), oo_me.col("OO2")]
    assert obs.startswith("learned_"), obs
    return [f"rhoI_{obs}", f"rhoO_{obs}"]


def ctd_dir(run, tag):
    return PROJECT / "validation" / "bdt_cp" / run / (f"cp_constraints_learned_16x8_{tag}" if tag else "cp_constraints")


# ------------------------------------------------------------------------------------------------------------ setup
def load(run, tag=""):
    base = PROJECT / "data" / "oo_cache" / "bdt_v2" / "events" / run / "unbinned"
    d = dict(np.load((base / "learned" / tag if tag else base) / "inputs.npz", allow_pickle=True))
    S = {k[2:]: v for k, v in d.items() if k.startswith("s_")}
    B = {k[2:]: v for k, v in d.items() if k.startswith("b_")}
    T0 = dict(np.load(ctd_dir(run, tag) / "templates" / f"{OBS}_cat1.npz"))
    return S, B, [T0["axis0"], T0["axis1"]]


class Builder:
    """fast per-category template filling with per-event weight factors (bin indices computed once)."""

    def __init__(self, S, B, ed):
        self.n1, self.n2 = len(ed[0]) - 1, len(ed[1]) - 1
        c1, c2 = obs_cols(OBS)
        bs, self.nb = CC.indices([S[c1], S[c2]], ed)
        bb, _ = CC.indices([B[c1], B[c2]], ed)
        self.ms = [(S["cat"] == c) & (bs >= 0) for c in (1, 2, 3)]
        self.mb = {(c, k): (B["cat"] == c) & (bb >= 0) & (B["cls"] == k) for c in (1, 2, 3) for k in "CVH"}
        self.bs, self.bb = bs, bb
        self.S, self.B = S, B
        self.nS, self.nB = len(S["E"]), len(B["w"])
        self.grp = {g: np.isin(B["sample"], s) for g, s in GROUPS.items()}

    def templates(self, fs=None, fb=None):
        Ts = []
        for c in (1, 2, 3):
            m = self.ms[c - 1]
            T = {k: np.bincount(self.bs[m], weights=self.S[k][m] * (1 if fs is None else fs[m]), minlength=self.nb)[:self.nb]
                 for k in ("E", "I", "O")}
            for k in "CVH":
                mm = self.mb[(c, k)]
                T[k] = np.bincount(self.bb[mm], weights=self.B["w"][mm] * (1 if fb is None else fb[mm]), minlength=self.nb)[:self.nb]
            T["s2"], T["VI"], T["n_sb"] = np.zeros(self.nb), np.zeros(self.nb), 1.0
            Ts.append(T)
        return Ts

    def mirror(self, x):
        return x.reshape(self.n1, self.n2)[::-1].ravel()

    def sym(self, Ts, keys="CVH"):
        out = []
        for T in Ts:
            T = dict(T)
            for k in keys:
                T[k] = 0.5 * (T[k] + self.mirror(T[k]))
            out.append(T)
        return out


def asimov(Ts):
    return [T["E"] + T["C"] + T["V"] + T["H"] for T in Ts]


def fit(Tm, ns, lumi):
    """a_t-profiled b_t fit of model templates Tm (at 300 fb-1) to data ns (at 300 fb-1), both scaled to lumi."""
    f = lumi / 300.0
    at, bt = CC.grids(lumi)
    Ts = [CC.scale(T, f) for T in Tm]
    Q = U.binned_Q(Ts, at, bt, None if ns is None else [n * f for n in ns])
    r, p = U.analyse(Q, at, bt)
    return {"bt_hat": r["bt_hat"], "at_hat": r["at_hat"], "hw68": 0.5 * (r["bt_68"][1] - r["bt_68"][0]),
            "hw95": 0.5 * (r["bt_95"][1] - r["bt_95"][0]), "bt_68": r["bt_68"], "bt_95": r["bt_95"]}, p


# ------------------------------------------------------------------------------------------------------- replicas
_G = {}


def one_replica(k):
    Bd, seed = _G["B"], _G["seed"]
    rng = np.random.default_rng([seed, k])
    fs_all, fb_all = rng.poisson(1.0, Bd.nS).astype(float), rng.poisson(1.0, Bd.nB).astype(float)
    nom, nom_sym = _G["nom"], _G["nom_sym"]
    out = {}
    T = Bd.templates(fs_all, fb_all)
    Ts = Bd.sym(T)
    for L in LUMIS:
        rb, pb = fit(T, nom, L)
        rw, _ = fit(T, None, L)
        rbs, pbs = fit(Ts, nom_sym, L)
        rws, _ = fit(Ts, None, L)
        out[L] = {"raw": {"bias": rb, "width": rw}, "sym": {"bias": rbs, "width": rws}, "prof_raw": pb, "prof_sym": pbs}
    # breakdown: one group resampled, the rest at nominal (300 fb-1, raw templates)
    bd = {}
    one = np.ones(Bd.nB)
    bd["signal"] = fit(Bd.templates(fs_all, None), nom, 300)[0]["bt_hat"]
    for g, m in Bd.grp.items():
        bd[g] = fit(Bd.templates(None, np.where(m, fb_all, one)), nom, 300)[0]["bt_hat"]
    out["breakdown"] = bd
    return k, out


# ---------------------------------------------------------------------------------------------------------- plots
def top_label(fig, extra=None):
    """the process label once per figure (generator/process, then the selection)."""
    extra = EXTRA if extra is None else extra
    fig.text(0.01, 0.995, PS.label_text() + "\n" + extra, ha="left", va="top", fontsize=8.2)

def plot_bias(R, A, plots):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for ax, L in zip(axes, LUMIS):
        sA = A[L]["hw68"]
        lim = max(4 * max(np.std(R[L]["raw"]["bias"]["bt_hat"]), np.std(R[L]["sym"]["bias"]["bt_hat"])), 1.2 * sA)
        e = np.linspace(-lim, lim, 41)
        ax.axvspan(-sA, sA, color=PS.C_BAND_REF, alpha=0.25, lw=0,
                   label=rf"data stat. 68% CL (method A): $\pm${sA:.3f}")
        for j, v in enumerate(("raw", "sym")):
            x = np.array(R[L][v]["bias"]["bt_hat"])
            n, _ = np.histogram(np.clip(x, e[0], e[-1]), e)
            lab = ("templates as simulated" if v == "raw" else "diagnostic: bkg symm. in " + MIRLAB)
            ax.stairs(n, e, color=PS.C[j], ls=PS.LS[j + 1] if j else "-", lw=1.6,
                      label=f"{lab}: mean {x.mean():+.3f}, std {x.std():.3f}")
        ax.set_xlim(e[0], e[-1])
        PS.axis_label(ax, r"best-fit $b_t$ of the replica templates")
        ax.set_ylabel(f"Replicas / {e[1] - e[0]:.3f}")
        PS.headroom(ax, False, factor_lin=1.75)
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title(f"{L} fb$^{{-1}}$")
    top_label(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    PS.save(fig, plots, "bias_bthat")


def plot_width(R, A, plots):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for ax, L in zip(axes, LUMIS):
        xs = {v: np.array(R[L][v]["width"]["hw68"]) for v in ("raw", "sym")}
        lo = min(min(x.min() for x in xs.values()), A[L]["hw68"]) * 0.97
        hi = max(max(x.max() for x in xs.values()), A[L]["hw68"]) * 1.03
        e = np.linspace(lo, hi, 31)
        for j, v in enumerate(("raw", "sym")):
            n, _ = np.histogram(xs[v], e)
            lab = ("templates as simulated" if v == "raw" else "diagnostic: bkg symm. in " + MIRLAB)
            ax.stairs(n, e, color=PS.C[j], ls="-" if j == 0 else PS.LS[2], lw=1.6,
                      label=f"{lab}: {xs[v].mean():.4f} $\\pm$ {xs[v].std():.4f}")
        ax.axvline(A[L]["hw68"], ymax=0.6, color=PS.C_REF, ls="--", lw=1.3, label=f"method A (full-MC templates): {A[L]['hw68']:.4f}")
        ax.set_xlim(e[0], e[-1])
        PS.axis_label(ax, r"expected 68% CL half-width in $b_t$")
        ax.set_ylabel(f"Replicas / {e[1] - e[0]:.4f}")
        PS.headroom(ax, False, factor_lin=2.0)
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title(f"{L} fb$^{{-1}}$")
    top_label(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    PS.save(fig, plots, "width_hw68")


def plot_breakdown(bd, sA, plots):
    import matplotlib.pyplot as plt
    keys = ["all", "aajj", "fakes", "other", "signal"]
    vals = [np.std(bd[k]) for k in keys]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(keys))[::-1]
    ax.barh(y, vals, color=[PS.C_REF] + PS.C[:4], height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(sA, color=PS.C_REF, ls="--", lw=1.2)
    ax.text(sA, y[0] + 0.55, f"data stat. 68% CL $\\pm${sA:.3f} ", fontsize=8, va="bottom", ha="right")
    ax.set_yticks(y, [GLABEL[k] for k in keys])
    ax.set_xlim(0, max(max(vals), sA) * 1.25)
    ax.set_ylim(y[-1] - 0.6, y[0] + 1.0)
    PS.axis_label(ax, r"std of best-fit $b_t$ from template MC noise")
    top_label(fig, "300 fb$^{-1}$, " + EXTRA)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    PS.save(fig, plots, "breakdown_bthat_300fb")


def plot_compare(cmp, plots):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    rows = [("A", "method A: full-MC templates (data stat.)", PS.C_REF),
            ("B_raw", r"method B: data stat. $\oplus$ MC stat.", PS.C[0]),
            ("B_sym", "diagnostic only: bkg symm. in " + MIRLAB, PS.C[1])]
    for ax, L in zip(axes, LUMIS):
        for i, (k, lab, col) in enumerate(rows):
            yv = len(rows) - 1 - i
            h68, h95 = cmp[L][k]["hw68"], cmp[L][k]["hw95"]
            ax.plot([-h95, h95], [yv, yv], color=col, lw=1.4, ls=":")
            ax.plot([-h68, h68], [yv, yv], color=col, lw=5, solid_capstyle="butt")
            ax.text(h95 * 1.04, yv, f"68%: $\\pm${h68:.3f}\n95%: $\\pm${h95:.3f}", va="center", fontsize=7.5)
        ax.set_yticks(range(len(rows))[::-1], [r[1] for r in rows], fontsize=8.5)
        if L != LUMIS[0]:
            ax.tick_params(labelleft=False)
        ax.axvline(0, color="0.6", lw=0.6)
        m = max(cmp[L][k]["hw95"] for k, _, _ in rows)
        ax.set_xlim(-1.1 * m, 1.75 * m)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        PS.axis_label(ax, r"expected $b_t$ interval (68% CL bar, 95% CL dotted)")
        ax.set_title(f"{L} fb$^{{-1}}$")
    top_label(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    PS.save(fig, plots, "compare_A_vs_B")


def plot_profiles(R, profA, plots):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for ax, L in zip(axes, LUMIS):
        bt = CC.grids(L)[1]
        for j, v in enumerate(("raw", "sym")):
            P = np.array(R[L][f"prof_{v}"])
            lo, mid, hi = np.percentile(P, [16, 50, 84], axis=0)
            lab = ("templates as simulated" if v == "raw" else "diagnostic only: background symmetrised in " + MIRLAB)
            ax.fill_between(bt, lo, hi, color=PS.C[j], alpha=0.25, lw=0, label=f"method B, {lab}: 16–84% of replicas")
            ax.plot(bt, mid, color=PS.C[j], ls="-" if j == 0 else PS.LS[2], lw=1.3, label=f"method B, {'as simulated' if v == 'raw' else 'diagnostic (symmetrised)'}: median replica")
        ax.plot(bt, profA[L], color=PS.C_REF, ls="--", lw=1.4, label="method A (full-MC templates)")
        for lev, t in ((1.0, "68%"), (3.84, "95%")):
            ax.axhline(lev, color="0.5", lw=0.7, ls=":")
        hwA = 0.5 * (CC.VB_interval(bt, profA[L], 3.84)[1] - CC.VB_interval(bt, profA[L], 3.84)[0])
        ax.set_xlim(-2.2 * hwA, 2.2 * hwA)
        for lev, t in ((1.0, "68% CL"), (3.84, "95% CL")):
            ax.text(-2.15 * hwA, lev, t, fontsize=8, va="bottom", color="0.4")
        ax.set_ylim(0, 9)
        PS.axis_label(ax, r"$b_t$")
        ax.set_ylabel(r"$-2\,\Delta\ln L$ ($a_t$ profiled)")
        ax.set_title(f"{L} fb$^{{-1}}$, nominal SM Asimov data")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    top_label(fig)
    fig.tight_layout(rect=(0, 0.12, 1, 0.9))
    PS.save(fig, plots, "profiles_A_vs_B")


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name")
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nproc", type=int, default=20)
    ap.add_argument("--replot", action="store_true", help="only remake the plots from txt/replicas.npz + summary.json")
    ap.add_argument("--tag", default="", help="cp_constraints_learned_16x8_<tag> run (inputs from the unbinned learned cache)")
    ap.add_argument("--obs", default="OO1xOO2", help="OO1xOO2, learned_part or learned_lgatr")
    args = ap.parse_args()
    global OBS, MIRLAB, EXTRA
    OBS = args.obs
    if OBS.startswith("learned_"):
        MIRLAB = r"$\hat\rho_I$"
    EXTRA = EXTRA.replace("3 BDT categories", f"3 {U.CATTXT} categories")
    if args.tag:
        EXTRA = f"{OBS}, " + EXTRA
    PS.style()
    out = PROJECT / "validation" / "bdt_cp" / args.run / ("mcstat_bootstrap" + (f"_{OBS}_{args.tag}" if args.tag else ""))
    plots, txt = out / "plots", out / "txt"
    plots.mkdir(parents=True, exist_ok=True)
    txt.mkdir(parents=True, exist_ok=True)
    if args.replot:
        plot_all(*load_results(txt), plots)
        return

    S, B, ed = load(args.run, args.tag)
    Bd = Builder(S, B, ed)
    nomT = Bd.templates()
    for c in (1, 2, 3):   # the per-event bins reproduce the stored binned templates exactly
        Tref = dict(np.load(ctd_dir(args.run, args.tag) / "templates" / f"{OBS}_cat{c}.npz"))
        for k in ("E", "I", "O", "C", "V", "H"):
            assert np.allclose(nomT[c - 1][k], Tref[k], rtol=1e-6, atol=1e-9 * max(1.0, np.abs(Tref[k]).max())), (c, k)
    print("replica builder reproduces the stored templates (E, I, O, C, V, H; 3 categories)", flush=True)
    assert np.allclose(ed[0], -ed[0][::-1]), "first-axis binning must be symmetric for the mirror"
    nom, nom_sym = asimov(nomT), asimov(Bd.sym(nomT))

    # method A, recomputed here (must equal cp_constraints) + its reference values
    ref = json.loads((ctd_dir(args.run, args.tag) / "txt" / "summary.json").read_text())
    ref = ref["constraints"][OBS]["3cat"]
    A, profA = {}, {}
    for L in LUMIS:
        r, profA[L] = fit(nomT, None, L)
        A[L] = r
        rr = ref[str(L)]["nll"]["bt_68"]
        print(f"method A {L} fb-1: 68% {np.round(r['bt_68'], 4)} (cp_constraints {np.round(rr, 4)}), "
              f"95% {np.round(r['bt_95'], 4)}", flush=True)
        # same templates; the profile here is refined parabolically (cp_unbinned_fit.analyse) while cp_constraints takes
        # grid points, hence the tolerance of max(3%, one b_t grid step). A and B below both use fit().
        assert abs(r["hw68"] - 0.5 * (rr[1] - rr[0])) < max(0.03 * r["hw68"], 0.004), "method A does not reproduce cp_constraints"
    # unit factors reproduce A exactly
    r1, _ = fit(Bd.templates(np.ones(Bd.nS), np.ones(Bd.nB)), nom, 300)
    assert abs(r1["bt_hat"]) < 1e-3 and abs(r1["hw68"] - A[300]["hw68"]) < 1e-6, r1

    _G.update(B=Bd, seed=args.seed, nom=nom, nom_sym=nom_sym)
    t0 = time.time()
    res = {}
    with mp.get_context("fork").Pool(args.nproc) as pool:
        for k, o in pool.imap_unordered(one_replica, range(args.nboot)):
            res[k] = o
            if len(res) % 10 == 0:
                print(f"{len(res)}/{args.nboot} replicas, {time.time() - t0:.0f} s", flush=True)
    ks = sorted(res)
    R = {L: {v: {w: {q: [res[k][L][v][w][q] for k in ks] for q in ("bt_hat", "at_hat", "hw68", "hw95")}
                 for w in ("bias", "width")} for v in ("raw", "sym")} for L in LUMIS}
    for L in LUMIS:
        for v in ("raw", "sym"):
            R[L][f"prof_{v}"] = [res[k][L][f"prof_{v}"] for k in ks]
    bd = {g: [res[k]["breakdown"][g] for k in ks] for g in ("signal", *GROUPS)}
    bd["all"] = R[300]["raw"]["bias"]["bt_hat"]

    # method B: total expected half-width = A (+) the MC-induced b_t spread (symmetrised: its own self-Asimov width)
    cmp, summ = {}, {"run": args.run, "nboot": args.nboot, "seed": args.seed, "observable": OBS, "tag": args.tag, "categories": U.CATTXT,
                     "binning": [len(ed[0]) - 1, len(ed[1]) - 1], "lumis": {}}
    for L in LUMIS:
        cmp[L] = {"A": {"hw68": A[L]["hw68"], "hw95": A[L]["hw95"]}}
        s = {"A": {"bt_68": A[L]["bt_68"], "bt_95": A[L]["bt_95"], "hw68": A[L]["hw68"], "hw95": A[L]["hw95"]}}
        for v in ("raw", "sym"):
            b = np.array(R[L][v]["bias"]["bt_hat"])
            w68, w95 = np.array(R[L][v]["width"]["hw68"]), np.array(R[L][v]["width"]["hw95"])
            sd = b.std()
            base68 = A[L]["hw68"] if v == "raw" else w68.mean()
            base95 = A[L]["hw95"] if v == "raw" else w95.mean()
            tot68, tot95 = np.hypot(base68, sd), np.hypot(base95, 1.96 * sd)
            cmp[L][f"B_{v}"] = {"hw68": tot68, "hw95": tot95}
            s[f"B_{v}"] = {"bias_mean": b.mean(), "bias_std": sd, "bias_std_err": sd / np.sqrt(2 * (len(b) - 1)),
                           "at_hat_mean": float(np.mean(R[L][v]["bias"]["at_hat"])),
                           "hw68_mean": w68.mean(), "hw68_std": w68.std(), "hw95_mean": w95.mean(), "hw95_std": w95.std(),
                           "total_hw68": tot68, "total_hw95": tot95, "inflation68": tot68 / A[L]["hw68"],
                           "mc_over_data_var": (sd / base68) ** 2}
        summ["lumis"][str(L)] = s
    summ["breakdown_300"] = {g: {"bias_std": float(np.std(bd[g])), "bias_mean": float(np.mean(bd[g]))} for g in bd}
    summ["breakdown_300"]["quadrature_sum_of_groups"] = float(np.sqrt(sum(np.var(bd[g]) for g in ("signal", *GROUPS))))
    summ["crosshalf_expectation"] = {"note": "two independent halves: b_t-shift std = 2 x full-sample bootstrap std",
                                     "expected_shift_std_300": 2 * summ["lumis"]["300"]["B_raw"]["bias_std"]}
    summ["seconds"] = time.time() - t0

    def conv(x):
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        return float(x) if isinstance(x, (np.floating, float)) else x
    (txt / "summary.json").write_text(json.dumps(conv(summ), indent=1))
    np.savez(txt / "replicas.npz", **{f"{L}_{v}_{w}_{q}": np.array(R[L][v][w][q]) for L in LUMIS for v in ("raw", "sym")
                                      for w in ("bias", "width") for q in ("bt_hat", "at_hat", "hw68", "hw95")},
             **{f"breakdown_{g}": np.array(bd[g]) for g in bd},
             **{f"{L}_prof_{v}": np.array(R[L][f"prof_{v}"]) for L in LUMIS for v in ("raw", "sym")},
             **{f"{L}_profA": profA[L] for L in LUMIS})

    lines = [f"MC-statistics bootstrap, run {args.run}, {args.nboot} Poisson(1) replicas, {OBS} (binning of {ctd_dir(args.run, args.tag).name}, {oo_me.SHORT} OOs), 3 {U.CATTXT} categories",
             f"{'lumi':>5s} {'method':28s} {'68% half-width':>15s} {'95% half-width':>15s} {'b_t hat mean':>13s} {'b_t hat std':>12s}"]
    for L in LUMIS:
        s = summ["lumis"][str(L)]
        lines.append(f"{L:5d} {'A (full-MC templates)':28s} {s['A']['hw68']:15.4f} {s['A']['hw95']:15.4f} {'-':>13s} {'-':>12s}")
        for v, n in (("raw", "B (data + MC stat)"), ("sym", "diagnostic: bkg symmetrised")):
            b = s[f"B_{v}"]
            lines.append(f"{L:5d} {n:28s} {b['total_hw68']:15.4f} {b['total_hw95']:15.4f} {b['bias_mean']:+13.4f} "
                         f"{b['bias_std']:12.4f}   (replica self-width {b['hw68_mean']:.4f} +- {b['hw68_std']:.4f}, "
                         f"MC/data var {b['mc_over_data_var']:.3f})")
    lines.append("breakdown (300 fb-1, std of b_t hat, one group resampled): " +
                 ", ".join(f"{g} {summ['breakdown_300'][g]['bias_std']:.4f}" for g in ("all", "aajj", "fakes", "other", "signal")) +
                 f"; quadrature sum {summ['breakdown_300']['quadrature_sum_of_groups']:.4f}")
    lines.append(f"expected cross-half shift std (2 x bootstrap std): {summ['crosshalf_expectation']['expected_shift_std_300']:.4f}")
    (txt / "bootstrap.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    plot_all(R, A, profA, cmp, bd, plots)


def plot_all(R, A, profA, cmp, bd, plots):
    plot_bias(R, A, plots)
    plot_width(R, A, plots)
    plot_breakdown(bd, A[300]["hw68"], plots)
    plot_compare(cmp, plots)
    plot_profiles(R, profA, plots)


def load_results(txt):
    """rebuild the plotting inputs from the stored replicas and summary (for --replot)."""
    z = np.load(txt / "replicas.npz")
    summ = json.loads((txt / "summary.json").read_text())
    R, A, profA, cmp = {}, {}, {}, {}
    for L in LUMIS:
        R[L] = {v: {w: {q: z[f"{L}_{v}_{w}_{q}"] for q in ("bt_hat", "at_hat", "hw68", "hw95")} for w in ("bias", "width")}
                for v in ("raw", "sym")}
        for v in ("raw", "sym"):
            R[L][f"prof_{v}"] = z[f"{L}_prof_{v}"]
        profA[L] = z[f"{L}_profA"]
        s = summ["lumis"][str(L)]
        A[L] = s["A"]
        cmp[L] = {"A": {"hw68": s["A"]["hw68"], "hw95": s["A"]["hw95"]}}
        for v in ("raw", "sym"):
            cmp[L][f"B_{v}"] = {"hw68": s[f"B_{v}"]["total_hw68"], "hw95": s[f"B_{v}"]["total_hw95"]}
    bd = {k[len("breakdown_"):]: z[k] for k in z.files if k.startswith("breakdown_")}
    return R, A, profA, cmp, bd


if __name__ == "__main__":
    main()
