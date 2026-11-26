#!/usr/bin/env python3
"""Evaluate a trained ensemble: predictions, likelihood scans, binned baselines, toys, closure tests and plots.

    python3 ml/scripts/evaluate.py --config ml/configs/<cfg>.yaml [--toys 500] [--skip-carl]

Writes cache/, txt/ (normalisation.json, results.json, intervals.md) and plots/ to the run directory. All fits use the
test jobs only; binned templates come from the training jobs.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from cplr import config as C  # noqa: E402
from cplr import inference as INF  # noqa: E402
from cplr import pipeline as P  # noqa: E402
from cplr.data import hard_scatter as HS  # noqa: E402
from cplr.physics import morphing as MO  # noqa: E402

sys.path.insert(0, os.path.join(C.REPO_ROOT, "analysis"))
import plot_style as PS  # noqa: E402

GEN = "MG5_aMC (heftCP, MLM)"
PROC = r"$pp \to H + \geq 2$ partons (hard scatter)"
CARL_ALPHAS = np.linspace(-np.pi / 2, np.pi / 2, 241)
PI_TICKS = ([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])


def lab(ax, extra=""):
    PS.process_label(ax, extra, gen=GEN, process=PROC)


# predictions
def members(cfg, kind):
    out = []
    for p in sorted(glob.glob(os.path.join(P.run_dir(cfg), "models", f"{kind}_seed*", "model_best.pt"))):
        out.append(int(os.path.basename(os.path.dirname(p)).split("seed")[1]))
    return out


def predict_all(cfg, d, mask, cache_dir, repredict, skip_carl):
    os.makedirs(cache_dir, exist_ok=True)
    ev = P.tensor_events(cfg, d, mask)
    res = {}
    f = os.path.join(cache_dir, "pred_morphing.npz")
    seeds = members(cfg, "morphing")
    if repredict or not os.path.exists(f):
        rI, rO = [], []
        for s in seeds:
            m = P.load_member(cfg, "morphing", s)
            a, b = P.predict_rho(m, ev)
            rI.append(a)
            rO.append(b)
            print(f"  predicted morphing seed {s}", flush=True)
        np.savez(f, rhoI=np.array(rI), rhoO=np.array(rO), seeds=np.array(seeds))
    res["morphing"] = dict(np.load(f))
    f = os.path.join(cache_dir, "pred_carl.npz")
    cseeds = members(cfg, "carl")
    if not skip_carl and cseeds:
        if repredict or not os.path.exists(f):
            L = []
            for s in cseeds:
                m = P.load_member(cfg, "carl", s)
                L.append(P.predict_carl(m, ev, CARL_ALPHAS))
                print(f"  predicted carl seed {s}", flush=True)
            np.savez(f, logr=np.array(L), seeds=np.array(cseeds), alphas=CARL_ALPHAS)
        res["carl"] = dict(np.load(f))
    return res


# plots
def plot_training(cfg, outdir):
    import matplotlib.pyplot as plt
    for kind, ylab in (("morphing", "Loss / validation loss before training"),
                       ("carl", "Loss / validation loss before training")):
        hs = sorted(glob.glob(os.path.join(P.run_dir(cfg), "models", f"{kind}_seed*", "history.jsonl")))
        if not hs:
            continue
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        for k, h in enumerate(hs):
            rec = [json.loads(x) for x in open(h)]
            ep = [r["epoch"] for r in rec]
            v0 = rec[0]["val_loss_epoch0"]
            seed = h.split("seed")[1].split("/")[0]
            ax.plot([0] + ep, [1.0] + [r["val_loss"] / v0 for r in rec], color=PS.C[k], ls=PS.LS[1], marker="o",
                    ms=3, label=f"seed {seed}, validation")
            ax.plot(ep, [r["train_loss"] / v0 for r in rec], color=PS.C[k], ls=PS.LS[0], lw=1.0,
                    label=f"seed {seed}, training")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(ylab)
        ax.legend(ncol=2, fontsize=7.5)
        PS.headroom(ax, False, factor_lin=1.25)
        lab(ax, f"{'morphing LR (weighted MSE)' if kind == 'morphing' else 'parameterised CARL (weighted BCE)'}")
        PS.save(fig, outdir, f"training_{kind}")


def plot_rho_maps(rI_hat, rO_hat, rI, rO, wE, outdir):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    for name, x, y, edges, unit_lab, logs in (
            ("rhoI", rI, rI_hat, np.linspace(-6, 6, 121), r"\rho_I", False),
            ("rhoO", rO, rO_hat, np.logspace(-2, 3, 121), r"\rho_O", True)):
        fig, ax = plt.subplots(figsize=(5.4, 4.6))
        H, xe, ye = np.histogram2d(np.clip(x, edges[0], edges[-1]), np.clip(y, edges[0], edges[-1]), [edges, edges],
                                   weights=wE)
        H = H / H.sum()
        im = ax.pcolormesh(xe, ye, H.T, cmap="Blues", norm=LogNorm(vmin=max(H[H > 0].min(), 1e-7), vmax=H.max()),
                           rasterized=True)
        ax.plot([edges[0], edges[-1]], [edges[0], edges[-1]], color=PS.C_REF, lw=0.8, ls="--", label="diagonal")
        if logs:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylim(edges[0], edges[-1])
        ax.set_xlabel(rf"Exact ${unit_lab} = w_{{{unit_lab[-1]}}}/w_E$ (per event)")
        ax.set_ylabel(rf"Learned $\hat{unit_lab}(x)$ (ensemble mean)")
        cb = fig.colorbar(im, ax=ax)
        cb.set_label(r"Fraction of SM cross-section per cell")
        ax.legend(loc="upper left")
        lab(ax, "test jobs, SM weights")
        PS.save(fig, outdir, f"{name}_learned_vs_exact")
    # residuals
    fig, ax, rx = PS.ratio_figure()
    e = np.linspace(-0.6, 0.6, 61)
    for k, (name, res) in enumerate((
            (r"$\hat\rho_I - \rho_I$", rI_hat - rI),
            (r"$(\hat\rho_O - \rho_O)/\rho_O$", (rO_hat - rO) / np.maximum(rO, 1e-6)))):
        n, dn = PS.hist(res, wE / wE.sum(), e)
        PS.step(ax, e, n, color=PS.C[k], ls=PS.LS[k + 1], label=name)
        PS.band(ax, e, n, dn, PS.C[k])
        cum = np.cumsum(n) / n.sum()
        rx.stairs(cum, e, color=PS.C[k], ls=PS.LS[k + 1], baseline=None)
    ax.set_yscale("log")
    PS.headroom(ax, True)
    ax.set_ylabel("Fraction of SM cross-section")
    ax.legend()
    rx.set_ylabel("Cumulative")
    rx.set_ylim(-0.05, 1.05)
    rx.set_xlabel("Residual of the learned morphing coefficient (overflow in the end bins)")
    rx.set_xlim(e[0], e[-1])
    lab(ax, "test jobs, SM weights")
    PS.save(fig, outdir, "rho_residuals")


def plot_calibration(rI_all, rO_all, wE, wI, wO, outdir, seeds):
    """E[w_c|rho_hat bin] / E[w_E|rho_hat bin] vs rho_hat."""
    import matplotlib.pyplot as plt
    out = {}
    for name, R, wc, edges, labx, logs in (
            ("rhoI", rI_all, wI, np.linspace(-4, 4, 33), r"\hat\rho_I", False),
            ("rhoO", rO_all, wO, np.logspace(-1.5, 2.5, 33), r"\hat\rho_O", True)):
        fig, ax, rx = PS.ratio_figure()
        cen = np.sqrt(edges[1:] * edges[:-1]) if logs else 0.5 * (edges[1:] + edges[:-1])
        ax.plot(edges[[0, -1]], edges[[0, -1]], color=PS.C_REF, lw=0.9, ls="--", label="perfect calibration")
        slopes = []
        for k, r in enumerate(R):
            sE, _ = PS.hist(r, wE, edges, overflow=False)
            sc, _ = PS.hist(r, wc, edges, overflow=False)
            # stat error of the ratio of weighted sums (delta method with per-event ratio t = w_c / w_E)
            t = wc / np.where(wE != 0, wE, 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.histogram(r, edges, weights=wE ** 2 * (t - np.interp(r, cen, np.where(sE > 0, sc / sE, 0))) ** 2)[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                y = sc / sE
                dy = np.sqrt(v) / sE
            ax.errorbar(cen, y, dy, fmt="o", ms=3, color=PS.C[k], label=f"seed {seeds[k]}")
            with np.errstate(divide="ignore", invalid="ignore"):
                if logs:
                    rx.errorbar(cen, y / cen, dy / np.abs(cen), fmt="o", ms=2.5, color=PS.C[k])
                else:
                    rx.errorbar(cen, y - cen, dy, fmt="o", ms=2.5, color=PS.C[k])
            ok = (sE > 0) & np.isfinite(y)
            slopes.append(float(np.polyfit(cen[ok], y[ok], 1, w=1 / np.maximum(dy[ok], 1e-3))[0]))
        out[name] = {"slopes": slopes}
        if logs:
            ax.set_xscale("log")
            ax.set_yscale("log")
            rx.set_xscale("log")
        ax.set_ylabel(rf"$\sum w_{{{name[-1]}}} / \sum w_E$ in bin of ${labx}$")
        rx.set_xlabel(rf"Learned ${labx}$")
        if logs:
            rx.set_ylabel("Truth / learned")
            rx.axhline(1, color=PS.C_REF, lw=0.8)
            rx.set_ylim(0.8, 1.2)
        else:
            rx.set_ylabel(r"Truth $-$ learned")
            rx.axhline(0, color=PS.C_REF, lw=0.8)
            rx.set_ylim(-0.25, 0.25)
        ax.set_xlim(edges[0], edges[-1])
        ax.legend(loc="upper left")
        lab(ax, "test jobs, calibration")
        PS.save(fig, outdir, f"calibration_{name}")
    return out


VARS = [  # (key, axis label, unit, edges, log-y, symbol for dsigma/d...)
    ("dphi_jj", r"Signed $\Delta\phi_{jj}$", "rad", np.linspace(-np.pi, np.pi, 25), False, r"$\Delta\phi_{jj}$"),
    ("m_jj", r"$m_{jj}$", "GeV", np.r_[0, 50, 100, 150, 200, 300, 400, 600, 800, 1200, 2000], True, r"$m_{jj}$"),
    ("dy_jj", r"$|\Delta y_{jj}|$", None, np.linspace(0, 8, 17), True, r"$|\Delta y_{jj}|$"),
    ("pt_H", r"$p_{\mathrm{T}}^{H}$", "GeV", np.r_[0, 20, 40, 60, 80, 100, 130, 170, 220, 300, 450, 700], True,
     r"$p_{\mathrm{T}}^{H}$"),
    ("pt_j1", r"$p_{\mathrm{T}}^{j_1}$", "GeV", np.r_[30, 40, 50, 60, 80, 100, 130, 170, 220, 300, 450, 700], True,
     r"$p_{\mathrm{T}}^{j_1}$"),
    ("y_H", r"$y_{H}$", None, np.linspace(-4, 4, 17), False, r"$y_{H}$"),
]
POINTS = [((0.0, 1.0), r"$(a_t, b_t) = (0, 1)$"), ((1.0, 1.0), r"$(a_t, b_t) = (1, 1)$"),
          ((1.0, -1.0), r"$(a_t, b_t) = (1, -1)$")]


def carl_weight(logr_mean, wE, alpha, sig):
    """Per-event dsigma(alpha)/dsigma_E from CARL: r(x; alpha, SM) x sigma(alpha)/sigma_E (unit-modulus theta)."""
    k = int(np.argmin(np.abs(CARL_ALPHAS - alpha)))
    a, b = MO.theta_of_alpha(CARL_ALPHAS[k])
    return wE * np.exp(logr_mean[:, k]) * MO.sigma(*sig, a, b) / sig[0], (a, b)


def plot_reweighting_closure(d, mask, dsig, rI_hat, rO_hat, carl, sig, outdir):
    """Truth dsigma(theta) (exact morphing weights) vs the SM events reweighted by the learned ratio."""
    import matplotlib.pyplot as plt  # noqa: F401
    chi = {}
    E, I, O = dsig
    for var, xl, unit, edges, logy, sym in VARS:
        x = d[var][mask]
        fig, ax, rx = PS.ratio_figure(figsize=(5.8, 5.8))
        handles = []
        for k, (th, tl) in enumerate(POINTS):
            a, b = th
            truth = a * a * E + a * b * I + b * b * O
            ml = E * MO.numerator(rI_hat, rO_hat, a, b)
            nt, dnt = PS.hist(x, truth, edges)
            nm, dnm = PS.hist(x, ml, edges)
            wdt = np.diff(edges)
            PS.points(ax, edges, nt / wdt, dnt / wdt, color=PS.C[k], ms=3.2)
            PS.step(ax, edges, nm / wdt, color=PS.C[k], ls=PS.LS[1])
            handles.append(Patch(color=PS.C[k], label=tl))
            r, er = PS.ratio(rx, edges, nm, dnm, nt, dnt, PS.C[k])
            if carl is not None:
                al = MO.alpha_of(a, b)
                wc, thc = carl_weight(carl, E, float(al), sig)
                kap2 = a * a + b * b
                nc, dnc = PS.hist(x, kap2 * wc, edges)
                PS.step(ax, edges, nc / wdt, color=PS.C[k], ls=PS.LS[0], lw=1.1)
                PS.ratio(rx, edges, nc, dnc, nt, dnt, PS.C[k], ls=PS.LS[0])
            chi.setdefault(var, {})[str(th)] = float(np.nansum(((nm - nt) / np.hypot(dnm, dnt).clip(1e-30)) ** 2)
                                                     / len(nt))
        if logy:
            ax.set_yscale("log")
        PS.headroom(ax, logy, factor_log=300, factor_lin=1.9)
        ax.set_ylabel(PS.dsigma_label(sym, unit))
        handles += [Line2D([], [], color="0.3", marker="o", ls="none", ms=3.5, label="exact morphing weights"),
                    Line2D([], [], color="0.3", ls=PS.LS[1], label=r"SM events $\times$ learned ratio (morphing head)")]
        if carl is not None:
            handles.append(Line2D([], [], color="0.3", ls=PS.LS[0], lw=1.1,
                                  label=r"SM events $\times$ learned ratio (CARL)"))
        ax.legend(handles=handles, fontsize=7, ncol=2, loc="upper center")
        PS.ref_band(rx, edges, np.ones(len(edges) - 1), np.zeros(len(edges) - 1))
        rx.set_ylim(0.9, 1.1)
        rx.set_ylabel("Learned / exact")
        PS.axis_label(rx, xl, unit)
        rx.set_xlim(edges[0], edges[-1])
        if var == "dphi_jj":
            rx.set_xticks(*PI_TICKS)
        lab(ax, r"test jobs, $\sigma\times$BR, $K$ = 4.14")
        PS.save(fig, outdir, f"closure_reweight_{var}")
    return chi


def plot_dphi_profile(d, mask, E, rI_exact, rI_hat, outdir):
    """<rho_I> vs signed Delta phi_jj under the SM: the learned interference coefficient carries the Delta phi modulation."""
    fig, ax, rx = PS.ratio_figure()
    e = np.linspace(-np.pi, np.pi, 25)
    x = d["dphi_jj"][mask]
    cen = 0.5 * (e[1:] + e[:-1])
    sE = np.histogram(x, e, weights=E)[0]
    out = {}
    for k, (lbl, r) in enumerate(((r"exact $\rho_I = w_I/w_E$", rI_exact), (r"learned $\hat\rho_I$ (ensemble mean)", rI_hat))):
        s = np.histogram(x, e, weights=E * r)[0] / sE
        v = np.histogram(x, e, weights=E ** 2 * (r - np.interp(x, cen, s)) ** 2)[0]
        ds = np.sqrt(v) / sE
        if k == 0:
            PS.points(ax, e, s, ds, color=PS.C_REF, label=lbl)
            ref, dref = s, ds
        else:
            PS.step(ax, e, s, color=PS.C[0], label=lbl)
            PS.band(ax, e, s, ds, PS.C[0])
            rx.errorbar(cen, s - ref, np.hypot(ds, 0 * dref), fmt="o", ms=2.5, color=PS.C[0])
        out[lbl] = s.tolist()
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set_ylabel(r"$\langle \rho_I \rangle_{\mathrm{SM}}$ in bin")
    ax.legend(loc="upper left")
    PS.headroom(ax, False, factor_lin=1.5)
    rx.axhline(0, color=PS.C_REF, lw=0.8)
    rx.set_ylabel("Learned $-$ exact")
    PS.axis_label(rx, r"Signed $\Delta\phi_{jj}$", "rad")
    rx.set_xlim(e[0], e[-1])
    rx.set_xticks(*PI_TICKS)
    lab(ax, "test jobs, SM weights")
    PS.save(fig, outdir, "rhoI_vs_dphijj")
    return out


def plot_carl_vs_exact(carl_mean, rI, rO, wE, sig, outdir):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    out = {}
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.3), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, al in zip(axs, (np.pi / 8, np.pi / 4, np.pi / 2 - 0.05)):
        k = int(np.argmin(np.abs(CARL_ALPHAS - al)))
        al = CARL_ALPHAS[k]
        th = MO.theta_of_alpha(al)
        exact = MO.log_likelihood_ratio(rI, rO, th, (1.0, 0.0), sig)
        e = np.linspace(-4, 4, 81)
        H, xe, ye = np.histogram2d(np.clip(exact, -4, 4), np.clip(carl_mean[:, k], -4, 4), [e, e], weights=wE)
        H /= H.sum()
        im = ax.pcolormesh(xe, ye, H.T, cmap="Blues", norm=LogNorm(vmin=1e-6, vmax=H.max()), rasterized=True)
        ax.plot([-4, 4], [-4, 4], color=PS.C_REF, ls="--", lw=0.8)
        ax.set_xlabel(r"Exact $\log r(x;\alpha,\mathrm{SM})$")
        if ax is axs[0]:
            ax.set_ylabel(r"CARL $\log \hat r(x;\alpha,\mathrm{SM})$")
        ax.set_title(rf"$\alpha = {np.degrees(al):.1f}^\circ$", fontsize=10)
        res = carl_mean[:, k] - exact
        out[f"{np.degrees(al):.1f}deg"] = {"rms_logr": float(np.sqrt(np.average(res ** 2, weights=wE))),
                                           "mean_logr": float(np.average(res, weights=wE))}
    fig.colorbar(im, ax=axs, label="Fraction of SM cross-section per cell")
    fig.suptitle(PS.label_text("test jobs, SM weights", gen=GEN, process=PROC), fontsize=8, x=0.02, ha="left")
    PS.save(fig, outdir, "carl_logr_vs_exact")
    return out


# likelihood
def carl_surface(logr, dsig, sig_basis, theta, lumi):
    wt = INF.asimov_weights(dsig, theta, lumi)
    sig_a = np.array([MO.sigma(*sig_basis, *MO.theta_of_alpha(a)) for a in CARL_ALPHAS])
    S = (logr * wt[:, None]).sum(0) + wt.sum() * np.log(sig_a / sig_basis[0])
    D = INF.D_of_alpha([lumi * s for s in sig_basis], CARL_ALPHAS)
    # interpolate S onto the fine grid (S and D are smooth in alpha)
    Sf = INF.spline_S(S, CARL_ALPHAS, INF.ALPHA_GRID)
    Df = INF.D_of_alpha([lumi * s for s in sig_basis], INF.ALPHA_GRID)
    del D
    return INF.LikelihoodSurface(Sf, Df, wt.sum(), INF.ALPHA_GRID)


SCALE = {}   # per luminosity: exact Fisher sigma_b and the rate-driven sigma_a at the SM (filled in main)


def grids(lumi, b0=0.0, a0=1.0, nb=12.0, na=12.0):
    """(b, a) grids adapted to the expected resolution: b0 +- nb sigma_b, a0 +- na sigma_a (exact-likelihood scales)."""
    sb, sa = SCALE[lumi]
    return np.linspace(b0 - nb * sb, b0 + nb * sb, 481), np.linspace(a0 - na * sa, a0 + na * sa, 241)


def estimators(d, M, rI_ens, rO_ens, carl):
    """Per-event (rho_I, rho_O) of every estimator on the test events."""
    te, tr = M["test"], M["train"]
    E, I, O = d["w_E"], d["w_I"], d["w_O"]
    est = {}
    est["exact"] = (I[te] / E[te], O[te] / E[te])
    est["ML morphing"] = (rI_ens.mean(0), rO_ens.mean(0))
    # binned baselines (templates from the training jobs)
    ed_dphi = [np.linspace(-np.pi, np.pi, 13)]
    a, b, _ = INF.binned_rho(d["dphi_jj"][tr][:, None], (E[tr], I[tr], O[tr]), d["dphi_jj"][te][:, None], ed_dphi)
    est[r"binned $\Delta\phi_{jj}$"] = (a, b)
    tI, tO = I / E, O / E
    qI = np.quantile(tI[tr], np.linspace(0, 1, 13)[1:-1])
    qI = np.r_[-1e9, np.unique(np.r_[qI, -qI]), 1e9]
    qO = np.r_[0, np.quantile(tO[tr], [0.2, 0.4, 0.6, 0.8]), 1e9]
    a, b, _ = INF.binned_rho(np.c_[tI[tr], tO[tr]], (E[tr], I[tr], O[tr]), np.c_[tI[te], tO[te]], [qI, qO])
    est[r"binned (OO$_1$, OO$_2$)"] = (a, b)
    return est


def scan_all(est, carl, dsig, sig_test, lumis, theta=(1.0, 0.0)):
    out = {}
    for lumi in lumis:
        bg, ag = grids(lumi)
        for name, (rI, rO) in est.items():
            L = INF.surface(rI, rO, dsig, sig_test, theta, lumi)
            qb, ah = L.profile_b(bg, ag)
            qa = L.q_alpha()
            out[(name, lumi)] = {"L": L, "qb": qb, "bg": bg, "ag": ag, "qa": qa,
                                 "b68": INF.interval(bg, qb, 1.0), "b95": INF.interval(bg, qb, 3.84),
                                 "a68": INF.interval(L.alphas, qa, 1.0), "a95": INF.interval(L.alphas, qa, 3.84)}
        if carl is not None:
            L = carl_surface(carl, dsig, sig_test, theta, lumi)
            qb, _ = L.profile_b(bg, ag)
            qa = L.q_alpha()
            out[("ML CARL", lumi)] = {"L": L, "qb": qb, "bg": bg, "ag": ag, "qa": qa,
                                      "b68": INF.interval(bg, qb, 1.0), "b95": INF.interval(bg, qb, 3.84),
                                      "a68": INF.interval(L.alphas, qa, 1.0), "a95": INF.interval(L.alphas, qa, 3.84)}
    return out


STYLE = {"exact": (PS.C_REF, "-", 2.0), "ML morphing": (PS.C[0], "--", 1.8), "ML CARL": (PS.C[1], "-.", 1.6),
         r"binned (OO$_1$, OO$_2$)": (PS.C[2], ":", 1.8), r"binned $\Delta\phi_{jj}$": (PS.C[3], (0, (5, 1)), 1.6)}


def plot_scans(scans, members_scans, lumis, outdir):
    import matplotlib.pyplot as plt
    for lumi in lumis:
        for what in ("b", "alpha"):
            fig, ax = plt.subplots(figsize=(5.0, 4.2))
            for (name, l), s in scans.items():
                if l != lumi:
                    continue
                c, ls, lw = STYLE[name]
                x = s["bg"] if what == "b" else np.degrees(s["L"].alphas)
                q = s["qb"] if what == "b" else s["qa"]
                lo, hi, _ = s["b68"] if what == "b" else s["a68"]
                if what == "alpha":
                    lo, hi = np.degrees(lo), np.degrees(hi)
                unit = "" if what == "b" else r"$^\circ$"
                ax.plot(x, q, color=c, ls=ls, lw=lw, label=f"{name}\n[{lo:+.4f}, {hi:+.4f}]{unit}")
            for k, s in enumerate(members_scans.get(lumi, [])):
                x = s["bg"] if what == "b" else np.degrees(s["L"].alphas)
                ax.plot(x, s["qb"] if what == "b" else s["qa"], color=PS.C[0], lw=0.6, alpha=0.6,
                        label="ML morphing, single members" if k == 0 else None)
            for lv, t in ((1.0, "68% CL"), (3.84, "95% CL")):
                ax.axhline(lv, color="0.5", lw=0.7, ls=":")
                ax.text(0.98, lv, t, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.5,
                        color="0.4")
            sb = SCALE[lumi][0]
            if what == "b":
                ax.set_xlim(-6 * sb, 6 * sb)
                ax.set_xlabel(r"$b_t$ ($a_t$ profiled)")
            else:
                ax.set_xlim(-6 * np.degrees(sb), 6 * np.degrees(sb))
                ax.set_xlabel(r"Mixing angle $\alpha = \arctan(b_t/a_t)$ [deg] ($|\kappa|$ profiled)")
            ax.set_ylabel(r"$-2\,\Delta\ln L$ (Asimov, SM)")
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.legend(fontsize=7.2, loc="upper left", bbox_to_anchor=(1.02, 1.0), title="68% CL interval",
                      title_fontsize=7.5)
            ax.set_ylim(0, 10)
            lab(ax, rf"{lumi:.0f} fb$^{{-1}}$, signal only")
            PS.save(fig, outdir, f"scan_{what}_{lumi:.0f}fb")


def plot_contours(scans, lumis, outdir):
    import matplotlib.pyplot as plt
    for lumi in lumis:
        fig, ax = plt.subplots(figsize=(5.4, 5.0))
        handles = []
        for (name, l), s in scans.items():
            if l != lumi:
                continue
            c, ls, lw = STYLE[name]
            sb, sa = SCALE[lumi]
            bg = np.linspace(-6 * sb, 6 * sb, 301)
            ag = np.linspace(1 - 6 * sa, 1 + 6 * sa, 301)
            A, B = np.meshgrid(ag, bg, indexing="xy")
            Q = s["L"].q_ab(A, B)
            Q = Q - Q.min()
            ax.contour(A, B, Q, levels=[2.30], colors=[c], linestyles=[ls], linewidths=[lw])
            ax.contour(A, B, Q, levels=[5.99], colors=[c], linestyles=[ls], linewidths=[lw * 0.6])
            handles.append(plt.Line2D([], [], color=c, ls=ls, lw=lw, label=name))
        ax.plot([1], [0], marker="*", color=PS.C_REF, ms=10, ls="none")
        handles.append(plt.Line2D([], [], marker="*", color=PS.C_REF, ls="none", ms=9, label="SM (Asimov truth)"))
        handles.append(plt.Line2D([], [], color="0.4", lw=1.6, label="68% CL (thick), 95% CL (thin)"))
        ax.set_xlabel(r"$a_t$")
        ax.set_ylabel(r"$b_t$")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        sb, sa = SCALE[lumi]
        ax.set_xlim(1 - 5 * sa, 1 + 5 * sa)
        ax.set_ylim(-6 * sb, 10 * sb)
        ax.legend(handles=handles, fontsize=7.2, loc="upper left", ncol=2)
        lab(ax, rf"{lumi:.0f} fb$^{{-1}}$, signal only")
        PS.save(fig, outdir, f"contours_{lumi:.0f}fb")


def injection(est, carl, dsig, sig_test, lumi, b_true_list):
    rows = []
    for bt in b_true_list:
        th = (1.0, bt)
        bg, ag = grids(lumi, b0=bt, nb=20, na=40)
        row = {"b_true": bt}
        for name in ("exact", "ML morphing"):
            L = INF.surface(*est[name], dsig, sig_test, th, lumi)
            qb, _ = L.profile_b(bg, ag)
            lo, hi, bh = INF.interval(bg, qb, 1.0)
            row[name] = {"b_hat": float(bh), "lo": float(lo), "hi": float(hi)}
        if carl is not None:
            L = carl_surface(carl, dsig, sig_test, th, lumi)
            qb, _ = L.profile_b(bg, ag)
            lo, hi, bh = INF.interval(bg, qb, 1.0)
            row["ML CARL"] = {"b_hat": float(bh), "lo": float(lo), "hi": float(hi)}
        rows.append(row)
    return rows


def plot_injection(rows, lumi, outdir):
    import matplotlib.pyplot as plt
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(5.6, 5.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3, 1.35], hspace=0.04))
    bt = np.array([r["b_true"] for r in rows])
    for k, name in enumerate(("exact", "ML morphing", "ML CARL")):
        if name not in rows[0]:
            continue
        c, ls, lw = STYLE[name]
        bh = np.array([r[name]["b_hat"] for r in rows])
        lo = np.array([r[name]["lo"] for r in rows])
        hi = np.array([r[name]["hi"] for r in rows])
        off = (k - 1) * 0.012
        ax.errorbar(bt + off, bh, [bh - lo, hi - bh], fmt="o", ms=3.5, color=c, label=f"{name} (68% CL)")
        sig = 0.5 * (hi - lo)
        rx.plot(bt + off, (bh - bt) / sig, "o", ms=3.5, color=c)
    ax.plot(bt[[0, -1]], bt[[0, -1]], color="0.5", ls="--", lw=0.8, label="fitted = injected")
    ax.set_ylabel(r"Fitted $\hat b_t$ ($a_t$ profiled)")
    ax.legend(fontsize=7.5)
    rx.axhline(0, color=PS.C_REF, lw=0.8)
    lim = max(0.5, 1.2 * max(abs(v) for ln in rx.get_lines() for v in np.atleast_1d(ln.get_ydata())))
    rx.set_ylim(-lim, lim)
    rx.set_ylabel(r"Bias / $\sigma_{68}$")
    rx.set_xlabel(r"Injected $b_t$ (Asimov, $a_t = 1$)")
    lab(ax, rf"{lumi:.0f} fb$^{{-1}}$, signal only")
    PS.save(fig, outdir, f"injection_{lumi:.0f}fb")


def run_toys(est, dsig, sig_test, lumi, n_toys, theta, seed):
    bg, ag = grids(lumi, b0=theta[1], nb=10, na=12)
    bg, ag = bg[::2], ag[::2]
    out = {}
    for name in ("exact", "ML morphing"):
        rI, rO = est[name]
        out[name] = INF.toys(rI, rO, dsig, sig_test, theta, lumi, n_toys, np.random.default_rng(seed), bg, ag)
    return out


def plot_toys(tres, theta, lumi, outdir):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    e = np.linspace(0, 8, 33)
    summ = {}
    for k, (name, recs) in enumerate(tres.items()):
        q = np.array([r["q_b_true"] for r in recs])
        n, dn = PS.hist(q, np.ones_like(q) / len(q) / np.diff(e)[0], e)
        c, ls, lw = STYLE[name]
        PS.step(ax, e, n, color=c, ls=ls, lw=lw, label=f"{name}: coverage 68% = {np.mean(q < 1):.3f}, 95% = {np.mean(q < 3.84):.3f}")
        PS.band(ax, e, n, dn, c if c != PS.C_REF else "0.5")
        summ[name] = {"cov68": float(np.mean(q < 1)), "cov95": float(np.mean(q < 3.84)), "n_toys": len(q),
                      "cov68_err": float(np.sqrt(np.mean(q < 1) * (1 - np.mean(q < 1)) / len(q))),
                      "b_hat_mean": float(np.mean([r["b_hat"] for r in recs])),
                      "b_hat_std": float(np.std([r["b_hat"] for r in recs]))}
    x = np.linspace(0.05, 8, 300)
    from math import gamma
    chi2_1 = x ** -0.5 * np.exp(-x / 2) / (np.sqrt(2) * gamma(0.5))
    ax.plot(x, chi2_1, color="0.45", lw=1.0, label=r"$\chi^2_1$ (Wilks)")
    ax.set_yscale("log")
    ax.set_xlim(e[0], e[-1])
    ax.set_ylim(0.3 / max(len(q), 1) / np.diff(e)[0], 10)
    PS.headroom(ax, True, factor_log=30)
    PS.axis_label(ax, r"$q(b_t^{\mathrm{true}})$ ($a_t$ profiled)")
    ax.set_ylabel("Toys (normalised density)")
    ax.legend(fontsize=7.2)
    lab(ax, rf"{lumi:.0f} fb$^{{-1}}$, toys at $({theta[0]:g}, {theta[1]:g})$")
    PS.save(fig, outdir, f"toys_q_{lumi:.0f}fb_b{theta[1]:g}")
    return summ


def plot_sig_hgg_closure(cfg, outdir):
    """Closure on samples generated directly at each CP point vs the SM sample x the learned ratio."""
    import matplotlib.pyplot as plt  # noqa: F401
    pts = {"at1bt0": (1, 0), "at1bt1": (1, 1), "at0bt1": (0, 1), "at1btm1": (1, -1)}
    data = {}
    for tag in pts:
        h5 = C.repo_path(f"data/ml/sig_hgg_{tag}.h5")
        cache = C.repo_path(f"data/ml/cplr_cache/sig_hgg_{tag}_hard_sel.npz")
        if not os.path.exists(cache):
            HS.prepare(h5, cache, HS.HardScatterSelection(**cfg["data"]["selection"]))
        data[tag] = HS.load_cache(cache)
    seeds = members(cfg, "morphing")
    sm = data["at1bt0"]
    ev = P.tensor_events(cfg, sm, np.ones(len(sm["w_E"]), bool))
    R = [P.predict_rho(P.load_member(cfg, "morphing", s), ev) for s in seeds]
    rI = np.mean([r[0] for r in R], 0)
    rO = np.mean([r[1] for r in R], 0)
    res = {}
    for var, xl, unit, edges, logy, sym in VARS[:4]:
        fig, ax, rx = PS.ratio_figure(figsize=(5.8, 5.8))
        handles = []
        for k, tag in enumerate(("at1bt1", "at0bt1", "at1btm1")):
            a, b = pts[tag]
            gen = data[tag]
            n_g, dn_g = PS.hist(gen[var], gen["w_nominal"], edges)
            w_ml = sm["w_nominal"] * MO.numerator(rI, rO, a, b)
            n_m, dn_m = PS.hist(sm[var], w_ml, edges)
            # shapes: both normalised to unit area (the sig_hgg samples are g g > h g g only)
            sg, sm_ = n_g.sum(), n_m.sum()
            wdt = np.diff(edges)
            PS.points(ax, edges, n_g / sg / wdt, dn_g / sg / wdt, color=PS.C[k])
            PS.step(ax, edges, n_m / sm_ / wdt, color=PS.C[k], ls=PS.LS[1])
            handles.append(Patch(color=PS.C[k], label=rf"$(a_t, b_t) = ({a}, {b})$"))
            PS.ratio(rx, edges, n_m / sm_, dn_m / sm_, n_g / sg, dn_g / sg, PS.C[k], both_errors=True)
            chi2 = float(np.sum(((n_m / sm_ - n_g / sg) / np.hypot(dn_m / sm_, dn_g / sg).clip(1e-30)) ** 2))
            res.setdefault(var, {})[tag] = {"chi2": chi2, "ndf": len(n_g) - 1}
        if logy:
            ax.set_yscale("log")
        PS.headroom(ax, logy, factor_log=300, factor_lin=1.9)
        ax.set_ylabel(r"$(1/\sigma)\,\mathrm{d}\sigma/\mathrm{d}$" + sym + (f" [1/{unit}]" if unit else ""))
        handles += [Line2D([], [], color="0.3", marker="o", ls="none", ms=3.5, label="generated directly at the point"),
                    Line2D([], [], color="0.3", ls=PS.LS[1], label=r"SM sample $\times$ learned ratio")]
        ax.legend(handles=handles, fontsize=7, ncol=2, loc="upper center")
        rx.axhline(1, color=PS.C_REF, lw=0.8)
        rx.set_ylim(0.8, 1.2)
        rx.set_ylabel("Learned / generated")
        PS.axis_label(rx, xl, unit)
        rx.set_xlim(edges[0], edges[-1])
        if var == "dphi_jj":
            rx.set_xticks(*PI_TICKS)
        PS.process_label(ax, "independent samples, shapes", gen="MG5_aMC (heftCP, unmerged)",
                         process=r"$gg \to Hgg$ (hard scatter)")
        PS.save(fig, outdir, f"closure_sig_hgg_{var}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--toys", type=int, default=500)
    ap.add_argument("--repredict", action="store_true")
    ap.add_argument("--skip-carl", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tag", default="", help="write plots/txt/cache to <run>/<tag>/ (e.g. an interim evaluation)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = C.load(args.config, args.overrides)
    PS.style()
    rd = P.run_dir(cfg)
    pdir, tdir, cdir = (os.path.join(rd, args.tag, x) for x in ("plots", "txt", "cache"))
    os.makedirs(tdir, exist_ok=True)
    d = P.load_events(cfg)
    M = P.masks(cfg, d)
    N = P.normalizer(cfg)
    te = M["test"]
    norm = {s: N.summary(d["w_E"][M[s]], d["w_I"][M[s]], d["w_O"][M[s]], d["job_id"][M[s]]) for s in M}
    P.write_json(norm, os.path.join(tdir, "normalisation.json"))
    jobs_te = d["job_id"][te]
    dsig = tuple(N.dsigma_fb(d[k][te], jobs_te) for k in ("w_E", "w_I", "w_O"))
    sig_test = tuple(float(x.sum()) for x in dsig)
    print("sigma_test (fb, x K):", sig_test, flush=True)

    pred = predict_all(cfg, d, te, cdir, args.repredict, args.skip_carl)
    rI_ens, rO_ens = pred["morphing"]["rhoI"], pred["morphing"]["rhoO"]
    seeds = [int(x) for x in pred["morphing"]["seeds"]]
    carl = pred["carl"]["logr"].mean(0) if "carl" in pred else None
    wE, wI, wO = d["w_E"][te], d["w_I"][te], d["w_O"][te]
    rI, rO = wI / wE, wO / wE
    rIh, rOh = rI_ens.mean(0), rO_ens.mean(0)
    results = {"normalisation": norm, "sigma_test_fb": sig_test, "morphing_seeds": seeds,
               "carl_seeds": [int(x) for x in pred["carl"]["seeds"]] if "carl" in pred else []}

    # per-event accuracy
    wn = wE / wE.sum()
    results["accuracy"] = {
        "rhoI_rms_residual": float(np.sqrt(np.sum(wn * (rIh - rI) ** 2))),
        "rhoI_rms_exact": float(np.sqrt(np.sum(wn * rI ** 2))),
        "rhoO_median_rel_residual": float(np.median(np.abs(rOh - rO) / rO)),
        "cp_even_offset_rhoI_ml": float(np.sum(wn * rIh)), "cp_even_offset_rhoI_exact": float(np.sum(wn * rI)),
        "ensemble_spread_rhoI_rms": float(np.sqrt(np.sum(wn * rI_ens.var(0)))),
        "psd_min": float(np.min(4 * rOh - rIh ** 2)),
    }
    print(json.dumps(results["accuracy"], indent=1), flush=True)

    plot_training(cfg, pdir)
    plot_rho_maps(rIh, rOh, rI, rO, wE, pdir)
    results["calibration"] = plot_calibration(rI_ens, rO_ens, wE, wI, wO, pdir, seeds)
    results["closure_reweight_chi2_per_bin"] = plot_reweighting_closure(d, te, dsig, rIh, rOh, carl, sig_test, pdir)
    results["rhoI_vs_dphi"] = plot_dphi_profile(d, te, wE, rI, rIh, pdir)
    if carl is not None:
        results["carl_vs_exact"] = plot_carl_vs_exact(carl, rI, rO, wE, sig_test, pdir)

    # likelihood scans (grids adapted to the exact-likelihood resolution)
    lumis = cfg["physics"]["lumis_fb"]
    for lumi in lumis:
        SCALE[lumi] = (1 / np.sqrt(INF.fisher_b_exact(dsig[0], rI, lumi)), 1 / (2 * np.sqrt(lumi * sig_test[0])))
    est = estimators(d, M, rI_ens, rO_ens, carl)
    scans = scan_all(est, carl, dsig, sig_test, lumis)
    mem = {}
    for lumi in lumis:
        bg, ag = grids(lumi)
        mem[lumi] = []
        for k in range(len(rI_ens)):
            L = INF.surface(rI_ens[k], rO_ens[k], dsig, sig_test, (1.0, 0.0), lumi)
            qb, _ = L.profile_b(bg, ag)
            mem[lumi].append({"L": L, "qb": qb, "bg": bg, "qa": L.q_alpha(), "b68": INF.interval(bg, qb, 1.0)})
    plot_scans(scans, mem, lumis, pdir)
    plot_contours(scans, lumis, pdir)
    tab = {}
    for (name, lumi), s in scans.items():
        tab[f"{name} @ {lumi:.0f}"] = {"b68": s["b68"][:2], "b95": s["b95"][:2], "alpha68_deg": np.degrees(s["a68"][:2]).tolist(),
                                      "alpha95_deg": np.degrees(s["a95"][:2]).tolist()}
    for lumi in lumis:
        tab[f"ML morphing members @ {lumi:.0f}"] = [m["b68"][:2] for m in mem[lumi]]
    # Fisher / sandwich at the SM, a_t fixed
    for lumi in lumis:
        tab[f"sigma_b at SM, a fixed @ {lumi:.0f}"] = {
            "exact Fisher": 1 / np.sqrt(INF.fisher_b_exact(dsig[0], rI, lumi)),
            "ML morphing sandwich": INF.sandwich_sigma_b(dsig[0], rI, rO, rIh, rOh, sig_test, lumi),
            **{f"{n} sandwich": INF.sandwich_sigma_b(dsig[0], rI, rO, *est[n], sig_test, lumi)
               for n in est if n.startswith("binned")}}
    results["intervals"] = tab
    rows = injection(est, carl, dsig, sig_test, 300.0, [-1.0, -0.5, 0.0, 0.5, 1.0])
    plot_injection(rows, 300.0, pdir)
    results["injection_300fb"] = rows
    # toys
    results["toys"] = {}
    for th in ((1.0, 0.0), (1.0, 0.5)):
        tres = run_toys(est, dsig, sig_test, 300.0, args.toys, th, seed=20261007)
        results["toys"][str(th)] = plot_toys(tres, th, 300.0, pdir)
        print("toys", th, results["toys"][str(th)], flush=True)
    results["sig_hgg_closure"] = plot_sig_hgg_closure(cfg, pdir)
    P.write_json(results, os.path.join(tdir, "results.json"))
    with open(os.path.join(tdir, "intervals.md"), "w") as f:
        f.write("| estimator @ lumi [fb^-1] | b_t 68% CL | b_t 95% CL | alpha 68% CL [deg] |\n|---|---|---|---|\n")
        for k, v in tab.items():
            if isinstance(v, dict) and "b68" in v:
                f.write(f"| {k} | [{v['b68'][0]:+.4f}, {v['b68'][1]:+.4f}] | [{v['b95'][0]:+.4f}, {v['b95'][1]:+.4f}] | "
                        f"[{v['alpha68_deg'][0]:+.2f}, {v['alpha68_deg'][1]:+.2f}] |\n")
        f.write("\n")
        for k, v in tab.items():
            if not (isinstance(v, dict) and "b68" in v):
                f.write(f"- {k}: {json.dumps(v, default=float)}\n")
    print("wrote", tdir, pdir)


if __name__ == "__main__":
    main()
