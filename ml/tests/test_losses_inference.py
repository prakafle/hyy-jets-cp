"""Loss minimisers and the likelihood on analytic toys.

x ~ U(-pi, pi), hidden z ~ N(0, 1): w_E = 1, w_O = 1 + cos 2x + z^2, w_I = 0.5 sin x (1 + 0.5 z), so the marginal
ratios are 0.5 sin x and 2 + cos 2x.
"""
import numpy as np
import torch

from cplr import inference as INF
from cplr import losses


def toy(n, rng):
    x = rng.uniform(-np.pi, np.pi, n)
    z = rng.normal(size=n)
    wE = np.ones(n)
    wO = 2 + np.cos(2 * x) + z ** 2 - 1
    wI = np.sin(x) * (1 + 0.5 * z) * 0.5
    return x, wE, wI, wO


def fit_binned_function(x, target, w, loss="mse", nb=24):
    """Minimise the loss over a piecewise-constant function of x (one free parameter per bin) with torch."""
    b = np.clip(((x + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1)
    bt = torch.as_tensor(b)
    par = torch.zeros(nb, target.shape[1] if target.ndim > 1 else 1, requires_grad=True)
    opt = torch.optim.Adam([par], lr=0.05)
    tt = torch.as_tensor(target, dtype=torch.float32)
    wt = torch.as_tensor(w, dtype=torch.float32)
    for _ in range(1500):
        opt.zero_grad()
        pred = par[bt]
        L = losses.weighted_mse(pred, tt, wt, comp_weights=[1.0] * pred.shape[1])
        L.backward()
        opt.step()
    return par.detach().numpy(), b


def test_weighted_mse_learns_marginal_fraction():
    rng = np.random.default_rng(0)
    x, wE, wI, wO = toy(200000, rng)
    W = wE + wO
    tgt = np.stack([wE / W, wI / (2 * W)], 1)
    par, b = fit_binned_function(x, tgt, W)
    cen = (np.arange(24) + 0.5) / 24 * 2 * np.pi - np.pi
    # bin averages of the marginal truth
    fE_true = np.array([wE[b == k].sum() / W[b == k].sum() for k in range(24)])
    g_true = np.array([wI[b == k].sum() / (2 * W[b == k].sum()) for k in range(24)])
    assert np.allclose(par[:, 0], fE_true, atol=3e-3)
    assert np.allclose(par[:, 1], g_true, atol=3e-3)
    rhoI = 2 * par[:, 1] / par[:, 0]
    assert np.allclose(rhoI, 0.5 * np.sin(cen), atol=0.04)


def test_carl_minimiser_is_log_ratio():
    rng = np.random.default_rng(1)
    x, wE, wI, wO = toy(200000, rng)
    a, bb = np.cos(0.6), np.sin(0.6)
    w1 = a * a * wE + a * bb * wI + bb * bb * wO
    c1 = torch.as_tensor(w1 / w1.mean(), dtype=torch.float32)
    c0 = torch.as_tensor(wE / wE.mean(), dtype=torch.float32)
    nb = 24
    b = torch.as_tensor(np.clip(((x + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1))
    par = torch.zeros(nb, requires_grad=True)
    opt = torch.optim.Adam([par], lr=0.05)
    for _ in range(1500):
        opt.zero_grad()
        L = losses.carl_bce(par[b], c1, c0)
        L.backward()
        opt.step()
    bn = b.numpy()
    exact = np.log(np.array([c1.numpy()[bn == k].sum() / c0.numpy()[bn == k].sum() for k in range(nb)]))
    assert np.allclose(par.detach().numpy(), exact, atol=5e-3)


def test_asimov_minimum_at_truth_and_binned_equivalence():
    rng = np.random.default_rng(2)
    x, wE, wI, wO = toy(50000, rng)
    rI, rO = wI / wE, wO / wE
    dsig = (wE / len(x), wI / len(x), wO / len(x))
    sig = tuple(s.sum() for s in dsig)
    for th in [(1.0, 0.0), (1.0, 0.4)]:
        L = INF.surface(rI, rO, dsig, sig, th, lumi=1e4)
        qa = L.q_alpha()
        al_hat = L.alphas[np.argmin(qa)]
        assert abs(al_hat - np.arctan2(th[1], th[0])) < 2e-3
        bg = np.linspace(-1, 1, 801)
        qb, ahat = L.profile_b(bg, np.linspace(0.5, 1.5, 401))
        assert abs(bg[np.argmin(qb)] - th[1]) < 4e-3
    # binned: per-event bin-constant rho == template fit
    edges = [np.linspace(-np.pi, np.pi, 9)]
    bI, bO, ib = INF.binned_rho(x[:, None], (wE, wI, wO), x[:, None], edges)
    L = INF.surface(bI, bO, dsig, sig, (1.0, 0.3), lumi=1e4)
    E = np.bincount(ib, dsig[0], 8) * 1e4
    I = np.bincount(ib, dsig[1], 8) * 1e4
    O = np.bincount(ib, dsig[2], 8) * 1e4
    n = E + 0.3 * I + 0.09 * O
    # the two differ by the theta-independent constant 2 sum_b n_b ln E_b: compare q differences
    def q_both(al, k2):
        c, s = np.cos(al), np.sin(al)
        nu = k2 * (c * c * E + c * s * I + s * s * O)
        return 2 * (nu.sum() - (n * np.log(nu)).sum()), L.q_ab(np.sqrt(k2) * c, np.sqrt(k2) * s)
    t0, u0 = q_both(0.0, 1.0)
    for al, k2 in [(-0.3, 1.3), (0.1, 0.8), (0.5, 1.1)]:
        t1, u1 = q_both(al, k2)
        assert np.isclose(t1 - t0, u1 - u0, rtol=1e-4, atol=2e-2)
    # Fisher width vs sandwich for the exact estimator
    I_bb = INF.fisher_b_exact(dsig[0], rI, 1e4)
    sw = INF.sandwich_sigma_b(dsig[0], rI, rO, rI, rO, sig, 1e4)
    J = 1e4 * np.sum(dsig[0] * (rI ** 2 - 2 * rO)) + 2e4 * sig[2]
    assert np.isclose(sw, np.sqrt(I_bb) / J)
