"""Extended unbinned likelihood of (a_t, b_t) with backgrounds.

    -ln L = nu(a, b, mu) - sum_i n_i ln(a^2 + a b rho_I,i + b^2 rho_O,i + sum_k mu_k rho_B,k,i),
with rho_B,k = dsig_B,k / dsig_E and n_i = 1 for toys or L dsigma_i(theta_true) for Asimov data. Free background
strengths are profiled by Newton's method at every (a, b); kappa cannot be profiled analytically, so the surface is
computed on a grid with a > 0.
"""
import numpy as np
import torch


def asimov_counts(dsig, theta, mu, lumi):
    """n_i = L dsigma_i(theta, mu) of the test events; dsig: (N, 3 + K) = (E, I, O, B_1..B_K) [fb]."""
    a, b = theta
    n = a * a * dsig[:, 0] + a * b * dsig[:, 1] + b * b * dsig[:, 2]
    for k, m in enumerate(mu):
        n = n + m * dsig[:, 3 + k]
    return lumi * n


def nll_grid(rhoI, rhoO, lrB, counts, sig, lumi, A, B, free, n_newton=12, chunk=16, threads=None):
    """-ln L at every grid point (A[g], B[g]) with the free background strengths profiled.

    sig = (sigma_E, sigma_I, sigma_O, sigma_B1, ...) [fb]; free: bool per background class.
    Returns (nll (G,), mu (G, K))."""
    if threads:
        torch.set_num_threads(int(threads))
    rI = torch.as_tensor(np.asarray(rhoI, np.float64))
    rO = torch.as_tensor(np.asarray(rhoO, np.float64))
    rB = torch.exp(torch.as_tensor(np.asarray(lrB, np.float64)))            # (N, K)
    n = torch.as_tensor(np.asarray(counts, np.float64))
    sig = np.asarray(sig, np.float64)
    K = rB.shape[1]
    fr = np.flatnonzero(np.asarray(free, bool))
    fixed = np.setdiff1d(np.arange(K), fr)
    rB_fix = rB[:, fixed].sum(1) if len(fixed) else torch.zeros_like(rI)
    nu_fix = lumi * sig[3 + fixed].sum() if len(fixed) else 0.0
    rBf = rB[:, fr]                                                            # (N, M)
    sigf = torch.as_tensor(lumi * sig[3 + fr])
    A = np.asarray(A, float).ravel()
    B = np.asarray(B, float).ravel()
    out = np.empty(len(A))
    mu_out = np.ones((len(A), K))
    for s in range(0, len(A), chunk):
        a = torch.as_tensor(A[s:s + chunk])[:, None]
        b = torch.as_tensor(B[s:s + chunk])[:, None]
        base = a * a + a * b * rI[None] + b * b * rO[None] + rB_fix[None]     # (g, N)
        nu_s = lumi * (a[:, 0] ** 2 * sig[0] + a[:, 0] * b[:, 0] * sig[1] + b[:, 0] ** 2 * sig[2]) + nu_fix
        mu = torch.ones(len(a), len(fr), dtype=torch.float64)
        for _ in range(n_newton if len(fr) else 0):
            N = (base + mu @ rBf.T).clamp(min=1e-300)                         # (g, N)
            q = rBf.T[None] / N[:, None, :]                                    # (g, M, N)
            grad = sigf[None] - (q * n[None, None]).sum(-1)                    # d(-lnL)/dmu
            H = torch.bmm(q * n[None, None], q.transpose(1, 2))
            step = torch.linalg.solve(H + 1e-12 * torch.eye(len(fr), dtype=torch.float64), grad[..., None])[..., 0]
            mu = (mu - step).clamp(min=1e-6)
        N = (base + (mu @ rBf.T if len(fr) else 0)).clamp(min=1e-300)
        nll = nu_s + (mu * sigf[None]).sum(1) - (torch.log(N) * n[None]).sum(1)
        out[s:s + chunk] = nll.numpy()
        mu_out[s:s + chunk, fr] = mu.numpy()
    return out, mu_out


class GridSurface:
    """q(a, b) = 2 [nll - min] on a rectangular grid (a > 0), with profiles and intervals."""

    def __init__(self, a_grid, b_grid, nll, mu_hat):
        self.a, self.b = np.asarray(a_grid), np.asarray(b_grid)
        self.nll = np.asarray(nll).reshape(len(self.b), len(self.a))
        self.mu = np.asarray(mu_hat).reshape(len(self.b), len(self.a), -1)
        self.q = 2 * (self.nll - self.nll.min())

    def profile_b(self):
        """q(b) with a_t (and mu) profiled; and the a_t of the minimum per b."""
        q = self.q.min(1)
        return q - q.min(), self.a[self.q.argmin(1)]

    def profile_a(self):
        q = self.q.min(0)
        return q - q.min(), self.b[self.q.argmin(0)]

    def best(self):
        i, j = np.unravel_index(np.argmin(self.q), self.q.shape)
        return self.a[j], self.b[i], self.mu[i, j]


def surface(rhoI, rhoO, lrB, dsig_test, sig_test, theta_true, mu_true, lumi, a_grid, b_grid, free, **kw):
    """Asimov surface of one estimator on the test events."""
    counts = asimov_counts(dsig_test, theta_true, mu_true, lumi)
    Bm, Am = np.meshgrid(b_grid, a_grid, indexing="ij")
    nll, mu = nll_grid(rhoI, rhoO, lrB, counts, sig_test, lumi, Am, Bm, free, **kw)
    return GridSurface(a_grid, b_grid, nll, mu)


def binned_rho_sb(x_train, dsig_train, x_eval, edges):
    """Bin-constant (rho_I, rho_O, ln rho_B) of a template fit in x (N, d) with edges (list of d arrays). Bins without
    signal get a tiny E_b."""
    def idx(x):
        ii = [np.clip(np.digitize(x[:, k], e) - 1, 0, len(e) - 2) for k, e in enumerate(edges)]
        return np.ravel_multi_index(ii, [len(e) - 1 for e in edges])
    nb = int(np.prod([len(e) - 1 for e in edges]))
    it = idx(x_train)
    S = np.stack([np.bincount(it, dsig_train[:, c], nb) for c in range(dsig_train.shape[1])], 1)
    E = np.maximum(S[:, 0], 1e-9 * max(S[:, 0].max(), 1e-300))
    rI, rO = S[:, 1] / E, np.maximum(S[:, 2], 0) / E
    rI = np.clip(rI, -2 * np.sqrt(rO), 2 * np.sqrt(rO))                      # PSD per bin
    lB = np.log(np.maximum(S[:, 3:], 1e-300) / E[:, None])
    ie = idx(x_eval)
    return rI[ie], rO[ie], lB[ie]


def interval(x, q, level=1.0):
    from .inference import interval as _iv
    return _iv(x, q, level)


def profile_b_newton(rhoI, rhoO, lrB, counts, sig, lumi, b_grid, free, a0=1.0, n_iter=40, chunk=41, threads=None):
    """q(b) with a_t and the free background strengths profiled by damped Newton per b. Returns (q, a_hat, mu_hat)."""
    if threads:
        torch.set_num_threads(int(threads))
    rI = torch.as_tensor(np.asarray(rhoI, np.float64))
    rO = torch.as_tensor(np.asarray(rhoO, np.float64))
    rB = torch.exp(torch.as_tensor(np.asarray(lrB, np.float64)))
    n = torch.as_tensor(np.asarray(counts, np.float64))
    sig = np.asarray(sig, np.float64)
    K = rB.shape[1]
    fr = np.flatnonzero(np.asarray(free, bool))
    fixed = np.setdiff1d(np.arange(K), fr)
    rB_fix = rB[:, fixed].sum(1) if len(fixed) else torch.zeros_like(rI)
    nu_fix = lumi * sig[3 + fixed].sum() if len(fixed) else 0.0
    rBf = rB[:, fr]
    sigf = torch.as_tensor(lumi * sig[3 + fr])
    M = len(fr)

    def nll_of(a, b, mu):
        N = (a[:, None] ** 2 + a[:, None] * b[:, None] * rI + b[:, None] ** 2 * rO + rB_fix + mu @ rBf.T).clamp(min=1e-300)
        nu = lumi * (a ** 2 * sig[0] + a * b * sig[1] + b ** 2 * sig[2]) + nu_fix + (mu * sigf).sum(1)
        return nu - (torch.log(N) * n).sum(1), N

    bg = np.asarray(b_grid, float)
    nll_out, a_out, mu_out = np.empty(len(bg)), np.empty(len(bg)), np.ones((len(bg), K))
    for s in range(0, len(bg), chunk):
        b = torch.as_tensor(bg[s:s + chunk])
        a = torch.full_like(b, float(a0))
        mu = torch.ones(len(b), M, dtype=torch.float64)
        f, N = nll_of(a, b, mu)
        done = torch.zeros(len(b), dtype=torch.bool)
        for _ in range(n_iter):
            dN = torch.cat([(2 * a[:, None] + b[:, None] * rI)[:, None, :], rBf.T[None].expand(len(b), M, -1)], 1)  # (g, 1+M, N)
            w = n / N                                                          # (g, N)
            dnu = torch.cat([(lumi * (2 * a * sig[0] + b * sig[1]))[:, None], sigf[None].expand(len(b), M)], 1)
            grad = dnu - (dN * w[:, None, :]).sum(-1)
            H = torch.bmm(dN * (w / N)[:, None, :], dN.transpose(1, 2))
            H[:, 0, 0] += 2 * lumi * sig[0] - 2 * w.sum(1)                     # d2nu/da2 - sum n d2N/da2 / N
            ev = torch.linalg.eigvalsh(H)[:, 0]
            H = H + torch.clamp(1e-9 - ev, min=0)[:, None, None] * torch.eye(1 + M, dtype=torch.float64)
            step = torch.linalg.solve(H, grad[..., None])[..., 0]
            dec = (grad * step).sum(1)                                          # Newton decrement^2
            done |= dec < 1e-8                                                  # converged: dq < 2e-8
            if bool(done.all()):
                break
            t = torch.ones(len(b), dtype=torch.float64)
            for _ls in range(30):                                               # backtracking (Armijo) line search
                a1 = (a - t * step[:, 0]).clamp(min=1e-4)
                mu1 = (mu - t[:, None] * step[:, 1:]).clamp(min=1e-6)
                f1, N1 = nll_of(a1, b, mu1)
                bad = (f1 > f - 0.25 * t * dec) & ~done
                if not bool(bad.any()):
                    break
                t = torch.where(bad, t / 2, t)
            ok = (f1 <= f) & ~done
            done |= ~ok | (f - f1 < 1e-9)                                       # no progress
            done |= ok & (a1 <= 1.0001e-4)                                      # on the a_t > 0 boundary
            a = torch.where(ok, a1, a)
            mu = torch.where(ok[:, None], mu1, mu)
            f = torch.where(ok, f1, f)
            N = torch.where(ok[:, None], N1, N)
        nll_out[s:s + chunk], a_out[s:s + chunk] = f.numpy(), a.numpy()
        mu_out[s:s + chunk, fr] = mu.numpy()
    q = 2 * (nll_out - nll_out.min())
    return q, a_out, mu_out


def compress(rhoI, rhoO, lrB, counts, n_bins=(400, 200, 200)):
    """Merge events in fine quantile cells of (rho_I, ln rho_O, ln rho_B) (count-weighted means, summed counts).
    The surface is unchanged up to the cell size and much cheaper."""
    def q_index(x, n):
        e = np.unique(np.quantile(x, np.linspace(0, 1, n + 1)))
        return np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2), len(e) - 1
    cols = [q_index(rhoI, n_bins[0]), q_index(np.log(np.maximum(rhoO, 1e-300)), n_bins[1])]
    cols += [q_index(lrB[:, k], n_bins[2]) for k in range(lrB.shape[1])]
    key = np.zeros(len(rhoI), np.int64)
    for i, n in cols:
        key = key * n + i
    u, inv = np.unique(key, return_inverse=True)
    w = np.abs(counts) + 1e-300
    W = np.bincount(inv, w)
    mean = lambda x: np.bincount(inv, w * x) / W  # noqa: E731
    rB = np.exp(lrB)
    return (mean(rhoI), mean(rhoO), np.log(np.stack([mean(rB[:, k]) for k in range(rB.shape[1])], 1)),
            np.bincount(inv, counts))
