"""Extended-likelihood inference of (a_t, b_t) from per-event morphing coefficients (rho_I, rho_O).

With (a, b) = kappa (cos alpha, sin alpha):
    -2 ln L = 2 [kappa^2 D(alpha) - n ln kappa^2 - S(alpha)] + const,
    D(alpha) = nu_E c^2 + nu_I c s + nu_O s^2,   S(alpha) = sum_i ln(c^2 + c s rho_I,i + s^2 rho_O,i),
so one 1D function S(alpha) fixes the surface, and kappa can be profiled analytically. Asimov data use weights
nu_i = L dsigma_i(theta_true). Exact, learned and binned estimators differ only in the rho they assign per event.
"""
import numpy as np

ALPHA_GRID = np.linspace(-np.pi / 2, np.pi / 2, 2401)   # 0.075 deg


def num_alpha(rhoI, rhoO, alpha):
    c, s = np.cos(alpha), np.sin(alpha)
    return c * c + c * s * rhoI + s * s * rhoO


def S_of_alpha(rhoI, rhoO, wt, alphas=ALPHA_GRID, chunk=64, floor=1e-300):
    """S(alpha) = sum_i wt_i ln N_i(alpha) on a grid (torch, float64, multi-threaded; chunks of alpha)."""
    import torch
    rI = torch.as_tensor(np.asarray(rhoI, np.float64))
    rO = torch.as_tensor(np.asarray(rhoO, np.float64))
    w = torch.as_tensor(np.asarray(wt, np.float64))
    al = torch.as_tensor(np.asarray(alphas, np.float64))
    out = np.empty(len(alphas))
    for s in range(0, len(alphas), chunk):
        a = al[s:s + chunk, None]
        c, sn = torch.cos(a), torch.sin(a)
        n = c * c + c * sn * rI[None, :] + sn * sn * rO[None, :]
        out[s:s + chunk] = (torch.log(n.clamp(min=floor)) @ w).numpy()
    return out


def D_of_alpha(nu_basis, alphas=ALPHA_GRID):
    nE, nI, nO = nu_basis
    c, s = np.cos(alphas), np.sin(alphas)
    return nE * c * c + nI * c * s + nO * s * s


class LikelihoodSurface:
    """q(a, b) = -2 Delta ln L for one estimator and one (Asimov or toy) data set."""

    def __init__(self, S, D, n, alphas=ALPHA_GRID):
        self.S, self.D, self.n, self.alphas = np.asarray(S), np.asarray(D), float(n), alphas
        # profile over kappa analytically: kappa^2 = n / D
        self.q_alpha_raw = 2 * (self.n - self.n * np.log(self.n / self.D) - self.S)
        self.qmin = self.q_alpha_raw.min()

    def q_alpha(self):
        """q(alpha) with kappa profiled (the mixing-angle measurement)."""
        return self.q_alpha_raw - self.qmin

    def q_ab(self, a, b):
        """q(a, b) on arrays (a > 0 half-plane; the (a, b) -> (-a, -b) mirror is identical)."""
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        k2 = a * a + b * b
        al = np.arctan2(b, a)
        al = np.where(al > np.pi / 2, al - np.pi, np.where(al < -np.pi / 2, al + np.pi, al))
        S = np.interp(al, self.alphas, self.S)
        D = np.interp(al, self.alphas, self.D)
        return 2 * (k2 * D - self.n * np.log(np.maximum(k2, 1e-300)) - S) - self.qmin

    def profile_b(self, b_grid, a_grid):
        """q(b) with a_t profiled (minimum over a_grid > 0)."""
        A, B = np.meshgrid(a_grid, b_grid, indexing="xy")
        Q = self.q_ab(A, B)
        q = Q.min(1)
        return q - q.min(), a_grid[Q.argmin(1)]


def interval(x, q, level=1.0):
    """[lo, hi] of {q < level} around the minimum (linear interpolation of the crossings). NaN if open."""
    i0 = int(np.argmin(q))
    lo = hi = np.nan
    for i in range(i0, 0, -1):
        if q[i - 1] >= level > q[i]:
            lo = x[i - 1] + (level - q[i - 1]) * (x[i] - x[i - 1]) / (q[i] - q[i - 1])
            break
    for i in range(i0, len(q) - 1):
        if q[i + 1] >= level > q[i]:
            hi = x[i] + (level - q[i]) * (x[i + 1] - x[i]) / (q[i + 1] - q[i])
            break
    return lo, hi, x[i0]


def asimov_weights(dsig_basis, theta, lumi):
    """nu_i(theta) = L dsigma_i(theta) on the test events (dsig_basis = per-event (E, I, O) in fb)."""
    a, b = theta
    E, I, O = dsig_basis
    return lumi * (a * a * E + a * b * I + b * b * O)


def spline_S(S_coarse, coarse, fine=ALPHA_GRID):
    """Cubic spline of a smooth S(alpha) (CARL) from a coarse grid; not for the morphing S (can be sharp)."""
    from scipy.interpolate import CubicSpline
    return CubicSpline(coarse, S_coarse)(fine)


def surface(rhoI, rhoO, dsig_basis, sig_basis, theta_true, lumi, alphas=ALPHA_GRID):
    """Asimov likelihood surface of one estimator (S evaluated directly on the fine grid)."""
    wt = asimov_weights(dsig_basis, theta_true, lumi)
    S = S_of_alpha(rhoI, rhoO, wt, alphas)
    D = D_of_alpha([lumi * s for s in sig_basis], alphas)
    return LikelihoodSurface(S, D, wt.sum(), alphas)


def fisher_b_exact(dsig_E, rhoI, lumi):
    """Unbinned Fisher information on b_t at the SM, a_t fixed: I_bb = L sum_i dsigma_E,i rho_I,i^2."""
    return lumi * float(np.sum(dsig_E * rhoI ** 2))


def sandwich_sigma_b(dsig_E, rhoI_true, rhoO_true, rhoI_hat, rhoO_hat, sig_basis, lumi):
    """Sandwich standard deviation of b_hat at the SM (a fixed) for a likelihood built with rho_hat.

    Var(U) = L sum dsig_E rho_hat_I^2,  J = L sum dsig_E [rho_hat_I^2 - 2 rho_hat_O] + 2 nu_O,  sigma_b = sqrt(Var U)/J.
    """
    V = lumi * float(np.sum(dsig_E * rhoI_hat ** 2))
    J = lumi * float(np.sum(dsig_E * (rhoI_hat ** 2 - 2 * rhoO_hat))) + 2 * lumi * sig_basis[2]
    return np.sqrt(V) / J if J > 0 else np.nan


def binned_rho(x_train, w_train, x_eval, edges):
    """Bin-constant rho of a template fit. x_*: (N, d) arrays of the binning variables; edges: list of d edge arrays.
    w_train = (w_E, w_I, w_O) on the template (training) events. Returns rho_I, rho_O, bin index for x_eval."""
    def idx(x):
        ii = [np.clip(np.digitize(x[:, k], e) - 1, 0, len(e) - 2) for k, e in enumerate(edges)]
        return np.ravel_multi_index(ii, [len(e) - 1 for e in edges])
    nb = int(np.prod([len(e) - 1 for e in edges]))
    it = idx(x_train)
    E = np.bincount(it, w_train[0], nb)
    I = np.bincount(it, w_train[1], nb)
    O = np.bincount(it, w_train[2], nb)
    with np.errstate(divide="ignore", invalid="ignore"):
        rI = np.where(E > 0, I / E, 0.0)
        rO = np.where(E > 0, O / E, 0.0)
    ie = idx(x_eval)
    return rI[ie], rO[ie], ie


def toys(rhoI, rhoO, dsig_basis, sig_basis, theta_true, lumi, n_toys, rng, b_grid=None, a_grid=None,
         alphas=np.linspace(-np.pi / 2, np.pi / 2, 1801)):
    """Poisson toys drawn from the test events (negative weights clipped). Per toy: alpha_hat, q(alpha_true) and, with
    grids, b_hat and q(b_true) with a profiled."""
    wt = asimov_weights(dsig_basis, theta_true, lumi)
    p = np.clip(wt, 0, None)
    nu = wt.sum()
    p = p / p.sum()
    D = D_of_alpha([lumi * s for s in sig_basis], alphas)
    a_t, b_t = theta_true
    al_true = np.arctan2(b_t, a_t)
    out = []
    for _ in range(n_toys):
        n = rng.poisson(nu)
        i = rng.choice(len(p), size=n, p=p)
        S = S_of_alpha(rhoI[i], rhoO[i], np.ones(n), alphas, chunk=1801)
        L = LikelihoodSurface(S, D, n, alphas)
        qa = L.q_alpha()
        rec = {"alpha_hat": alphas[np.argmin(qa)], "q_alpha_true": float(np.interp(al_true, alphas, qa)), "n": n}
        if b_grid is not None:
            qb, _ = L.profile_b(b_grid, a_grid)
            rec["b_hat"] = b_grid[np.argmin(qb)]
            rec["q_b_true"] = float(np.interp(b_t, b_grid, qb))
        out.append(rec)
    return out
