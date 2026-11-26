"""Quadratic morphing in (a_t, b_t).

    w(x; a, b) = a^2 w_E + a b w_I + b^2 w_O,   w_E = w(1,0), w_O = w(0,1), w_I = w(1,1) - w_E - w_O,
    r(x; theta, theta0) = [a^2 + a b rho_I + b^2 rho_O] / [a0^2 + a0 b0 rho_I + b0^2 rho_O] * sigma(theta0)/sigma(theta)

with rho_I = E[w_I|x]/E[w_E|x], rho_O = E[w_O|x]/E[w_E|x]. Shapes depend only on alpha = atan2(b, a).
"""
import numpy as np


def coefficients(a, b):
    """(a^2, a b, b^2): the morphing coefficients of (w_E, w_I, w_O)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return a * a, a * b, b * b


def weight(w_E, w_I, w_O, a, b):
    """Event weight at (a, b) from the basis weights (exact, per event)."""
    cE, cI, cO = coefficients(a, b)
    return cE * w_E + cI * w_I + cO * w_O


def basis_from_points(w10, w01, w11):
    """(w_E, w_I, w_O) from the reweighting points (1,0), (0,1), (1,1)."""
    return w10, w11 - w10 - w01, w01


def sigma(sig_E, sig_I, sig_O, a, b):
    """Cross-section at (a, b) from the basis cross-sections (any units)."""
    cE, cI, cO = coefficients(a, b)
    return cE * sig_E + cI * sig_I + cO * sig_O


def numerator(rho_I, rho_O, a, b):
    """dsigma(x | a, b) / dsigma(x | 1, 0) = a^2 + a b rho_I + b^2 rho_O (positive when rho_I^2 <= 4 rho_O)."""
    cE, cI, cO = coefficients(a, b)
    return cE + cI * rho_I + cO * rho_O


def log_likelihood_ratio(rho_I, rho_O, theta, theta0, sig):
    """log r(x; theta, theta0) = log p(x|theta) - log p(x|theta0), with sig = (sigma_E, sigma_I, sigma_O)."""
    a, b = theta
    a0, b0 = theta0
    return (np.log(numerator(rho_I, rho_O, a, b)) - np.log(numerator(rho_I, rho_O, a0, b0))
            + np.log(sigma(*sig, a0, b0)) - np.log(sigma(*sig, a, b)))


def alpha_of(a, b):
    """Mixing angle alpha = atan(b/a) in (-pi/2, pi/2] (the only shape parameter)."""
    al = np.arctan2(b, a)
    al = np.where(al > np.pi / 2, al - np.pi, al)
    return np.where(al <= -np.pi / 2, al + np.pi, al)


def theta_of_alpha(alpha):
    """(a, b) = (cos alpha, sin alpha): the unit-modulus representative of a shape hypothesis."""
    return np.cos(alpha), np.sin(alpha)


def sample_alpha(n, rng, prior="uniform", width=np.pi / 2):
    """Mixing angles for CARL: "uniform" alpha ~ U(-width, width), "atan" b/a ~ U(-tan(width), tan(width))."""
    if prior == "uniform":
        return rng.uniform(-width, width, n)
    if prior == "atan":
        return np.arctan(rng.uniform(-np.tan(width), np.tan(width), n))
    raise ValueError(prior)


def psd_violation(w_E, w_I, w_O, tol=1e-6):
    """Events whose form [[w_E, w_I/2], [w_I/2, w_O]] is not PSD (negative weights or capped reweighting factors)."""
    s = np.sign(w_E)
    return (s * w_O < -tol * np.abs(w_E)) | (w_I ** 2 > 4 * w_E * w_O * (1 + tol) + tol)
