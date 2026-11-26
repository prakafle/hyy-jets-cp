"""Morphing algebra, normalisation, parity and kinematics (fast, no training)."""
import numpy as np
import pytest

from cplr.physics import kinematics as K
from cplr.physics import morphing as M
from cplr.physics.normalization import CrossSectionNormalizer
from cplr.physics.parity import mirror


def random_psd_basis(n, rng):
    """Per-event basis weights from random complex amplitudes summed over 3 'helicities' (PSD by construction)."""
    mE = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
    mO = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
    wE = (np.abs(mE) ** 2).sum(1)
    wO = (np.abs(mO) ** 2).sum(1)
    wI = 2 * (mE.conj() * mO).real.sum(1)
    return wE, wI, wO, mE, mO


def test_morphing_reproduces_amplitude_squares():
    rng = np.random.default_rng(1)
    wE, wI, wO, mE, mO = random_psd_basis(1000, rng)
    for a, b in [(1, 0), (0, 1), (1, 1), (0.3, 0.5), (-0.7, 1.9)]:
        exact = (np.abs(a * mE + b * mO) ** 2).sum(1)
        assert np.allclose(M.weight(wE, wI, wO, a, b), exact)
    w10, w01, w11 = M.weight(wE, wI, wO, 1, 0), M.weight(wE, wI, wO, 0, 1), M.weight(wE, wI, wO, 1, 1)
    e, i, o = M.basis_from_points(w10, w01, w11)
    assert np.allclose(e, wE) and np.allclose(i, wI) and np.allclose(o, wO)
    assert not M.psd_violation(wE, wI, wO).any()


def test_log_lr_and_scale_invariance():
    rng = np.random.default_rng(2)
    wE, wI, wO, _, _ = random_psd_basis(500, rng)
    sig = (wE.sum(), wI.sum(), wO.sum())
    rI, rO = wI / wE, wO / wE
    for th in [(1, 0.4), (0.2, 1.0)]:
        llr = M.log_likelihood_ratio(rI, rO, th, (1, 0), sig)
        direct = np.log(M.weight(wE, wI, wO, *th) / M.sigma(*sig, *th)) - np.log(wE / sig[0])
        assert np.allclose(llr, direct)
        # the normalised density only depends on the mixing angle
        th2 = (-2.5 * th[0], -2.5 * th[1])
        assert np.allclose(llr, M.log_likelihood_ratio(rI, rO, th2, (1, 0), sig))
    al = M.alpha_of(np.array([1.0, -1.0, 0.0]), np.array([1.0, -1.0, 1.0]))
    assert np.allclose(al, [np.pi / 4, np.pi / 4, np.pi / 2])


def test_normalizer_sigma_and_splits():
    rng = np.random.default_rng(3)
    n_jobs, per = 10, 1000
    jobs = np.repeat(np.arange(n_jobs), per)
    w = rng.exponential(1.0, n_jobs * per)            # pb, 'average' normalisation: sigma = sum w / N_LHE
    N = CrossSectionNormalizer({j: 2 * per for j in range(n_jobs)}, br=0.5, k_factor=2.0)
    sig_all = N.dsigma_fb(w, jobs).sum()
    assert np.isclose(sig_all, 0.5 * 1000 * 2.0 * w.sum() / (2 * per * n_jobs))
    half = jobs < 5
    assert np.isclose(N.dsigma_fb(w[half], jobs[half]).sum(), 0.5 * 1000 * 2.0 * w[half].sum() / (2 * per * 5))
    p = N.pdf_weights(w, 0 * w, w, 1.0, 0.3)
    assert np.isclose(p.sum(), 1.0)
    assert np.isclose(N.to_unit_mean(w).mean(), 1.0)
    with pytest.raises(KeyError):
        N.n_lhe([99])


def test_parity_and_dphi():
    rng = np.random.default_rng(4)
    j1 = np.c_[rng.normal(size=(100, 3)) * 50, np.zeros(100)]
    j2 = np.c_[rng.normal(size=(100, 3)) * 50, np.zeros(100)]
    for j in (j1, j2):
        j[:, 3] = np.linalg.norm(j[:, :3], axis=1)
    d = K.signed_dphi_jj(j1, j2)
    dm = K.signed_dphi_jj(mirror(j1), mirror(j2))
    ok = np.abs(np.abs(d) - np.pi) > 1e-6
    assert np.allclose(dm[ok], -d[ok])                 # signed Delta phi_jj is P-odd
    assert np.allclose(K.signed_dphi_jj(j2, j1), d)    # independent of the input order
    assert np.all((d > -np.pi) & (d <= np.pi))
