"""JointLR and the S/B likelihood: signal-head symmetries, CE minimiser, rho_B conversion, likelihood closure."""
import numpy as np
import torch

from cplr import inference_sb as SB
from cplr import losses
from cplr.data.tokens import TYPES
from cplr.models.heads import JointLR
from cplr.physics.parity import mirror

SMALL = dict(d_model=32, heads=4, n_blocks=2, n_cls_blocks=1, pair_hidden=16)


def reco_events(B=64, seed=0, n_aux=8):
    g = torch.Generator().manual_seed(seed)
    T = 11
    p = torch.randn(B, T, 3, generator=g) * 50
    e = torch.linalg.norm(p, dim=-1)
    p4 = torch.cat([p, e[..., None]], -1)
    p4[:, 2] = p4[:, 0] + p4[:, 1]
    types = torch.tensor([TYPES["photon"]] * 2 + [TYPES["diphoton"]] + [TYPES["jet"]] * 6 + [TYPES["met"], TYPES["lepton"]]).repeat(B, 1)
    types[:, 6:9] = 0
    types[:, 10] = 0
    p4[types == 0] = 0.0
    mask = types > 0
    aux = torch.randn(B, T, n_aux, generator=g) * (types == TYPES["jet"])[..., None]
    return p4, types, mask, aux


def joint_model():
    torch.manual_seed(0)
    m = JointLR(n_aux=8, n_bkg=2, head_hidden=(32,), **SMALL)
    m.backbone.scaler.fit(*reco_events(256, 9))
    return m.eval()


def test_signal_head_parity_and_psd():
    m = joint_model()
    p4, t, mk, aux = reco_events(128, 1)
    rI, rO, lB = m.rho(p4, t, mk, aux)
    rIp, rOp, lBp = m.rho(mirror(p4), t, mk, aux)
    assert torch.allclose(rI, -rIp, atol=1e-5) and torch.allclose(rO, rOp, atol=1e-5)
    assert bool((4 * rO - rI ** 2 >= -1e-6).all())
    assert lB.shape == (128, 2)


def test_rhoB_conversion():
    """rho_B = exp(l_k) (1 + rho_O) / c_k: shifting ln c_k by delta shifts ln rho_B by -delta exactly."""
    m = joint_model()
    x = reco_events(32, 2)
    _, _, l0 = m.rho(*x)
    m.log_c.fill_(0.7)
    _, _, l1 = m.rho(*x)
    assert torch.allclose(l1, l0 - 0.7, atol=1e-6)


def test_weighted_ce_minimiser():
    """Soft classes: the CE minimiser of a constant logit vector is softmax = w-weighted class fractions."""
    torch.manual_seed(1)
    lab = torch.randint(0, 3, (5000,))
    w = torch.rand(5000) * torch.tensor([1.0, 3.0, 0.5])[lab]
    z = torch.zeros(3, requires_grad=True)
    opt = torch.optim.LBFGS([z], max_iter=200)

    def closure():
        opt.zero_grad()
        loss = losses.weighted_ce(z.expand(5000, 3), lab, w)
        loss.backward()
        return loss
    opt.step(closure)
    frac = torch.stack([w[lab == k].sum() for k in range(3)]) / w.sum()
    assert torch.allclose(torch.softmax(z, 0), frac, atol=1e-4)


def _toy(N=4000, seed=1):
    rng = np.random.default_rng(seed)
    rI = rng.normal(0, 1, N)
    rO = rI ** 2 / 4 + rng.exponential(1, N)
    lB = np.log(rng.exponential(5, (N, 2)))
    dE = rng.exponential(1e-3, N)
    dsig = np.stack([dE, dE * rI, dE * rO, dE * np.exp(lB[:, 0]), dE * np.exp(lB[:, 1])], 1)
    return rI, rO, lB, dsig


def test_sb_likelihood_closure():
    rI, rO, lB, dsig = _toy()
    sig = dsig.sum(0)
    for th in [(1.0, 0.0), (1.0, 0.4)]:
        c = SB.asimov_counts(dsig, th, [1.0, 1.0], 300.0)
        bg = np.linspace(th[1] - 0.6, th[1] + 0.6, 61)
        q, ah, mh = SB.profile_b_newton(rI, rO, lB, c, sig, 300.0, bg, [True, False], threads=2)
        i = np.argmin(q)
        assert abs(bg[i] - th[1]) < 1e-9 and abs(ah[i] - 1) < 1e-6 and abs(mh[i, 0] - 1) < 1e-6
        S = SB.surface(rI, rO, lB, dsig, sig, th, [1.0, 1.0], 300.0, np.linspace(0.6, 1.4, 81), bg, [True, False], threads=2)
        qg, _ = S.profile_b()
        lo, hi, _ = SB.interval(bg, q)
        glo, ghi, _ = SB.interval(bg, qg)
        assert abs(lo - glo) < 0.01 and abs(hi - ghi) < 0.01   # the grid is coarser in a_t


def test_sb_even_head_is_parity_invariant():
    torch.manual_seed(0)
    m = JointLR(n_aux=8, n_bkg=2, head_hidden=(32,), sb_parity="even", **SMALL)
    m.backbone.scaler.fit(*reco_events(256, 9))
    m.eval()
    p4, t, mk, aux = reco_events(64, 3)
    _, l = m(p4, t, mk, aux)
    _, lp = m(mirror(p4), t, mk, aux)
    assert torch.allclose(l, lp, atol=1e-5)


def test_sb_free_head_sees_parity():
    m = joint_model()
    p4, t, mk, aux = reco_events(64, 3)
    _, l = m(p4, t, mk, aux)
    _, lp = m(mirror(p4), t, mk, aux)
    assert not torch.allclose(l, lp, atol=1e-4)


def test_myy_blind_tokens():
    from cplr.pipeline import myy_blind
    p4, t, mk, aux = reco_events(64, 4)
    q = myy_blind(p4.numpy(), t.numpy())
    g = q[:, 0] + q[:, 1]
    m = np.sqrt(np.maximum(g[:, 3] ** 2 - (g[:, :3] ** 2).sum(1), 0))
    assert np.allclose(m, 125.0, rtol=1e-4)
    assert np.allclose(q[:, 2], g, rtol=1e-5, atol=1e-3)                  # diphoton token = new photon sum
    assert np.array_equal(q[:, 3:], p4.numpy()[:, 3:])                    # jets untouched
    a0 = np.arctan2(p4.numpy()[:, 0, 1], p4.numpy()[:, 0, 0])
    assert np.allclose(np.arctan2(q[:, 0, 1], q[:, 0, 0]), a0, atol=1e-6)  # directions unchanged


def test_lgatr_joint_parity():
    import pytest
    pytest.importorskip("lgatr")
    torch.manual_seed(0)
    for par in ("free", "even"):
        m = JointLR(n_aux=8, n_bkg=2, head_hidden=(32,), backbone="lgatr", sb_parity=par,
                    lgatr=dict(hidden_mv=4, hidden_s=8, n_blocks=1, heads=2, out_mv=2, out_s=4))
        m.backbone.scaler.fit(*reco_events(256, 9))
        m.eval()
        x = reco_events(32, 5)
        rI, rO, lB = m.rho(*x)
        rIp, rOp, lBp = m.rho(mirror(x[0]), *x[1:])
        assert torch.allclose(rI, -rIp, atol=1e-5) and torch.allclose(rO, rOp, atol=1e-5)
        if par == "even":
            assert torch.allclose(lB, lBp, atol=1e-5)
