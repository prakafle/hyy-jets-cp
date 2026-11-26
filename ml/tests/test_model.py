"""Exact symmetries of the network: permutation, padding, rotation, parity; aux columns change only input widths."""
import math

import numpy as np
import torch

from cplr.data.tokens import TYPES, TokenSpec, aux_width
from cplr.models.heads import MorphingLR, ParamCARL
from cplr.physics.kinematics import t_rotate_phi
from cplr.physics.parity import mirror

SMALL = dict(d_model=32, heads=4, n_blocks=2, n_cls_blocks=1, pair_hidden=16)


def toy_events(B=64, seed=0, n_aux=0):
    g = torch.Generator().manual_seed(seed)
    T = 6
    p = torch.randn(B, T, 3, generator=g) * 60
    p[:, 0:2, :2] = 0.0                                     # incoming partons along the beam
    e = torch.linalg.norm(p, dim=-1)
    e[:, 2] = torch.sqrt(e[:, 2] ** 2 + 125.0 ** 2)          # the Higgs
    p4 = torch.cat([p, e[..., None]], -1)
    types = torch.tensor([TYPES["in_gluon"], TYPES["in_quark"], TYPES["higgs"], TYPES["out_gluon"],
                          TYPES["out_quark"], TYPES["out_gluon"]]).repeat(B, 1)
    types[B // 2:, 5] = 0                                    # half the events with 2 partons
    p4[types == 0] = 0.0
    mask = types > 0
    aux = torch.randn(B, T, n_aux, generator=g) * mask[..., None]
    return p4, types, mask, aux


def model(n_aux=0, kind="morphing"):
    torch.manual_seed(0)
    m = MorphingLR(n_aux=n_aux, **SMALL) if kind == "morphing" else ParamCARL(n_aux=n_aux, **SMALL)
    x = toy_events(256, 9, n_aux)
    m.backbone.scaler.fit(*x)
    return m.eval()


def test_parity_exact():
    m = model()
    p4, t, mk, a = toy_events()
    with torch.no_grad():
        rI, rO = m.rho(p4, t, mk, a)
        rIp, rOp = m.rho(mirror(p4), t, mk, a)
    assert torch.allclose(rIp, -rI, atol=1e-5)
    assert torch.allclose(rOp, rO, atol=1e-5)
    assert torch.all(rI ** 2 <= 4 * rO + 1e-6)                # PSD quadratic form


def test_rotation_invariance():
    m = model()
    p4, t, mk, a = toy_events()
    ang = torch.rand(p4.shape[0]) * 2 * math.pi
    with torch.no_grad():
        o1 = m(p4, t, mk, a)
        o2 = m(t_rotate_phi(p4, ang) * mk[..., None], t, mk, a)
    assert torch.allclose(o1, o2, atol=2e-4)


def test_permutation_and_padding_invariance():
    m = model()
    p4, t, mk, a = toy_events()
    perm = torch.tensor([3, 0, 5, 2, 4, 1])
    with torch.no_grad():
        o1 = m(p4, t, mk, a)
        o2 = m(p4[:, perm], t[:, perm], mk[:, perm], a[:, perm])
        # extra padding tokens must not change anything
        pad = lambda x: torch.cat([x, torch.zeros_like(x[:, :2])], 1)  # noqa: E731
        o3 = m(pad(p4), pad(t), pad(mk), pad(a))
    assert torch.allclose(o1, o2, atol=1e-5)
    assert torch.allclose(o1, o3, atol=1e-5)


def test_carl_cp_structure():
    m = model(kind="carl")
    p4, t, mk, a = toy_events()
    al = torch.rand(p4.shape[0]) * 2 - 1
    with torch.no_grad():
        l1 = m(p4, t, mk, a, al)
        l2 = m(mirror(p4), t, mk, a, -al)
    assert torch.allclose(l1, l2, atol=1e-5)


def test_aux_columns_extend_inputs():
    n, cols = aux_width([TokenSpec("jet", ["ptd", "girth"]), TokenSpec("photon", ["iso", "ptd"])])
    assert n == 3 and cols == ["ptd", "girth", "iso"]
    m = model(n_aux=n)
    with torch.no_grad():
        out = m(*toy_events(n_aux=n))
    assert out.shape == (64, 2) and np.isfinite(out.numpy()).all()


def test_beam_swap_symmetry_exact():
    """beam_sym: exact invariance under R_x(pi), parity kept; not built in without it."""
    from cplr.models.heads import beam_swap
    torch.manual_seed(0)
    m = MorphingLR(beam_sym=True, **SMALL)
    m.backbone.scaler.fit(*toy_events(256, 9))
    m.eval()
    p4, t, mk, a = toy_events()
    with torch.no_grad():
        rI, rO = m.rho(p4, t, mk, a)
        rIb, rOb = m.rho(beam_swap(p4), t, mk, a)
        rIz, rOz = m.rho(mirror(beam_swap(p4)), t, mk, a)
        rIp, rOp = m.rho(mirror(p4), t, mk, a)
    assert torch.allclose(rIb, rI, atol=1e-5) and torch.allclose(rOb, rO, atol=1e-5)
    assert torch.allclose(rIz, -rI, atol=1e-5) and torch.allclose(rOz, rO, atol=1e-5)
    assert torch.allclose(rIp, -rI, atol=1e-5) and torch.allclose(rOp, rO, atol=1e-5)
    m0 = model()
    with torch.no_grad():
        assert not torch.allclose(m0.rho(beam_swap(p4), t, mk, a)[0], m0.rho(p4, t, mk, a)[0], atol=1e-4)
