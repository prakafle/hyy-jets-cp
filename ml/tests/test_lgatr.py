"""L-GATr backbone: parity structure from the network itself. Skipped if lgatr is not installed."""
import math

import pytest
import torch

pytest.importorskip("lgatr")

from cplr.models.heads import MorphingLR  # noqa: E402
from cplr.physics.kinematics import t_rotate_phi  # noqa: E402
from cplr.physics.parity import mirror  # noqa: E402
from test_model import toy_events  # noqa: E402

LG = dict(hidden_mv=8, hidden_s=16, n_blocks=2, heads=2, out_mv=4, out_s=8)


def lg_model():
    torch.manual_seed(0)
    m = MorphingLR(backbone="lgatr", lgatr=LG, head_hidden=(32, 16))
    m.backbone.scaler.fit(*toy_events(256, 9))
    return m.eval()


def test_backbone_pseudoscalars_flip_scalars_stay():
    """Without any symmetrisation: scalar features are P-even, pseudoscalar features P-odd (full Lorentz group)."""
    m = lg_model()
    p4, t, mk, a = toy_events()
    with torch.no_grad():
        z, zp = m.backbone(p4.double().float(), t, mk, a), m.backbone(mirror(p4), t, mk, a)
    n = LG["out_mv"]
    sc, ps, s = slice(0, n), slice(n, 2 * n), slice(2 * n, None)
    assert torch.allclose(z[:, sc], zp[:, sc], atol=1e-4, rtol=1e-4)
    assert torch.allclose(z[:, s], zp[:, s], atol=1e-4, rtol=1e-4)
    assert torch.allclose(z[:, ps], -zp[:, ps], atol=1e-4, rtol=1e-4)
    assert z[:, ps].pow(2).mean().sqrt() > 0.3   # calibrated: the P-odd channels are O(1), not suppressed ~1e-7


def test_morphing_parity_and_rotation():
    m = lg_model()
    p4, t, mk, a = toy_events()
    with torch.no_grad():
        rI, rO = m.rho(p4, t, mk, a)
        rIp, rOp = m.rho(mirror(p4), t, mk, a)
        rIr, rOr = m.rho(t_rotate_phi(p4, torch.full((p4.shape[0],), 0.7 * math.pi)), t, mk, a)
    assert torch.allclose(rI, -rIp, atol=1e-6)
    assert torch.allclose(rO, rOp, atol=1e-6)
    assert torch.allclose(rI, rIr, atol=1e-4, rtol=1e-3)
    assert torch.allclose(rO, rOr, atol=1e-4, rtol=1e-3)
    assert (4 * rO - rI ** 2).min() >= -1e-6     # PSD quadratic form
