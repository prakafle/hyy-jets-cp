"""Event-level OO features as aux columns, some of them P-odd."""
import numpy as np
import torch

from cplr.models.heads import MorphingLR
from cplr.physics.parity import mirror


def _events(B=64, T=9, F=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    p3 = torch.randn(B, T, 3, generator=g) * 50
    e = torch.sqrt((p3 ** 2).sum(-1) + 10.0)
    p4 = torch.cat([p3, e[..., None]], -1)
    types = torch.full((B, T), 9, dtype=torch.long)
    types[:, 0:2] = 8
    types[:, 2] = 12
    types[:, 7:] = 0
    mask = types > 0
    aux = torch.randn(B, 1, F, generator=g).expand(B, T, F).clone() * mask[..., None]
    return p4, types, mask, aux


def test_parity_exact_with_odd_aux():
    torch.manual_seed(1)
    odd = (0, 2, 4, 6)
    m = MorphingLR(n_aux=9, d_model=32, heads=4, n_blocks=2, n_cls_blocks=1, pair_hidden=16, ffn_mult=2, head_hidden=(16,),
                   aux_odd=odd).eval()
    p4, types, mask, aux = _events()
    sign = torch.ones(9)
    sign[list(odd)] = -1
    rI, rO = m.rho(p4, types, mask, aux)
    rIp, rOp = m.rho(mirror(p4), types, mask, aux * sign)
    assert torch.allclose(rI, -rIp, atol=1e-5, rtol=1e-4)
    assert torch.allclose(rO, rOp, atol=1e-5, rtol=1e-4)
    # without the sign flip of the odd features the symmetry must be broken (the features are used)
    rIb, _ = m.rho(mirror(p4), types, mask, aux)
    assert not torch.allclose(rI, -rIb, atol=1e-4)


def test_old_models_unchanged():
    m = MorphingLR(n_aux=0, d_model=32, heads=4, n_blocks=2, n_cls_blocks=1, pair_hidden=16, ffn_mult=2, head_hidden=(16,))
    assert "aux_sign" not in m.state_dict()


def test_parity_exact_late_fusion():
    torch.manual_seed(2)
    odd = (0, 2, 4, 6)
    m = MorphingLR(n_aux=9, d_model=32, heads=4, n_blocks=2, n_cls_blocks=1, pair_hidden=16, ffn_mult=2, head_hidden=(16,),
                   aux_odd=odd, aux_late=True).eval()
    p4, types, mask, aux = _events(seed=3)
    m.fit_event_features(aux)
    sign = torch.ones(9)
    sign[list(odd)] = -1
    rI, rO = m.rho(p4, types, mask, aux)
    rIp, rOp = m.rho(mirror(p4), types, mask, aux * sign)
    assert torch.allclose(rI, -rIp, atol=1e-5, rtol=1e-4)
    assert torch.allclose(rO, rOp, atol=1e-5, rtol=1e-4)
    rIb, _ = m.rho(mirror(p4), types, mask, aux)
    assert not torch.allclose(rI, -rIb, atol=1e-4)
    assert m.backbone.tok[0].in_features == 7      # tokens see no aux
