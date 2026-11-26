"""L-GATr backbone (arXiv:2405.14806, package lgatr) as a drop-in for ParT in MorphingLR / JointLR.

With the full Lorentz group (parity included) the pseudoscalar outputs are exactly P-odd and the scalars P-even.
Inputs per token: the 4-momentum (E, px, py, pz) / scale as a multivector, plus the beam and time spurions as extra
channels (invariant under P and azimuthal rotations); scalars are the one-hot type and aux columns.
Output per event (masked mean over tokens): [scalar parts, pseudoscalar parts, scalar channels].
gatr_config is a package global read when layers are built; it is set here on import.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# torch < 2.4: lgatr calls torch.is_autocast_enabled("cpu"), whose device argument appeared in torch 2.4.
_is_ac = torch.is_autocast_enabled
try:
    _is_ac("cpu")
except TypeError:
    def _is_autocast_enabled(device_type=None):
        if device_type is None or device_type == "cuda":
            return _is_ac()
        if device_type == "cpu":
            return torch.is_autocast_cpu_enabled()
        return False
    torch.is_autocast_enabled = _is_autocast_enabled

from lgatr import LGATr, MLPConfig, SelfAttentionConfig, embed_vector, extract_scalar, extract_pseudoscalar, gatr_config
from lgatr import get_spurions

from ..data.tokens import N_TYPES

gatr_config.use_fully_connected_subgroup = False     # full O(1,3): parity-odd representations kept separate
gatr_config.mix_pseudoscalar_into_scalar = False


class LGATrScaler(nn.Module):
    """Global momentum scale (median token energy) and aux standardisation; fit() then calls ``_after_fit``."""

    def __init__(self, n_aux=0):
        super().__init__()
        self.register_buffer("scale", torch.ones(()))
        self.n_aux = n_aux
        if n_aux:
            self.register_buffer("aux_mu", torch.zeros(n_aux))
            self.register_buffer("aux_sd", torch.ones(n_aux))
        self._after_fit = None

    @torch.no_grad()
    def fit(self, p4, types, mask, aux):
        self.scale.fill_(float(p4[..., 3][mask].median().clamp(min=1.0)))
        if self.n_aux:
            av = aux[mask]
            self.aux_mu.copy_(av.mean(0))
            self.aux_sd.copy_(av.std(0).clamp(min=1e-3))
        if self._after_fit is not None:
            self._after_fit(p4, types, mask, aux)


class LGATrBackbone(nn.Module):
    def __init__(self, n_aux=0, hidden_mv=16, hidden_s=32, n_blocks=4, heads=4, out_mv=8, out_s=16, dropout=0.0):
        super().__init__()
        if gatr_config.use_fully_connected_subgroup or gatr_config.mix_pseudoscalar_into_scalar:
            raise RuntimeError("lgatr.gatr_config was changed after import: the network would not be parity-covariant")
        self.scaler = LGATrScaler(n_aux)
        self.register_buffer("spurions", get_spurions("lightlike", add_time_spurion=True, beam_mirror=True))
        n_in_mv = 1 + self.spurions.shape[0]
        self.n_aux = n_aux
        self.net = LGATr(in_mv_channels=n_in_mv, out_mv_channels=out_mv, hidden_mv_channels=hidden_mv,
                         in_s_channels=N_TYPES + n_aux, out_s_channels=out_s, hidden_s_channels=hidden_s,
                         attention=SelfAttentionConfig(num_heads=heads), mlp=MLPConfig(),
                         num_blocks=n_blocks, dropout_prob=dropout or None)
        self.d = 2 * out_mv + out_s
        # Per-channel RMS of the pooled outputs at init: the pseudoscalars start ~1e6 below the scalars, so each channel
        # is divided by a fixed positive constant (keeps the parity behaviour exact).
        self.register_buffer("feat_rms", torch.ones(self.d))
        self.scaler._after_fit = self._calibrate

    @torch.no_grad()
    def _calibrate(self, p4, types, mask, aux, n=4096):
        self.feat_rms.fill_(1.0)
        was = self.training
        self.eval()
        z = torch.cat([self(p4[i:i + 512], types[i:i + 512], mask[i:i + 512], aux[i:i + 512])
                       for i in range(0, min(n, p4.shape[0]), 512)])
        self.train(was)
        self.feat_rms.copy_(z.pow(2).mean(0).sqrt().clamp(min=1e-12))

    def forward(self, p4, types, mask, aux):
        B, T, _ = p4.shape
        x = p4 / self.scaler.scale
        v = torch.cat([x[..., 3:4], x[..., 0:3]], -1)                      # (px, py, pz, E) -> (E, px, py, pz)
        mv = torch.cat([embed_vector(v)[:, :, None], self.spurions.to(v.dtype)[None, None].expand(B, T, -1, -1)], 2)
        s = F.one_hot(types.long(), N_TYPES).to(v.dtype)
        if self.n_aux:
            s = torch.cat([s, (aux - self.scaler.aux_mu) / self.scaler.aux_sd * mask[..., None].to(v.dtype)], -1)
        out_mv, out_s = self.net(mv, scalars=s, attn_mask=mask[:, None, None, :])
        feat = torch.cat([extract_scalar(out_mv)[..., 0], extract_pseudoscalar(out_mv)[..., 0], out_s], -1)
        m = mask[..., None].to(feat.dtype)
        return (feat * m).sum(1) / m.sum(1).clamp(min=1.0) / self.feat_rms
