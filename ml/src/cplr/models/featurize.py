"""Token and pairwise features, computed from raw 4-vectors inside the network.

Each event is first rotated so the reference token (Higgs or diphoton) has phi = 0; the rotation commutes with the
parity mirror. Token features (7): log(1 + pT), y, pz/E, sin phi, cos phi, log(1 + E), log(1 + m).
Pair features (8): Delta y, sin Delta phi, cos Delta phi, ln Delta R, ln kT, ln z, ln(1 + m_ij^2), both-transverse flag.
sin phi and sin Delta phi are the P-odd inputs. Beam partons (pT < 1e-3) only get ln(1 + m_ij^2) and the flag.
"""
import torch
import torch.nn as nn

from ..physics.kinematics import EPS, t_mass2, t_pt, t_rapidity, t_rotate_phi
from ..data.tokens import REFERENCE_TYPES, TYPES

N_TOK_FEAT = 7
N_PAIR_FEAT = 8
PT_MIN = 1e-3


def canonical_rotation(p4, types, mask):
    """Rotate each event so the first reference-type token has phi = 0 (fallback: the leading-pT token)."""
    ref = torch.zeros_like(types, dtype=torch.bool)
    for name in REFERENCE_TYPES:
        ref |= types == TYPES[name]
    pt = t_pt(p4) * mask
    has_ref = ref.any(1)
    idx = torch.where(has_ref, ref.float().argmax(1), pt.argmax(1))
    pref = p4[torch.arange(p4.shape[0], device=p4.device), idx]
    phi_ref = torch.atan2(pref[:, 1], pref[:, 0])
    return t_rotate_phi(p4, -phi_ref)


def token_features(p4, mask):
    pt = t_pt(p4)
    tr = (pt > PT_MIN).float()
    y = t_rapidity(p4) * tr
    phi = torch.atan2(p4[..., 1], p4[..., 0])
    e = p4[..., 3]
    pz_e = p4[..., 2] / e.clamp(min=EPS)
    m = torch.sqrt(t_mass2(p4).clamp(min=0.0))
    f = torch.stack([torch.log1p(pt * tr), y, pz_e, torch.sin(phi) * tr, torch.cos(phi) * tr,
                     torch.log1p(e.clamp(min=0.0)), torch.log1p(m)], -1)
    return f * mask[..., None].float()


def pair_features(p4, mask):
    pt = t_pt(p4)
    tr = (pt > PT_MIN) & mask
    y = t_rapidity(p4)
    phi = torch.atan2(p4[..., 1], p4[..., 0])
    both = (tr[:, :, None] & tr[:, None, :]).float()
    dy = (y[:, :, None] - y[:, None, :]) * both
    dphi = phi[:, :, None] - phi[:, None, :]
    sdp, cdp = torch.sin(dphi) * both, torch.cos(dphi) * both
    dr = torch.sqrt(dy ** 2 + torch.atan2(torch.sin(dphi), torch.cos(dphi)) ** 2 + EPS)
    ptmin = torch.minimum(pt[:, :, None], pt[:, None, :])
    lndr = torch.log(dr) * both
    lnkt = torch.log((ptmin * dr).clamp(min=EPS)) * both
    lnz = torch.log((ptmin / (pt[:, :, None] + pt[:, None, :]).clamp(min=EPS)).clamp(min=EPS)) * both
    psum = p4[:, :, None, :] + p4[:, None, :, :]
    lnm2 = torch.log1p(t_mass2(psum).clamp(min=0.0))
    pm = (mask[:, :, None] & mask[:, None, :]).float()
    f = torch.stack([dy, sdp, cdp, lndr, lnkt, lnz, lnm2 * pm, both], -1)
    return f * pm[..., None]


class FeatureScaler(nn.Module):
    """Standardisation of token, aux and pair features, fitted on training events. P-odd columns are scaled, not
    shifted."""
    ODD_TOK = (3,)       # sin phi
    ODD_PAIR = (1,)      # sin Delta phi
    ANTI_PAIR = (0, 1)   # Delta y and sin Delta phi are antisymmetric in (i, j): mean over pairs is 0 by symmetry

    def __init__(self, n_aux, aux_odd=()):
        super().__init__()
        self.aux_odd = tuple(aux_odd)      # P-odd aux columns
        self.register_buffer("tok_mu", torch.zeros(N_TOK_FEAT))
        self.register_buffer("tok_sd", torch.ones(N_TOK_FEAT))
        self.register_buffer("aux_mu", torch.zeros(n_aux))
        self.register_buffer("aux_sd", torch.ones(n_aux))
        self.register_buffer("pair_mu", torch.zeros(N_PAIR_FEAT))
        self.register_buffer("pair_sd", torch.ones(N_PAIR_FEAT))

    @torch.no_grad()
    def fit(self, p4, types, mask, aux):
        p4 = canonical_rotation(p4, types, mask)
        tf = token_features(p4, mask)[mask]
        self.tok_mu.copy_(tf.mean(0))
        self.tok_sd.copy_(tf.std(0).clamp(min=1e-3))
        for k in self.ODD_TOK:
            self.tok_mu[k] = 0.0
        if aux.shape[-1]:
            av = aux[mask]
            self.aux_mu.copy_(av.mean(0))
            self.aux_sd.copy_(av.std(0).clamp(min=1e-3))
            for k in self.aux_odd:
                self.aux_mu[k] = 0.0
        B, T = mask.shape
        if B * T * T <= 40_000_000:
            pm = mask[:, :, None] & mask[:, None, :]
            pf = pair_features(p4, mask)[pm]
            self.pair_mu.copy_(pf.mean(0))
            self.pair_sd.copy_(pf.std(0).clamp(min=1e-3))
        else:   # many tokens: accumulate the moments in chunks
            step = max(1, 40_000_000 // (T * T))
            s1 = s2 = None
            n = 0
            for a in range(0, B, step):
                m = mask[a:a + step]
                pf = pair_features(p4[a:a + step], m)[m[:, :, None] & m[:, None, :]].double()
                s1 = pf.sum(0) if s1 is None else s1 + pf.sum(0)
                s2 = (pf ** 2).sum(0) if s2 is None else s2 + (pf ** 2).sum(0)
                n += pf.shape[0]
            mu = s1 / n
            sd = torch.sqrt(((s2 - n * mu ** 2) / max(n - 1, 1)).clamp(min=0.0))
            self.pair_mu.copy_(mu.float())
            self.pair_sd.copy_(sd.float().clamp(min=1e-3))
        for k in self.ODD_PAIR + self.ANTI_PAIR:
            self.pair_mu[k] = 0.0

    def forward(self, p4, types, mask, aux):
        p4 = canonical_rotation(p4, types, mask)
        m = mask[..., None].float()
        tf = (token_features(p4, mask) - self.tok_mu) / self.tok_sd * m
        if aux.shape[-1]:
            tf = torch.cat([tf, (aux - self.aux_mu) / self.aux_sd * m], -1)
        pm = (mask[:, :, None] & mask[:, None, :])[..., None].float()
        pf = (pair_features(p4, mask) - self.pair_mu) / self.pair_sd * pm
        return tf, pf
