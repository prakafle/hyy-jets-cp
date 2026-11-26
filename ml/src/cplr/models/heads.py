"""Likelihood-ratio heads.

MorphingLR: learns f_E = E[w_E|x] / E[w_E + w_O|x] (P-even) and g = E[w_I|x] / (2 E[w_E + w_O|x]) (P-odd),
    f_E = sigmoid([h_E(x) + h_E(Px)]/2),   g = tanh([h_g(x) - h_g(Px)]/2) sqrt(f_E (1 - f_E)),
    so rho_I^2 <= 4 rho_O (PSD); rho_I = 2g/f_E, rho_O = (1 - f_E)/f_E.
ParamCARL: classifier between p(x|alpha) and p(x|SM), logit(x, alpha) = [h(x, alpha) + h(Px, -alpha)]/2.
JointLR: shared backbone, MorphingLR's signal head plus a (1 + K)-class S/B head with
    rho_B,k = dsigma_B,k / dsigma_E = exp(logit_k - logit_0) (1 + rho_O) / c_k. The S/B head is not P-symmetrised
    unless sb_parity = "even".
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..physics.parity import mirror
from .part import MLP, ParticleTransformer


def _both(backbone, p4, types, mask, aux, aux_sign=None):
    """Backbone on x and P(x) in one batch. aux_sign (n_aux,): -1 for P-odd aux columns; None = all P-even."""
    B = p4.shape[0]
    auxp = aux if aux_sign is None else aux * aux_sign
    z = backbone(torch.cat([p4, mirror(p4)]), torch.cat([types, types]), torch.cat([mask, mask]),
                 torch.cat([aux, auxp]))
    return z[:B], z[B:]


def beam_swap(p4):
    """Rotation by pi about x, (px, py, pz, E) -> (px, -py, -pz, E): swaps the beams, a symmetry of pp."""
    return p4 * p4.new_tensor([1.0, -1.0, -1.0, 1.0])


class MorphingLR(nn.Module):
    def __init__(self, n_aux=0, target="fraction", head_hidden=(128, 64), backbone="part", lgatr=None, beam_sym=False,
                 aux_odd=(), aux_late=False, **backbone_kw):
        super().__init__()
        self.target = target
        # late fusion: event-level aux features are concatenated to the backbone embedding instead of the tokens
        self.aux_late = bool(aux_late)
        n_ev = n_aux if self.aux_late else 0
        if self.aux_late:
            self.register_buffer("ev_mu", torch.zeros(n_aux))
            self.register_buffer("ev_sd", torch.ones(n_aux))
            n_aux = 0
        # P-odd aux columns flip sign under the mirror (non-persistent buffer)
        sign = torch.ones(max(n_aux, n_ev))
        for k in aux_odd:
            sign[k] = -1.0
        self.register_buffer("aux_sign", sign, persistent=False)
        self.has_odd_aux = len(aux_odd) > 0
        if self.has_odd_aux and backbone != "part":
            raise ValueError("P-odd aux columns are implemented for the ParT backbone only")
        self.aux_odd = tuple(aux_odd)
        if self.has_odd_aux and not self.aux_late:
            backbone_kw = dict(backbone_kw, aux_odd=tuple(aux_odd))
        # optional exact beam-swap symmetry: average the heads over x and R_x(pi) x (doubles the cost)
        self.beam_sym = bool(beam_sym)
        if backbone == "lgatr":
            from .lgatr_backbone import LGATrBackbone
            self.backbone = LGATrBackbone(n_aux=n_aux, **(lgatr or {}))
        else:
            self.backbone = ParticleTransformer(n_aux=n_aux, **backbone_kw)
        self.head = MLP([self.backbone.d + n_ev, *head_hidden, 2])

    @torch.no_grad()
    def fit_event_features(self, aux):
        """Late fusion: standardise the event features aux[:, 0, :]; odd columns are not shifted."""
        f = aux[:, 0, :]
        self.ev_mu.copy_(f.mean(0))
        self.ev_sd.copy_(f.std(0).clamp(min=1e-3))
        for k in self.aux_odd:
            self.ev_mu[k] = 0.0

    def _raw1(self, p4, types, mask, aux):
        if self.aux_late:
            f = (aux[:, 0, :] - self.ev_mu) / self.ev_sd
            z, zp = _both(self.backbone, p4, types, mask, aux[..., :0])
            h, hp = self.head(torch.cat([z, f], -1)), self.head(torch.cat([zp, f * self.aux_sign], -1))
        else:
            z, zp = _both(self.backbone, p4, types, mask, aux, self.aux_sign if self.has_odd_aux else None)
            h, hp = self.head(z), self.head(zp)
        even = 0.5 * (h[:, 0] + hp[:, 0])
        odd = 0.5 * (h[:, 1] - hp[:, 1])
        return even, odd

    def raw(self, p4, types, mask, aux):
        even, odd = self._raw1(p4, types, mask, aux)
        if self.beam_sym:
            e2, o2 = self._raw1(beam_swap(p4), types, mask, aux)
            even, odd = 0.5 * (even + e2), 0.5 * (odd + o2)
        return even, odd

    def forward(self, p4, types, mask, aux):
        """Outputs in the space of the training targets: (f_E, g) or (rho_I, rho_O)."""
        even, odd = self.raw(p4, types, mask, aux)
        if self.target == "fraction":
            fE = torch.sigmoid(even)
            g = torch.tanh(odd) * torch.sqrt((fE * (1 - fE)).clamp(min=0.0))
            return torch.stack([fE, g], 1)
        rhoI = odd
        rhoO = 0.25 * odd ** 2 + F.softplus(even)
        return torch.stack([rhoI, rhoO], 1)

    @torch.no_grad()
    def rho(self, p4, types, mask, aux):
        """(rho_I, rho_O) per event: the morphing coefficients of the likelihood ratio."""
        out = self.forward(p4, types, mask, aux).double()
        if self.target == "fraction":
            fE = out[:, 0].clamp(min=1e-12)
            return 2 * out[:, 1] / fE, (1 - out[:, 0]) / fE
        return out[:, 0], out[:, 1]


def alpha_features(alpha):
    return torch.stack([torch.sin(alpha), torch.cos(alpha), torch.sin(2 * alpha), torch.cos(2 * alpha)], -1)


class ParamCARL(nn.Module):
    def __init__(self, n_aux=0, head_hidden=(128, 64), theta_hidden=32, logit_clip=20.0, **backbone_kw):
        super().__init__()
        self.backbone = ParticleTransformer(n_aux=n_aux, **backbone_kw)
        self.theta = MLP([4, theta_hidden, theta_hidden], last_act=True)
        self.film = nn.Linear(theta_hidden, 2 * self.backbone.d)
        self.head = MLP([self.backbone.d + theta_hidden, *head_hidden, 1])
        self.logit_clip = logit_clip

    def _h(self, z, alpha):
        t = self.theta(alpha_features(alpha))
        gamma, beta = self.film(t).chunk(2, -1)
        return self.head(torch.cat([z * (1 + gamma) + beta, t], -1))[:, 0]

    def embed(self, p4, types, mask, aux):
        return _both(self.backbone, p4, types, mask, aux)

    def logit_from_embedding(self, z, zp, alpha):
        """log r(x; alpha, SM) estimate; z, zp = backbone(x), backbone(Px). alpha: (B,)."""
        lg = 0.5 * (self._h(z, alpha) + self._h(zp, -alpha))
        return lg.clamp(-self.logit_clip, self.logit_clip)

    def forward(self, p4, types, mask, aux, alpha):
        z, zp = self.embed(p4, types, mask, aux)
        return self.logit_from_embedding(z, zp, alpha)


class JointLR(nn.Module):
    """backbone: "part" or "lgatr". sb_parity: "free" (S/B head not symmetrised) or "even" (S/B logits averaged over
    x and Px, an exactly P-even discriminant)."""

    def __init__(self, n_aux=0, n_bkg=1, head_hidden=(128, 64), backbone="part", lgatr=None, sb_parity="free",
                 **backbone_kw):
        super().__init__()
        if backbone == "lgatr":
            from .lgatr_backbone import LGATrBackbone
            self.backbone = LGATrBackbone(n_aux=n_aux, **(lgatr or {}))
        else:
            self.backbone = ParticleTransformer(n_aux=n_aux, **backbone_kw)
        if sb_parity not in ("free", "even"):
            raise ValueError(sb_parity)
        self.sb_parity = sb_parity
        self.sig_head = MLP([self.backbone.d, *head_hidden, 2])
        self.sb_head = MLP([self.backbone.d, *head_hidden, 1 + n_bkg])
        self.n_bkg = n_bkg
        self.register_buffer("log_c", torch.zeros(n_bkg))   # class-balance constants ln c_k (set before training)

    def forward(self, p4, types, mask, aux):
        """(f_E, g) of the signal head (as MorphingLR "fraction") and the (1 + K) S/B logits."""
        z, zp = _both(self.backbone, p4, types, mask, aux)
        h, hp = self.sig_head(z), self.sig_head(zp)
        even = 0.5 * (h[:, 0] + hp[:, 0])
        odd = 0.5 * (h[:, 1] - hp[:, 1])
        fE = torch.sigmoid(even)
        g = torch.tanh(odd) * torch.sqrt((fE * (1 - fE)).clamp(min=0.0))
        sb = self.sb_head(z)
        if self.sb_parity == "even":
            sb = 0.5 * (sb + self.sb_head(zp))
        return torch.stack([fE, g], 1), sb

    @torch.no_grad()
    def rho(self, p4, types, mask, aux):
        """(rho_I, rho_O, ln rho_B (N, K)) per event."""
        sig, logits = self.forward(p4, types, mask, aux)
        sig, logits = sig.double(), logits.double()
        fE = sig[:, 0].clamp(min=1e-12)
        rhoI, rhoO = 2 * sig[:, 1] / fE, (1 - sig[:, 0]) / fE
        lrB = logits[:, 1:] - logits[:, :1] + torch.log1p(rhoO)[:, None] - self.log_c.double()[None, :]
        return rhoI, rhoO, lrB


def build(kind, n_aux, cfg):
    bb = dict(d_model=cfg["d_model"], heads=cfg["heads"], n_blocks=cfg["n_blocks"], n_cls_blocks=cfg["n_cls_blocks"],
              pair_hidden=cfg["pair_hidden"], ffn_mult=cfg["ffn_mult"], dropout=cfg["dropout"])
    if kind == "morphing":
        return MorphingLR(n_aux=n_aux, target=cfg.get("target", "fraction"), head_hidden=tuple(cfg["head_hidden"]),
                          backbone=cfg.get("backbone", "part"), lgatr=cfg.get("lgatr"), beam_sym=cfg.get("beam_sym", False),
                          aux_odd=tuple(cfg.get("aux_odd", ())), aux_late=cfg.get("aux_late", False), **bb)
    if kind == "carl":
        return ParamCARL(n_aux=n_aux, head_hidden=tuple(cfg["head_hidden"]), **bb)
    if kind == "joint":
        return JointLR(n_aux=n_aux, n_bkg=int(cfg.get("n_bkg", 1)), head_hidden=tuple(cfg["head_hidden"]),
                       backbone=cfg.get("backbone", "part"), lgatr=cfg.get("lgatr"), sb_parity=cfg.get("sb_parity", "free"), **bb)
    raise ValueError(kind)
