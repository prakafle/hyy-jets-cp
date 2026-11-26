"""Particle Transformer backbone (Qu, Li, Qian, arXiv:2202.03772).

Pre-LN encoder over a padded token set: token MLP + type embedding, pairwise features -> per-head attention bias,
n_blocks particle-attention blocks, then n_cls_blocks class-attention blocks; returns LayerNorm(CLS), (B, d_model).
No positional encoding, so the output is permutation invariant.
"""
import math

import torch
import torch.nn as nn

from ..data.tokens import N_TYPES
from .featurize import N_PAIR_FEAT, N_TOK_FEAT, FeatureScaler

NEG = -1e9


class MLP(nn.Sequential):
    def __init__(self, sizes, act=nn.GELU, dropout=0.0, last_act=False):
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2 or last_act:
                layers.append(act())
                if dropout:
                    layers.append(nn.Dropout(dropout))
        super().__init__(*layers)


class Attention(nn.Module):
    def __init__(self, d, heads, dropout=0.0):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, xq, xkv, key_mask, bias=None):
        B, Tq, D = xq.shape
        Tk = xkv.shape[1]
        q = self.q(xq).view(B, Tq, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(xkv).view(B, Tk, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        att = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if bias is not None:
            att = att + bias
        att = att.masked_fill(~key_mask[:, None, None, :], NEG)
        att = self.drop(torch.softmax(att, -1))
        out = (att @ v).transpose(1, 2).reshape(B, Tq, D)
        return self.o(out)


class Block(nn.Module):
    """Pre-LN attention block (particle attention with pair bias, or class attention)."""

    def __init__(self, d, heads, ffn_mult=4, dropout=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.att = Attention(d, heads, dropout)
        self.n2 = nn.LayerNorm(d)
        self.ffn = MLP([d, ffn_mult * d, d], dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_mask, bias=None, kv=None):
        h = self.n1(x)
        hk = h if kv is None else self.n1(kv)
        x = x + self.drop(self.att(h, hk, key_mask, bias))
        return x + self.drop(self.ffn(self.n2(x)))


class ParticleTransformer(nn.Module):
    def __init__(self, n_aux=0, d_model=128, heads=8, n_blocks=4, n_cls_blocks=2, pair_hidden=64, ffn_mult=4,
                 dropout=0.0, aux_odd=()):
        super().__init__()
        self.scaler = FeatureScaler(n_aux, aux_odd)
        self.d = d_model
        self.heads = heads
        self.tok = MLP([N_TOK_FEAT + n_aux, d_model, d_model])
        self.type_emb = nn.Embedding(N_TYPES, d_model)
        self.pair = MLP([N_PAIR_FEAT, pair_hidden, pair_hidden, heads])
        self.blocks = nn.ModuleList([Block(d_model, heads, ffn_mult, dropout) for _ in range(n_blocks)])
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.cls_blocks = nn.ModuleList([Block(d_model, heads, ffn_mult, dropout) for _ in range(n_cls_blocks)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, p4, types, mask, aux):
        tf, pf = self.scaler(p4, types, mask, aux)
        x = self.tok(tf) + self.type_emb(types)
        x = x * mask[..., None].float()
        bias = self.pair(pf).permute(0, 3, 1, 2)  # (B, heads, T, T)
        for b in self.blocks:
            x = b(x, mask, bias)
        c = self.cls.expand(x.shape[0], -1, -1)
        for b in self.cls_blocks:
            kv = torch.cat([c, x], 1)
            km = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
            c = b(c, km, kv=kv)
        return self.norm(c[:, 0])
