"""Four-vector helpers on (..., 4) arrays of (px, py, pz, E): numpy, and t_* versions for torch tensors."""
import numpy as np

EPS = 1e-8


def pt(p):
    return np.hypot(p[..., 0], p[..., 1])


def phi(p):
    return np.arctan2(p[..., 1], p[..., 0])


def rapidity(p, clip=10.0):
    e, pz = p[..., 3], p[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 0.5 * np.log(np.maximum(e + pz, EPS) / np.maximum(e - pz, EPS))
    return np.clip(np.nan_to_num(y), -clip, clip)


def pseudorapidity(p, clip=10.0):
    pp = np.linalg.norm(p[..., :3], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = 0.5 * np.log(np.maximum(pp + p[..., 2], EPS) / np.maximum(pp - p[..., 2], EPS))
    return np.clip(np.nan_to_num(eta), -clip, clip)


def mass(p):
    m2 = p[..., 3] ** 2 - (p[..., :3] ** 2).sum(-1)
    return np.sqrt(np.maximum(m2, 0.0))


def wrap(dphi):
    """Wrap to (-pi, pi]."""
    out = np.mod(dphi + np.pi, 2 * np.pi) - np.pi
    return np.where(out <= -np.pi, out + 2 * np.pi, out)


def signed_dphi_jj(j1, j2):
    """Signed Delta phi_jj: jets ordered in rapidity, phi(forward) - phi(backward) in (-pi, pi]. j1, j2: (N, 4)."""
    y1, y2 = rapidity(j1), rapidity(j2)
    f = np.where((y1 >= y2)[:, None], j1, j2)
    b = np.where((y1 >= y2)[:, None], j2, j1)
    return wrap(phi(f) - phi(b))


# torch versions
def t_pt(p):
    import torch
    return torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + EPS)


def t_rapidity(p, clip=10.0):
    import torch
    e, pz = p[..., 3], p[..., 2]
    y = 0.5 * torch.log((e + pz).clamp(min=EPS) / (e - pz).clamp(min=EPS))
    return y.clamp(-clip, clip)


def t_mass2(p):
    return p[..., 3] ** 2 - (p[..., :3] ** 2).sum(-1)


def t_rotate_phi(p, angle):
    """Rotate 4-vectors about the beam axis by ``angle`` (broadcast over the token axis). p: (B, T, 4); angle: (B,)."""
    import torch
    c, s = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
    px = c * p[..., 0] - s * p[..., 1]
    py = s * p[..., 0] + c * p[..., 1]
    return torch.stack([px, py, p[..., 2], p[..., 3]], -1)
