"""Parity mirror P: (px, py, pz) -> (px, -py, pz), i.e. phi -> -phi.

P is space parity times a rotation by pi about y (which swaps the beams), so w_E and w_O are P-even and w_I is P-odd.
Heads are made exactly odd/even with f_odd = [f(x) - f(Px)]/2, f_even = [f(x) + f(Px)]/2. Do not use P as a
label-preserving augmentation.
"""
import numpy as np


def mirror(p):
    """py -> -py on (..., 4) arrays or tensors of (px, py, pz, E)."""
    if isinstance(p, np.ndarray):
        q = p.copy()
        q[..., 1] = -q[..., 1]
        return q
    q = p.clone()
    q[..., 1] = -q[..., 1]
    return q
