"""Training losses.

weighted_mse: regression on the joint ratio; with weights W and targets u/W the minimiser is E[u|x]/E[W|x], the
marginal ratio, also at detector level. Signed weights are fine as long as E[W|x] > 0.
carl_bce: weighted CARL cross-entropy, logit(s*) = log p(x|theta)/p(x|SM).
"""
import torch
import torch.nn.functional as F


def weighted_mse(pred, target, w, comp_weights=(1.0, 4.0)):
    """sum_c lambda_c sum_i w_i (pred_ic - target_ic)^2 / sum_i w_i. The default (1, 4) puts g in [-1/2, 1/2] on the
    scale of f_E in [0, 1]; the minimiser does not depend on lambda."""
    lam = torch.as_tensor(comp_weights, dtype=pred.dtype, device=pred.device)
    se = ((pred - target) ** 2 * lam).sum(1)
    return (w * se).sum() / w.sum()


def carl_bce(logit, c1, c0):
    """Weighted CARL cross-entropy: -[c1 log s + c0 log(1-s)], s = sigmoid(logit). Normalised by sum(c0 + c1)."""
    return (c1 * F.softplus(-logit) + c0 * F.softplus(logit)).sum() / (c1 + c0).sum()


def weighted_ce(logits, label, w):
    """Weighted multi-class cross-entropy; minimiser softmax_k = c_k dsigma_k / sum_j c_j dsigma_j."""
    nll = F.cross_entropy(logits, label.long(), reduction="none")
    return (w * nll).sum() / w.sum()
