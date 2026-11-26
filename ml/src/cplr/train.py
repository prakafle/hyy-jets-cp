"""Training loop: MorphingLR / JointLR (weighted MSE + CE) and ParamCARL (weighted BCE over sampled mixing angles).

AdamW, linear warm-up + cosine decay, gradient clipping, early stopping on the validation loss; one JSON line per
epoch in history.jsonl. The CARL validation loss uses a fixed set of angles.
"""
import json
import math
import os
import time

import numpy as np
import torch

from . import losses
from .physics.kinematics import t_rotate_phi


def pick_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def carl_class_weights(ev, idx, alpha):
    """c1 = w(alpha)/sigma(alpha), c0 = w_E/sigma_E with sigma from the split's mean basis weights (pdf weights)."""
    c, s = torch.cos(alpha), torch.sin(alpha)
    wa = c * c * ev.wE[idx] + c * s * ev.wI[idx] + s * s * ev.wO[idx]
    S = ev.basis_means
    sig_a = c * c * S[0] + c * s * S[1] + s * s * S[2]
    return wa / sig_a, ev.wE[idx] / S[0]


def sample_alpha_t(n, gen, prior, width, device):
    u = torch.rand(n, generator=gen).to(device)
    if prior == "uniform":
        return (2 * u - 1) * width
    if prior == "atan":
        return torch.atan((2 * u - 1) * math.tan(width))
    raise ValueError(prior)


def batch_loss(model, kind, ev, idx, tcfg, gen, alpha=None, augment=False, training=False):
    p4, types, mask, aux = ev.inputs(idx)
    if augment:
        ang = (torch.rand(p4.shape[0], generator=gen) * 2 * math.pi).to(p4.device)
        p4 = t_rotate_phi(p4, ang) * mask[..., None]
    if kind == "joint":
        sig, logits = model(p4, types, mask, aux)
        cls = ev.cls[idx]
        ws = ev.w_sig[idx]
        wce = ev.w_ce[idx]
        if training:  # stratified batch: undo the per-class sampling rates
            wce = wce * torch.where(cls == 0, ev.strat[0], ev.strat[1])
        lam_sig = float(tcfg.get("sig_weight", 1.0))      # 0: S/B classifier only
        l_sig = losses.weighted_mse(sig, ev.y[idx], ws, tcfg["comp_weights"]) if lam_sig and bool((ws != 0).any()) else 0.0
        return lam_sig * l_sig + float(tcfg.get("sb_weight", 1.0)) * losses.weighted_ce(logits, cls, wce)
    if kind == "morphing":
        pred = model(p4, types, mask, aux)
        return losses.weighted_mse(pred, ev.y[idx], ev.w[idx], tcfg["comp_weights"])
    if alpha is None:
        alpha = sample_alpha_t(len(idx), gen, tcfg["carl_prior"], tcfg["carl_width"], p4.device)
    c1, c0 = carl_class_weights(ev, idx, alpha)
    logit = model(p4, types, mask, aux, alpha)
    return losses.carl_bce(logit, c1, c0)


@torch.no_grad()
def evaluate_loss(model, kind, ev, tcfg, batch_size=8192):
    model.eval()
    gen = torch.Generator().manual_seed(12345)
    tot, n = 0.0, 0
    T = ev.p4.shape[1]
    if T > 12:     # pair tensors grow as T^2
        batch_size = max(128, int(batch_size * (12 / T) ** 2))
    for idx in ev.batches(batch_size, shuffle=False):
        alpha = None
        if kind == "carl":
            alpha = sample_alpha_t(len(idx), gen, tcfg["carl_prior"], tcfg["carl_width"], ev.p4.device)
        tot += float(batch_loss(model, kind, ev, idx, tcfg, gen, alpha)) * len(idx)
        n += len(idx)
    return tot / n


def fit(model, kind, train_ev, val_ev, tcfg, outdir, log=print):
    os.makedirs(outdir, exist_ok=True)
    device = train_ev.p4.device
    model.to(device)
    for ev in (train_ev, val_ev) if kind != "joint" else ():
        ev.basis_means = torch.stack([ev.wE.mean(), ev.wI.mean(), ev.wO.mean()]).to(device)
    gen = torch.Generator().manual_seed(int(tcfg["seed"]))
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    steps_per_epoch = math.ceil(train_ev.n / tcfg["batch_size"])
    if kind == "joint":   # one epoch = one pass over the background events
        nb = tcfg["batch_size"] - max(1, int(round(train_ev.signal_fraction * tcfg["batch_size"])))
        steps_per_epoch = len(train_ev.bkg_idx) // nb
    if tcfg.get("max_steps_per_epoch"):
        steps_per_epoch = min(steps_per_epoch, int(tcfg["max_steps_per_epoch"]))
    total = steps_per_epoch * tcfg["epochs"]
    warm = max(1, int(tcfg["warmup_frac"] * total))

    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best, best_state, bad, step = float("inf"), None, 0, 0
    hist_path = os.path.join(outdir, "history.jsonl")
    open(hist_path, "w").close()
    v0 = evaluate_loss(model, kind, val_ev, tcfg)
    log(f"  epoch 0: val {v0:.6g}")
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        t0, run, nb = time.time(), 0.0, 0
        for k, idx in enumerate(train_ev.batches(tcfg["batch_size"], generator=gen, drop_last=True)):
            if k >= steps_per_epoch:
                break
            loss = batch_loss(model, kind, train_ev, idx, tcfg, gen, augment=tcfg["rotation_augment"], training=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            run += float(loss)
            nb += 1
        tr = run / max(1, nb)
        va = evaluate_loss(model, kind, val_ev, tcfg)
        rec = {"epoch": epoch, "train_loss": tr, "val_loss": va, "val_loss_epoch0": v0, "lr": sched.get_last_lr()[0],
               "seconds": time.time() - t0, "steps": step}
        with open(hist_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"  epoch {epoch}: train {tr:.6g} val {va:.6g} ({rec['seconds']:.0f} s)")
        if not math.isfinite(best) or va < best - 1e-7 * abs(best):
            best, bad = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(outdir, "model_best.pt"))
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                log(f"  early stop at epoch {epoch} (best val {best:.6g})")
                break
    model.load_state_dict(best_state)
    return {"best_val": best, "epochs_run": epoch}
