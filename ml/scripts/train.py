#!/usr/bin/env python3
"""Train one ensemble member.

    python3 ml/scripts/train.py --config ml/configs/<cfg>.yaml --kind morphing --seed 1 [key=value ...]

Writes <output.root>/<name>/models/<kind>_seed<seed>/{model_best.pt, history.jsonl, train_summary.json}.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from cplr import config as C  # noqa: E402
from cplr import pipeline as P  # noqa: E402
from cplr.train import fit, pick_device, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--kind", choices=("morphing", "carl", "joint"), default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = C.load(args.config, args.overrides)
    kind = args.kind or cfg["model"]["kind"]
    tcfg = dict(cfg["train"], seed=args.seed)
    torch.set_num_threads(int(tcfg["threads"]))
    set_seed(args.seed)
    device = pick_device(tcfg["device"])
    out = P.member_dir(cfg, kind, args.seed)
    os.makedirs(out, exist_ok=True)
    C.save(cfg, os.path.join(P.run_dir(cfg), "config_resolved.yaml"))
    log = open(os.path.join(out, "train.log"), "w")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    if kind == "joint":
        import numpy as np
        import torch as _t
        from cplr.data.dataset import class_balance
        cfg = P.apply_cross_fit(cfg, args.seed)
        say(f"splits: {cfg['data']['splits']}")
        d = P.load_reco_events(cfg, say)
        tr_mask, tr_dsig = P.joint_split(cfg, d, "train", seed=args.seed)
        va_mask, va_dsig = P.joint_split(cfg, d, "val", seed=0)
        log_c = class_balance(d["cls"][tr_mask], tr_dsig, len(cfg["data"]["classes"]))
        tr = P.joint_events(cfg, d, tr_mask, tr_dsig, log_c, device)
        va = P.joint_events(cfg, d, va_mask, va_dsig, log_c, device)
        say(f"joint seed {args.seed} on {device}: train {tr.n} ({len(tr.sig_idx)} signal), val {va.n} events; "
            f"ln c_k = {np.round(log_c, 3).tolist()}")
        model = P.make_joint_model(cfg).to(device)
        model.log_c.copy_(_t.as_tensor(log_c, dtype=_t.float32))
    else:
        d = P.load_events(cfg, say)
        M = P.masks(cfg, d)
        tr_mask = P.subsample(M["train"], cfg["data"]["max_train"], seed=args.seed)
        va_mask = P.subsample(M["val"], cfg["data"].get("max_val"), seed=0)
        say(f"{kind} seed {args.seed} on {device}: train {tr_mask.sum()}, val {va_mask.sum()} events")
        tr = P.tensor_events(cfg, d, tr_mask, device)
        va = P.tensor_events(cfg, d, va_mask, device)
        model = P.make_model(cfg, kind).to(device)
    n_fit = min(tr.n, 200000)
    fit_idx = torch.randperm(tr.n, generator=torch.Generator().manual_seed(0))[:n_fit]
    if getattr(model, "aux_late", False):     # late fusion: tokens without aux
        model.backbone.scaler.fit(tr.p4[fit_idx], tr.types[fit_idx], tr.mask[fit_idx], tr.aux[fit_idx][..., :0])
        model.fit_event_features(tr.aux[fit_idx])
    else:
        model.backbone.scaler.fit(tr.p4[fit_idx], tr.types[fit_idx], tr.mask[fit_idx], tr.aux[fit_idx])
    init = tcfg.get("init_from")
    if init:   # fine-tune a trained member (scaler included)
        init = C.repo_path(str(init).format(seed=args.seed))
        model.load_state_dict(torch.load(init, map_location=device))
        say(f"initialised from {init}")
    say(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    t0 = time.time()
    res = fit(model, kind, tr, va, tcfg, out, say)
    res.update(splits=cfg["data"]["splits"], kind=kind, seed=args.seed, n_train=int(tr.n), n_val=int(va.n), device=str(device),
               minutes=(time.time() - t0) / 60, n_params=sum(p.numel() for p in model.parameters()))
    P.write_json(res, os.path.join(out, "train_summary.json"))
    say(f"done: {res}")


if __name__ == "__main__":
    main()
