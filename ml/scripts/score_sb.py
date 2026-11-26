#!/usr/bin/env python
"""Out-of-fold scores of the S/B and joint transformers.

With cross-fitting, member k never saw job fold k-1, so every event is scored by the member whose test fold contains
it. Writes preds/<run>.npz: rhoI, rhoO (CP head), lnrB = ln dsigma_B,k / dsigma_E, lnrBref = ln dsigma_B,k / dsigma_ref
and D = dsigma_ref / (dsigma_ref + sum_k dsigma_B,k), dsigma_ref = dsigma_E + dsigma_O; plus parity checks per member.
--psym writes <run>_psym.npz with the P-even D_sym = [D(x) + D(Px)] / 2.

    python3 ml/scripts/score_sb.py --device cuda [--runs ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "ml" / "src"))
from cplr import config as C  # noqa: E402
from cplr import pipeline as P  # noqa: E402
from cplr.physics.parity import mirror  # noqa: E402

RUNS = PROJECT / "validation" / "ml_multijet" / "sbcmp" / "runs"
OUT = PROJECT / "validation" / "ml_multijet" / "sbcmp" / "preds"


@torch.no_grad()
def score(model, d, idx, device, bs=8192, flip=False):
    rI, rO, lB = [], [], []
    for s in range(0, len(idx), bs):
        i = idx[s:s + bs]
        x = torch.as_tensor(d["p4"][i], dtype=torch.float32, device=device)
        if flip:
            x = mirror(x)
        t = torch.as_tensor(d["types"][i].astype(np.int64), device=device)
        a = torch.as_tensor(d["aux"][i], dtype=torch.float32, device=device)
        m = t > 0
        x = x * m[..., None]
        out = model.rho(x, t, m, a)
        rI.append(out[0].cpu().numpy())
        rO.append(out[1].cpu().numpy())
        lB.append(out[2].cpu().numpy())
    return np.concatenate(rI), np.concatenate(rO), np.concatenate(lB)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--psym", action="store_true", help="also write <run>_psym.npz with the P-symmetrised D (see docstring)")
    ap.add_argument("--variant", default=None,
                    help="score data/ml/sbcmp/table_<variant>.npz (e.g. JES/JER) -> <run>[_psym]_<variant>.npz")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "txt").mkdir(exist_ok=True)
    runs = args.runs or sorted(p.name for p in RUNS.iterdir() if (p / "config_resolved.yaml").exists())
    tables = {}
    for run in runs:
        t0 = time.time()
        cfg = C.load(str(RUNS / run / "config_resolved.yaml"))
        if args.variant:
            cfg["data"]["table"] = f"data/ml/sbcmp/table_{args.variant}.npz"
        sfx = f"_{args.variant}" if args.variant else ""
        key = bool(cfg["data"].get("myy_blind"))
        if key not in tables:
            tables[key] = P.load_reco_events(cfg)
        d = tables[key]
        nf = cfg["data"].get("n_folds", 5)
        fold = (d["job_id"] % nf).astype(np.int8)
        N = len(fold)
        rI, rO, lB = np.full(N, np.nan), np.full(N, np.nan), np.full((N, 2), np.nan)
        rOf, lBf = np.full(N, np.nan), np.full((N, 2), np.nan)     # mirrored events (--psym)
        par = {}
        for k in range(1, nf + 1):
            mdir = RUNS / run / "models" / f"joint_seed{k}" / "model_best.pt"
            if not mdir.exists():
                print(f"{run}: member {k} missing", flush=True)
                continue
            f, _ = P.cross_fit_fold(cfg, k)
            model = P.load_member(cfg, "joint", k, args.device)
            model.eval()
            idx = np.flatnonzero(fold == f)
            a, b, c = score(model, d, idx, args.device)
            rI[idx], rO[idx], lB[idx] = a, b, c
            if args.psym:
                _, rOf[idx], lBf[idx] = score(model, d, idx, args.device, flip=True)
            sub = idx[np.random.default_rng(k).choice(len(idx), min(20000, len(idx)), replace=False)]
            a0, b0, c0 = score(model, d, sub, args.device)
            a1, b1, c1 = score(model, d, sub, args.device, flip=True)
            sc = lambda u: float(np.mean(np.abs(u))) + 1e-30  # noqa: E731
            par[k] = {"max_rel_rhoI_odd": float(np.max(np.abs(a0 + a1)) / sc(a0)),
                      "max_rel_rhoO_even": float(np.max(np.abs(b0 - b1)) / sc(b0)),
                      "max_abs_lnrB_change_under_P": float(np.max(np.abs(c0 - c1))),
                      "mean_abs_lnrB_change_under_P": float(np.mean(np.abs(c0 - c1))),
                      "sb_parity": cfg["model"].get("sb_parity", "free")}
        # D from the S/B logits alone (lnrB - ln(1 + rho_O)), so it is also defined for S/B-only runs
        lBref = lB - np.log1p(rO)[:, None]
        D = 1.0 / (1.0 + np.exp(lBref).sum(1))
        if args.psym:
            Df = 1.0 / (1.0 + np.exp(lBf - np.log1p(rOf)[:, None]).sum(1))
            np.savez(OUT / f"{run}_psym{sfx}.npz", job_id=d["job_id"], event_index=d["event_index"], sample_id=d["sample_id"],
                     cls=d["cls"], fold=fold, rhoI=rI.astype(np.float32), rhoO=rO.astype(np.float32),
                     D=(0.5 * (D + Df)).astype(np.float32), D_nominal=D.astype(np.float32), D_mirror=Df.astype(np.float32),
                     sample_names=d["sample_names"])
            print(f"{run}_psym: mean |D(x) - D(Px)| {np.nanmean(np.abs(D - Df)):.4g}", flush=True)
        if not args.psym:   # --psym leaves the existing <run>.npz untouched
            np.savez(OUT / f"{run}{sfx}.npz", job_id=d["job_id"], event_index=d["event_index"], sample_id=d["sample_id"],
                     cls=d["cls"], fold=fold, rhoI=rI.astype(np.float32), rhoO=rO.astype(np.float32),
                     lnrB=lB.astype(np.float32), lnrBref=lBref.astype(np.float32), D=D.astype(np.float32),
                     sample_names=d["sample_names"])
        (OUT / "txt" / f"parity_{run}{'_psym' if args.psym else ''}{sfx}.json").write_text(json.dumps(par, indent=1))
        print(f"{run}: {N} events, scored {np.isfinite(D).sum()}, {time.time() - t0:.0f} s; parity {par}", flush=True)


if __name__ == "__main__":
    main()
