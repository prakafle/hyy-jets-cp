#!/usr/bin/env python
"""Learned OOs (rho_I, rho_O of the morphing heads) of a trained ensemble for every event of its level.

Reads <run dir>/config_resolved.yaml and models/morphing_seed*/model_best.pt; writes preds/<tag>.npz with job_id,
event_index, the ensemble-mean and per-member rhoI, rhoO, and the split of each event.

    python3 ml/scripts/predict_learned_oo.py --run-dir <run dir> --test-only --tag part_reco
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "ml" / "src"))
from cplr import config as C  # noqa: E402
from cplr import pipeline as P  # noqa: E402

OUT = PROJECT / "validation" / "ml_multijet" / "preds"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="phase1_hs_full", help="run name under validation/ml_cplr")
    ap.add_argument("--run-dir", default=None, help="any run directory (overrides --run)")
    ap.add_argument("--tag", default=None, help="output name (default part_hs_<run>)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--test-only", action="store_true", help="predict only the test jobs (job_id %% 5 == 4)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rdir = PROJECT / args.run_dir if args.run_dir else PROJECT / "validation" / "ml_cplr" / args.run
    cfg = C.load(str(rdir / "config_resolved.yaml"))
    d = P.load_events(cfg)
    M = P.masks(cfg, d)
    mask = M["test"] if args.test_only else np.ones(len(d["w_E"]), bool)
    seeds = sorted(int(p.name.split("seed")[1]) for p in (rdir / "models").glob("morphing_seed*")
                   if (p / "model_best.pt").exists())
    print(f"{rdir.name}: {mask.sum()} events, members {seeds}", flush=True)
    ev = P.tensor_events(cfg, d, mask, args.device)
    rI, rO = [], []
    for s in seeds:
        a, b = P.predict_rho(P.load_member(cfg, "morphing", s, args.device), ev)
        rI.append(a)
        rO.append(b)
        print(f"  seed {s} done", flush=True)
    rI, rO = np.array(rI, np.float32), np.array(rO, np.float32)
    split = np.select([M["train"], M["val"], M["test"]], [0, 1, 2], -1)[mask].astype(np.int8)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{args.tag or 'part_hs_' + args.run}.npz"
    np.savez(f, job_id=d["job_id"][mask], event_index=d["event_index"][mask], rhoI=rI.mean(0), rhoO=rO.mean(0),
             rhoI_members=rI, rhoO_members=rO, seeds=np.array(seeds), split=split)
    print(f"wrote {f}")


if __name__ == "__main__":
    main()
