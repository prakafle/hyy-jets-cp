#!/usr/bin/env python
"""Score a sample set with the saved models of a finished run, without retraining (a derived run directory).

Folds are assigned with the same hash as in training, so events of the source run get identical out-of-fold scores
(checked against its scores.pkl) and new events were never trained on. Working points are not re-optimised: the
source metrics.json is copied. OO files of unchanged samples are linked; new samples need scripts/compute_oos.py.

    python scripts/score_run.py --run runs/<source run> --config configs/<config with more MC>.yaml --out runs/<new run>
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from hjj_bdt.config import load_config
from hjj_bdt.pipeline import build_result_frame, prepare_table
from hjj_bdt.strategies.base import build_strategy
from hjj_bdt.utils.logging import setup_logging
from hjj_bdt.utils.rundir import git_revision, repo_root


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="source run (models, metrics.json, scores.pkl)")
    ap.add_argument("--config", required=True, help="config with the extended sample set")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    src = Path(args.run) if Path(args.run).is_absolute() else repo_root() / args.run
    out = Path(args.out) if Path(args.out).is_absolute() else repo_root() / args.out
    (out / "plots").mkdir(parents=True, exist_ok=False)
    setup_logging(args.log_level, out / "score.log")
    cfg = load_config(args.config)
    (out / "config.yaml").write_text(cfg.to_yaml())
    (out / "git_rev.txt").write_text(git_revision() + "\n")
    shutil.copy(src / "metrics.json", out / "metrics.json")
    (out / "models").symlink_to(src / "models")
    (out / "source_run.txt").write_text(f"{src}\nscored with {args.config}; models and working points of the source run\n")

    table, cutflows = prepare_table(cfg)
    (out / "cutflow.json").write_text(json.dumps(cutflows, indent=2, default=str))
    strategy = build_strategy(cfg)
    strategy.load(src / "models")
    scores = strategy.score(table)
    infold = strategy.score(table, infold=True)
    result = build_result_frame(table, scores, infold)
    result.to_pickle(out / "scores.pkl")

    # the events of the source run must get the same scores (same folds, same models)
    old = pd.read_pickle(src / "scores.pkl")
    check = {}
    key = ["sample", "job_id", "event_index"]
    sc = [c for c in old if c.startswith("pB_")]
    for name in old["sample"].astype(str).unique():
        o = old[old["sample"].astype(str) == name]
        n = result[result["sample"].astype(str) == name]
        same_rows = len(o) == len(n) and np.array_equal(o["job_id"].to_numpy(), n["job_id"].to_numpy()) \
            and np.array_equal(o["event_index"].to_numpy(), n["event_index"].to_numpy())
        d = {"rows_identical": bool(same_rows), "n_old": int(len(o)), "n_new": int(len(n))}
        if same_rows:
            for c in sc:
                a, b = o[c].to_numpy(float), n[c].to_numpy(float)
                ok = np.isfinite(a) | np.isfinite(b)
                d[f"max_abs_diff_{c}"] = float(np.nanmax(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0
            d["weight_ratio_new_old"] = float(n["weight"].sum() / o["weight"].sum())
        check[name] = d
    for name in result["sample"].astype(str).unique():
        if name not in check:
            r = result[result["sample"].astype(str) == name]
            check[name] = {"new_sample": True, "n_new": int(len(r)), "sum_weight": float(r["weight"].sum())}
    (out / "score_check.json").write_text(json.dumps(check, indent=1))
    # OO files of the unchanged samples
    (out / "oos").mkdir(exist_ok=True)
    for f in ([] if cfg.get("jet_syst") else sorted((src / "oos").glob("*.npz"))):   # jet variation: every OO changes
        if check.get(f.stem, {}).get("rows_identical"):
            (out / "oos" / f.name).symlink_to(f)
    print(json.dumps(check, indent=1))
    print(out)


if __name__ == "__main__":
    main()
