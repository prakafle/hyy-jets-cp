#!/usr/bin/env python
"""Train and evaluate one strategy.

    python scripts/train.py --config configs/strategy_b_chained.yaml
    python scripts/train.py --config configs/strategy_b_chained.yaml --set folds.k=3
"""
import argparse

from hjj_bdt.config import load_config
from hjj_bdt.pipeline import train
from hjj_bdt.utils.logging import setup_logging
from hjj_bdt.utils.rundir import make_rundir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override (repeatable)")
    ap.add_argument("--name", help="run name suffix (default: config name)")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    rundir = make_rundir(cfg, args.name)
    setup_logging(args.log_level, rundir / "train.log")
    train(cfg, rundir)
    print(rundir)


if __name__ == "__main__":
    main()
