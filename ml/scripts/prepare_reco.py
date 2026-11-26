#!/usr/bin/env python3
"""Build the reco-level token caches, one .npz per sample, in data.cache_dir.

    python3 ml/scripts/prepare_reco.py --config ml/configs/<cfg>.yaml [--only aajj fakes] [--jobs 6]

Samples and weights come from data.samples_yaml (the BDT samples file); normalise_to is applied when combining.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from cplr import config as C  # noqa: E402
from cplr.data import reco as R  # noqa: E402


def one(args):
    cfg_path, overrides, name, kind, max_events = args
    cfg = C.load(cfg_path, overrides)
    dc = cfg["data"]
    spec = R.sample_specs(C.repo_path(dc["samples_yaml"]), [name])[0]
    out = os.path.join(C.repo_path(dc["cache_dir"]), f"{name}.npz")
    R.prepare_sample(spec, out, kind, max_events=max_events, jet_syst=dc.get("jet_syst"))
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-events", type=int, default=None, help="entries read per sample (smoke tests)")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = C.load(a.config, a.overrides)
    dc = cfg["data"]
    todo = [(dc["signal"], "signal")] + [(s, "background") for c in dc["classes"] for s in c["samples"]]
    if a.only:
        todo = [t for t in todo if t[0] in a.only]
    if a.max_events is None and dc.get("max_entries_per_sample"):
        a.max_events = int(dc["max_entries_per_sample"])
    jobs = [(a.config, a.overrides, n, k, a.max_events) for n, k in todo]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for name in ex.map(one, jobs):
            print(f"done {name}", flush=True)


if __name__ == "__main__":
    main()
