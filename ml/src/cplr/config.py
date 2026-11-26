"""Config: defaults, YAML files (with ``base:`` chains) and dotted command-line overrides.

    cfg = load("configs/phase1_hs.yaml", ["model.d_model=64", "train.epochs=2"])
"""
import copy
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(os.path.dirname(HERE))           # ml
REPO_ROOT = os.path.dirname(PKG_ROOT)

DEFAULTS = {
    "name": "phase1_hs",
    "data": {
        "level": "hard",
        "sample": "signal_h0123j",
        "h5": "data/ml/signal_h0123j_hard.h5",
        "slim": "data/slim/signal_h0123j_v2_merged.root",
        "cache": "data/ml/cplr_cache/signal_h0123j_hard_sel.npz",
        "max_events": None,
        "selection": {"min_partons": 2, "parton_pt_min": 30.0, "parton_absy_max": 4.4},
        "n_folds": 5,
        "splits": {"train": [0, 1, 2], "val": [3], "test": [4]},
        "max_train": None,           # subsample the training split (smoke runs)
        "tokens": [{"name": "hard_scatter", "aux": []}],
    },
    "physics": {
        "br": 2.27e-3,
        "k_factor": "auto",         # "auto": read from the NLO reweighting map
        "lumis_fb": [300.0, 3000.0],
    },
    "model": {
        "kind": "morphing",          # morphing | carl
        "target": "fraction",        # morphing only: fraction | ratio
        "d_model": 128, "heads": 8, "n_blocks": 4, "n_cls_blocks": 2, "pair_hidden": 64, "ffn_mult": 4,
        "dropout": 0.0, "head_hidden": [128, 64],
    },
    "train": {
        "epochs": 30, "batch_size": 1024, "lr": 1e-3, "weight_decay": 1e-5, "warmup_frac": 0.03,
        "patience": 6, "seed": 1, "threads": 8, "device": "auto", "comp_weights": [1.0, 4.0],
        "rotation_augment": True,    # random global phi rotation (exact symmetry; a no-op after canonicalisation)
        "carl_prior": "uniform", "carl_width": 1.5707963,
        "val_every": 1, "max_steps_per_epoch": None, "grad_clip": 1.0,
    },
    "ensemble": {"seeds": [1, 2, 3, 4, 5]},
    "output": {"root": "validation/ml_cplr"},
}


def deep_update(base, upd):
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _parse(v):
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def _layers(path):
    """The YAML of ``path`` preceded by its chain of ``base:`` files."""
    with open(path) as f:
        y = yaml.safe_load(f) or {}
    base = y.pop("base", None)
    return (_layers(os.path.join(os.path.dirname(os.path.abspath(path)), base)) if base else []) + [y]


def load(path=None, overrides=()):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        for layer in _layers(path):
            deep_update(cfg, layer)
    for o in overrides:
        key, val = o.split("=", 1)
        d = cfg
        ks = key.split(".")
        for k in ks[:-1]:
            d = d.setdefault(k, {})
        d[ks[-1]] = _parse(val)
    return cfg


def repo_path(p):
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def save(cfg, path):
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
