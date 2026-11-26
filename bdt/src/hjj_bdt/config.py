"""YAML configuration: loading, `defaults:` inheritance, CLI overrides, validation."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

TOP_LEVEL_KEYS = {
    "name", "seed", "defaults", "samples_file", "input", "selection", "features",
    "folds", "weights", "evaluation", "output", "model", "strategy", "runs",
    "_config_dir", "_samples",
    "jet_syst",            # io/jet_syst.py: JES/JER variations of the reco jets
}


class ConfigError(ValueError):
    pass


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base` (lists are replaced)."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _load_with_defaults(path: Path, _chain: Optional[frozenset] = None) -> dict:
    """`_chain`: the files above this one in the inheritance chain. A file may be inherited
    through two parents (e.g. strategy_*_v2.yaml -> strategy_*.yaml and base_v2.yaml, both on base.yaml);
    only a file that inherits from itself is an error."""
    path = path.resolve()
    _chain = frozenset() if _chain is None else _chain
    if path in _chain:
        raise ConfigError(f"circular `defaults` involving {path}")
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    merged: dict = {}
    for parent in raw.pop("defaults", []) or []:
        merged = deep_merge(merged, _load_with_defaults(path.parent / parent, _chain | {path}))
    return deep_merge(merged, raw)


def parse_override(expr: str) -> tuple:
    """'a.b.c=value' -> (['a','b','c'], parsed_value). Values are parsed as YAML."""
    if "=" not in expr:
        raise ConfigError(f"override must look like key.path=value, got {expr!r}")
    key, val = expr.split("=", 1)
    return key.strip().split("."), yaml.safe_load(val)


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for expr in overrides or []:
        keys, val = parse_override(expr)
        node = cfg
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = val
    return cfg


class Config(dict):
    """A plain dict with a few helpers. Nested access: cfg.get_path('a.b', default)."""

    @property
    def config_dir(self) -> Path:
        return Path(self["_config_dir"])

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for k in dotted.split("."):
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    @property
    def samples(self) -> dict:
        return self["_samples"]

    def to_yaml(self) -> str:
        clean = {k: v for k, v in self.items() if not k.startswith("_")}
        clean["samples"] = self.get("_samples")
        return yaml.safe_dump(clean, sort_keys=False)


def load_config(path, overrides: Optional[List[str]] = None, validate: bool = True) -> Config:
    path = Path(path)
    raw = _load_with_defaults(path)
    raw = apply_overrides(raw, overrides or [])
    raw["_config_dir"] = str(path.resolve().parent)
    if "samples_file" in raw:
        samples_path = path.resolve().parent / raw["samples_file"]
        with open(samples_path) as fh:
            samples = yaml.safe_load(fh) or {}
        # overrides: --set samples.<name>.<key>=...  and  --set samples.data_dir=...
        over = dict(raw.pop("samples", {}) or {})
        if "data_dir" in over:
            samples["data_dir"] = over.pop("data_dir")
        samples["samples"] = deep_merge(samples.get("samples", {}), over)
        samples["_dir"] = str(samples_path.parent)   # relative data_dir resolves against this
        raw["_samples"] = samples
    cfg = Config(raw)
    if validate:
        validate_config(cfg)
    return cfg


def load_resolved(path) -> Config:
    """Load the fully resolved config saved in a run directory."""
    path = Path(path)
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    raw["_samples"] = raw.pop("samples", None) or {}
    raw["_config_dir"] = str(path.resolve().parent)
    return Config(raw)


def validate_config(cfg: Config) -> None:
    unknown = set(cfg) - TOP_LEVEL_KEYS
    if unknown:
        raise ConfigError(f"unknown top-level config keys: {sorted(unknown)}")
    if "runs" in cfg:  # comparison config: nothing else required
        return

    for key in ("input", "selection", "features", "folds", "weights", "evaluation"):
        if key not in cfg:
            raise ConfigError(f"missing config section `{key}`")

    # features must exist in the registry and training features must be reco-level
    from .features import registry  # local import: avoids a cycle at package import

    train = cfg["features"].get("train", [])
    if not train:
        raise ConfigError("features.train is empty")
    for name in train + cfg["features"].get("spectators", []):
        if name not in registry.FEATURES:
            raise ConfigError(f"unknown feature `{name}`; known: {sorted(registry.FEATURES)}")
    truth_in_train = [n for n in train if registry.FEATURES[n].truth]
    if truth_in_train:
        raise ConfigError(f"truth-level features cannot be used for training: {truth_in_train}")
    fmt = cfg["input"].get("format", "legacy")
    if fmt not in ("legacy", "v2"):
        raise ConfigError(f"input.format must be legacy|v2, got {fmt}")
    wrong_fmt = [n for n in train + cfg["features"].get("spectators", []) if fmt not in registry.FEATURES[n].formats]
    if wrong_fmt:
        raise ConfigError(f"features not available with input.format={fmt}: {wrong_fmt}")

    mode = cfg["folds"].get("mode", "kfold")
    if mode not in ("kfold", "holdout"):
        raise ConfigError(f"folds.mode must be kfold|holdout, got {mode}")
    if mode == "kfold" and int(cfg["folds"].get("k", 0)) < 2:
        raise ConfigError("folds.k must be >= 2")

    norm = cfg["weights"].get("normalisation", "per_file")
    if fmt == "legacy" and norm not in ("none", "per_file"):
        raise ConfigError("weights.normalisation must be none|per_file for legacy input")
    if fmt == "v2" and norm != "n_lhe":
        raise ConfigError("weights.normalisation must be n_lhe for v2 input (br * w / sum Metadata.n_lhe)")
    if fmt == "v2" and mode == "holdout":
        # a random row split would put CP-hypothesis copies of one event on both sides
        raise ConfigError("folds.mode holdout is not supported with v2 input; use kfold")
    if cfg["weights"].get("training", "balance_classes") not in ("balance_classes", "raw"):
        raise ConfigError("weights.training must be balance_classes|raw")
    if cfg["weights"].get("negative", "keep") not in ("keep", "abs", "zero"):
        raise ConfigError("weights.negative must be keep|abs|zero")

    from .evaluation.significance import METRICS

    metric = cfg["evaluation"].get("metric")
    if metric not in METRICS:
        raise ConfigError(f"evaluation.metric must be one of {sorted(METRICS)}")

    samples = cfg.get("_samples", {}).get("samples", {})
    if not samples:
        raise ConfigError("no samples defined")
    if fmt == "v2":
        from .io.v2 import weight_branches

        seen = {}
        for name, s in samples.items():
            if not s.get("enabled", True):
                continue
            try:
                weight_branches(s.get("weight"))
            except ValueError as err:
                raise ConfigError(f"sample `{name}`: {err}") from None
            if not s.get("train", True):
                continue
            key = tuple(s.get("files") or [s.get("pattern"), tuple(s.get("indices", []))])
            if key in seen:
                raise ConfigError(f"samples `{seen[key]}` and `{name}` read the same events and are both training "
                                  "samples; set `train: false` on all but one (the others are still evaluated)")
            seen[key] = name

    sig = cfg["evaluation"].get("signal_samples", "all")
    if sig != "all":
        missing = [s for s in sig if s not in samples]
        if missing:
            raise ConfigError(f"evaluation.signal_samples not in samples.yaml: {missing}")

    strat = cfg.get("strategy")
    if strat is not None:
        if strat.get("type") not in ("multiclass", "chained"):
            raise ConfigError("strategy.type must be multiclass|chained")
        processes = {s.get("process") for s in samples.values() if s.get("enabled", True)}
        needed = set(strat.get("classes", [])) | {strat.get("signal_class")}
        needed |= set(strat.get("stage1", {}).get("background", []))
        needed |= set(strat.get("stage2", {}).get("background", []))
        needed.discard(None)
        missing = needed - processes
        if missing:
            raise ConfigError(f"strategy refers to processes without enabled samples: {sorted(missing)}")
