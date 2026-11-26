"""Sample definitions (samples.yaml / samples_v2.yaml) -> SampleSpec objects."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

# v2 weight specs: a branch name ("w_nominal") or {"morph": [at, bt]}
WeightSpec = Union[str, Dict[str, list]]


@dataclass
class SampleSpec:
    name: str
    process: str
    files: List[str]
    metadata: Dict[str, float] = field(default_factory=dict)
    scale: float = 1.0
    # v2 only
    weight: Optional[WeightSpec] = None   # per-event weight before normalisation
    br: float = 1.0                       # multiplies sigma (BR(H->yy) for Higgs samples: Pythia forces it to 1)
    train: bool = True                    # False: scored and evaluated, but not a training event
    # per-entry weight factors: [{npz: path, key: array}], each array has one value per slim Events entry (single-file
    # samples only), e.g. the NLO r of the ggF signal or the Sherpa r of the MG5 continuum (scripts/make_weight_factors.py)
    weight_factors: List[Dict[str, str]] = field(default_factory=list)
    fake: Optional[Dict[str, object]] = None          # {r: 0.9, eps: flat}: gamma-jet fake emulation (io/fakes.py)
    normalise_to: Optional[Dict[str, object]] = None  # {sample: aajj, fraction: f}: sum w = f x sum w(sample) / scales


def _expand_files(name: str, spec: dict, data_dir: Optional[str], base_dir: Optional[str]) -> List[str]:
    if "files" in spec:
        files = list(spec["files"])
    elif "pattern" in spec:
        lo, hi = spec["indices"]
        files = [spec["pattern"].format(i=i) for i in range(int(lo), int(hi) + 1)]
    else:
        raise ValueError(f"sample `{name}` needs `files` or `pattern` + `indices`")
    base = Path(spec.get("data_dir", data_dir or "."))
    if not base.is_absolute() and base_dir:   # relative data_dir: relative to the samples file
        base = Path(base_dir) / base
    return [str(f if Path(f).is_absolute() else base / f) for f in files]


def _resolve_factor(f: dict, base_dir: Optional[str]) -> Dict[str, str]:
    path = Path(f["npz"])
    if not path.is_absolute() and base_dir:
        path = Path(base_dir) / path
    return {"npz": str(path), "key": str(f["key"])}


def expand_samples(samples_cfg: dict, only: Optional[List[str]] = None, check_exists: bool = True) -> List[SampleSpec]:
    data_dir = samples_cfg.get("data_dir")
    base_dir = samples_cfg.get("_dir")
    out = []
    for name, spec in samples_cfg["samples"].items():
        if not spec.get("enabled", True):
            continue
        if only is not None and name not in only:
            continue
        files = _expand_files(name, spec, data_dir, base_dir)
        if check_exists:
            missing = [f for f in files if not Path(f).exists()]
            if missing:
                raise FileNotFoundError(
                    f"sample `{name}`: {len(missing)} missing file(s), e.g. {missing[0]} "
                    f"(not produced yet? disable it with --set samples.{name}.enabled=false)")
        out.append(SampleSpec(name=name, process=spec["process"], files=files,
                              metadata=dict(spec.get("metadata", {})), scale=float(spec.get("scale", 1.0)),
                              weight=spec.get("weight"), br=float(spec.get("br", 1.0)),
                              train=bool(spec.get("train", True)),
                              weight_factors=[_resolve_factor(f, base_dir) for f in spec.get("weight_factors", [])],
                              fake=spec.get("fake"), normalise_to=spec.get("normalise_to")))
        if out[-1].weight_factors and len(files) != 1:
            raise ValueError(f"sample `{name}`: weight_factors need exactly one file (per-entry arrays)")
    if not out:
        raise ValueError("no enabled samples")
    return out
