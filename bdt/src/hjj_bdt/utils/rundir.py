"""Run directories: runs/<timestamp>_<name>/ with a resolved config and git revision."""
from __future__ import annotations

import datetime as dt
import subprocess
from pathlib import Path
from typing import Optional


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def git_revision(cwd: Optional[Path] = None) -> str:
    cwd = cwd or repo_root()
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True).stdout.strip()
        return rev + (" (dirty)" if dirty else "")
    except Exception:
        return "unknown (no git commit)"


def make_rundir(cfg, name: Optional[str] = None) -> Path:
    base = Path(cfg.get_path("output.runs_dir", "runs"))
    if not base.is_absolute():
        base = repo_root() / base
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    d = base / f"{stamp}_{name or cfg.get('name', 'run')}"
    (d / "plots").mkdir(parents=True, exist_ok=False)
    (d / "config.yaml").write_text(cfg.to_yaml())
    (d / "git_rev.txt").write_text(git_revision() + "\n")
    return d


def resolve_run(spec: str, runs_dir: Path) -> Path:
    """'latest:<name>' -> newest runs/*_<name>; otherwise a path."""
    if spec.startswith("latest:"):
        name = spec.split(":", 1)[1]
        cands = sorted(p for p in runs_dir.glob(f"*_{name}") if (p / "metrics.json").exists())
        if not cands:
            raise FileNotFoundError(f"no finished run matching *_{name} in {runs_dir}")
        return cands[-1]
    p = Path(spec)
    return p if p.is_absolute() else repo_root() / p
