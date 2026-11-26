"""Side-by-side comparison of finished strategy runs (A vs B, or any number)."""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ..config import load_resolved
from ..plotting import distributions as pdist
from ..plotting import importance as pimp
from ..plotting import performance as pperf
from ..plotting.style import process_label, save
from ..strategies.base import build_strategy
from .significance import LABELS, METRICS

log = logging.getLogger(__name__)

# sections that must be identical for a fair comparison
SHARED_SECTIONS = ["input", "selection", "features", "folds", "weights", "evaluation", "_samples"]


class StrategyComparison:
    def __init__(self, runs: Dict[str, Path]):
        self.runs = {}
        for label, d in runs.items():
            d = Path(d)
            cfg = load_resolved(d / "config.yaml")
            strategy = build_strategy(cfg)
            strategy.set_state(json.loads((d / "models" / "strategy.json").read_text()))
            with open(d / "scan.pkl", "rb") as fh:
                scan = pickle.load(fh)
            self.runs[label] = {
                "dir": d, "cfg": cfg, "strategy": strategy, "scan": scan,
                "metrics": json.loads((d / "metrics.json").read_text()),
                "scores": pd.read_pickle(d / "scores.pkl"),
            }

    def consistency_warnings(self) -> List[str]:
        warnings = []
        def digest(cfg, key):
            return hashlib.md5(json.dumps(cfg.get(key), sort_keys=True, default=str).encode()).hexdigest()
        labels = list(self.runs)
        ref = self.runs[labels[0]]["cfg"]
        for lab in labels[1:]:
            cfg = self.runs[lab]["cfg"]
            for key in SHARED_SECTIONS:
                if digest(ref, key) != digest(cfg, key):
                    warnings.append(f"`{key}` differs between '{labels[0]}' and '{lab}' - comparison may not be fair")
        return warnings

    def summary(self) -> pd.DataFrame:
        rows = []
        for label, r in self.runs.items():
            m = r["metrics"]
            metric = m["metric"]
            b = m["best"][metric]
            row = {"strategy": label, "optimised_metric": metric, f"Z ({metric})": b["z"][metric]}
            for mm in METRICS:
                if mm != metric:
                    row[f"{mm} @ this WP"] = b["z"][mm]
            spread = m.get("fold_spread", {})
            row["Z fold std"] = spread.get("std")
            row.update({"t1": b["t1"], "t2": b["t2"], "s": b["s"], "b": b["b"], "b stat unc": b["b_stat_unc"],
                        "S/B": b["s_over_b"], "signal eff": b["signal_eff"]})
            for p, v in b["b_by_process"].items():
                row[f"b[{p}]"] = v
            for p, v in b["bkg_eff_by_process"].items():
                row[f"eff[{p}]"] = v
            for smp, v in b["eff_by_sample"].items():
                if smp.startswith("ggh"):
                    row[f"eff[{smp}]"] = v
            for mm in METRICS:
                row[f"best {mm}"] = m["best"][mm]["z"][mm]
            rows.append(row)
        return pd.DataFrame(rows)

    def write(self, outdir: Path) -> Path:
        outdir = Path(outdir)
        plots = outdir / "plots"
        plots.mkdir(parents=True, exist_ok=True)
        labels = list(self.runs)
        metric = self.runs[labels[0]]["metrics"]["metric"]

        # frontiers
        for m in METRICS:
            curves = {lab: r["scan"].z_vs_signal_eff(m) for lab, r in self.runs.items()}
            save(pperf.plot_frontiers(curves, f"best {LABELS[m]} at efficiency $\\geq$ x",
                                      title="Significance vs signal efficiency"), plots / f"z_vs_signal_eff_{m}.png")
        bkgs = self.runs[labels[0]]["scan"].background_processes
        for p in bkgs + [None]:
            curves = {lab: r["scan"].bkg_eff_vs_signal_eff(p) for lab, r in self.runs.items()}
            name = process_label(p) if p else "all backgrounds"
            save(pperf.plot_frontiers(curves, f"{name} efficiency", title=f"Background rejection: {name}", logy=True),
                 plots / f"bkg_eff_vs_signal_eff_{p or 'all'}.png")

        # permutation importance side by side
        perms = {lab: {f: v["delta_z"] for f, v in r["metrics"]["importance_permutation"].items()}
                 for lab, r in self.runs.items() if "importance_permutation" in r["metrics"]}
        if perms:
            save(pimp.plot_importance(perms, f"drop in {metric} when permuted",
                                      title="Permutation importance at each strategy's best WP"),
                 plots / "importance_permutation.png")

        # mass and CP distributions after each strategy's best selection
        for k, (lab, r) in enumerate(self.runs.items()):
            res, strat = r["scores"], r["strategy"]
            wp = r["metrics"]["best"][metric]
            sel = strat.select(res, wp)
            ew = res["eval_weight"].to_numpy()
            by_proc = {p: (res.loc[(res["process"].astype(str) == p).to_numpy() & sel & (ew > 0), "h_m"].to_numpy(),
                           ew[(res["process"].astype(str) == p).to_numpy() & sel & (ew > 0)])
                       for p in res["process"].astype(str).unique()}
            win = r["cfg"]["evaluation"]["mass_window"]
            slug = f"strategy{k + 1}"
            save(pdist.plot_mass_stack(by_proc, win, title=f"{lab}: after selection"), plots / f"myy_{slug}.png")
            from ..pipeline import _cp_plots
            _cp_plots(res, sel, win, plots / slug, lab, strat.signal_class)

        summary = self.summary()
        summary.to_csv(outdir / "summary.csv", index=False)
        warnings = self.consistency_warnings()
        md = ["# Strategy comparison", ""]
        md += [f"- **{lab}**: `{r['dir']}`" for lab, r in self.runs.items()]
        if warnings:
            md += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]
        md += ["", f"## Best working point (optimised for `{metric}`, in the mass window)", "",
               _markdown_table(summary.set_index("strategy").T), "",
               "## Classifier AUCs (weighted, out-of-fold)", ""]
        for lab, r in self.runs.items():
            for view, aucs in r["metrics"]["auc"].items():
                md.append(f"- {lab} / {view}: " + ", ".join(f"{k} {v:.4f}" for k, v in aucs.items()))
        md += ["", "## Overtraining (KS p-value, in-fold vs out-of-fold)", ""]
        for lab, r in self.runs.items():
            for view, d in r["metrics"]["overtraining_ks"].items():
                md.append(f"- {lab} / {view}: " + ", ".join(f"{k} p={v['p_value']:.3g}" for k, v in d.items()))
        md += ["", "## Plots", ""] + [f"- `plots/{p.relative_to(plots)}`" for p in sorted(plots.rglob("*.png"))]
        (outdir / "summary.md").write_text("\n".join(md) + "\n")
        (outdir / "comparison.json").write_text(json.dumps({
            "runs": {lab: str(r["dir"]) for lab, r in self.runs.items()},
            "warnings": warnings, "summary": summary.to_dict(orient="records")}, indent=2, default=str))
        return outdir


def _markdown_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "-"
        if isinstance(v, (float, np.floating)):
            return f"{v:.4g}"
        return str(v)
    cols = [""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row.values]) + " |")
    return "\n".join(lines)
