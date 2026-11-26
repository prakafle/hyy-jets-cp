"""End-to-end orchestration: load -> folds -> train strategy -> score -> evaluate."""
from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .dataset import EventTable
from .evaluation import importance as imp
from .evaluation import metrics as met
from .evaluation.optimize import fold_spread, scan, signal_weights_for
from .evaluation.significance import METRICS
from .io.loader import load_all
from .plotting import distributions as pdist
from .plotting import importance as pimp
from .plotting import performance as pperf
from .plotting.style import save
from .strategies.base import Strategy, build_strategy
from .utils.rundir import make_rundir

log = logging.getLogger(__name__)

META_KEEP = ["sample", "process", "file_idx", "eventNumber", "job_id", "event_index", "entry", "train_ok", "fold", "weight",
             "weight_raw", "eval_weight", "at", "bt"]


def prepare_table(cfg) -> tuple:
    table, cutflows = load_all(cfg)
    f = cfg["folds"]
    table.assign_folds(f.get("mode", "kfold"), int(f.get("k", 5)), float(f.get("test_fraction", 0.25)),
                       int(cfg.get("seed", 42)), key=f.get("key", "auto"))
    return table, cutflows


def build_result_frame(table: EventTable, scores: pd.DataFrame, infold: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in META_KEEP if c in table.df] + list(dict.fromkeys(["h_m"] + table.spectators))
    out = table.df[cols].copy()
    for c in scores:
        out[c] = scores[c].to_numpy()
    for c in infold:
        out[f"infold_{c}"] = infold[c].to_numpy()
    return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def train(cfg, rundir: Optional[Path] = None) -> Path:
    t0 = time.time()
    rundir = rundir or make_rundir(cfg)
    log.info("run directory: %s", rundir)
    table, cutflows = prepare_table(cfg)
    log.info("event table: %d events, %d training features", len(table), len(table.train_features))
    (rundir / "cutflow.json").write_text(json.dumps(cutflows, indent=2, default=_json_default))

    strategy = build_strategy(cfg)
    strategy.fit(table)
    strategy.save(rundir / "models")

    scores = strategy.score(table)
    infold = strategy.score(table, infold=True)
    result = build_result_frame(table, scores, infold)
    result.to_pickle(rundir / "scores.pkl")

    evaluate(cfg, strategy, result, rundir, table=table)
    log.info("finished in %.1f min: %s", (time.time() - t0) / 60, rundir)
    return rundir


def _scan_for(cfg, strategy: Strategy, result: pd.DataFrame):
    ev = cfg["evaluation"]
    x, y = strategy.selection_variables(result)
    t1, t2 = strategy.grid()
    valid = strategy.valid_grid(t1, t2 if t2 is not None else np.array([-np.inf]))
    sw = signal_weights_for(cfg.samples, strategy.signal_class, ev.get("signal_samples", "all"))
    kw = dict(signal_weights=sw, background_processes=strategy.background_processes, mass_window=ev["mass_window"])
    res = scan(x, y, result, result["eval_weight"].to_numpy(), t1, t2, valid=valid,
               min_bkg_mc_events=int(ev.get("min_bkg_mc_events", 0)),
               min_signal_mc_events=int(ev.get("min_signal_mc_events", 0)), **kw)
    return res, x, y, kw


def evaluate(cfg, strategy: Strategy, result: pd.DataFrame, rundir: Path, table: Optional[EventTable] = None) -> dict:
    ev = cfg["evaluation"]
    metric = ev["metric"]
    plots = rundir / "plots"
    res, x, y, kw = _scan_for(cfg, strategy, result)
    with open(rundir / "scan.pkl", "wb") as fh:
        pickle.dump(res, fh)

    best = {m: res.best(m) for m in METRICS}
    primary = best[metric]
    spread = fold_spread(x, y, result, result["eval_weight"].to_numpy(), primary, metric=metric, **kw)
    log.info("best WP (%s): t1=%s t2=%s  Z=%.4f  s=%.4g  b=%.4g  (fold spread %s)", metric, primary["t1"],
             primary["t2"], primary["z"][metric], primary["s"], primary["b"], spread.get("std"))

    views = strategy.model_views()
    oof = result
    # same frame with the in-fold (trained-on) scores in place of the OOF ones
    infold = result.copy()
    for c in [c[len("infold_"):] for c in result if c.startswith("infold_")]:
        infold[c] = result[f"infold_{c}"]
    infold["eval_weight"] = infold["weight"]  # in holdout mode training events have eval_weight 0

    metrics = {
        "strategy": strategy.type, "name": cfg.get("name"), "metric": metric,
        "strategy_state": strategy.state(),
        "best": best, "fold_spread": spread,
        "auc": met.auc_table(result, oof, views),
        "overtraining_ks": met.overtraining_ks(result, oof, infold, views),
        "fold_info": {n: tr.fold_info for n, tr in strategy.trainers().items()},
        "n_events": int(len(result)),
        "n_events_by_sample": result["sample"].astype(str).value_counts().to_dict(),
    }

    # ---- plots: classifier level ----------------------------------------------
    for v in views:
        slug = v.name.split(":")[0].strip().lower() + "_" + v.score_column
        rocs = {"all": met.roc_for_view(result, oof, v)}
        for b in v.background_processes:
            rocs[b] = met.roc_for_view(result, oof, v, b)
        save(pperf.plot_roc(rocs, title=v.name), plots / f"roc_{slug}.png")

        def dists(frame, col):
            out = {}
            for lab, procs in (("signal", v.signal_processes), ("background", v.background_processes)):
                m = frame["process"].astype(str).isin(procs).to_numpy() & np.isfinite(frame[col].to_numpy())
                if v.mask_column:
                    m &= frame[v.mask_column].to_numpy().astype(bool)
                out[lab] = (frame.loc[m, col].to_numpy(), frame.loc[m, "weight"].to_numpy())
            return out
        save(pdist.plot_train_test_scores(dists(infold, v.score_column),
                                          dists(oof.loc[oof["eval_weight"] > 0], v.score_column), title=v.name),
             plots / f"scores_train_vs_test_{slug}.png")

    if strategy.type == "multiclass":
        probs = result[[f"pA_{c}" for c in strategy.classes]].to_numpy()
        ok = np.isfinite(probs).all(axis=1) & (result["eval_weight"].to_numpy() > 0)
        cm = met.weighted_confusion(result["process"].astype(str).map(strategy.class_map).fillna(-1).astype(int)
                                    .to_numpy()[ok], probs[ok].argmax(axis=1), result["eval_weight"].to_numpy()[ok],
                                    len(strategy.classes))
        metrics["confusion_argmax"] = {"classes": strategy.classes, "matrix": cm.tolist()}

    # ---- plots: selection level ------------------------------------------------
    xl, yl = ("p(ggH)", "p(ggH) / (p(ggH) + p(VBF))") if strategy.type == "multiclass" else ("stage-1 score s1", "stage-2 score s2")
    for m in METRICS:
        save(pperf.plot_scan_heatmap(res, m, best[m], xl, yl, title=f"{cfg.get('name')}: {m}"), plots / f"scan_{m}.png")
    save(pperf.plot_z_slices(res, metric, primary, xl, title=cfg.get("name")), plots / f"scan_slices_{metric}.png")

    selected = strategy.select(result, primary)
    sel_tab = met.selection_table(result, selected, ev["mass_window"])
    sel_tab.to_csv(rundir / "selection_table.csv", index=False)
    metrics["selection_table"] = sel_tab.to_dict(orient="records")

    ew = result["eval_weight"].to_numpy()
    by_proc = {}
    for p in result["process"].astype(str).unique():
        mk = (result["process"].astype(str) == p).to_numpy() & selected & (ew > 0)
        by_proc[p] = (result.loc[mk, "h_m"].to_numpy(), ew[mk])
    save(pdist.plot_mass_stack(by_proc, ev["mass_window"], title=f"{cfg.get('name')}: after selection"),
         plots / "myy_after_selection.png")
    _cp_plots(result, selected, ev["mass_window"], plots, cfg.get("name"), strategy.signal_class)

    # ---- importance -----------------------------------------------------------
    icfg = ev.get("importance", {})
    if icfg.get("gain", True):
        gains = imp.gain_importance(strategy)
        metrics["importance_gain"] = gains
        for name, g in gains.items():
            save(pimp.plot_importance({name: {f: v["mean"] for f, v in g.items()}}, "gain (fold mean, normalised)",
                                      title=f"{cfg.get('name')}: {name}",
                                      errors={name: {f: v["std"] for f, v in g.items()}}),
                 plots / f"importance_gain_{name}.png")
    if table is not None and icfg.get("permutation", True):
        perm = imp.permutation_importance(strategy, table, primary, metric=metric,
                                          max_events=int(icfg.get("permutation_max_events", 400000)),
                                          seed=int(cfg.get("seed", 42)), **kw)
        metrics["importance_permutation"] = perm
        save(pimp.plot_importance({cfg.get("name"): {f: v["delta_z"] for f, v in perm.items()}},
                                  f"drop in {metric} when permuted", title="Permutation importance (at best WP)"),
             plots / "importance_permutation.png")
    if table is not None and icfg.get("shap", False):
        metrics["importance_shap"] = imp.shap_importance(strategy, table, int(icfg.get("shap_max_events", 20000)))

    (rundir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_default))
    return metrics


def _cp_plots(result, selected, window, plots, name, signal_class):
    if not {"at", "bt"} <= set(result.columns):
        return
    lo, hi = window
    ew = result["eval_weight"].to_numpy()
    base = (result["process"].astype(str) == signal_class).to_numpy() & result["h_m"].between(lo, hi).to_numpy() & (ew > 0)
    for col, label in (("dphi_jj_signed_eta", r"$\Delta\phi_{jj}$ (reco, signed, $\eta$-ordered)"),
                       ("hs_dphi_jj_signed_eta", r"$\Delta\phi_{jj}$ (hard-scatter partons, signed)"),
                       ("dphi_jj_signed", r"$\Delta\phi_{jj}$ (reco, signed, leading jets $y$-ordered)"),
                       ("ptcl_dphi_jj", r"$\Delta\phi_{jj}$ (particle level, signed)"),
                       ("hs_dphi_jj_signed", r"$\Delta\phi_{jj}$ (hard-scatter partons, signed, $y$-ordered)")):
        if col not in result:
            continue
        before, after = {}, {}
        for (at, bt), g in result.loc[base].groupby(["at", "bt"]):
            m = base & (result["at"] == at).to_numpy() & (result["bt"] == bt).to_numpy()
            before[(int(at), int(bt))] = (result.loc[m, col].to_numpy(), ew[m])
            ma = m & selected
            after[(int(at), int(bt))] = (result.loc[ma, col].to_numpy(), ew[ma])
        save(pdist.plot_cp_dphi(before, after, label, title=f"{name}: ggH CP points (mass window)"),
             plots / f"cp_{col}.png")


def evaluate_run(rundir, reload_data: bool = False) -> dict:
    """Re-run the evaluation of a finished run from its saved models and scores."""
    from .config import load_resolved

    rundir = Path(rundir)
    cfg = load_resolved(rundir / "config.yaml")
    strategy = build_strategy(cfg)
    strategy.load(rundir / "models")
    result = pd.read_pickle(rundir / "scores.pkl")
    table = None
    if reload_data:
        table, _ = prepare_table(cfg)
    return evaluate(cfg, strategy, result, rundir, table=table)
