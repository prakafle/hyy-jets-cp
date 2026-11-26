"""Working-point scans over (t1, t2) with the selection x >= t1, y >= t2.

The yields for the whole grid come from one 2D histogram over threshold indices and a reversed cumulative sum."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .significance import METRICS


def default_grid(n: int = 51) -> np.ndarray:
    """Linear on [0, 1] plus extra points close to 1, where purity cuts live."""
    lin = np.linspace(0.0, 1.0, n)
    tail = 1.0 - np.geomspace(1e-4, 5e-2, max(n // 3, 5))
    return np.unique(np.round(np.concatenate([lin, tail]), 6))


def _threshold_index(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Index of the largest threshold <= value; -1 if below all (NaN counts as below)."""
    v = np.where(np.isnan(values), -np.inf, values)
    return np.searchsorted(thresholds, v, side="right") - 1


def cumulative_yields_2d(x, y, w, t1, t2) -> np.ndarray:
    """Y[i, j] = sum of w over events with x >= t1[i] and y >= t2[j]."""
    i1 = _threshold_index(np.asarray(x, float), t1)
    i2 = _threshold_index(np.asarray(y, float), t2)
    keep = (i1 >= 0) & (i2 >= 0)
    hist = np.zeros((len(t1), len(t2)))
    np.add.at(hist, (i1[keep], i2[keep]), np.asarray(w, float)[keep])
    return hist[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]


@dataclass
class ScanResult:
    t1: np.ndarray
    t2: np.ndarray
    sample_process: Dict[str, str]
    signal_weights: Dict[str, float]          # sample -> factor in the signal yield
    background_processes: List[str]
    yields: Dict[str, np.ndarray]             # sample -> (n1, n2) weighted yield
    sumw2: Dict[str, np.ndarray]
    counts: Dict[str, np.ndarray]             # raw MC events
    totals: Dict[str, float]                  # sample -> yield in window, no BDT cut
    valid: np.ndarray                         # strategy-level validity of each WP
    min_bkg_mc_events: int = 0
    min_signal_mc_events: int = 0
    is_1d: bool = False
    meta: dict = field(default_factory=dict)

    # ---- aggregated quantities ------------------------------------------
    def s(self) -> np.ndarray:
        return sum(f * self.yields[n] for n, f in self.signal_weights.items())

    def s_total(self) -> float:
        return float(sum(f * self.totals[n] for n, f in self.signal_weights.items()))

    def b_process(self, process: str) -> np.ndarray:
        arrs = [self.yields[n] for n, p in self.sample_process.items() if p == process]
        return sum(arrs) if arrs else np.zeros_like(self.valid, dtype=float)

    def b(self) -> np.ndarray:
        return sum(self.b_process(p) for p in self.background_processes)

    def b_sumw2(self) -> np.ndarray:
        return sum(self.sumw2[n] for n, p in self.sample_process.items() if p in self.background_processes)

    def b_total(self, process: Optional[str] = None) -> float:
        procs = [process] if process else self.background_processes
        return float(sum(self.totals[n] for n, p in self.sample_process.items() if p in procs))

    def counts_of(self, processes: Sequence[str]) -> np.ndarray:
        return sum(self.counts[n] for n, p in self.sample_process.items() if p in processes)

    def usable(self) -> np.ndarray:
        sig_procs = {self.sample_process[n] for n in self.signal_weights}
        return (self.valid
                & (self.counts_of(self.background_processes) >= self.min_bkg_mc_events)
                & (self.counts_of(sorted(sig_procs)) >= self.min_signal_mc_events))

    def z(self, metric: str) -> np.ndarray:
        z = METRICS[metric](self.s(), self.b())
        return np.where(self.usable(), z, -np.inf)

    def best(self, metric: str) -> dict:
        z = self.z(metric)
        i, j = np.unravel_index(np.argmax(z), z.shape)
        return self.point(int(i), int(j), metric)

    def point(self, i: int, j: int, metric: Optional[str] = None) -> dict:
        s, b = float(self.s()[i, j]), float(self.b()[i, j])
        out = {
            "i": i, "j": j, "t1": float(self.t1[i]), "t2": None if self.is_1d else float(self.t2[j]),
            "s": s, "b": b,
            "b_stat_unc": float(np.sqrt(self.b_sumw2()[i, j])),
            "s_over_b": s / b if b > 0 else float("inf"),
            "signal_eff": s / self.s_total() if self.s_total() > 0 else 0.0,
            "b_by_process": {p: float(self.b_process(p)[i, j]) for p in self.background_processes},
            "bkg_eff_by_process": {p: (float(self.b_process(p)[i, j]) / self.b_total(p)) if self.b_total(p) > 0 else 0.0
                                   for p in self.background_processes},
            "yield_by_sample": {n: float(y[i, j]) for n, y in self.yields.items()},
            "eff_by_sample": {n: (float(y[i, j]) / self.totals[n]) if self.totals[n] > 0 else 0.0
                              for n, y in self.yields.items()},
            "mc_events_by_sample": {n: int(c[i, j]) for n, c in self.counts.items()},
            "z": {m: float(fn(s, b)) for m, fn in METRICS.items()},
        }
        if metric:
            out["optimised_for"] = metric
        return out

    # ---- frontiers ---------------------------------------------------------
    def z_vs_signal_eff(self, metric: str, n_bins: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """Best Z achievable with signal efficiency >= e (upper envelope)."""
        eff = self.s() / self.s_total() if self.s_total() > 0 else np.zeros_like(self.valid, float)
        z = self.z(metric)
        edges = np.linspace(0, 1, n_bins + 1)
        best = np.full(n_bins, -np.inf)
        idx = np.clip(np.digitize(eff, edges) - 1, 0, n_bins - 1)
        ok = np.isfinite(z)
        np.maximum.at(best, idx[ok], z[ok])
        best = np.maximum.accumulate(best[::-1])[::-1]  # "efficiency >= e"
        return edges[:-1], np.where(np.isfinite(best), best, np.nan)

    def bkg_eff_vs_signal_eff(self, process: Optional[str] = None, n_bins: int = 100):
        """Smallest background efficiency reachable at signal efficiency >= e (ROC of the full selection)."""
        eff_s = self.s() / self.s_total()
        b = self.b_process(process) if process else self.b()
        eff_b = b / (self.b_total(process) or 1.0)
        edges = np.linspace(0, 1, n_bins + 1)
        best = np.full(n_bins, np.inf)
        idx = np.clip(np.digitize(eff_s, edges) - 1, 0, n_bins - 1)
        ok = self.valid
        np.minimum.at(best, idx[ok], eff_b[ok])
        best = np.minimum.accumulate(best[::-1])[::-1]
        return edges[:-1], np.where(np.isfinite(best), best, np.nan)


def signal_weights_for(samples_cfg: dict, signal_process: str, signal_samples) -> Dict[str, float]:
    enabled = {n: s for n, s in samples_cfg["samples"].items() if s.get("enabled", True)}
    if signal_samples == "all":
        names = [n for n, s in enabled.items() if s["process"] == signal_process]
        return {n: 1.0 for n in names}
    return {n: 1.0 / len(signal_samples) for n in signal_samples}


def scan(x, y, df, eval_weight, t1, t2, *, signal_weights, background_processes, mass_window,
         valid=None, min_bkg_mc_events=0, min_signal_mc_events=0, meta=None) -> ScanResult:
    """df: DataFrame with `sample`, `process`, `h_m`; x/y: selection variables (y=None for 1D)."""
    is_1d = y is None
    if is_1d:
        y = np.zeros(len(df))
        t2 = np.array([-np.inf])
    lo, hi = mass_window
    h_m = df["h_m"].to_numpy()
    base = (h_m >= lo) & (h_m <= hi) & (eval_weight > 0)
    samples = df["sample"].astype(str).to_numpy()
    sample_process = df.groupby("sample", observed=True)["process"].first().astype(str).to_dict()
    yields, sumw2, counts, totals = {}, {}, {}, {}
    x, y = np.asarray(x, float), np.asarray(y, float)
    for name in sample_process:
        m = base & (samples == name)
        w = eval_weight[m]
        yields[name] = cumulative_yields_2d(x[m], y[m], w, t1, t2)
        sumw2[name] = cumulative_yields_2d(x[m], y[m], w ** 2, t1, t2)
        counts[name] = cumulative_yields_2d(x[m], y[m], np.ones(m.sum()), t1, t2)
        totals[name] = float(w.sum())
    if valid is None:
        valid = np.ones((len(t1), len(t2)), dtype=bool)
    return ScanResult(t1=np.asarray(t1), t2=np.asarray(t2), sample_process=sample_process,
                      signal_weights={n: f for n, f in signal_weights.items() if n in sample_process},
                      background_processes=list(background_processes), yields=yields, sumw2=sumw2,
                      counts=counts, totals=totals, valid=valid, min_bkg_mc_events=min_bkg_mc_events,
                      min_signal_mc_events=min_signal_mc_events, is_1d=is_1d, meta=meta or {})


def fold_spread(x, y, df, eval_weight, wp: dict, *, signal_weights, background_processes, mass_window,
                metric: str) -> dict:
    """Z at a fixed working point evaluated separately per fold (weights scaled by
    #folds), as a rough statistical spread of the result."""
    folds = df["fold"].to_numpy()
    fold_ids = [f for f in np.unique(folds) if eval_weight[folds == f].sum() > 0]
    if len(fold_ids) < 2:
        return {"per_fold": [], "mean": None, "std": None}
    t1 = np.array([wp["t1"]])
    t2 = None if wp.get("t2") is None else np.array([wp["t2"]])
    zs = []
    for f in fold_ids:
        m = (folds == f)
        res = scan(np.asarray(x)[m], None if y is None else np.asarray(y)[m], df.loc[m], eval_weight[m] * len(fold_ids),
                   t1, t2, signal_weights=signal_weights, background_processes=background_processes,
                   mass_window=mass_window)
        zs.append(float(METRICS[metric](res.s(), res.b())[0, 0]))
    return {"per_fold": zs, "mean": float(np.mean(zs)), "std": float(np.std(zs, ddof=1))}
