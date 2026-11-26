"""Cross-section normalisation of the basis weights.

Weights are in pb with event_norm = average: dsigma_i [fb] = BR x K x 1000 x w_i / N_LHE, where N_LHE counts the
generated LHE events of the jobs in the split. K cancels in every shape and likelihood ratio; a per-event factor
(CP-blind) cancels in rho_I, rho_O but not in sigma(theta). pdf weights sum to one per hypothesis; training weights are
rescaled to mean one.
"""
import json
import os

import numpy as np

from .morphing import sigma as morph_sigma
from .morphing import weight as morph_weight

PB_TO_FB = 1000.0


class CrossSectionNormalizer:
    """Basis weights (w_E, w_I, w_O) [pb] -> cross-sections, yields and pdf weights.

    n_lhe_by_job: {job_id: generated LHE events}; per_event_factor: optional CP-blind correction r(x), None = LO shapes.
    """

    def __init__(self, n_lhe_by_job, br, k_factor=1.0, per_event_factor=None, label=""):
        self.n_lhe_by_job = {int(k): int(v) for k, v in n_lhe_by_job.items()}
        self.br = float(br)
        self.k_factor = float(k_factor)
        self.per_event_factor = per_event_factor
        self.label = label

    @classmethod
    def from_slim(cls, slim_path, br, k_factor=1.0, **kw):
        """Read N_LHE per job from the slim's Metadata tree."""
        import uproot
        with uproot.open(slim_path) as f:
            m = f["Metadata"].arrays(["job_id", "n_lhe"], library="np")
        d = {}
        for j, n in zip(m["job_id"], m["n_lhe"]):
            d[int(j)] = d.get(int(j), 0) + int(n)
        return cls(d, br, k_factor, **kw)

    @staticmethod
    def k_from_nlo_map(path):
        """K from an NLO reweighting map (json with key "K")."""
        with open(path) as f:
            return float(json.load(f)["K"])

    def n_lhe(self, jobs=None):
        """Generated LHE events of a set of jobs (all jobs if None)."""
        if jobs is None:
            return sum(self.n_lhe_by_job.values())
        missing = [int(j) for j in np.unique(jobs) if int(j) not in self.n_lhe_by_job]
        if missing:
            raise KeyError(f"jobs without Metadata n_lhe: {missing[:10]}")
        return sum(self.n_lhe_by_job[int(j)] for j in np.unique(jobs))

    def jobs_fraction(self, jobs):
        """Fraction of the generated LHE events in a job subset."""
        return self.n_lhe(jobs) / self.n_lhe()

    def dsigma_fb(self, w, jobs, x=None, with_k=True):
        """Per-event cross-section [fb] of weights w [pb] from the job subset ``jobs`` (the jobs of the split)."""
        f = self.br * PB_TO_FB / self.n_lhe(jobs) * (self.k_factor if with_k else 1.0)
        out = np.asarray(w, dtype=float) * f
        if self.per_event_factor is not None:
            out = out * self.per_event_factor(x)
        return out

    def basis_sigma_fb(self, w_E, w_I, w_O, jobs, x=None, with_k=True):
        """(sigma_E, sigma_I, sigma_O) [fb] of a selection, using the N_LHE of the jobs ``jobs``."""
        return tuple(float(self.dsigma_fb(w, jobs, x, with_k).sum()) for w in (w_E, w_I, w_O))

    def sigma_fb(self, w_E, w_I, w_O, jobs, a, b, x=None, with_k=True):
        """sigma(a, b) [fb] of a selection."""
        return morph_sigma(*self.basis_sigma_fb(w_E, w_I, w_O, jobs, x, with_k), a, b)

    def expected_events(self, w_E, w_I, w_O, jobs, a, b, lumi_fb, x=None):
        """nu(a, b) = L x sigma(a, b) (with K): the Poisson mean of the extended likelihood."""
        return lumi_fb * self.sigma_fb(w_E, w_I, w_O, jobs, a, b, x)

    @staticmethod
    def pdf_weights(w_E, w_I, w_O, a, b):
        """p_i(a, b) = w_i(a, b) / sum_j w_j(a, b): a unit-normalised density sample at (a, b) (signs kept)."""
        w = morph_weight(w_E, w_I, w_O, a, b)
        return w / w.sum()

    @staticmethod
    def to_unit_mean(w):
        """Rescale weights to mean one."""
        w = np.asarray(w, dtype=float)
        return w / np.mean(w)

    def summary(self, w_E, w_I, w_O, jobs, x=None):
        """sigma_c with and without K, their ratios and N_LHE (for logs)."""
        sE, sI, sO = self.basis_sigma_fb(w_E, w_I, w_O, jobs, x, with_k=False)
        return {"label": self.label, "n_lhe": self.n_lhe(jobs), "n_events": int(len(w_E)), "br": self.br,
                "k_factor": self.k_factor, "sigma_E_LO_fb": sE, "sigma_I_LO_fb": sI, "sigma_O_LO_fb": sO,
                "sigma_E_fb": sE * self.k_factor, "sigma_I_fb": sI * self.k_factor, "sigma_O_fb": sO * self.k_factor,
                "sigma_O_over_E": sO / sE, "sigma_I_over_E": sI / sE}


def default_k_factor(root):
    """K of the LO signal sample from the NLO reweighting map, 4.1446 if missing."""
    p = os.path.join(root, "validation", "nlo_reweight_h0123j", "nlo_reweight_map.json")
    try:
        return CrossSectionNormalizer.k_from_nlo_map(p)
    except (OSError, KeyError, ValueError):
        return 4.1446
