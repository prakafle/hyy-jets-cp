"""Reading FilterH_v2 slims (slimming/FilterH_v2.C).

Tree `Events`: one row per Delphes event, selections as flags (pass_reco = HGam-like reco
selection: 2 photons |eta| < 2.37 without crack, 105 < m_yy < 160, pT/m_yy > 0.35/0.25,
>= 2 jets pT > 30, |y| < 4.4, dR(j, y) > 0.4). Tree `Metadata`: one row per input file with n_lhe.

Weights (pb per event, LHE event_norm = average, sign kept):
  sigma-weight = br * w / sum_files(Metadata.n_lhe)
  signal: w(at, bt) = at^2 w_even + bt^2 w_odd + at bt w_int   (w_even = w(1,0), w_odd = w(0,1),
          w_int = w(1,1) - w(1,0) - w(0,1)); backgrounds: w_nominal.
The branching ratio comes from the sample config (`br`): Metadata.br_yy is a constant 2.27e-3 for every sample."""
from __future__ import annotations

import logging
from typing import Dict, Iterator, List, Optional

import awkward as ak
import numpy as np
import uproot

log = logging.getLogger(__name__)

TREE = "Events"
META_TREE = "Metadata"

JET_FIELDS = ("pt", "eta", "y", "phi", "m", "ncharged", "nneutral", "ptd", "girth", "cef", "btag", "flavor",
              "fracpt0", "fracpt1", "fracpt2", "fracpt3", "fracpt4")
HL_FIELDS = ("m_yy", "pt_yy", "y_yy", "ptt_yy", "costs_yy", "dy_yy", "x1", "x2", "nj25", "nj30", "m_jj", "dy_jj",
             "deta_jj", "dphi_jj", "dphi_yy_jj", "pt_yyjj", "m_yyjj", "zepp", "j3_pt", "j3_zepp", "min_dr_yj", "ht30")
# always read (every FilterH_v2 file has them)
CORE_BRANCHES = (["job_id", "event_index", "pass_reco", "reco_stage"]
                 + [f"reco_ph_{f}" for f in ("pt", "eta", "phi", "e")]
                 + [f"reco_jet_{f}" for f in JET_FIELDS]
                 + [f"reco_{f}" for f in HL_FIELDS])
# read when present (truth: spectators only; oo*_rwgt exist only in reweighted signal files)
OPTIONAL_BRANCHES = ("lhe_npartons", "ptcl_stage", "pass_fid", "ptcl_dphi_jj", "ptcl_m_yy",
                     # grouped dphi_jj; computed from the jets for older slims
                     "reco_dphi_jj_grp", "reco_dphi_jj_grpfb", "reco_nj_fwd", "reco_nj_bwd",
                     "oo1_rwgt", "oo2_rwgt", "hs_pid", "hs_status", "hs_px", "hs_py", "hs_pz", "hs_e")


def weight_branches(spec) -> List[str]:
    if spec is None:
        raise ValueError("v2 samples need a `weight`: a branch name (e.g. w_nominal) or {morph: [at, bt]}")
    if isinstance(spec, str):
        return [spec]
    if isinstance(spec, dict) and ("morph" in spec or "morph_mix" in spec):
        if "morph_mix" in spec and spec.get("norm") not in (None, "xsec") and "coeffs" not in spec:
            raise ValueError(f"bad weight spec {spec!r}: morph_mix norm must be `xsec` or absent")
        if spec.get("cap") is not None:      # capped morphing basis (rwgt_weights.cap_basis) from the raw rwgt slots
            return ["w_at1bt0", "w_at0bt1", "w_at1bt1"]
        return ["w_even", "w_odd", "w_int"]
    raise ValueError(f"bad weight spec {spec!r}: use a branch name, {{morph: [at, bt]}} or "
                     "{morph_mix: [[at, bt], ...], norm: xsec}")


def _mix(spec):
    """(at, bt, coefficient) terms of a weight spec: one term for `morph`; for `morph_mix` the listed points with the
    coefficients `coeffs` (set by resolve_weight_spec for norm: xsec, else 1)."""
    if "morph" in spec:
        at, bt = (float(x) for x in spec["morph"])
        return [(at, bt, 1.0)]
    pts = [(float(a), float(b)) for a, b in spec["morph_mix"]]
    coeffs = spec.get("coeffs") or [1.0] * len(pts)
    return [(a, b, float(c)) for (a, b), c in zip(pts, coeffs)]


def resolve_weight_spec(spec, metas: List[Dict[str, np.ndarray]]):
    """morph_mix with norm: xsec -> coefficients sigma_1 / sigma_k from the Metadata sums of all files (all events,
    before cuts), so that every CP point of the mixture has the same total rate (for (1,0) + (0,1): the interference
    cancels and the CP-even and CP-odd parts are equally weighted). Other specs are returned unchanged."""
    if not (isinstance(spec, dict) and "morph_mix" in spec and spec.get("norm") == "xsec" and "coeffs" not in spec):
        return spec
    sig = []
    for a, b in spec["morph_mix"]:
        s = [metadata_sigma(m, {"morph": [a, b]}) for m in metas]
        if any(x is None for x in s):
            raise ValueError("morph_mix norm: xsec needs the Metadata sums sumw_at1bt0/at0bt1/at1bt1")
        sig.append(sum(s))
    return {**spec, "coeffs": [sig[0] / x for x in sig]}


def event_weight(arrays, spec) -> np.ndarray:
    """Per-event weight (pb, before normalisation) from a weight spec."""
    if isinstance(spec, str):
        return ak.to_numpy(arrays[spec]).astype(np.float64)
    if spec.get("cap") is not None:
        w10, w01, w11 = (ak.to_numpy(arrays[b]).astype(np.float64) for b in ("w_at1bt0", "w_at0bt1", "w_at1bt1"))
        we, wo, wi, _ = cap_basis(w10, w01, w11, rmax=float(spec["cap"]))
    else:
        we, wo, wi = (ak.to_numpy(arrays[b]).astype(np.float64) for b in ("w_even", "w_odd", "w_int"))
    return sum(c * (at * at * we + bt * bt * wo + at * bt * wi) for at, bt, c in _mix(spec))


def cap_basis(w10, w01, w11, rmax=50.0):
    """= cphjj_paper analysis/rwgt_weights.cap_basis (copied so that the package has no path dependency; a test checks
    that the two agree): events with max(|w10|, |w01|) > rmax |w11| get w10, w01 scaled down to rmax |w11| (sign kept).
    Returns (w10, w01, w_int = w11 - w10 - w01, capped mask)."""
    w10, w01, w11 = (np.asarray(x, dtype=float) for x in (w10, w01, w11))
    lim = rmax * np.abs(w11)
    capped = np.maximum(np.abs(w10), np.abs(w01)) > lim
    c10 = np.where(np.abs(w10) > lim, np.sign(w10) * lim, w10)
    c01 = np.where(np.abs(w01) > lim, np.sign(w01) * lim, w01)
    return c10, c01, w11 - c10 - c01, capped


def metadata_sigma(meta: Dict[str, np.ndarray], spec) -> Optional[float]:
    """sum_w over ALL events (before any cut) from the Metadata sums, if available (sanity check)."""
    if isinstance(spec, str):
        key = "sumw_nominal" if spec == "w_nominal" else "sum" + spec
        return float(meta[key].sum()) if key in meta else None
    need = ("sumw_at1bt0", "sumw_at0bt1", "sumw_at1bt1")
    if not all(k in meta for k in need):
        return None
    s10, s01, s11 = (float(meta[k].sum()) for k in need)
    return sum(c * (at * at * s10 + bt * bt * s01 + at * bt * (s11 - s10 - s01)) for at, bt, c in _mix(spec))


def read_metadata(path: str) -> Dict[str, np.ndarray]:
    with uproot.open(path) as fh:
        if META_TREE not in fh:
            raise KeyError(f"{path}: no `{META_TREE}` tree; is this a FilterH_v2 slim?")
        t = fh[META_TREE]
        names = [b for b in t.keys() if not b.startswith(("sample", "input_file", "code_version", "rwgt_names"))]
        return t.arrays(names, library="np")


def branches_to_read(path: str, spec) -> List[str]:
    with uproot.open(path) as fh:
        have = set(fh[TREE].keys())
    need = list(CORE_BRANCHES) + weight_branches(spec)
    missing = [b for b in need if b not in have]
    if missing:
        raise KeyError(f"{path}: missing branches {missing} (FilterH_v2 slim with this weight spec?)")
    return list(dict.fromkeys(need + [b for b in OPTIONAL_BRANCHES if b in have]))


def iter_chunks(path: str, branches: List[str], step_size: int) -> Iterator[Dict[str, ak.Array]]:
    with uproot.open(path) as fh:
        for arrays in fh[TREE].iterate(branches, step_size=step_size, library="ak"):
            yield {b: arrays[b] for b in arrays.fields}
