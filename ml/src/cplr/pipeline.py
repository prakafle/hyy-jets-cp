"""Glue between config, data, normaliser, models and run directories.

Run layout: <output.root>/<name>/{config_resolved.yaml, models/<kind>_seed<k>/model_best.pt, cache/}
"""
import json
import os

import numpy as np
import torch

from . import config as C
from .data import hard_scatter as HS
from .data import levels as LV
from .data.dataset import TensorEvents, split_mask
from .data.tokens import TokenSpec, aux_width
from .models.heads import build
from .physics.normalization import CrossSectionNormalizer, default_k_factor


def run_dir(cfg):
    return C.repo_path(os.path.join(cfg["output"]["root"], cfg["name"]))


def member_dir(cfg, kind, seed):
    return os.path.join(run_dir(cfg), "models", f"{kind}_seed{seed}")


def _load_one(dc, h5, cache, log):
    cache = C.repo_path(cache)
    if not os.path.exists(cache):
        log(f"preparing {h5} -> {cache}")
        if dc.get("level") == "particle_const":           # particle tokens + visible stable particles
            LV.prepare_constituents(C.repo_path(dc["base_cache"]), C.repo_path(dc["const_dir"]), cache)
        elif dc.get("level", "hard") in LV.STAGE:          # signal-only particle / reco tokens
            LV.prepare(C.repo_path(h5), cache, dc["level"], max_events=dc.get("max_events"),
                       tok_pt_min=float(dc.get("token_jet_pt_min", LV.JET_PT_MIN)))
        else:
            HS.prepare(C.repo_path(h5), cache, HS.HardScatterSelection(**dc["selection"]),
                       max_events=dc.get("max_events"))
    if dc.get("level", "hard") in LV.STAGE or dc.get("level") == "particle_const":   # check the cache token threshold
        want = float(dc.get("token_jet_pt_min", LV.JET_PT_MIN))
        with np.load(cache) as z:
            have = float(z["tok_pt_min"]) if "tok_pt_min" in z.files else LV.JET_PT_MIN
        if abs(have - want) > 1e-6:
            raise ValueError(f"cache {cache} has token jet pT > {have} GeV, config wants {want}: set data.cache")
    return HS.load_cache(cache)


def attach_event_features(cfg, d, log=print):
    """data.event_features = {tag, set: oo4|grp}: adds d["aux_evt"] (N, F); events without features are dropped."""
    ef = cfg["data"].get("event_features")
    if not ef:
        return d
    from .data import oo_features as OF
    F, found = OF.load(C.repo_path(os.path.join("data/jetoo", ef["tag"])), d["job_id"], d["event_index"], ef.get("set", "oo4"))
    want = tuple(cfg["model"].get("aux_odd", ()))
    assert want == OF.ODD[ef.get("set", "oo4")], f"model.aux_odd {want} must equal {OF.ODD[ef.get('set', 'oo4')]}"
    log(f"event features {ef}: {found.sum()} / {len(found)} events have them ({(~found).sum()} dropped)")
    n = len(found)
    out = {k: (v[found] if np.ndim(v) and len(v) == n else v) for k, v in d.items()}
    out["aux_evt"] = F[found]
    return out


def load_events(cfg, log=print):
    d = _load_events(cfg, log)
    return attach_event_features(cfg, d, log)


def _load_events(cfg, log=print):
    """Events of data.h5: one file, or a list (with data.cache a list of the same length). With several files each
    file's w_* are scaled by N_LHE,i / sum N_LHE before concatenation."""
    dc = cfg["data"]
    h5s, caches = dc["h5"], dc["cache"]
    if isinstance(h5s, str):
        return _load_one(dc, h5s, caches, log)
    import h5py
    assert len(h5s) == len(caches), "data.h5 and data.cache must have the same length"
    n_lhe = []
    for h in h5s:
        with h5py.File(C.repo_path(h), "r") as f:
            n_lhe.append(float(f.attrs["n_lhe"]))
    parts = [_load_one(dc, h, c, log) for h, c in zip(h5s, caches)]
    tot = sum(n_lhe)
    out = {}
    for k in parts[0]:
        if np.ndim(parts[0][k]) == 0:
            out[k] = parts[0][k]
            continue
        arrs = []
        for p, n in zip(parts, n_lhe):
            a = p[k]
            if k.startswith("w_"):
                a = a * (n / tot)
            arrs.append(a)
        out[k] = np.concatenate(arrs)
    ids = [set(np.unique(p["job_id"]).tolist()) for p in parts]
    if not dc.get("allow_shared_jobs"):   # re-showers of the same LHE share job ids
        assert not set.intersection(*ids), "job ids of the files overlap"
    log(f"combined {len(h5s)} files: " + ", ".join(f"{len(p['job_id'])} events (N_LHE {n:.0f})" for p, n in zip(parts, n_lhe)))
    return out


def normalizer(cfg):
    pc, dc = cfg["physics"], cfg["data"]
    k = default_k_factor(C.REPO_ROOT) if pc["k_factor"] == "auto" else float(pc["k_factor"])
    return CrossSectionNormalizer.from_slim(C.repo_path(dc["slim"]), pc["br"], k, label=dc["sample"])


def masks(cfg, d):
    dc = cfg["data"]
    return {s: split_mask(d["job_id"], s, dc["n_folds"], dc["splits"]) for s in ("train", "val", "test")}


def n_aux(cfg):
    ef = cfg["data"].get("event_features")
    extra = 0
    if ef:
        from .data import oo_features as OF
        extra = OF.NCOL[ef.get("set", "oo4")]
        assert aux_width([TokenSpec(**t) for t in cfg["data"]["tokens"]])[0] == 0, "event features with token aux: not implemented"
    return aux_width([TokenSpec(**t) for t in cfg["data"]["tokens"]])[0] + extra


def subsample(mask, n, seed=0):
    if n is None or mask.sum() <= n:
        return mask
    idx = np.flatnonzero(mask)
    keep = np.random.default_rng(seed).choice(idx, n, replace=False)
    out = np.zeros_like(mask)
    out[keep] = True
    return out


def make_model(cfg, kind=None):
    mc = dict(cfg["model"])
    return build(kind or mc["kind"], n_aux(cfg), mc)


def load_member(cfg, kind, seed, device="cpu"):
    m = make_joint_model(cfg) if kind == "joint" else make_model(cfg, kind)
    m.load_state_dict(torch.load(os.path.join(member_dir(cfg, kind, seed), "model_best.pt"), map_location=device))
    return m.to(device).eval()


@torch.no_grad()
def predict_rho(model, ev, batch_size=16384):
    rI, rO = [], []
    T = ev.p4.shape[1]
    if T > 12:     # pair tensors grow as T^2
        batch_size = max(128, int(batch_size * (12 / T) ** 2))
    for idx in ev.batches(batch_size, shuffle=False):
        a, b = model.rho(*ev.inputs(idx))
        rI.append(a.cpu().numpy())
        rO.append(b.cpu().numpy())
    return np.concatenate(rI), np.concatenate(rO)


@torch.no_grad()
def predict_carl(model, ev, alphas, batch_size=4096, alpha_chunk=512 * 256):
    """log r(x; alpha, SM) for every event and alpha: (N, n_alpha) float32. The backbone runs once per event."""
    K = len(alphas)
    out = np.empty((ev.n, K), np.float32)
    al = torch.as_tensor(alphas, dtype=torch.float32, device=ev.p4.device)
    s = 0
    for idx in ev.batches(batch_size, shuffle=False):
        z, zp = model.embed(*ev.inputs(idx))
        n = len(idx)
        step = max(1, alpha_chunk // K)
        for e0 in range(0, n, step):
            zz, zzp = z[e0:e0 + step], zp[e0:e0 + step]
            m = zz.shape[0]
            lg = model.logit_from_embedding(zz.repeat_interleave(K, 0), zzp.repeat_interleave(K, 0), al.repeat(m))
            out[s + e0:s + e0 + m] = lg.view(m, K).cpu().numpy()
        s += n
    return out


def write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def tensor_events(cfg, d, mask, device="cpu"):
    aux = None
    if "aux_evt" in d:
        from .data import oo_features as OF
        aux = OF.broadcast(d["aux_evt"], d["types"])
    return TensorEvents(d, mask, cfg["model"].get("target", "fraction"), device, aux=aux)


# reco level, signal + background (JointLR)
def is_joint(cfg):
    return cfg["data"].get("level") == "reco"


def load_reco_events(cfg, log=print):
    """The combined signal + background table (prepared table, or the per-sample reco caches)."""
    from .data import reco as R
    dc = cfg["data"]
    if dc.get("table"):      # one prepared table
        with np.load(C.repo_path(dc["table"])) as f:
            d = {k: f[k] for k in f.files if not k.startswith("nlhe_")}
            d["nlhe"] = {k[5:]: f[k] for k in f.files if k.startswith("nlhe_")}
        log(f"reco events (table {dc['table']}): {len(d['cls'])}")
        if dc.get("myy_blind"):
            d["p4"] = myy_blind(d["p4"], d["types"])
            log(f"m_yy-blind inputs: photons and diphoton scaled to m_yy = {MYY_REF} GeV")
        return d
    want = [n for n in aux_width([TokenSpec(**t) for t in dc["tokens"]])[1]]
    assert tuple(want) == R.JET_AUX, f"aux columns {want} must equal data/reco.JET_AUX {R.JET_AUX}"
    names = [dc["signal"]] + [s for c in dc["classes"] for s in c["samples"]]
    cache_dir = C.repo_path(dc["cache_dir"])
    caches = {}
    for n in names:
        p = os.path.join(cache_dir, f"{n}.npz")
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: run scripts/prepare_reco.py --config ... first")
        caches[n] = R.load_sample_cache(p)
    specs = R.sample_specs(C.repo_path(dc["samples_yaml"]), names)
    R.apply_normalise_to(caches, specs)
    d = R.combine(caches, dc["classes"], dc["signal"])
    log(f"reco events: {len(d['cls'])} (" + ", ".join(f"{n}: {len(caches[n]['job_id'])}" for n in names) + ")")
    if dc.get("myy_blind"):
        d["p4"] = myy_blind(d["p4"], d["types"])
        log(f"m_yy-blind inputs: photons and diphoton scaled to m_yy = {MYY_REF} GeV")
    return d


MYY_REF = 125.0


def myy_blind(p4, types, m_ref=MYY_REF):
    """Scale the photon and diphoton tokens by m_ref / m_yy, so the network cannot see m_yy. Angles are unchanged."""
    from .data.tokens import TYPES
    p4 = np.array(p4, copy=True)
    is_g = types == TYPES["photon"]
    is_d = types == TYPES["diphoton"]
    g = np.where(is_g[..., None], p4, 0.0).sum(1).astype(np.float64)
    m = np.sqrt(np.maximum(g[:, 3] ** 2 - (g[:, :3] ** 2).sum(1), 1e-12))
    f = (m_ref / m).astype(p4.dtype)
    sel = (is_g | is_d)[..., None]
    p4 = np.where(sel, p4 * f[:, None, None], p4)
    return p4


def joint_split(cfg, d, name, seed=0):
    """(mask, dsig) of one split: events of the split's job folds (optionally subsampled), dsig unbiased for the fold."""
    from .data import reco as R
    dc = cfg["data"]
    m = split_mask(d["job_id"], name, dc.get("n_folds", 5), dc["splits"])
    dsig = R.split_dsig(d, m, dc["splits"][name], dc.get("n_folds", 5))
    lim = {"train": dc.get("max_train"), "val": dc.get("max_val")}.get(name)
    if lim is not None and m.sum() > lim:
        sub = subsample(m, int(lim), seed)
        frac = m.sum() / sub.sum()
        dsig = dsig[sub[m]] * frac
        m = sub
    return m, dsig


def joint_events(cfg, d, mask, dsig, log_c, device="cpu"):
    from .data.dataset import JointEvents
    return JointEvents(d, mask, dsig, log_c, device, cfg["train"].get("signal_fraction", 0.5))


def make_joint_model(cfg):
    mc = dict(cfg["model"], n_bkg=len(cfg["data"]["classes"]))
    return build("joint", n_aux(cfg), mc)


@torch.no_grad()
def predict_joint(model, ev, batch_size=16384):
    rI, rO, lB = [], [], []
    for idx in ev.batches(batch_size, shuffle=False):
        a, b, c = model.rho(*ev.inputs(idx))
        rI.append(a.cpu().numpy())
        rO.append(b.cpu().numpy())
        lB.append(c.cpu().numpy())
    return np.concatenate(rI), np.concatenate(rO), np.concatenate(lB)


def cross_fit_fold(cfg, seed):
    """Member ``seed`` tests on job fold f = (seed - 1) mod n_folds, validates on f + 1 and trains on the rest."""
    n = cfg["data"].get("n_folds", 5)
    f = (int(seed) - 1) % n
    return f, {"train": [k for k in range(n) if k not in (f, (f + 1) % n)], "val": [(f + 1) % n], "test": [f]}


def apply_cross_fit(cfg, seed):
    """cfg with data.splits set for member ``seed`` when cross-fitting (unchanged otherwise)."""
    if not cfg["data"].get("cross_fit"):
        return cfg
    _, sp = cross_fit_fold(cfg, seed)
    return dict(cfg, data=dict(cfg["data"], splits=sp))
