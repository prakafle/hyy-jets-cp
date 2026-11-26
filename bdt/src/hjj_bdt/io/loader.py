"""ROOT -> selection -> features -> one flat pandas DataFrame per sample.

Files are read chunk by chunk with uproot, so only the flat feature columns of
selected events are ever held in memory. No intermediate files are written.
Two input formats (input.format): `legacy` (the old FilterH ntuples) and `v2` (FilterH_v2 slims, io/v2.py)."""
from __future__ import annotations

import logging
import time
import zlib
from typing import Dict, List, Optional, Tuple

import awkward as ak
import numpy as np
import pandas as pd
import uproot

from ..features.registry import EventView, compute_features
from ..physics.selection import Cutflow, apply_event_selection, apply_event_selection_v2, merge_cutflows
from . import v2
from .samples import SampleSpec, expand_samples

log = logging.getLogger(__name__)

META_COLUMNS = ["sample", "process", "file_idx", "eventNumber", "weight_raw", "weight"]
META_COLUMNS_V2 = META_COLUMNS + ["job_id", "event_index", "train_ok", "entry"]


def iter_file_chunks(path: str, tree: str, branch_map: Dict[str, str], step_size: int):
    """Yield dicts {analysis_name: awkward array} for successive chunks of one file."""
    inv = {v: k for k, v in branch_map.items()}
    with uproot.open(path) as fh:
        for arrays in fh[tree].iterate(list(branch_map.values()), step_size=step_size, library="ak"):
            yield {inv[b]: arrays[b] for b in arrays.fields}


def process_chunk(data: Dict[str, ak.Array], selection: dict, feature_names: List[str]) -> Tuple[Dict[str, np.ndarray], Cutflow]:
    selected, cutflow = apply_event_selection(data, selection)
    if len(selected["event_weight"]) == 0:
        return {}, cutflow
    view = EventView(selected)
    cols = compute_features(view, feature_names)
    cols["eventNumber"] = ak.to_numpy(selected["eventNumber"]).astype(np.int64)
    cols["weight_raw"] = ak.to_numpy(selected["event_weight"]).astype(np.float64)
    return cols, cutflow


def input_format(cfg) -> str:
    return cfg["input"].get("format", "legacy")


def load_sample(spec: SampleSpec, cfg, feature_names: List[str]) -> Tuple[pd.DataFrame, Cutflow]:
    if input_format(cfg) == "v2":
        return load_sample_v2(spec, cfg, feature_names)
    inp = cfg["input"]
    frames, cutflow = [], []
    t0 = time.time()
    for file_idx, path in enumerate(spec.files):
        for chunk in iter_file_chunks(path, inp["tree"], inp["branches"], int(inp.get("step_size", 200000))):
            cols, cf = process_chunk(chunk, cfg["selection"], feature_names)
            cutflow = merge_cutflows(cutflow, cf)
            if cols:
                df = pd.DataFrame(cols)
                df["file_idx"] = np.int32(file_idx)
                frames.append(df)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=feature_names + META_COLUMNS)

    wcfg = cfg["weights"]
    norm = 1.0 / len(spec.files) if wcfg.get("normalisation", "per_file") == "per_file" else 1.0
    df["weight"] = df["weight_raw"] * norm * spec.scale * float(wcfg.get("luminosity", 1.0))
    _finish_frame(df, spec, cfg, feature_names)
    log.info("loaded %-18s %2d files  %9d events after selection  (%.1fs)",
             spec.name, len(spec.files), len(df), time.time() - t0)
    return df, cutflow


def load_sample_v2(spec: SampleSpec, cfg, feature_names: List[str]) -> Tuple[pd.DataFrame, Cutflow]:
    """FilterH_v2 slims: selection = pass_reco + m_yy window + analysis jets;
    weight = br * w / sum_files(Metadata.n_lhe) (x scale x luminosity), sign kept."""
    return load_group_v2([spec], cfg, feature_names)[0]


def shared_read_key(spec: SampleSpec, cfg):
    """Samples with the same key are read in one pass (load_group_v2): the same files, no fake-photon expansion and no
    max_events limit. The ggH CP samples are the same events with different weights."""
    if input_format(cfg) != "v2" or spec.fake or cfg["input"].get("max_events_per_sample") is not None:
        return None
    return tuple(spec.files)


def load_group_v2(specs: List[SampleSpec], cfg, feature_names: List[str]) -> List[Tuple[pd.DataFrame, Cutflow]]:
    """load_sample_v2 for several samples that share their files: every chunk is read once (the union of the samples'
    branches) and each sample then runs its own weight, selection and features on it, exactly as if read alone."""
    inp = cfg["input"]
    step = int(inp.get("step_size", 200000))
    max_events = inp.get("max_events_per_sample")   # for quick looks only: the normalisation stays that of all events
    if len(specs) > 1:
        assert all(s.files == specs[0].files and not s.fake for s in specs) and max_events is None
    t0 = time.time()
    st = []
    for spec in specs:
        wspec = v2.resolve_weight_spec(spec.weight, [v2.read_metadata(p) for p in spec.files])
        if wspec is not spec.weight:
            log.info("sample %s: morph_mix coefficients %s", spec.name, wspec["coeffs"])
        st.append({"spec": spec, "wspec": wspec, "factors": _load_factors(spec), "frames": [], "cutflow": [],
                   "n_lhe": 0, "meta_sumw": 0.0})
    n_read = 0
    files = specs[0].files
    for file_idx, path in enumerate(files):
        meta = v2.read_metadata(path)
        if np.any(meta["n_lhe"] <= 0):
            raise ValueError(f"{path}: Metadata.n_lhe <= 0 (slim made without --n-lhe); cannot normalise")
        n_entries = _num_entries(path)
        branches = []
        for x in st:
            spec = x["spec"]
            x["n_lhe"] += int(meta["n_lhe"].sum())
            s = v2.metadata_sigma(meta, x["wspec"])
            x["meta_sumw"] = None if (s is None or x["meta_sumw"] is None or spec.fake) else x["meta_sumw"] + s
            if spec.fake:
                from . import fakes
                branches += list(fakes.FAKE_BRANCHES)
            else:
                branches += v2.branches_to_read(path, x["wspec"])
                if cfg.get("jet_syst"):
                    from . import jet_syst
                    branches += jet_syst.extra_branches(cfg["jet_syst"], path)
            for name, arr in x["factors"].items():
                if len(arr) != n_entries:
                    raise ValueError(f"sample {spec.name}: weight factor {name} has {len(arr)} values, {path} has {n_entries} entries")
        branches = list(dict.fromkeys(branches))
        offset = 0
        for chunk0 in v2.iter_chunks(path, branches, step):
            if max_events is not None and n_read >= int(max_events):
                break
            n = len(chunk0["job_id"])
            n_read += n
            entry = np.arange(offset, offset + n, dtype=np.int64)   # slim Events entry of each row
            offset += n
            for x in st:
                spec = x["spec"]
                chunk = dict(chunk0)
                chunk["_entry"] = entry
                if cfg.get("jet_syst"):          # JES / JER systematic variation (io/jet_syst.py)
                    from . import jet_syst
                    chunk = jet_syst.apply(chunk, cfg["jet_syst"], path)
                if spec.fake:
                    chunk = _fake_chunk(chunk, spec.fake)
                chunk["event_weight"] = v2.event_weight(chunk, x["wspec"])
                for arr in x["factors"].values():
                    chunk["event_weight"] = chunk["event_weight"] * arr[ak.to_numpy(chunk["_entry"])]
                selected, cf = apply_event_selection_v2(chunk, cfg["selection"])
                x["cutflow"] = merge_cutflows(x["cutflow"], cf)
                if len(selected["event_weight"]) == 0:
                    continue
                cols = compute_features(EventView(selected), feature_names)
                cols["job_id"] = ak.to_numpy(selected["job_id"]).astype(np.int64)
                cols["event_index"] = ak.to_numpy(selected["event_index"]).astype(np.int64)
                cols["eventNumber"] = cols["event_index"]
                cols["entry"] = ak.to_numpy(selected["_entry"]).astype(np.int64)
                cols["weight_raw"] = np.asarray(selected["event_weight"], dtype=np.float64)
                df = pd.DataFrame(cols)
                df["file_idx"] = np.int32(file_idx)
                x["frames"].append(df)
    out = []
    for x in st:
        spec, frames, n_lhe, meta_sumw = x["spec"], x["frames"], x["n_lhe"], x["meta_sumw"]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=feature_names + META_COLUMNS_V2)
        norm = spec.br / n_lhe
        df["weight"] = df["weight_raw"] * norm * spec.scale * float(cfg["weights"].get("luminosity", 1.0))
        df["train_ok"] = bool(spec.train)
        _finish_frame(df, spec, cfg, feature_names)
        sig = f"{spec.br * meta_sumw / n_lhe:.5g} pb" if meta_sumw is not None else "n/a"
        log.info("loaded %-18s %2d files  %9d events after selection  sigma x br (all events, Metadata) = %s, "
                 "selected = %.5g pb, N_LHE = %d%s  (%.1fs%s)", spec.name, len(spec.files), len(df), sig,
                 df["weight"].sum() / float(cfg["weights"].get("luminosity", 1.0)) / spec.scale if len(df) else 0.0,
                 n_lhe, f"  [only first {n_read} entries read]" if max_events is not None else "", time.time() - t0,
                 f", read once for {len(specs)} samples" if len(specs) > 1 else "")
        out.append((df, x["cutflow"]))
    return out


def _num_entries(path: str) -> int:
    with uproot.open(path) as fh:
        return int(fh[v2.TREE].num_entries)


def _load_factors(spec: SampleSpec) -> Dict[str, np.ndarray]:
    out = {}
    for f in spec.weight_factors:
        with np.load(f["npz"]) as z:
            out[f"{f['npz']}:{f['key']}"] = np.asarray(z[f["key"]], dtype=np.float64)
    return out


def _fake_chunk(chunk, fake_cfg):
    """gamma + jets chunk -> one row per fake-photon candidate (io/fakes.py); `_entry` follows its source event."""
    from . import fakes
    src_entry = chunk.pop("_entry")
    has_ph = ak.to_numpy(ak.num(chunk["reco_ph_pt"]) >= 1)
    out = fakes.build(chunk, r=float(fake_cfg.get("r", 0.9)), eps=str(fake_cfg.get("eps", "flat")))
    # the candidates' source events, in build()'s order: events with a photon, one row per candidate jet
    cand = fakes._acc(chunk["reco_jet_eta"][has_ph]) & (chunk["reco_jet_pt"][has_ph] * float(fake_cfg.get("r", 0.9)) > 20)
    out["_entry"] = np.repeat(src_entry[has_ph], ak.to_numpy(ak.sum(cand, axis=1)))
    return out


def apply_normalisation(df: pd.DataFrame, specs: List[SampleSpec]) -> None:
    """samples with `normalise_to: {sample, fraction}`: sum w(sample) / its scale x fraction x own scale (the fakes:
    gamma-jet / gamma-gamma = 18.6 / 78.7 after the selection, as analysis/cp_scan_public.add_fakes)."""
    by = {s.name: s for s in specs}
    for s in specs:
        if not s.normalise_to:
            continue
        ref = by[s.normalise_to["sample"]]
        mine = (df["sample"] == s.name).to_numpy()
        target = df.loc[(df["sample"] == ref.name).to_numpy(), "weight"].sum() / ref.scale
        have = df.loc[mine, "weight"].sum() / s.scale
        f = float(s.normalise_to["fraction"]) * target / have
        df.loc[mine, "weight"] *= f
        df.loc[mine, "weight_raw"] *= f
        log.info("normalised %s to %.4f x %s (factor %.4g)", s.name, float(s.normalise_to["fraction"]), ref.name, f)


def _finish_frame(df: pd.DataFrame, spec: SampleSpec, cfg, feature_names: List[str]) -> None:
    df["sample"] = spec.name
    df["process"] = spec.process
    for key, val in spec.metadata.items():
        df[key] = val
    dtype = cfg["features"].get("dtype", "float32")
    for name in feature_names:
        df[name] = df[name].astype(dtype)


def constant_features(df: pd.DataFrame, features: List[str]) -> Dict[str, float]:
    """Training features that take a single value in `df` ({name: value})."""
    out = {}
    for f in features:
        if f in df and len(df):
            v = df[f].to_numpy()
            if np.nanmin(v) == np.nanmax(v):
                out[f] = float(v[0])
    return out


def warn_constant_features(table_df: pd.DataFrame, features: List[str]) -> Dict[str, Dict[str, float]]:
    """Loud warning for every sample in which a training feature is constant (e.g. Delphes ptd/girth == 0
    when the card has no PileUpJetID). Returns {sample: {feature: value}}."""
    found = {}
    for name, g in table_df.groupby("sample", observed=True):
        const = constant_features(g, features)
        if const:
            found[str(name)] = const
            log.warning("!!! sample %s: training feature(s) constant: %s -- not filled in these files? "
                        "(ptd/girth/fracpt need PileUpJetID in the Delphes card)", name,
                        ", ".join(f"{k}={v:g}" for k, v in const.items()))
    return found


def load_all(cfg, only: Optional[List[str]] = None):
    """Load every enabled sample. Returns (EventTable, {sample: cutflow})."""
    from ..dataset import EventTable

    # h_m is needed by the evaluation (mass window) even when it is not a training feature
    feats = list(dict.fromkeys(cfg["features"]["train"] + cfg["features"].get("spectators", []) + ["h_m"]))
    specs = expand_samples(cfg.samples, only=only)
    # samples sharing their files (the ggH CP points) are read in one pass; frames keep the order of `specs`
    groups: Dict[tuple, List[SampleSpec]] = {}
    for spec in specs:
        key = shared_read_key(spec, cfg)
        if key is not None:
            groups.setdefault(key, []).append(spec)
    loaded = {}
    for spec in specs:
        if spec.name in loaded:
            continue
        key = shared_read_key(spec, cfg)
        if key is not None and len(groups[key]) > 1:
            for s_, res in zip(groups[key], load_group_v2(groups[key], cfg, feats)):
                loaded[s_.name] = res
        else:
            loaded[spec.name] = load_sample(spec, cfg, feats)
    frames = [loaded[s.name][0] for s in specs]
    cutflows = {s.name: loaded[s.name][1] for s in specs}
    df = pd.concat(frames, ignore_index=True)
    apply_normalisation(df, specs)
    for col in ("sample", "process"):
        df[col] = df[col].astype("category")
    warn_constant_features(df, list(cfg["features"]["train"]))
    table = EventTable(df, train_features=list(cfg["features"]["train"]),
                       spectators=list(cfg["features"].get("spectators", [])))
    return table, cutflows


def sample_hash(name: str) -> int:
    return zlib.crc32(name.encode()) & 0xFFFFFFFF
