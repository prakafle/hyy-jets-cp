#!/usr/bin/env python
"""OO1 / OO2 (one-loop and EFT) for every event of a BDT run, in four phase-space variants:

  reco_pt   reco diphoton + the two leading analysis jets
  reco_grp  reco diphoton + the forward / backward jet systems (vector sums of the jets with y > / < y_yy);
            falls back to reco_pt without a jet on each side (flag grp_valid_reco)
  hs_pt     hard scatter: the Higgs (or the two hard photons) + the two leading status-23 partons; nan with fewer
            than two partons
  hs_grp    hard scatter, partons grouped as in reco_grp (falls back to hs_pt; flag grp_valid_hs)

All partons are treated as gluons; the incoming gluons are rebuilt from the final state after the transverse boost
(optimal_observables.psp_vectors), which is exact for a momentum-conserving hard scatter. --mode getoo uses the
older construction without the boost (cache suffix _getoo). Events are re-read through the BDT loader, so the rows
match scores.pkl one to one. Only events in the mass window get OOs.

    python scripts/compute_oos.py --run runs/<run> --config configs/strategy_b_cpsafe_fixed_v2.yaml

Output: <run>/oos/<sample>.npz (columns OO{1,2}_{OL,EFT}_{reco,hs}_{pt,grp}, flags, keys), cache data/oo_cache/bdt_v2.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import awkward as ak
import numpy as np
import pandas as pd

from hjj_bdt.config import load_config
from hjj_bdt.io import v2
from hjj_bdt.io.loader import _fake_chunk
from hjj_bdt.io.samples import expand_samples
from hjj_bdt.physics.selection import apply_event_selection_v2
from hjj_bdt.utils.rundir import repo_root

sys.path.insert(0, str(repo_root().parent / "analysis"))
import optimal_observables as OO  # noqa: E402

PROJECT = repo_root().parent
CACHE = PROJECT / "data" / "oo_cache" / "bdt_v2"
HS = ["hs_pid", "hs_status", "hs_px", "hs_py", "hs_pz", "hs_e"]
SAMPLES = ["ggh_at1bt0", "aajj", "aajj_ew", "fakes", "vbf", "vh", "tth"]
VARIANTS = ["reco_pt", "reco_grp", "hs_pt", "hs_grp"]


def _np(x):
    return ak.to_numpy(x).astype(np.float64)


def collect(spec, cfg):
    """event arrays of the selected rows (BDT order): keys, photons, analysis jets (3-momenta), hard scatter."""
    inp = cfg["input"]
    step = int(inp.get("step_size", 200000))
    wspec = v2.resolve_weight_spec(spec.weight, [v2.read_metadata(p) for p in spec.files])
    out = {k: [] for k in ("job_id", "event_index", "entry", "m_yy", "H", "jets", "hs")}
    for path in spec.files:
        if spec.fake:
            from hjj_bdt.io import fakes
            branches = list(fakes.FAKE_BRANCHES)
        else:
            branches = v2.branches_to_read(path, wspec)
            import uproot
            with uproot.open(path) as fh:
                have = set(fh[v2.TREE].keys())
            branches += [b for b in HS if b in have and b not in branches]
            if cfg.get("jet_syst"):
                from hjj_bdt.io import jet_syst
                branches += [b for b in jet_syst.extra_branches(cfg["jet_syst"], path) if b not in branches]
        offset = 0
        for chunk in v2.iter_chunks(path, branches, step):
            n = len(chunk["job_id"])
            chunk["_entry"] = np.arange(offset, offset + n, dtype=np.int64)
            offset += n
            if cfg.get("jet_syst"):              # same JES / JER variation as the loader
                from hjj_bdt.io import jet_syst
                chunk = jet_syst.apply(chunk, cfg["jet_syst"], path)
            if spec.fake:
                chunk = _fake_chunk(chunk, spec.fake)
            chunk["event_weight"] = v2.event_weight(chunk, wspec)
            sel, _ = apply_event_selection_v2(chunk, cfg["selection"])
            if len(sel["event_weight"]) == 0:
                continue
            out["job_id"].append(_np(sel["job_id"]).astype(np.int64))
            out["event_index"].append(_np(sel["event_index"]).astype(np.int64))
            out["entry"].append(ak.to_numpy(sel["_entry"]).astype(np.int64))
            # diphoton (massless photons, as optimal_observables.psp)
            ppt, peta, pphi = (sel[f"phot_{f}"][:, :2] for f in ("pt", "eta", "phi"))
            H = np.zeros((len(ppt), 4))
            for k in (0, 1):
                pt, eta, phi = _np(ppt[:, k]), _np(peta[:, k]), _np(pphi[:, k])
                p = np.column_stack([pt * np.cosh(eta), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)])
                H += p
            out["H"].append(H)
            out["m_yy"].append(np.sqrt(np.maximum(H[:, 0] ** 2 - np.sum(H[:, 1:] ** 2, axis=1), 0)))
            jpt, jeta, jphi = sel["jet_pt"], sel["jet_eta"], sel["jet_phi"]
            out["jets"].append(ak.zip({"px": jpt * np.cos(jphi), "py": jpt * np.sin(jphi), "pz": jpt * np.sinh(jeta),
                                       "pt": jpt, "y": sel["jet_y"]}))
            out["hs"].append(ak.zip({k[3:]: sel[k] for k in HS}) if "hs_pid" in sel else None)
    res = {k: np.concatenate(out[k]) for k in ("job_id", "event_index", "entry", "m_yy")}
    res["H"] = np.concatenate(out["H"])
    res["jets"] = ak.concatenate(out["jets"])
    res["hs"] = ak.concatenate(out["hs"]) if all(h is not None for h in out["hs"]) else None
    return res


def rapidity(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * np.log((p[:, 0] + p[:, 3]) / (p[:, 0] - p[:, 3]))


def lead2(px, py, pz, pt):
    """the two leading (by pT) objects of jagged arrays -> two (N, 3) arrays (nan when missing)."""
    order = ak.argsort(pt, axis=1, ascending=False)
    px, py, pz = px[order], py[order], pz[order]
    out = []
    for k in (0, 1):
        out.append(np.column_stack([ak.to_numpy(ak.fill_none(ak.pad_none(a, 2, clip=True)[:, k], np.nan))
                                    for a in (px, py, pz)]).astype(np.float64))
    return out


def grouped(px, py, pz, y, y_ref):
    """forward (y > y_ref) and backward vector sums -> two (N, 3) arrays and the valid flag (a jet on each side)."""
    fwd = y > y_ref
    bwd = y < y_ref
    f = np.column_stack([_np(ak.sum(a[fwd], axis=1)) for a in (px, py, pz)])
    b = np.column_stack([_np(ak.sum(a[bwd], axis=1)) for a in (px, py, pz)])
    valid = ak.to_numpy((ak.sum(fwd, axis=1) > 0) & (ak.sum(bwd, axis=1) > 0))
    return f, b, valid


def phase_spaces(ev, mode="boost"):
    """the four (N, 5, 4) phase-space arrays and their masks (mode: optimal_observables.psp_vectors)."""
    H = ev["H"]
    yH = rapidity(H)
    j = ev["jets"]
    P, ok, flags = {}, {}, {}
    j1, j2 = lead2(j["px"], j["py"], j["pz"], j["pt"])
    P["reco_pt"] = OO.psp_vectors(H, OO.massless(j1), OO.massless(j2), mode)
    ok["reco_pt"] = np.isfinite(j2[:, 0])
    f, b, valid = grouped(j["px"], j["py"], j["pz"], j["y"], ak.Array(yH))
    P["reco_grp"] = OO.psp_vectors(H, OO.massless(np.where(valid[:, None], f, j1)),
                                   OO.massless(np.where(valid[:, None], b, j2)), mode)
    ok["reco_grp"] = valid                      # fallback rows are copied from reco_pt afterwards
    flags["grp_valid_reco"] = valid
    hs = ev["hs"]
    n = len(H)
    if hs is None:
        nanP = np.full((n, 5, 4), np.nan)
        for v in ("hs_pt", "hs_grp"):
            P[v], ok[v] = nanP, np.zeros(n, bool)
        flags["hs_valid"] = np.zeros(n, bool)
        flags["grp_valid_hs"] = np.zeros(n, bool)
        return P, ok, flags
    st, pid = hs["status"], hs["pid"]
    four = lambda m: np.column_stack([_np(ak.sum(hs[c][m], axis=1)) for c in ("e", "px", "py", "pz")])  # noqa: E731
    hig = (st == 22) & (pid == 25)
    pho = (st == 23) & (pid == 22)
    has_h = ak.to_numpy(ak.sum(hig, axis=1) > 0)
    Hh = np.where(has_h[:, None], four(hig), four(pho))
    has_hh = has_h | ak.to_numpy(ak.sum(pho, axis=1) >= 2)
    part = (st == 23) & ((np.abs(pid) <= 5) | (pid == 21))
    ppx, ppy, ppz = hs["px"][part], hs["py"][part], hs["pz"][part]
    ppt = np.sqrt(ppx ** 2 + ppy ** 2)
    pe = hs["e"][part]
    pyr = 0.5 * np.log((pe + ppz) / (pe - ppz))
    h1, h2 = lead2(ppx, ppy, ppz, ppt)
    hs_ok = has_hh & np.isfinite(h2[:, 0])
    P["hs_pt"] = OO.psp_vectors(Hh, OO.massless(h1), OO.massless(h2), mode)
    ok["hs_pt"] = hs_ok
    yHh = rapidity(Hh)
    f, b, valid = grouped(ppx, ppy, ppz, pyr, ak.Array(yHh))
    vh = valid & hs_ok
    P["hs_grp"] = OO.psp_vectors(Hh, OO.massless(np.where(vh[:, None], f, h1)),
                                 OO.massless(np.where(vh[:, None], b, h2)), mode)
    ok["hs_grp"] = vh
    flags["hs_valid"] = hs_ok
    flags["grp_valid_hs"] = vh
    return P, ok, flags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", required=True, help="the run's strategy config (for the samples and the selection)")
    ap.add_argument("--samples", nargs="*", default=SAMPLES)
    ap.add_argument("--window", nargs=2, type=float, default=[120.0, 130.0])
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--variants", nargs="*", default=VARIANTS, choices=VARIANTS,
                    help="phase-space variants to evaluate (the others are stored as nan); a jet_syst run needs only reco_*")
    ap.add_argument("--cache-dir", default=None, help="OO cache (default data/oo_cache/bdt_v2; use a separate one for a "
                    "jet_syst variation: the cache is keyed by sample and event count only)")
    ap.add_argument("--mode", default="boost", choices=["boost", "getoo"],
                    help="incoming-gluon construction (optimal_observables.psp_vectors); getoo = without the boost")
    args = ap.parse_args()
    rundir = Path(args.run).resolve()
    outdir = rundir / "oos"
    outdir.mkdir(exist_ok=True)
    cfg = load_config(args.config)
    scores = pd.read_pickle(rundir / "scores.pkl")
    specs = {s.name: s for s in expand_samples(cfg.samples, only=args.samples)}
    sj = outdir / "summary.json"
    summary = json.loads(sj.read_text()) if sj.exists() else {}
    for name in args.samples:
        t0 = time.time()
        spec = specs[name]
        ev = collect(spec, cfg)
        ref = scores[scores["sample"].astype(str) == name]
        if len(ref) != len(ev["job_id"]) or not (np.array_equal(ref["job_id"].to_numpy(), ev["job_id"])
                                                 and np.array_equal(ref["event_index"].to_numpy(), ev["event_index"])):
            raise RuntimeError(f"{name}: rows do not match scores.pkl ({len(ev['job_id'])} vs {len(ref)})")
        dm = np.nanmax(np.abs(ref["h_m"].to_numpy() - ev["m_yy"]))
        win = (ref["h_m"].to_numpy() > args.window[0]) & (ref["h_m"].to_numpy() < args.window[1])
        P, ok, flags = phase_spaces(ev, args.mode)
        n = len(win)
        res = {"job_id": ev["job_id"], "event_index": ev["event_index"], "entry": ev["entry"], "in_window": win}
        res.update({k: v for k, v in flags.items()})
        for var in VARIANTS:
            if var not in args.variants:
                for k in ("OO1_OL", "OO2_OL", "OO1_EFT", "OO2_EFT"):
                    a, kind = k.split("_")
                    res[f"{a}_{kind}_{var}"] = np.full(n, np.nan)
                continue
            m = ok[var] & win
            tag = f"{name}_{var}_n{n}" + ("" if args.mode == "boost" else f"_{args.mode}")
            r = OO.compute_psp(P[var], n, m, tag, str(Path(args.cache_dir) if args.cache_dir else CACHE),
                               workers=args.workers, chunk=args.chunk)
            for k in ("OO1_OL", "OO2_OL", "OO1_EFT", "OO2_EFT"):
                a, kind = k.split("_")
                col = f"{a}_{kind}_{var}"
                res[col] = np.where(m, r[k], np.nan)
        for kind in ("OL", "EFT"):          # grouped fallback: the pT-ordered value where one side is empty
            for a in ("OO1", "OO2"):
                for lvl, flag in (("reco", "grp_valid_reco"), ("hs", "grp_valid_hs")):
                    g, p = f"{a}_{kind}_{lvl}_grp", f"{a}_{kind}_{lvl}_pt"
                    res[g] = np.where(res[flag], res[g], res[p])
        np.savez(outdir / f"{name}.npz", **res)
        cov = {v: float(np.isfinite(res[f"OO1_OL_{v}"])[win].mean()) for v in args.variants}
        summary[name] = {"rows": int(n), "window": int(win.sum()), "max_dm_yy_vs_scores": float(dm),
                         "coverage_in_window": cov,
                         "grp_valid_reco": float(flags["grp_valid_reco"][win].mean()),
                         "grp_valid_hs": float(flags["grp_valid_hs"][win].mean()), "mode": args.mode,
                         "seconds": round(time.time() - t0, 1)}
        print(name, json.dumps(summary[name]), flush=True)
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(outdir)


if __name__ == "__main__":
    main()
