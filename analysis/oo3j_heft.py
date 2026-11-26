#!/usr/bin/env python3
"""Heavy-top optimal observables for the all-gluon g g -> H g g g events of the signal_h0123j hard-process file.

OO1 = HEFT_inter / HEFT_at2, OO2 = HEFT_bt2 / HEFT_at2 from $OO_LIB/build/evalpsp3j --heft-only, compared per event
with the MG5 reweighting ratios w_I/w_E and w_O/w_E.
Usage: python3 analysis/oo3j_heft.py [--h5 FILE] [--out DIR] [--workers 20] [--chunk 25000] [--max N]
"""
import argparse, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
import h5py, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(os.environ.get("OO_LIB", ""), "build", "evalpsp3j")
H5 = os.path.join(ROOT, "data/ml/hsum2/signal_h0123j_hard.h5")


def run_chunk(args):
    k, P, wdir = args
    inp, out = os.path.join(wdir, f"in_{k:04d}.dat"), os.path.join(wdir, f"out_{k:04d}.dat")
    if not (os.path.exists(out) and sum(1 for l in open(out) if not l.startswith("#")) == len(P)):
        with open(inp, "w") as fo:
            for ev in P:
                for i, v in enumerate(ev):
                    m = np.sqrt(max(v[0] ** 2 - v[1:] @ v[1:], 0.))
                    fo.write(f"{i+1} {v[0]:.10e} {v[1]:.10e} {v[2]:.10e} {v[3]:.10e} {m:.10e}\n")
        subprocess.run([EXE, "--heft-only", inp, out], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.remove(inp)
    r = np.loadtxt(out, ndmin=2)
    return k, r[:, 6:9]   # HEFT_at2, HEFT_bt2, HEFT_inter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default=H5)
    ap.add_argument("--out", default=os.path.join(ROOT, "validation", "oo3j_heft"))
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=25000)
    ap.add_argument("--max", type=int, default=-1)
    a = ap.parse_args()
    wdir = os.path.join(a.out, "work"); os.makedirs(wdir, exist_ok=True)

    f = h5py.File(a.h5, "r")
    n = f["n_parton"][:]
    inc, par = f["hs_incoming"][:], f["hs_partons"][:]
    sel = np.nonzero((n == 3) & np.all(inc[:, :, 0] == 21, 1) & np.all(par[:, :, 0] == 21, 1))[0]
    if a.max > 0: sel = sel[:a.max]
    print(f"{a.h5}: {len(sel)} g g > h g g g events", flush=True)
    E = lambda x: x[..., [4, 1, 2, 3]].astype(np.float64)     # (pid,px,py,pz,e) -> (E,px,py,pz)
    P = np.stack([E(inc[sel, 0]), E(inc[sel, 1]), E(f["hs_higgs"][:][sel]),
                  E(par[sel, 0]), E(par[sel, 1]), E(par[sel, 2])], axis=1)          # [N, 6, 4]
    del inc, par
    viol = np.abs(P[:, 0] + P[:, 1] - P[:, 2:].sum(1)).max(1) / (P[:, 0, 0] + P[:, 1, 0])
    print(f"max relative 4-momentum non-conservation (float32 storage): {viol.max():.2e}", flush=True)

    chunks = [(k, P[s:s + a.chunk], wdir) for k, s in enumerate(range(0, len(sel), a.chunk))]
    res = [None] * len(chunks); t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (k, r) in enumerate(ex.map(run_chunk, chunks)):
            res[k] = r
            print(f"chunk {k+1}/{len(chunks)} done ({time.time()-t0:.0f} s)", flush=True)
    H = np.concatenate(res)
    at2, bt2, inter = H.T
    wE, wO, wI = (f[k][:][sel] for k in ("w_E", "w_O", "w_I"))
    d = dict(h5_index=sel, job_id=f["job_id"][:][sel], event_index=f["event_index"][:][sel],
             heft_at2=at2, heft_bt2=bt2, heft_inter=inter, OO1=inter / at2, OO2=bt2 / at2,
             OO1_mg=wI / wE, OO2_mg=wO / wE)
    np.savez(os.path.join(a.out, "oo3j_heft.npz"), **d)
    d2 = np.abs(d["OO2"] / d["OO2_mg"] - 1); d1 = np.abs(d["OO1"] - d["OO1_mg"]) / np.sqrt(d["OO2_mg"])
    q = lambda x: f"median {np.median(x):.2e}  99.9% {np.quantile(x, .999):.2e}  max {x.max():.2e}"
    lines = [f"events: {len(sel)} (g g > h g g g, all-gluon 3-parton, {a.h5})",
             f"max 4-momentum non-conservation (float32): {viol.max():.2e}",
             f"OO2 vs w_O/w_E, |rel diff|:            {q(d2)}",
             f"OO1 vs w_I/w_E, |diff|/sqrt(OO2_mg):   {q(d1)}",
             f"OO1 sign agreement: {np.mean(np.sign(d['OO1']) == np.sign(d['OO1_mg'])):.6f}",
             f"time: {time.time()-t0:.0f} s with {a.workers} workers"]
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
