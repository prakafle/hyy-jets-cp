#!/usr/bin/env python3
"""MG5 reweighting weights in the Delphes Weight branch: slot mapping, morphing and a validation printout.

HepMC2 stores the weight names sorted alphabetically and Delphes keeps only the values, so with rwgt names
starting with a lowercase letter ("at...") the last N slots are the rwgt points in sorted(name) order and the
slot before them is the central weight. Event.Weight (slot 0) is NOT the central weight when reweighting is on.
Weights are in pb per LHE event: sigma_k = sum_{accepted} w_k / N_LHE.

|M|^2 is quadratic in (at, bt), so from the points (1,0), (0,1), (1,1):
  w(at, bt) = at^2 w10 + at bt (w11 - w10 - w01) + bt^2 w01        (morph())

  python3 rwgt_weights.py --card reweight_card.dat --nlhe 2000 tag_1_delphes_events.root
"""
import argparse
import re
import numpy as np


def rwgt_names_from_card(card):
    names = []
    with open(card) as f:
        for line in f:
            m = re.match(r"\s*launch\s+--rwgt_name=(\S+)", line)
            if m:
                names.append(m.group(1))
    return names


def weight_slots(n_slots, rwgt_names):
    """Return (central_slot, {rwgt_name: slot})."""
    n = len(rwgt_names)
    if n_slots < n + 2:
        raise ValueError(f"only {n_slots} weight slots for {n} rwgt names")
    order = sorted(rwgt_names)
    first = n_slots - n
    return first - 1, {name: first + i for i, name in enumerate(order)}


def load_weights(root_file, rwgt_names):
    import uproot
    t = uproot.open(root_file)["Delphes"]
    arr = t["Weight/Weight.Weight"].array(library="np")
    sizes = {len(x) for x in arr}
    if len(sizes) != 1:
        raise ValueError(f"inconsistent number of weights per event: {sizes}")
    W = np.vstack(arr).astype(np.float64)
    central, slots = weight_slots(W.shape[1], rwgt_names)
    return W, central, slots


BASIS = ("at1p00_bt0p00", "at0p00_bt1p00", "at1p00_bt1p00")


def morph(W, slots, at, bt, basis=BASIS):
    """Per-event weight at (at, bt) from the three basis reweighting weights."""
    w10, w01, w11 = (W[:, slots[n]] for n in basis)
    return at * at * w10 + at * bt * (w11 - w10 - w01) + bt * bt * w01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root_file")
    ap.add_argument("--card", required=True, help="reweight card used for the run")
    ap.add_argument("--nlhe", type=int, required=True, help="number of LHE events (before matching)")
    ap.add_argument("--show", type=int, default=10, help="number of points to print")
    args = ap.parse_args()

    names = rwgt_names_from_card(args.card)
    W, central, slots = load_weights(args.root_file, names)
    wc = W[:, central]
    print(f"{W.shape[0]} accepted events, {W.shape[1]} weight slots, {len(names)} rwgt points")
    print(f"central slot {central}: min {wc.min():.4g} max {wc.max():.4g} "
          f"(constant for unweighted LO events: {np.allclose(wc, wc[0])}); "
          f"slot {central - 1} equal: {np.allclose(W[:, central - 1], wc)}")
    print(f"matched sigma (central) = {wc.sum() / args.nlhe:.4g} pb")
    print(f"{'point':>18s} {'sigma_matched [pb]':>19s} {'ratio to central':>17s} {'Kish N_eff':>11s}")
    for name in names[:args.show]:
        w = W[:, slots[name]]
        neff = w.sum() ** 2 / np.sum(w ** 2)
        print(f"{name:>18s} {w.sum() / args.nlhe:19.4g} {w.sum() / wc.sum():17.4f} {neff:11.0f}")

    # closure: every non-basis rwgt point (and the central weight) predicted from the basis
    if all(b in slots for b in BASIS):
        import re as _re
        def parse(name):
            m = _re.match(r"at(m?)(\d+)p(\d+)_bt(m?)(\d+)p(\d+)$", name)
            if not m:
                return None
            a = float(f"{m.group(2)}.{m.group(3)}") * (-1 if m.group(1) else 1)
            b = float(f"{m.group(5)}.{m.group(6)}") * (-1 if m.group(4) else 1)
            return a, b
        for name in names:
            if name in BASIS or parse(name) is None:
                continue
            pred = morph(W, slots, *parse(name))
            rel = np.max(np.abs(pred / W[:, slots[name]] - 1))
            print(f"closure {name}: max per-event |morph/direct - 1| = {rel:.2e}")


if __name__ == "__main__":
    main()


def cap_basis(w10, w01, w11, rmax=50.0):
    """Cap w10, w01 at rmax |w11|, keeping the sign. Events with near-total destructive interference at the
    generation point (1,1) get huge reweighting factors; rmax = 50 changes sigma by < 0.1%.
    Returns the capped (w10, w01, w_int = w11 - w10 - w01) and the mask of capped events."""
    import numpy as np
    w10, w01, w11 = (np.asarray(x, dtype=float) for x in (w10, w01, w11))
    lim = rmax * np.abs(w11)
    capped = np.maximum(np.abs(w10), np.abs(w01)) > lim
    c10 = np.where(np.abs(w10) > lim, np.sign(w10) * lim, w10)
    c01 = np.where(np.abs(w01) > lim, np.sign(w01) * lim, w01)
    return c10, c01, w11 - c10 - c01, capped
