"""Feature registry: @feature("name") registers a function of an EventView returning one value per event."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional

import awkward as ak
import numpy as np

PAD = -999.0


BOTH = ("legacy", "v2")
V2 = ("v2",)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    func: Callable
    truth: bool = False
    description: str = ""
    formats: tuple = BOTH   # input formats (input.format) that provide the branches this feature needs


FEATURES: Dict[str, FeatureSpec] = {}


def feature(name: str, truth: bool = False, description: str = "", formats: tuple = BOTH):
    def deco(func):
        if name in FEATURES:
            raise ValueError(f"feature `{name}` registered twice")
        FEATURES[name] = FeatureSpec(name, func, truth, description, tuple(formats))
        return func
    return deco


def register(name: str, func: Callable, truth: bool = False, description: str = "", formats: tuple = BOTH) -> None:
    feature(name, truth, description, formats)(func)


class EventView:
    """Lazy, cached access to the leading objects of selected events.

    `data` is the dict returned by `physics.selection.apply_event_selection`
    (every event has >= 2 photons and >= 2 jets)."""

    def __init__(self, data: Dict[str, ak.Array]):
        self.data = data
        self._cache: Dict[str, object] = {}

    def __len__(self) -> int:
        return len(self.data["event_weight"])

    def _cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def flat(self, key: str) -> np.ndarray:
        """A per-event branch as numpy."""
        return self._cached(("flat", key), lambda: ak.to_numpy(self.data[key]))

    def flat_or_pad(self, key: str, pad: float = PAD) -> np.ndarray:
        """A per-event branch, or `pad` for every event if the file does not have it
        (e.g. oo1_rwgt exists only in reweighted signal slims)."""
        if key not in self.data:
            return np.full(len(self), pad)
        return self.flat(key)

    def nth(self, key: str, i: int, pad: Optional[float] = None) -> np.ndarray:
        """i-th element of a jagged branch; `pad` fills events with fewer entries."""
        def get():
            arr = self.data[key]
            if pad is None:
                return ak.to_numpy(arr[:, i])
            return ak.to_numpy(ak.fill_none(ak.pad_none(arr, i + 1)[:, i], pad))
        return self._cached(("nth", key, i, pad), get)

    # ---- reconstructed objects -------------------------------------------------
    def _photon(self, i):
        return {f: self.nth(f"phot_{f}", i) for f in ("pt", "eta", "phi", "e")}

    def _jet(self, i):
        from ..physics.kinematics import energy_from_ptetaphim
        j = {f: self.nth(f"jet_{f}", i) for f in ("pt", "eta", "phi", "m")}
        j["e"] = energy_from_ptetaphim(j["pt"], j["eta"], j["phi"], j["m"])
        return j

    @property
    def a1(self):
        return self._cached("a1", lambda: self._photon(0))

    @property
    def a2(self):
        return self._cached("a2", lambda: self._photon(1))

    @property
    def j1(self):
        return self._cached("j1", lambda: self._jet(0))

    @property
    def j2(self):
        return self._cached("j2", lambda: self._jet(1))

    @property
    def h(self):
        """Diphoton system: px, py, pz, e, pt, m, eta (rapidity, as legacy), phi."""
        def build():
            from ..physics import kinematics as kin
            a1, a2 = self.a1, self.a2
            px1, py1, pz1 = kin.pxpypz(a1["pt"], a1["eta"], a1["phi"])
            px2, py2, pz2 = kin.pxpypz(a2["pt"], a2["eta"], a2["phi"])
            px, py, pz, e = px1 + px2, py1 + py2, pz1 + pz2, a1["e"] + a2["e"]
            return {
                "px": px, "py": py, "pz": pz, "e": e,
                "pt": np.sqrt(px ** 2 + py ** 2),
                "m": kin.invariant_mass(e, px, py, pz),
                "eta": kin.rapidity(e, pz),
                "phi": np.arctan2(py, px),
            }
        return self._cached("h", build)

    @property
    def jj(self):
        """Dijet system of j1 + j2."""
        def build():
            from ..physics import kinematics as kin
            j1, j2 = self.j1, self.j2
            px1, py1, pz1 = kin.pxpypz(j1["pt"], j1["eta"], j1["phi"])
            px2, py2, pz2 = kin.pxpypz(j2["pt"], j2["eta"], j2["phi"])
            px, py, pz, e = px1 + px2, py1 + py2, pz1 + pz2, j1["e"] + j2["e"]
            return {"px": px, "py": py, "pz": pz, "e": e,
                    "m": kin.invariant_mass(e, px, py, pz), "phi": np.arctan2(py, px)}
        return self._cached("jj", build)


def compute_features(view: EventView, names: Iterable[str]) -> Dict[str, np.ndarray]:
    from . import definitions  # noqa: F401  (populates the registry)

    out = {}
    for name in names:
        if name not in FEATURES:
            raise KeyError(f"unknown feature `{name}`")
        out[name] = np.asarray(FEATURES[name].func(view))
    return out


def _ensure_definitions_loaded():
    from . import definitions  # noqa: F401
