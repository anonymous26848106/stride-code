"""One simulation unit: a topology, its system, the damaged skeletons, the series and the intervals of every method."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np

from .baselines import bvar_minnesota, full_var, psel, psel_union, tlp
from .calibration import BETA
from .flag import FEATURES, pair_features
from .generator import System, draw_system
from .method import TAU, joint_band, plugin, rows_per_regressor, stride, stride_no_counts
from .skeleton import KINDS, damage_skeleton, stated_kind
from .topology import Topology

H = 4                  # horizon of the cumulative effect
N_BOOT = 199
TAU_EFFECT = 0.1       # effects above this absolute size are non-null
RATES = (0.2, 0.5)

# method -> (function, tag of its random stream). The tags are arbitrary; changing one changes the draws.
METHODS = {
    "stride": (stride, 24099),
    "no_counts": (stride_no_counts, 255277),
    "plugin": (plugin, 551201),
    "no_reselection": (partial(stride, reselect=False), 77003),     # only where the selection would be repeated
    "bvar": (bvar_minnesota, 0),          # seeded by its input
    "psel_union": (psel_union, 0),        # seeded by its input
    "psel": (psel, 985186),
    "full_var": (full_var, 768190),
    "tlp": (tlp, 107853),
}


@dataclass(frozen=True)
class Setting:
    p: int
    T: tuple[int, ...]
    methods: tuple[str, ...] = ("stride",)
    feedback: bool = False
    shocks: str = "gaussian"
    error_ratio: float = 0.0
    features: bool = False
    kinds: tuple[str, ...] = KINDS
    bands: tuple[str, ...] = ()        # methods whose draws also give the two joint bands


def damaged_skeletons(system: System, seed: int, kinds=KINDS) -> dict:
    """The undamaged skeleton and every kind of damage at both rates, with nested rates."""
    true, out = system.true_skeleton(), {}
    for k, kind in enumerate(kinds):
        for rate in RATES if kind != "none" else (0.0,):
            out[kind, rate] = damage_skeleton(true, kind, rate, np.random.default_rng([seed, 1, k]), system.edge_lag)
    return out


def non_null(C: np.ndarray) -> np.ndarray:
    return ~np.eye(len(C), dtype=bool) & (np.abs(C) > TAU_EFFECT)


def run_unit(topology: Topology, seed: int, setting: Setting) -> list[dict]:
    """One record per sample size, damaged skeleton and method.

    ``dist`` is the distance of the true effect to the interval midpoint and ``half`` the raw half-width, for the
    non-null pairs. ``kind`` is the kind of the stated damage: a draw that damages no edge is filed under "none".
    """
    s = setting
    system = draw_system(topology, s.p, np.random.default_rng([seed, 0]), s.feedback)
    C = system.true_effects(H)
    pairs = non_null(C)
    records = []
    for T in s.T:
        data = system.simulate(T, np.random.default_rng([seed, 2, T]), s.shocks, s.error_ratio)
        for cell, skel in enumerate(damaged_skeletons(system, seed).values()):
            if stated_kind(skel.damage) not in s.kinds:
                continue
            for name in s.methods:
                selective = stated_kind(skel.damage) == "missing" and rows_per_regressor(skel, T, s.p) < TAU
                if name == "no_reselection" and not selective:
                    continue
                fn, tag = METHODS[name]
                res = fn(data, skel.copy(), s.p, H, N_BOOT, np.random.default_rng([seed, 3, T, cell, tag]))
                results = {name: res}
                if name in s.bands:
                    results.update({f"{name}_sup_t": joint_band(res), f"{name}_k_fwe": joint_band(res, BETA)})
                for label, r in results.items():
                    record = {"T": T, "kind": stated_kind(skel.damage), "method": label, "ok": r.ok,
                              "dist": np.empty(0), "half": np.empty(0)}
                    if s.features:
                        record["X"] = np.empty((0, len(FEATURES)))
                    if r.ok:
                        mid = (r.lo + r.hi) / 2
                        record.update(dist=np.abs(C - mid)[pairs], half=((r.hi - r.lo) / 2)[pairs])
                        if s.features:
                            record["X"] = pair_features(r, skel, T, s.p, pairs)
                    records.append(record)
    return records
