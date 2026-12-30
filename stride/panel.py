"""The case-study panel: 14 standardised quarterly variables over 19 quarters, and the assumed skeleton of 21 edges.

The seven banking variables are SIMULATED (calibrated to published figures), not observed; see variables.csv.
The panel itself, panel.csv, is not distributed.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .effects import companion_radius
from .estimator import fit_equations, skeleton_terms
from .generator import System
from .skeleton import Edge, Skeleton

DATA = Path(__file__).resolve().parents[1] / "data" / "case_study"


@dataclass(frozen=True)
class Panel:
    names: tuple[str, ...]
    observed: tuple[bool, ...]
    X: np.ndarray                 # (quarters, variables), every column with mean 0 and variance 1
    edges: tuple[Edge, ...]

    def skeleton(self, k_missing: int = 0) -> Skeleton:
        """The assumed skeleton, with ``k_missing`` edges stated as missing."""
        damage = {"kind": "missing", "k": k_missing} if k_missing else {"kind": "none", "k": 0}
        return Skeleton(len(self.names), oriented=set(self.edges), damage=damage)

    def observed_pairs(self) -> list[Edge]:
        """The 42 ordered pairs (cause, effect) of observed variables."""
        idx = [i for i, seen in enumerate(self.observed) if seen]
        return [(i, j) for i in idx for j in idx if i != j]


def load_panel() -> Panel:
    def rows(name):
        with (DATA / name).open(newline="") as f:
            return list(csv.DictReader(f))

    variables = rows("variables.csv")
    names = tuple(v["name"] for v in variables)
    X = np.array([[float(r[name]) for name in names] for r in rows("panel.csv")])
    edges = tuple((names.index(r["cause"]), names.index(r["effect"])) for r in rows("edges.csv"))
    return Panel(names, tuple(v["source"] == "observed" for v in variables), X, edges)


def fitted_system(panel: Panel) -> System:
    """The structural VAR fitted to the panel under the assumed skeleton, used as the truth of a simulation."""
    skel = panel.skeleton()
    fit = fit_equations(panel.X, [skeleton_terms(skel, j, 1) for j in range(skel.n)], 1)
    B = fit.B.copy()
    while companion_radius(B) >= 0.9:
        B[1:] *= 0.95
    return System(B, (fit.residuals ** 2).sum(axis=0) / np.maximum(fit.dof, 1), {e: 0 for e in panel.edges})
