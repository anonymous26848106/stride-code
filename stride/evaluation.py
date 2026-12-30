"""Topology scores, covered shares and interval scores from the raw output of a simulation."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .calibration import calibrated_factor, clopper_pearson, run_score
from .skeleton import KINDS

PENALTY = 40.0      # 2 / 0.05, the penalty of the interval score at the 95% level


class Cell:
    """All runs of one method at one sample size and stated damage kind."""

    def __init__(self, units, ok, bounds, dist, half, profile):
        self.units = np.unique(units)                    # topologies that contribute a run to this cell
        self.profile = profile[self.units]
        self.dist, self.half = dist, half
        self.pair_unit = np.repeat(units, [b - a for a, b in bounds])
        starts = np.cumsum([0] + [b - a for a, b in bounds])
        run_scores = np.array([run_score(dist[a:b], half[a:b]) if good else np.inf
                               for good, a, b in zip(ok, starts[:-1], starts[1:])])
        self.scores = np.array([run_scores[units == u].max() for u in self.units])    # infinite when a fit failed

    @property
    def failed(self) -> float:
        return float(np.isinf(self.scores).mean())

    def covered(self, c: float) -> np.ndarray:
        return self.scores <= c

    def share(self, c: float) -> tuple[float, float, float]:
        k, n = int(self.covered(c).sum()), len(self.scores)
        return (k / n, *clopper_pearson(k, n))

    def coverage(self, c: float) -> float:
        return float((self.dist <= c * self.half).mean())

    def widths(self, c: float) -> np.ndarray:
        return 2 * c * self.half

    def interval_scores(self, c: float) -> np.ndarray:
        return self.widths(c) + PENALTY * np.maximum(self.dist - c * self.half, 0)

    def per_topology(self, values: np.ndarray) -> dict[int, float]:
        return {int(u): float(values[self.pair_unit == u].mean()) for u in np.unique(self.pair_unit)}


def load_cells(path: Path) -> dict[tuple[str, int, str], Cell]:
    """(method, T, kind) -> Cell."""
    with np.load(path) as d:
        unit, T, kind, method, ok, n = (d[k] for k in ("unit", "T", "kind", "method", "ok", "n_pairs"))
        dist, half, profile = d["dist"], d["half"], d["profile"]
    end = np.cumsum(n)
    out = {}
    for m in dict.fromkeys(method):
        for t in sorted(set(T[method == m])):
            for k in KINDS:
                idx = np.flatnonzero((method == m) & (T == t) & (kind == k))
                if len(idx):
                    bounds = [(end[i] - n[i], end[i]) for i in idx]
                    pick = np.concatenate([np.arange(a, b) for a, b in bounds])
                    out[str(m), int(t), k] = Cell(unit[idx], ok[idx], bounds, dist[pick], half[pick], profile)
    return out


def factors(cells) -> dict[tuple[str, int, str], float | None]:
    """Factors of all cells, rounded up to a multiple of 0.0005 for STRIDE and of 0.001 for the other methods."""
    return {key: calibrated_factor(cell.scores, 2000 if key[0] == "stride" else 1000) for key, cell in cells.items()}


def bootstrap_mean(x: np.ndarray, rng, n_boot: int = 1000) -> tuple[float, float]:
    """95% percentile interval of the mean of x under resampling of its entries (topologies)."""
    means = [rng.choice(x, len(x)).mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
