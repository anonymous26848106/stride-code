"""Dynamic systems with known truth: a recursive structural VAR drawn on a given topology."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .effects import companion_radius, cumulative, irf
from .skeleton import Edge, Skeleton
from .topology import Topology

P_CONTEMPORANEOUS = 0.3
EDGE_COEF, OWN_COEF, SHOCK_VAR = (0.3, 0.8), (0.2, 0.6), (0.5, 1.5)
MAX_RADIUS, BURN_IN = 0.9, 200
# simulator with feedback and high persistence
OWN_COEF_FB, FEEDBACK_COEF, P_FEEDBACK, MAX_RADIUS_FB = (0.5, 0.9), (0.1, 0.5), 0.5, 0.95


@dataclass
class System:
    B: np.ndarray                # (p + 1, n, n), see effects.py
    shock_var: np.ndarray        # (n,)
    edge_lag: dict[Edge, int]    # lag of every topology edge

    @property
    def n(self) -> int:
        return self.B.shape[1]

    def true_effects(self, H: int) -> np.ndarray:
        return cumulative(irf(self.B, H), H)

    def true_skeleton(self) -> Skeleton:
        return Skeleton(self.n, oriented=set(self.edge_lag))

    def simulate(self, T: int, rng: np.random.Generator, shocks: str = "gaussian", error_ratio: float = 0.0) -> np.ndarray:
        """T observations after a burn-in. ``shocks`` is gaussian, t4 or laplace, each scaled to unit variance.
        ``error_ratio`` adds independent measurement error with that share of the variance of each column."""
        n, p = self.n, self.B.shape[0] - 1
        A, sd = np.linalg.inv(np.eye(n) - self.B[0]), np.sqrt(self.shock_var)
        draw = {"gaussian": lambda: rng.normal(size=n),
                "t4": lambda: rng.standard_t(4, size=n) / np.sqrt(2.0),
                "laplace": lambda: rng.laplace(0.0, 1.0 / np.sqrt(2.0), size=n)}[shocks]
        x = np.zeros((T + BURN_IN + p, n))
        for t in range(p, len(x)):
            acc = draw() * sd
            for k in range(1, p + 1):
                acc += self.B[k] @ x[t - k]
            x[t] = A @ acc
        x = x[p + BURN_IN:]
        if error_ratio:
            x = x + rng.normal(size=x.shape) * np.sqrt(error_ratio * x.var(axis=0))
        return x


def _shrink(B: np.ndarray, max_radius: float) -> None:
    while companion_radius(B) >= max_radius:
        B[1:] *= 0.95


def draw_system(topology: Topology, p: int, rng: np.random.Generator, feedback: bool = False) -> System:
    """Draw lags, coefficients and shock variances for the edges of a topology.

    With ``feedback``, own-lag coefficients are larger and every adjacent pair receives, with probability 0.5, a
    lag-one effect against the direction of its edge.
    """
    n = len(topology.nodes)
    B, edge_lag = np.zeros((p + 1, n, n)), {}
    for i, j in topology.edges:
        lag = 0 if rng.random() < P_CONTEMPORANEOUS else int(rng.integers(1, p + 1))
        B[lag, j, i] = rng.uniform(*EDGE_COEF) * rng.choice((-1.0, 1.0))
        edge_lag[i, j] = lag
    for j in range(n):
        B[1, j, j] = rng.uniform(*OWN_COEF)
    shock_var = rng.uniform(*SHOCK_VAR, size=n)
    if not feedback:
        _shrink(B, MAX_RADIUS)
        return System(B, shock_var, edge_lag)
    for j in range(n):
        B[1, j, j] = rng.uniform(*OWN_COEF_FB)
    for i, j in edge_lag:
        b = rng.uniform(*FEEDBACK_COEF) * rng.choice((-1.0, 1.0))
        if rng.random() < P_FEEDBACK:
            B[1, i, j] = b
    _shrink(B, MAX_RADIUS_FB)
    return System(B, shock_var, edge_lag)
