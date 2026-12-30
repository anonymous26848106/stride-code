"""Topology-level calibration: scores, the order-statistic factor and exact binomial intervals."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta as beta_distribution

BETA = 0.10          # share of the non-null effects of a system that may be missed
DELTA = 0.10         # share of the systems that may miss more than that
MAX_FACTOR = 5.0     # the procedure abstains above this factor


def run_score(dist: np.ndarray, half: np.ndarray, beta: float = BETA) -> float:
    """Smallest factor c for which at most floor(beta * m) of the m non-null effects fall outside mid +- c * half."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(half > 0, dist / half, np.where(dist > 0, np.inf, 0.0))
    m = len(ratio)
    allowed = math.floor(beta * m + 1e-12)
    return 0.0 if allowed >= m else float(np.sort(ratio)[::-1][allowed])


def order_statistic(scores, delta: float = DELTA) -> float:
    """The ceil((N + 1)(1 - delta))-th smallest score, infinite when there are too few topologies."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = math.ceil((len(s) + 1) * (1 - delta))
    return float(s[k - 1]) if k <= len(s) else math.inf


def calibrated_factor(scores, steps: int = 2000) -> float | None:
    """The factor, rounded up to a multiple of 1 / steps, or None when the procedure abstains."""
    c = order_statistic(scores)
    if not math.isfinite(c):
        return None
    c = math.ceil(c * steps) / steps
    return c if c <= MAX_FACTOR else None


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_distribution.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_distribution.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi
