"""Equation-by-equation least squares on a skeleton, and the recursive residual bootstrap."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .effects import cumulative, irf
from .skeleton import Skeleton

Term = tuple[int, int]  # (source node, lag)


def skeleton_terms(skel: Skeleton, j: int, p: int) -> list[Term]:
    """Regressors of equation j: own lags, lags of every adjacent node, contemporaneous assumed parents."""
    terms = [(j, lag) for lag in range(1, p + 1)]
    for pair in sorted(skel.pairs(), key=sorted):
        if j in pair:
            (i,) = pair - {j}
            terms += [(i, lag) for lag in range(1, p + 1)]
    return terms + sorted((u, 0) for u, v in skel.oriented if v == j)


def all_lag_terms(skel: Skeleton, j: int, p: int) -> list[Term]:
    """Regressors of equation j: lags of every node and the contemporaneous assumed parents."""
    terms = [(i, lag) for lag in range(1, p + 1) for i in range(skel.n)]
    return terms + sorted((u, 0) for u, v in skel.oriented if v == j)


@dataclass
class Fit:
    ok: bool
    B: np.ndarray           # (p + 1, n, n)
    intercept: np.ndarray   # (n,)
    residuals: np.ndarray   # (T - p, n)
    dof: np.ndarray         # residual degrees of freedom per equation
    terms: list[list[Term]]


def design(data: np.ndarray, terms: list[Term], p: int) -> np.ndarray:
    rows = np.arange(p, len(data))
    return np.column_stack([data[rows - lag, i] for i, lag in terms])


def fit_equations(data: np.ndarray, terms: list[list[Term]], p: int) -> Fit:
    """Least squares with an intercept. The fit fails when an equation has more regressors than rows allow."""
    T, n = data.shape
    m = T - p
    fit = Fit(True, np.zeros((p + 1, n, n)), np.zeros(n), np.zeros((m, n)), np.zeros(n), terms)
    for j in range(n):
        if len(terms[j]) + 2 > m:
            fit.ok = False
            continue
        X, y = design(data, terms[j], p), data[p:, j]
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        beta = np.linalg.lstsq(Xc, yc, rcond=None)[0]
        fit.intercept[j] = y_mean - x_mean @ beta
        for (i, lag), b in zip(terms[j], beta):
            fit.B[lag, j, i] = b
        fit.residuals[:, j] = yc - Xc @ beta
        fit.dof[j] = m - 1 - len(terms[j])
    return fit


def simulate_from_fit(fit: Fit, data: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One pseudo-series. Whole residual rows are resampled, after centring and a degrees-of-freedom correction."""
    T, n = data.shape
    p, m = fit.B.shape[0] - 1, len(fit.residuals)
    A = np.linalg.inv(np.eye(n) - fit.B[0])
    residuals = (fit.residuals - fit.residuals.mean(axis=0)) * np.sqrt(m / np.maximum(fit.dof, 1.0))
    draws = residuals[rng.integers(0, m, size=T - p)]
    x = np.zeros_like(data)
    x[:p] = data[:p]
    for t in range(p, T):
        acc = fit.intercept + draws[t - p]
        for k in range(1, p + 1):
            acc = acc + fit.B[k] @ x[t - k]
        x[t] = A @ acc
    return x


def bootstrap_effects(data: np.ndarray, fit: Fit, H: int, n_boot: int, rng: np.random.Generator,
                      refit: Callable[[np.ndarray], Fit] | None = None) -> np.ndarray:
    """C(H) on ``n_boot`` pseudo-series. ``refit`` maps a series to a fit; by default the same terms are refitted."""
    p = fit.B.shape[0] - 1
    refit = refit or (lambda x: fit_equations(x, fit.terms, p))
    out: list[np.ndarray] = []
    tries = 0
    while len(out) < n_boot and tries < 3 * n_boot:
        tries += 1
        fb = refit(simulate_from_fit(fit, data, rng))
        if fb.ok:
            out.append(cumulative(irf(fb.B, H), H))
    return np.array(out)


def too_few(draws: np.ndarray, n_boot: int) -> bool:
    return len(draws) < max(10, n_boot // 4)


def percentile_interval(draws: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.quantile(draws, (alpha / 2, 1 - alpha / 2), axis=0)
    return lo, hi
