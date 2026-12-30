"""Impulse responses of a recursive structural VAR and their cumulative sums.

Coefficients are stored as ``B[k, j, i]``, the effect of x_i at time t-k on x_j at time t, so that

    x_t = B[0] x_t + B[1] x_{t-1} + ... + B[p] x_{t-p} + e_t.
"""
from __future__ import annotations

import numpy as np


def irf(B: np.ndarray, H: int) -> np.ndarray:
    """``theta[h, j, i]``: change of x_j at t+h after a unit structural shock to x_i at t."""
    p, n = B.shape[0] - 1, B.shape[1]
    A = np.linalg.inv(np.eye(n) - B[0])
    theta = np.zeros((H + 1, n, n))
    theta[0] = A
    for h in range(1, H + 1):
        acc = np.zeros((n, n))
        for k in range(1, min(h, p) + 1):
            acc += B[k] @ theta[h - k]
        theta[h] = A @ acc
    return theta


def cumulative(theta: np.ndarray, H: int) -> np.ndarray:
    """C(H), the sum of theta(h) over h = 0..H, for every ordered pair (j, i)."""
    return theta[: H + 1].sum(axis=0)


def companion_radius(B: np.ndarray) -> float:
    """Spectral radius of the reduced-form companion matrix; the system is stationary when it is below 1."""
    p, n = B.shape[0] - 1, B.shape[1]
    A = np.linalg.inv(np.eye(n) - B[0])
    companion = np.zeros((n * p, n * p))
    companion[:n] = np.hstack([A @ B[k] for k in range(1, p + 1)])
    if p > 1:
        companion[n:, : n * (p - 1)] = np.eye(n * (p - 1))
    return float(np.max(np.abs(np.linalg.eigvals(companion))))
