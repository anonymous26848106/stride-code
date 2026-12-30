"""Observable features of a single interval, used by the reliability flag (Table 5)."""
from __future__ import annotations

from collections import deque

import numpy as np

from .skeleton import Skeleton, stated_counts

FEATURES = ("estimate", "half", "ratio", "zero_inside", "log_T", "p", "k_missing", "k_extra", "k_reversed",
            "path", "path_length", "edge", "adjacent", "distance", "out_degree_cause",
            "in_degree_effect", "median_half_row", "median_half_column", "half_rank", "rows_per_regressor", "selective",
            "n_restored")
FAR = 99.0      # distance of unconnected nodes


def _distances(neighbours: list[list[int]]) -> np.ndarray:
    n = len(neighbours)
    out = np.full((n, n), np.inf)
    for s in range(n):
        out[s, s] = 0
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in neighbours[u]:
                if not np.isfinite(out[s, v]):
                    out[s, v] = out[s, u] + 1
                    queue.append(v)
    return out


def pair_features(res, skel: Skeleton, T: int, p: int, pairs: np.ndarray) -> np.ndarray:
    """One row per True entry (j, i) of ``pairs``, the effect of i on j, in row order. Only observable quantities.

    Path, path length, edge and the two degrees refer to the assumed graph in the direction from cause to effect.
    """
    n = skel.n
    half = (res.hi - res.lo) / 4          # the scale of the half-width is irrelevant for the tree model
    C, off = res.C, ~np.eye(n, dtype=bool)
    directed, linked = [[] for _ in range(n)], [[] for _ in range(n)]
    for u, v in sorted(skel.oriented):
        directed[u].append(v)
    for u, v in (sorted(q) for q in skel.pairs()):
        linked[u].append(v)
        linked[v].append(u)
    d_dir, d_any = _distances(directed), _distances(linked)
    out_degree = np.array([len(x) for x in directed])
    in_degree = np.bincount([v for _, v in skel.oriented], minlength=n)
    rank = np.zeros((n, n))
    rank[off] = half[off].argsort().argsort() / (off.sum() - 1)
    row = np.array([np.median(half[i][off[i]]) for i in range(n)])
    column = np.array([np.median(half[:, i][off[:, i]]) for i in range(n)])
    k = stated_counts(skel.damage)
    constant = (np.log(T), p, k["missing"], k["extra"], k["reversed"])
    ratio = res.info["ratio"]
    selective, n_restored = float(res.info.get("selective", False)), float(res.info.get("n_restored", 0))
    rows = []
    d_dir, d_any = (np.where(np.isfinite(d), d, FAR) for d in (d_dir, d_any))
    for j, i in np.argwhere(pairs):
        rows.append((C[j, i], half[j, i], abs(C[j, i]) / (half[j, i] + 1e-9), float(abs(C[j, i]) <= half[j, i]), *constant,
                     float(d_dir[i, j] < FAR), d_dir[i, j], float((i, j) in skel.oriented),
                     float(d_any[i, j] == 1), d_any[i, j], out_degree[i], in_degree[j], row[j], column[i], rank[j, i],
                     ratio, selective, n_restored))
    return np.array(rows, dtype=float).reshape(-1, len(FEATURES))
