"""Assumed skeletons, their stated damage, and the controlled damage used in the simulations.

A skeleton lists the adjacent pairs, with a direction where one is known. It carries no lags. The dictionary
``damage`` is what the user states about its errors: ``{"kind", "rate", "k"}`` for one kind of error, or the three
counts ``{"missing", "extra", "reversed"}``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Edge = tuple[int, int]
KINDS = ("none", "extra", "missing", "reversed")
NO_DAMAGE = {"kind": "none", "rate": 0.0, "k": 0}


@dataclass
class Skeleton:
    n: int
    oriented: set[Edge] = field(default_factory=set)              # (u, v) stands for u -> v
    undetermined: set[frozenset[int]] = field(default_factory=set)
    damage: dict = field(default_factory=lambda: dict(NO_DAMAGE))

    def pairs(self) -> set[frozenset[int]]:
        return {frozenset(e) for e in self.oriented} | set(self.undetermined)

    def is_adjacent(self, u: int, v: int) -> bool:
        return frozenset((u, v)) in self.pairs()

    def copy(self) -> "Skeleton":
        return Skeleton(self.n, set(self.oriented), set(self.undetermined), dict(self.damage))


def stated_counts(damage: dict) -> dict[str, int]:
    """Stated numbers of missing, extra and reversed edges."""
    if any(key in damage for key in ("missing", "extra", "reversed")):
        return {key: int(damage.get(key, 0)) for key in ("missing", "extra", "reversed")}
    kind, k = damage.get("kind", "none"), int(damage.get("k", 0))
    return {key: k if kind == key else 0 for key in ("missing", "extra", "reversed")}


def stated_kind(damage: dict) -> str:
    """The kind whose calibrated factor applies: missing takes precedence, then reversed, then extra."""
    counts = stated_counts(damage)
    return next((key for key in ("missing", "reversed", "extra") if counts[key] > 0), "none")


def creates_cycle(oriented: set[Edge], n: int) -> bool:
    children: list[list[int]] = [[] for _ in range(n)]
    indegree = [0] * n
    for u, v in oriented:
        children[u].append(v)
        indegree[v] += 1
    queue = [i for i in range(n) if indegree[i] == 0]
    seen = 0
    while queue:
        i = queue.pop()
        seen += 1
        for c in children[i]:
            indegree[c] -= 1
            if indegree[c] == 0:
                queue.append(c)
    return seen != n


def damage_skeleton(true: Skeleton, kind: str, rate: float, rng: np.random.Generator,
                    edge_lag: dict[Edge, int]) -> Skeleton:
    """A copy of the true skeleton with floor(rate * base + 0.5) damaged pairs.

    missing   delete edges (base: number of edges)
    extra     add non-adjacent pairs with a random direction, flipped if it would close a cycle (same base)
    reversed  flip contemporaneous edges, passing over flips that would close a cycle (base: contemporaneous edges)

    All random choices are drawn up front, so with the same seed a higher rate damages a superset of the pairs
    damaged at a lower rate.
    """
    out, n = true.copy(), true.n
    if kind == "none":
        return out
    if kind == "missing":
        pool = sorted(tuple(sorted(p)) for p in true.pairs())
        order = rng.permutation(len(pool))
        k = done = int(np.floor(rate * len(pool) + 0.5))
        for idx in order[:k]:
            u, v = pool[idx]
            out.oriented -= {(u, v), (v, u)}
    elif kind == "extra":
        present = true.pairs()
        pool = [(u, v) for u in range(n) for v in range(u + 1, n) if frozenset((u, v)) not in present]
        order = rng.permutation(len(pool))
        forward = rng.random(len(pool)) < 0.5
        k = done = int(np.floor(rate * len(present) + 0.5))
        for idx in order[:k]:
            u, v = pool[idx] if forward[idx] else pool[idx][::-1]
            out.oriented.add((v, u) if creates_cycle(out.oriented | {(u, v)}, n) else (u, v))
    elif kind == "reversed":
        pool = sorted(e for e in true.oriented if edge_lag[e] == 0)
        k = int(np.floor(rate * len(pool) + 0.5))
        done = 0
        for idx in rng.permutation(len(pool)):
            if done == k:
                break
            u, v = pool[idx]
            trial = (out.oriented - {(u, v)}) | {(v, u)}
            if not creates_cycle(trial, n):
                out.oriented = trial
                done += 1
    else:
        raise ValueError(f"unknown damage kind {kind!r}")
    out.damage = {"kind": kind, "rate": rate, "k": done}
    if done < k:
        out.damage["k_requested"] = k
    return out
