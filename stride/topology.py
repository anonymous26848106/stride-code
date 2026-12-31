"""Random causal graphs with 14 nodes and 21 edges, half Erdos-Renyi and half scale-free with hubs."""
from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "topologies"
N_EDGES = 21
NODES = ("npl", "car", "nim", "roe", "ldr", "provision", "zscore", "gdp", "cpi", "policy_rate",
         "price", "return", "volume", "value")
HUB_CANDIDATES = (7, 8, 9)   # hubs are drawn among the macroeconomic nodes
# order in which edges are sorted by the sampler: alphabetical order of the original variable names
SORT_RANK = {i: r for r, i in enumerate((1, 4, 2, 0, 5, 3, 6, 8, 7, 9, 10, 13, 12, 11))}
PROFILES = ("erdos_renyi", "scale_free_hub")

# name -> (seed, sizes of the parts)
SETS = {
    "main": (20261116, {"design": 100, "calibration": 550, "test": 550}),
    "recalibration": (20261227, {"design": 20, "calibration": 550, "test": 550}),
    "replication": (20261231, {"design": 20, "calibration": 550, "test": 550}),
    "flag": (20261115, {"design": 60, "calibration": 150, "test": 150}),
}


@dataclass(frozen=True)
class Topology:
    id: str
    part: str
    profile: str
    edges: tuple[tuple[int, int], ...]     # (u, v) stands for u -> v, indices into nodes
    nodes: tuple[str, ...] = NODES


def _n_v_structures(edges) -> int:
    linked = {frozenset(e) for e in edges}
    parents: dict[int, set[int]] = {}
    for u, v in edges:
        parents.setdefault(v, set()).add(u)
    return sum(frozenset(pair) not in linked for ps in parents.values() for pair in combinations(ps, 2))


def _connected(edges) -> bool:
    seen, stack = set(), [0]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack += [v if u == i else u for u, v in edges if i in (u, v)]
    return len(seen) == len(NODES)


def _sorted(edges):
    return tuple(sorted(edges, key=lambda e: (SORT_RANK[e[0]], SORT_RANK[e[1]])))


def sample_erdos_renyi(rng: random.Random):
    while True:
        order = list(range(len(NODES)))
        rng.shuffle(order)
        edges = _sorted(rng.sample(list(combinations(order, 2)), N_EDGES))
        if _connected(edges) and _n_v_structures(edges) >= 3:
            return edges


def sample_hub(rng: random.Random):
    while True:
        hubs = rng.sample(HUB_CANDIDATES, rng.choice([1, 2]))
        others = [i for i in range(len(NODES)) if i not in hubs]
        rng.shuffle(others)
        order = hubs + others
        edges = set()
        targets = order[1:]
        degree = rng.randint(4, min(6, len(targets)))
        edges |= {(hubs[0], t) for t in rng.sample(targets, degree)}
        if len(hubs) > 1:
            targets = order[2:]
            degree = rng.randint(3, min(5, len(targets)))
            edges |= {(hubs[1], t) for t in rng.sample(targets, degree)}
        out_degree = Counter(u for u, _ in edges)
        candidates = [e for e in combinations(order, 2) if e not in edges]
        while len(edges) < N_EDGES:              # preferential attachment on the out-degree of the source
            weights = [(out_degree[u] + 1) ** 1.5 for u, _ in candidates]
            e = rng.choices(candidates, weights=weights, k=1)[0]
            edges.add(e)
            out_degree[e[0]] += 1
            candidates.remove(e)
        edges = _sorted(edges)
        if _connected(edges) and _n_v_structures(edges) >= 3 and max(out_degree.values()) >= 4:
            return edges


def generate(name: str) -> list[Topology]:
    """Draw a topology set from its seed: distinct edge sets, split at random within each profile."""
    seed, parts = SETS[name]
    total = sum(parts.values())
    rng = random.Random(seed)
    graphs, seen = [], set()
    for profile, sampler in zip(PROFILES, (sample_erdos_renyi, sample_hub)):
        made = 0
        while made < total // 2:
            edges = sampler(rng)
            if edges not in seen:
                seen.add(edges)
                graphs.append((profile, edges))
                made += 1
    part_of = {}
    for profile in PROFILES:
        idx = [i for i, (q, _) in enumerate(graphs) if q == profile]
        rng.shuffle(idx)
        start = 0
        for part, size in parts.items():
            part_of.update({i: part for i in idx[start: start + size // 2]})
            start += size // 2
    order = list(range(total))
    rng.shuffle(order)
    return [Topology(f"syn_dag_{rank:03d}", part_of[i], *graphs[i]) for rank, i in enumerate(order)]


def save(name: str) -> Path:
    path = DATA / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.dumps({"id": t.id, "part": t.part, "profile": t.profile, "edges": t.edges}) for t in generate(name)]
    path.write_text('{"nodes": %s,\n "topologies": [\n%s\n]}\n' % (json.dumps(NODES), ",\n".join(rows)))
    return path


def load(name: str, part: str, limit: int | None = None) -> list[Topology]:
    """The topologies of one part, in the fixed order that also determines their random seeds."""
    rows = json.loads((DATA / f"{name}.json").read_text())["topologies"]
    out = [Topology(r["id"], r["part"], r["profile"], tuple(map(tuple, r["edges"]))) for r in rows if r["part"] == part]
    return out[:limit]


if __name__ == "__main__":
    for set_name in SETS:
        print("wrote", save(set_name))
