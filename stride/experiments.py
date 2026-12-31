"""The simulation runs behind the paper, and the storage of their raw output."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .simulation import Setting, run_unit
from .topology import load

REFERENCES = ("psel_union", "psel", "full_var", "tlp", "bvar")
SIZES = {1: (19, 30, 40, 80, 150), 2: (30, 40, 80, 150), 3: (40, 80, 150)}      # T by lag order p


@dataclass(frozen=True)
class Experiment:
    topologies: str
    part: str
    seed: int
    setting: Setting
    limit: int | None = None


def _experiments() -> dict[str, Experiment]:
    main, recal = 20761116, {"calibration": 20761227, "test": 40761227}
    out = {}
    for part in ("calibration", "test"):
        for p, sizes in SIZES.items():
            out[f"main_p{p}_{part}"] = Experiment("main", part, main, Setting(p, sizes, features=part == "calibration" or p > 1))
        n = {"calibration": 150, "test": 200}[part]
        compare = Setting(1, (40, 150), ("stride", *REFERENCES, "no_counts"))
        out[f"compare_{part}"] = Experiment("main", part, main, compare, n)
        for name, s in (("feedback", Setting(1, SIZES[1], feedback=True)), ("error10", Setting(1, SIZES[1], error_ratio=0.1)),
                        ("error30", Setting(1, SIZES[1], error_ratio=0.3))):
            out[f"{name}_{part}"] = Experiment("recalibration", part, recal[part], s)
        compare = Setting(1, (40, 150), ("stride", *REFERENCES), feedback=True)
        out[f"compare_feedback_{part}"] = Experiment("recalibration", part, recal[part], compare, n)
    for name, s in (("t4", Setting(1, SIZES[1], shocks="t4")), ("laplace", Setting(1, SIZES[1], shocks="laplace")),
                    ("error10", Setting(1, SIZES[1], error_ratio=0.1)), ("error30", Setting(1, SIZES[1], error_ratio=0.3))):
        out[f"departure_{name}_test"] = Experiment("main", "test", main, s)
    fresh = {"calibration": 20761231, "test": 40761231}
    for part in ("calibration", "test"):
        for p, sizes, s in ((1, SIZES[1], {"bands": ("stride", "plugin"), "methods": ("stride", "plugin", "no_reselection")}),
                            (2, (40, 80, 150), {"kinds": ("missing",), "methods": ("stride", "no_reselection")}),
                            (3, (80, 150), {"kinds": ("missing",), "methods": ("stride", "no_reselection")})):
            out[f"replication_p{p}_{part}"] = Experiment("replication", part, fresh[part], Setting(p, sizes, **s))
    out["flag_test"] = Experiment("flag", "test", 20761115, Setting(1, SIZES[1], features=True))
    return out


EXPERIMENTS = _experiments()


def _job(args):
    return run_unit(*args)


def run(name: str, workers: int = 10, limit: int | None = None, progress=lambda i, n: None) -> dict[str, np.ndarray]:
    """Run an experiment; the i-th topology of the part uses the seed ``seed + 1000 * i``."""
    e = EXPERIMENTS[name]
    topologies = load(e.topologies, e.part, min(x for x in (limit, e.limit, 10**9) if x is not None))
    jobs = [(t, e.seed + 1000 * i, e.setting) for i, t in enumerate(topologies)]
    units = []
    with ProcessPoolExecutor(workers) as pool:
        for i, records in enumerate(pool.map(_job, jobs)):
            units.append(records)
            progress(i + 1, len(jobs))
    return pack(units, [t.profile for t in topologies])


def pack(units: list[list[dict]], profiles: list[str]) -> dict[str, np.ndarray]:
    """Columns with one entry per run, and the values of all pairs concatenated in the order of the runs."""
    rows = [(i, r) for i, records in enumerate(units) for r in records]
    out = {"unit": np.array([i for i, _ in rows]), "profile": np.array(profiles), "n_pairs": np.array([len(r["dist"]) for _, r in rows])}
    out.update({key: np.array([r[key] for _, r in rows]) for key in ("T", "kind", "method", "ok")})
    out.update({key: np.concatenate([r[key] for _, r in rows]) for key in ("dist", "half", "X") if key in rows[0][1]})
    return out


def save(path: Path, data: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
