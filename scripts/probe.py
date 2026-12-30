"""Exploratory checks on the 100 design topologies: a calibrated plug-in, STRIDE without re-selection, misstated damage
counts, and how often intervals exclude zero (lag order one, T = 40 and 150)."""
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import folders, read_factors, write_csv
from stride.calibration import order_statistic, run_score
from stride.evaluation import PENALTY
from stride.generator import draw_system
from stride.method import TAU, plugin, rows_per_regressor, stride
from stride.simulation import H, N_BOOT, damaged_skeletons, non_null
from stride.skeleton import NO_DAMAGE
from stride.topology import load

SEED, SIZES, KINDS = 20261226, (40, 150), ("none", "missing", "reversed")
STATED = {"none stated": 0, "half": 0.5, "correct": 1, "double": 2}


def run_topology(job):
    """The true effects and, per run, the midpoint and half-width of every method (None for a failed fit)."""
    i, topology = job
    seed = SEED + 1000 * i
    system = draw_system(topology, 1, np.random.default_rng([seed, 0]))
    runs = []
    for T in SIZES:
        data = system.simulate(T, np.random.default_rng([seed, 2, T]))
        for cell, ((kind, rate), skel) in enumerate(damaged_skeletons(system, seed, KINDS).items()):
            k = skel.damage["k"]
            if kind != "none" and k == 0:
                continue
            res = {}

            def fit(name, method, s, tag, **options):
                r = method(data, s, 1, H, N_BOOT, np.random.default_rng([seed, 3, T, cell, tag]), **options)
                res[name] = ((r.lo + r.hi) / 2, (r.hi - r.lo) / 2) if r.ok else None

            fit("plugin", plugin, skel, 1)
            fit("stride", stride, skel, 2)
            if kind == "missing" and rows_per_regressor(skel, T, 1) < TAU:
                fit("no re-selection", stride, skel, 3, reselect=False)
            if kind != "none":
                for name in ("none stated", "half", "double"):
                    s = skel.copy()
                    s.damage = {**skel.damage, "k": math.floor(k * STATED[name] + 0.5)} if STATED[name] else dict(NO_DAMAGE)
                    fit(name, stride, s, 4 + len(res))
                res["correct"] = res["stride"]
            runs.append({"T": T, "kind": kind, "res": res})
    return system.true_effects(H), runs


def interval_score(dist, half, c):
    return float(np.mean(2 * c * half + PENALTY * np.maximum(dist - c * half, 0)))


class Table:
    """Runs of one method in one cell, grouped by topology."""

    def __init__(self, units, T, kind, method):
        self.runs = {}
        for i, (C, runs) in enumerate(units):
            pairs = non_null(C)
            rs = [r["res"][method] for r in runs if (r["T"], r["kind"]) == (T, kind) and method in r["res"]]
            if rs:
                self.runs[i] = [None if r is None else (np.abs(C - r[0])[pairs], r[1][pairs]) for r in rs]
        self.scores = np.array([max(math.inf if r is None else run_score(*r) for r in rs) for rs in self.runs.values()])

    def interval_scores(self, c):
        """Mean interval score of every topology; nan when all its fits failed or c is infinite."""
        if not math.isfinite(c):
            return np.full(len(self.runs), np.nan)
        return np.array([np.mean([interval_score(*r, c) for r in rs if r is not None] or [np.nan]) for rs in self.runs.values()])


def role_of_repair(units, rng):
    rows = []
    for T in SIZES:
        for kind in KINDS:
            tables = {m: Table(units, T, kind, m) for m in ("stride", "plugin", "no re-selection")}
            tables = {m: t for m, t in tables.items() if t.runs}
            factor = {m: order_statistic(t.scores) for m, t in tables.items()}
            score = {m: t.interval_scores(factor[m]) for m, t in tables.items()}
            for m, t in tables.items():
                diff = score[m] - score["stride"]
                boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
                known = m != "stride" and math.isfinite(factor[m])
                rows.append({"T": T, "damage": kind, "method": m, "factor": factor[m],
                             "infinite_scores": float(np.isinf(t.scores).mean()), "interval_score": float(score[m].mean()),
                             "minus_stride": float(diff.mean()) if known else "",
                             "diff_lower": float(np.quantile(boot, 0.025)) if known else "",
                             "diff_upper": float(np.quantile(boot, 0.975)) if known else ""})
    return rows


def misstated(units, factor):
    rows = []
    for T in SIZES:
        for kind in KINDS[1:]:
            for name in STATED:
                t = Table(units, T, kind, name)
                c = factor["stride", T, "none" if name == "none stated" else kind]
                rows.append({"T": T, "damage": kind, "stated": name, "share": float((t.scores <= c).mean()),
                             "interval_score": float(np.nanmean(t.interval_scores(c)))})
    return rows


def zero_excluded(units, factor):
    rows = []
    for T in SIZES:
        for kind in KINDS:
            for m in ("plugin", "stride"):
                c = 1.0 if m == "plugin" else factor["stride", T, kind]
                found = {"no_effect": [], "up_to_0.1": [], "right_sign": [], "wrong_sign": []}
                for C, runs in units:
                    size, off, large = np.abs(C), ~np.eye(len(C), dtype=bool), non_null(C)
                    for r in runs:
                        if (r["T"], r["kind"]) == (T, kind) and r["res"][m] is not None:
                            mid, half = r["res"][m]
                            excludes, same = np.abs(mid) > c * half, np.sign(mid) == np.sign(C)
                            found["no_effect"].append(excludes[off & (size == 0)])
                            found["up_to_0.1"].append(excludes[off & (size > 0) & ~large])
                            found["right_sign"].append((excludes & same)[large])
                            found["wrong_sign"].append((excludes & ~same)[large])
                rows.append({"T": T, "damage": kind, "method": m, **{k: float(np.concatenate(v).mean()) for k, v in found.items()}})
    return rows


def main():
    ap = folders(__doc__)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        units = list(pool.map(run_topology, enumerate(load("main", "design", a.limit))))
    factor = read_factors(a.results, "main_p1")
    write_csv(a.results / "probe_repair.csv", role_of_repair(units, np.random.default_rng(SEED)))
    write_csv(a.results / "probe_misstated.csv", misstated(units, factor))
    write_csv(a.results / "probe_zero.csv", zero_excluded(units, factor))


if __name__ == "__main__":
    main()
