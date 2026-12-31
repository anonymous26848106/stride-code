"""Tables of the main test, the comparison, the departures and the recalibration, from output/ and results/factors.json."""
import csv
import gzip
import io

import numpy as np

from common import folders, read_factors, write_csv
from stride.evaluation import bootstrap_mean, load_cells
from stride.experiments import REFERENCES
from stride.skeleton import KINDS


def cell_rows(cells, factor, **extra):
    """One row per cell: the share of covered topologies, and coverage, width and score averaged over all pairs."""
    rows = []
    for (method, T, kind), cell in cells.items():
        c = factor[method, T, kind]
        row = {**extra, "T": T, "damage": kind, "topologies": len(cell.scores), "failed": cell.failed, "factor": c}
        names = ("share", "lower", "upper", "share_uncalibrated", "pair_coverage", "width", "interval_score")
        if c is None:
            row.update(dict.fromkeys(names, ""), factor="abstain")
        else:
            row.update(zip(names, (*cell.share(c), cell.share(1.0)[0], cell.coverage(c), float(cell.widths(c).mean()),
                                   float(cell.interval_scores(c).mean()))))
        rows.append(row)
    return rows


def comparison(cells, factor):
    """Scores averaged within topologies first, and paired differences to STRIDE with a topology bootstrap."""
    rows, by_topology = [], {}
    for (method, T, kind), cell in cells.items():
        c = factor[method, T, kind]
        if c is None:
            continue
        by_topology[method, T, kind] = cell.per_topology(cell.interval_scores(c))
        share, lower, upper = cell.share(c)
        rows.append({"T": T, "damage": kind, "method": method, "factor": c, "share": share, "lower": lower, "upper": upper,
                     "at_level": upper >= 0.9, "pair_coverage": cell.coverage(c),
                     "width": float(np.mean(list(cell.per_topology(cell.widths(c)).values()))),
                     "interval_score": float(np.mean(list(by_topology[method, T, kind].values())))})
    rows.sort(key=lambda r: (r["T"], KINDS.index(r["damage"])))
    for r in rows:
        r.update(minus_stride="", diff_lower="", diff_upper="")
    for group in (REFERENCES, ("no_counts",)):
        rng = np.random.default_rng(0)
        for r in (r for r in rows if r["method"] in group):
            base, other = (by_topology[m, r["T"], r["damage"]] for m in ("stride", r["method"]))
            d = np.array([other[u] - base[u] for u in sorted(set(base) & set(other))])
            r.update(zip(("minus_stride", "diff_lower", "diff_upper"), (float(d.mean()), *bootstrap_mean(d, rng))))
    return rows


def by_size(rows, sizes):
    """Covered share averaged over damage kinds, over all cells and per T."""
    mean = lambda sel: float(np.mean([r["share"] for r in sel]))  # noqa: E731
    return {"all": mean(rows), **{f"T={T}": mean([r for r in rows if r["T"] == T]) for T in sizes}}


def topology_scores(path, cells_by_run):
    """One line per topology and cell, so that every covered share can be recomputed without the simulations."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as raw, io.TextIOWrapper(raw, newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("run", "method", "T", "damage", "topology", "profile", "score"))
        for run, cells in cells_by_run.items():
            for (method, T, kind), cell in cells.items():
                w.writerows((run, method, T, kind, u, q, f"{s:.6g}") for u, q, s in zip(cell.units, cell.profile, cell.scores))
    print("wrote", path)


def main():
    a = folders(__doc__).parse_args()
    load = lambda name: load_cells(a.output / f"{name}.npz")  # noqa: E731
    runs, rows = {}, []
    for p in (1, 2, 3):
        runs[f"main_p{p}_calibration"], runs[f"main_p{p}_test"] = load(f"main_p{p}_calibration"), load(f"main_p{p}_test")
        rows += cell_rows(runs[f"main_p{p}_test"], read_factors(a.results, f"main_p{p}"), p=p)
    write_csv(a.results / "main_test.csv", rows)

    main_1 = read_factors(a.results, "main_p1")
    sizes = sorted({T for _, T, _ in main_1})
    summary = [{"setting": "gaussian", **by_size([r for r in rows if r["p"] == 1], sizes)}]
    for name in ("t4", "laplace", "error10", "error30"):
        runs[f"departure_{name}_test"] = load(f"departure_{name}_test")
        summary.append({"setting": name, **by_size(cell_rows(runs[f"departure_{name}_test"], main_1), sizes)})
    write_csv(a.results / "departures.csv", summary)

    detail, summary = [], []
    own = {name: read_factors(a.results, name) for name in ("feedback", "error10", "error30")}
    for name in own:
        runs[f"{name}_calibration"], runs[f"{name}_test"] = load(f"{name}_calibration"), load(f"{name}_test")
    for name, source, factor in (("feedback", "main", main_1), ("feedback", "feedback", own["feedback"]),
                                 ("error10", "error10", own["error10"]), ("error30", "error30", own["error30"]),
                                 ("error10", "error30", own["error30"]), ("error30", "error10", own["error10"])):
        r = cell_rows(runs[f"{name}_test"], factor, setting=name, factors_from=source)
        detail += r
        summary.append({"setting": name, "factors_from": source, **by_size(r, sizes)})
    write_csv(a.results / "recalibration_cells.csv", detail)
    write_csv(a.results / "recalibration.csv", summary)

    for name in ("compare", "compare_feedback"):
        runs[f"{name}_calibration"], runs[f"{name}_test"] = load(f"{name}_calibration"), load(f"{name}_test")
        write_csv(a.results / f"{name}.csv", comparison(runs[f"{name}_test"], read_factors(a.results, name)))
    for p in (1, 2, 3):
        runs[f"replication_p{p}_calibration"], runs[f"replication_p{p}_test"] = (load(f"replication_p{p}_{part}") for part in ("calibration", "test"))
    topology_scores(a.results / "topology_scores.csv.gz", runs)


if __name__ == "__main__":
    main()
