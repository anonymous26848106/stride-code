"""Second set of topologies: replication of the main test at lag order one, STRIDE without re-selection, and joint bands.

The factors of the replication come from the main study. All other factors are those of the calibration part of the new
set (scripts/calibrate.py)."""
import numpy as np

from common import folders, read_factors, write_csv
from stride.evaluation import load_cells
from stride.experiments import SIZES

N_BOOT, N_CELLS = 10_000, 9
BANDS = ("stride_sup_t", "stride_k_fwe", "plugin_sup_t", "plugin_k_fwe")


def topology_means(cell, c):
    return cell.per_topology(cell.interval_scores(c))


def paired(cell, c, base, c_base, rng, levels=(0.95,)):
    """Mean difference of the topology-mean interval scores, cell minus base, with topology bootstrap intervals."""
    a, b = topology_means(cell, c), topology_means(base, c_base)
    d = np.array([a[u] - b[u] for u in sorted(set(a) & set(b))])
    means = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(axis=1)
    out = {"minus_stride": float(d.mean())}
    for level in levels:
        lo, hi = np.quantile(means, ((1 - level) / 2, (1 + level) / 2))
        out |= {f"lower_{100 * level:.4g}": float(lo), f"upper_{100 * level:.4g}": float(hi)}
    return out


def summary(cell, c):
    share, lower, upper = cell.share(c)
    return {"share": share, "lower": lower, "upper": upper, "width": float(cell.widths(c).mean())}


def mean_score(cell, c):
    return float(np.mean(list(topology_means(cell, c).values())))


def replication(cells, factor):
    return [{"T": T, "damage": kind, "topologies": len(cell.scores), "factor": factor["stride", T, kind],
             **summary(cell, factor["stride", T, kind]), "interval_score": float(cell.interval_scores(factor["stride", T, kind]).mean())}
            for (method, T, kind), cell in cells.items() if method == "stride"]


def reselection(p, cells, factor, rng):
    rows = []
    for (method, T, kind), cell in cells.items():
        if method != "no_reselection":
            continue
        base, c, c_base = cells["stride", T, kind], factor[method, T, kind], factor["stride", T, kind]
        row = {"p": p, "T": T, "damage": kind, "factor_stride": c_base or "abstain", "factor_without": c or "abstain",
               "failed_stride": base.failed, "failed_without": cell.failed}
        if c and c_base:
            row |= {"share_stride": base.share(c_base)[0], "share_without": cell.share(c)[0], "score_stride": mean_score(base, c_base),
                    "score_without": mean_score(cell, c), **paired(cell, c, base, c_base, rng, (0.95, 1 - 0.05 / N_CELLS))}
        rows.append(row)
    return rows


def bands(cells, factor, rng):
    rows = []
    for (method, T, kind), cell in cells.items():
        if method == "no_reselection":
            continue
        c, base = factor[method, T, kind], cells["stride", T, kind]
        row = {"T": T, "damage": kind, "method": method, "failed": cell.failed, **{f"raw_{k}": v for k, v in summary(cell, 1.0).items()},
               "raw_at_level": cell.share(1.0)[2] >= 0.9, "raw_pair_coverage": cell.coverage(1.0), "factor": c or "abstain"}
        row |= dict.fromkeys(("share", "interval_score", "minus_stride", "lower_95", "upper_95"), "")
        if c:
            row |= {"share": cell.share(c)[0], "interval_score": mean_score(cell, c)}
            if method != "stride" and factor["stride", T, kind]:
                row |= paired(cell, c, base, factor["stride", T, kind], rng)
        rows.append(row)
    return sorted(rows, key=lambda r: r["T"])


def main():
    a = folders(__doc__).parse_args()
    rng = np.random.default_rng(20261231)
    cells = {p: load_cells(a.output / f"replication_p{p}_test.npz") for p in SIZES}
    new = {p: read_factors(a.results, f"replication_p{p}") for p in SIZES}
    rows = replication(cells[1], read_factors(a.results, "main_p1"))
    write_csv(a.results / "replication.csv", rows)
    print(f"replication: {sum(r['upper'] >= 0.9 for r in rows)} of {len(rows)} intervals reach 0.90, "
          f"smallest upper limit {min(r['upper'] for r in rows):.3f}, mean share {np.mean([r['share'] for r in rows]):.3f}")
    rows = [r for p in SIZES for r in reselection(p, cells[p], new[p], rng)]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(a.results / "reselection.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    write_csv(a.results / "bands.csv", bands(cells[1], new[1], rng))


if __name__ == "__main__":
    main()
