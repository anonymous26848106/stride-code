"""Sampling variability of the covered share, seed pairs and topology profiles (exploratory analyses of the main test).

Uses only results/topology_scores.csv.gz and results/factors.json, so it runs without any simulation.
"""
import csv
import gzip

import numpy as np
from scipy.stats import ks_2samp, spearmanr

from common import folders, read_factors, write_csv
from stride.calibration import MAX_FACTOR, clopper_pearson, order_statistic
from stride.experiments import SIZES
from stride.skeleton import KINDS
from stride.topology import PROFILES, load

N_DRAWS = 2000


def read_scores(path):
    """(run, T, damage) -> score per topology of the part, nan when the topology has no run in the cell."""
    out = {}
    with gzip.open(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["run"].startswith(("main_p", "replication_p1")) and r["method"] == "stride":
                key = r["run"], int(r["T"]), r["damage"]
                out.setdefault(key, np.full(550, np.nan))[int(r["topology"])] = float(r["score"])
    return out


def finite(x):
    return x[~np.isnan(x)]


def low(scores, c):
    """Whether the exact interval of the covered share stays below 0.90."""
    return clopper_pearson(int((scores <= c).sum()), len(scores))[1] < 0.90


def replication(scores, main_calibration):
    """Is the covered share of the replication lower at one sample size than new splits of the topologies explain?

    The calibration part of the main set and the test part of the replication set are pooled and split again within each
    profile. Statistics: the mean covered share per sample size, and its minimum over the sample sizes."""
    rng = np.random.default_rng(1)
    profile = np.array([t.profile for t in main_calibration + load("replication", "test")])
    n, sizes = len(main_calibration), SIZES[1]
    S = {(T, k): np.concatenate((scores["main_p1_calibration", T, k], scores["replication_p1_test", T, k])) for T in sizes for k in KINDS}

    def shares(cal, test):
        return np.array([np.mean([(finite(S[T, k][test]) <= order_statistic(finite(S[T, k][cal]))).mean() for k in KINDS]) for T in sizes])

    observed = shares(np.arange(n), np.arange(n, len(profile)))
    null = []
    for _ in range(N_DRAWS):
        parts = [(q[: n // 2], q[n // 2:]) for q in (rng.permutation(np.flatnonzero(profile == name)) for name in PROFILES)]
        null.append(shares(*(np.concatenate(x) for x in zip(*parts))))
    null = np.array(null)
    rows = [{"T": T, "mean_share": float(o), "prob_as_low": float(np.mean(null[:, i] <= o + 1e-12))} for i, (T, o) in enumerate(zip(sizes, observed))]
    return rows + [{"T": "lowest", "mean_share": float(observed.min()), "prob_as_low": float(np.mean(null.min(axis=1) <= observed.min() + 1e-12))}]


def main():
    a = folders(__doc__).parse_args()
    scores = read_scores(a.results / "topology_scores.csv.gz")
    calibration, test = load("main", "calibration"), load("main", "test")
    ids = np.array([t.id for t in calibration + test])
    profile = np.array([t.profile for t in calibration + test])
    by_id, n = np.argsort(ids), len(calibration)
    rng_count, rng_mean = np.random.default_rng(20261120), np.random.default_rng(20261226)
    summary, cells, correlations = [], [], []
    for p, sizes in SIZES.items():
        factor = read_factors(a.results, f"main_p{p}")
        keys = [(T, k) for T in sizes for k in KINDS]
        both = {key: (scores[f"main_p{p}_calibration", *key], scores[f"main_p{p}_test", *key]) for key in keys}
        for key, (x, y) in both.items():                   # topologies i of the two parts share their random seeds
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 30:
                correlations.append(float(spearmanr(x[ok], y[ok])[0]))
        keys = [key for key in keys if factor["stride", *key] is not None]
        S = np.array([np.concatenate(both[key]) for key in keys])
        c = np.array([factor["stride", *key] for key in keys])
        rows = []
        for (T, kind), s, f in zip(keys, S, c):
            x, y = finite(s[:n]), finite(s[n:])
            row = {"p": p, "T": T, "damage": kind, "share": float((y <= f).mean()), "below": low(y, f),
                   "ks_p": float(ks_2samp(x[np.isfinite(x)], y[np.isfinite(y)]).pvalue)}
            pair_out = [s[n + i] <= order_statistic(finite(np.delete(s[:n], i)))
                        for i in range(n) if not np.isnan(s[n + i])]
            row["share_pair_left_out"] = float(np.mean(pair_out))
            for q in PROFILES:
                of = profile == q
                own = order_statistic(finite(np.where(of, s, np.nan)[:n]))
                z = finite(np.where(of, s, np.nan)[n:])
                row.update({f"share_{q}": float((z <= f).mean()), f"own_factor_ratio_{q}": own / f,
                            f"share_{q}_own_factor": float((z <= own).mean())})
            rows.append(row)
        cells += rows
        # the new splits below use factors that are not rounded up, so the observed mean is compared without rounding too
        mean = float(np.mean([(finite(s[n:]) <= order_statistic(finite(s[:n]))).mean() for s in S]))

        # number of cells below 0.90 when the split into calibration and test is drawn again
        count = []
        for _ in range(N_DRAWS):
            perm = rng_count.permutation(len(ids))
            new_cal, new_test = by_id[perm[:n]], by_id[perm[n:]]
            count.append(sum(low(finite(s[new_test]), order_statistic(finite(s[new_cal]))) for s in S))
        # mean covered share: bootstrap over test topologies, then new splits within each profile
        hit = np.where(np.isnan(S[:, n:]), np.nan, S[:, n:] <= c[:, None])
        boot = [np.nanmean(hit[:, rng_mean.integers(0, n, n)], axis=1).mean() for _ in range(N_DRAWS)]
        null = []
        for _ in range(N_DRAWS):
            parts = [(q[: n // 2], q[n // 2:]) for q in (rng_mean.permutation(np.flatnonzero(profile == name)) for name in PROFILES)]
            new_cal, new_test = (np.concatenate(x) for x in zip(*parts))
            null.append(np.mean([(finite(s[new_test]) <= order_statistic(finite(s[new_cal]))).mean() for s in S]))
        observed = sum(r["below"] for r in rows)
        summary.append({"p": p, "cells": len(rows), "below": observed, "below_expected": float(np.mean(count)),
                        "prob_at_least": float(np.mean(np.array(count) >= observed)),
                        "mean_share": float(np.mean([r["share"] for r in rows])), "mean_share_unrounded": mean,
                        "mean_share_se": float(np.std(boot)),
                        "prob_mean_as_low": float(np.mean(np.array(null) <= mean + 1e-12)),
                        "mean_share_pair_left_out": float(np.mean([r["share_pair_left_out"] for r in rows])),
                        "min_ks_p": min(r["ks_p"] for r in rows)})
    assert all(f <= MAX_FACTOR for f in c)
    write_csv(a.results / "sampling_cells.csv", cells)
    write_csv(a.results / "sampling.csv", summary)
    average = lambda key: float(np.mean([r[key] for r in cells]))  # noqa: E731
    write_csv(a.results / "profiles.csv", [{"profile": q, "share": average(f"share_{q}"),
                                            "own_factor_ratio": average(f"own_factor_ratio_{q}"),
                                            "share_own_factor": average(f"share_{q}_own_factor")} for q in PROFILES])
    write_csv(a.results / "seed_pairs.csv", [{"cells": len(correlations), "mean_spearman": float(np.mean(correlations)),
                                              "min": min(correlations), "max": max(correlations)}])
    write_csv(a.results / "replication_sampling.csv", replication(scores, calibration))


if __name__ == "__main__":
    main()
