"""Train the reliability flag on the calibration part and evaluate it once per lag order (needs scikit-learn).

A pair is missed when its true effect lies outside the final interval.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import folders, read_factors, write_csv
from stride.flag import FEATURES

GROUPS = {"19-30": (19, 30), "40": (40,), "80-150": (80, 150)}
CANDIDATES = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)),
              "boosting, depth 3, rate 0.1": lambda: boosting(3, 0.1), "boosting, depth 5, rate 0.05": lambda: boosting(5, 0.05),
              "boosting, depth 5, rate 0.1": lambda: boosting(5, 0.1)}
SELECTED = "boosting, depth 5, rate 0.05"


def boosting(depth, rate):
    return HistGradientBoostingClassifier(max_depth=depth, learning_rate=rate, max_iter=200, random_state=0)


def read_pairs(path, factor):
    """Features, label, topology, T and width of every non-null pair in the cells with a finite factor."""
    with np.load(path) as d:
        X, dist, n = d["X"], d["dist"], d["n_pairs"]
        unit, T = np.repeat(d["unit"], n), np.repeat(d["T"], n)
        c = np.repeat([factor["stride", int(t), str(k)] or np.nan for t, k in zip(d["T"], d["kind"])], n)
    keep = np.isfinite(c)
    X, dist, unit, T, c = (v[keep] for v in (X, dist, unit, T, c))
    estimate, half = X[:, FEATURES.index("estimate")], 2 * c * X[:, FEATURES.index("half")]
    X = np.column_stack([X, 2 * half, np.log1p(2 * half / (np.abs(estimate) + 1e-9)), np.abs(estimate) <= half, 2 * c])
    return {"X": X, "missed": dist > half, "unit": unit, "T": T, "width": 2 * half}


def auroc(score, label):
    n1 = int(label.sum())
    n0 = len(label) - n1
    return (rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cross_validate(job):
    """Mean AUROC of one candidate in five folds of topologies, on 40% of the calibration topologies."""
    name, X, y, unit = job
    return float(np.mean([auroc(CANDIDATES[name]().fit(X[a], y[a]).predict_proba(X[b])[:, 1], y[b])
                          for a, b in GroupKFold(5).split(X, y, unit)]))


def evaluate(job):
    """AUROC of the flag and of the negative width in one group, with topology-cluster bootstrap intervals."""
    p, group, scores, y, unit, n_boot = job
    members = [np.flatnonzero(unit == u) for u in np.unique(unit)]
    rng, boot = np.random.default_rng(0), []
    for _ in range(n_boot):
        i = np.concatenate([members[j] for j in rng.choice(len(members), len(members))])
        boot.append([auroc(s[i], y[i]) for s in scores])
    boot = np.array(boot)
    boot = np.column_stack([boot, boot[:, 0] - boot[:, 1]])
    value = [auroc(s, y) for s in scores]
    row = {"p": p, "T": group, "pairs": len(y), "missed": float(y.mean())}
    for name, v, b in zip(("flag", "width", "difference"), (*value, value[0] - value[1]), boot.T):
        row.update({name: float(v), f"{name}_lower": float(np.percentile(b, 2.5)), f"{name}_upper": float(np.percentile(b, 97.5))})
    return row


def main():
    ap = folders(__doc__)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--cross-validate", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()
    factor = {p: read_factors(a.results, f"main_p{p}") for p in (1, 2, 3)}
    train = [read_pairs(a.output / f"main_p{p}_calibration.npz", factor[p]) for p in (1, 2, 3)]
    X, y, unit = (np.concatenate([d[key] for d in train]) for key in ("X", "missed", "unit"))
    if a.cross_validate:
        ids = np.unique(unit)
        sub = np.isin(unit, np.random.default_rng(0).choice(ids, int(0.4 * len(ids)), replace=False))
        with ProcessPoolExecutor(4) as pool:
            cv = dict(zip(CANDIDATES, pool.map(cross_validate, [(name, X[sub], y[sub], unit[sub]) for name in CANDIDATES])))
        write_csv(a.results / "flag_selection.csv", [{"model": k, "auroc": v} for k, v in cv.items()])
        assert max(cv, key=cv.get) == SELECTED
    model = CANDIDATES[SELECTED]().fit(X, y)
    jobs = []
    for p, name in ((1, "flag_test"), (2, "main_p2_test"), (3, "main_p3_test")):
        d = read_pairs(a.output / f"{name}.npz", factor[p])
        flag = model.predict_proba(d["X"])[:, 1]
        for group, sizes in GROUPS.items():
            s = np.isin(d["T"], sizes)
            if s.any():
                jobs.append((p, group, (flag[s], -d["width"][s]), d["missed"][s], d["unit"][s], a.n_boot))
    with ProcessPoolExecutor(len(jobs)) as pool:
        write_csv(a.results / "flag.csv", list(pool.map(evaluate, jobs)))


if __name__ == "__main__":
    main()
