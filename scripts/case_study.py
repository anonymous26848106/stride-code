"""Case study: a macro-financial panel of 14 variables and 19 quarters (illustrative and exploratory).

The seven banking variables are simulated, and there is no causal ground truth: no accuracy is reported on the panel.
Matrices of effects are indexed [effect, cause]; pairs are written (cause, effect).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import folders, read_factors, write_csv
from stride.effects import cumulative, irf
from stride.estimator import fit_equations, skeleton_terms
from stride.experiments import SIZES
from stride.method import plugin, rescale, stride
from stride.panel import fitted_system, load_panel
from stride.simulation import H, N_BOOT, TAU_EFFECT, non_null
from stride.skeleton import Skeleton, creates_cycle, damage_skeleton, stated_kind

PAIRS = (("policy_rate", "return"), ("policy_rate", "value"), ("policy_rate", "gdp"), ("policy_rate", "cpi"), ("cpi", "volume"),
         ("policy_rate", "npl"), ("policy_rate", "roe"), ("cpi", "roe"), ("gdp", "car"), ("ldr", "npl"))   # chosen in advance
STATED = {"none": 0, "4 missing": 4, "11 missing": 11}
N_SEEDS = 5


def intervals(panel, method, k_missing, factor, seed):
    """Medians over the bootstrap seeds of the estimate and the bounds, and whether any seed excludes zero."""
    skel = panel.skeleton(k_missing)
    res = [method(panel.X, skel, 1, H, N_BOOT, np.random.default_rng([*seed, s])) for s in range(N_SEEDS)]
    if method is stride:
        res = [rescale(r, factor["stride", 19, stated_kind(skel.damage)]) for r in res]
    C, lo, hi = (np.median([getattr(r, key) for r in res], axis=0) for key in ("C", "lo", "hi"))
    return C, lo, hi, np.any([(r.lo > 0) | (r.hi < 0) for r in res], axis=0)


def chosen_pairs(panel, factor):
    rows = []
    for stated, k in STATED.items():
        C, lo, hi, excludes = intervals(panel, stride, k, factor, (20261115,))
        for cause, effect in PAIRS:
            i, j = panel.names.index(cause), panel.names.index(effect)
            rows.append({"cause": cause, "effect": effect, "stated": stated,
                         "data": "observed" if panel.observed[i] and panel.observed[j] else "illustrative", "estimate": float(C[j, i]), "lower": float(lo[j, i]), "upper": float(hi[j, i]),
                         "excludes_zero_in_a_seed": bool(excludes[j, i])})
    return sorted(rows, key=lambda r: PAIRS.index((r["cause"], r["effect"])))


def all_observed_pairs(panel, factor):
    rows = []
    for method, stated, k in ((plugin, "none", 0), *((stride, s, k) for s, k in STATED.items())):
        C, lo, hi, _ = intervals(panel, method, k, factor, (20261120, 1))
        rows += [{"method": method.__name__, "stated": stated, "cause": panel.names[i], "effect": panel.names[j],
                  "estimate": float(C[j, i]), "lower": float(lo[j, i]), "upper": float(hi[j, i]),
                  "excludes_zero": bool(lo[j, i] > 0 or hi[j, i] < 0)}
                 for i, j in panel.observed_pairs()]
    return rows


def influential_edges(panel):
    """Change of the plug-in estimates of the observed pairs when one assumed edge is dropped or reversed."""
    effect, cause = np.array(panel.observed_pairs()).T[::-1]

    def estimates(edges):
        skel = Skeleton(len(panel.names), oriented=set(edges))
        fit = fit_equations(panel.X, [skeleton_terms(skel, j, 1) for j in range(skel.n)], 1)
        return cumulative(irf(fit.B, H), H)[effect, cause] if fit.ok else None

    base, rows = estimates(panel.edges), []
    for u, v in sorted(panel.edges):
        rest = set(panel.edges) - {(u, v)}
        for change, edges in (("drop", rest), ("reverse", rest | {(v, u)})):
            new = None if creates_cycle(edges, len(panel.names)) else estimates(edges)
            if new is None:
                continue
            size = np.abs(new - base)
            k = int(size.argmax())
            rows.append({"cause": panel.names[u], "effect": panel.names[v], "change": change,
                         "simulated_end": not (panel.observed[u] and panel.observed[v]),
                         "max_change": float(size.max()), "effects_moved": int((size > 0.1).sum()),
                         "sign_flips": int(((np.abs(base) > 0.1) & (np.sign(new) != np.sign(base))).sum()),
                         "most_affected": f"{panel.names[cause[k]]} -> {panel.names[effect[k]]}"})
    return sorted(rows, key=lambda r: -r["max_change"])


def simulate_panel(job):
    """One series of length T from the system fitted to the panel: both methods, for the given stated damage levels."""
    T, s, levels, streams, factor = job
    panel = load_panel()
    system = fitted_system(panel)
    C, true = system.true_effects(H), system.true_skeleton()
    data = system.simulate(T, np.random.default_rng([*streams[0], s]))
    observed = np.zeros_like(C, dtype=bool)
    for i, j in panel.observed_pairs():
        observed[j, i] = True
    out = []
    for k, (kind, rate) in enumerate(levels):
        skel = true if kind == "none" else damage_skeleton(true, kind, rate, np.random.default_rng([*streams[1], s, k]), system.edge_lag)
        for method in (plugin, stride):
            res = method(data, skel.copy(), 1, H, N_BOOT, np.random.default_rng([*streams[2], s, k]))
            if method is stride:
                res = rescale(res, factor["stride", T, stated_kind(skel.damage)])
            row = {"T": T, "missing": skel.damage["k"], "method": method.__name__, "ok": res.ok}
            if res.ok:
                covers, side = (res.lo <= C) & (C <= res.hi), np.where(res.lo > 0, 1, np.where(res.hi < 0, -1, 0))
                row.update({name: {"right": side[sel] == np.sign(C[sel]), "wrong": side[sel] == -np.sign(C[sel]),
                                   "covers": covers[sel]}
                            for name, sel in (("observed", non_null(C) & observed), ("all", non_null(C)))},
                           width=float(np.median((res.hi - res.lo)[non_null(C)])))
            out.append(row)
    return out


def groups(rows):
    for key in dict.fromkeys((r["T"], r["missing"], r["method"]) for r in rows):
        yield dict(zip(("T", "missing", "method"), key)), [r for r in rows if (r["T"], r["missing"], r["method"]) == key]


def sign_recovery(rows):
    out = []
    for head, rs in groups(rows):
        ok = [r["observed"] for r in rs if r["ok"]]
        out.append({**head, "fits": len(ok), "right_sign": float(np.mean([r["right"] for r in ok])),
                    "wrong_sign": float(np.mean([r["wrong"] for r in ok])),
                    "pair_coverage": float(np.mean([r["covers"] for r in ok]))})
    return out


def short_series(rows):
    """All non-null pairs at T = 19. A failed fit counts as a system that is not covered. Widths are medians within a series."""
    out = []
    for head, rs in groups(rows):
        ok = [r for r in rs if r["ok"]]
        width = [r["width"] for r in ok]
        out.append({**head, "failed": 1 - len(ok) / len(rs),
                    "share": sum((~r["all"]["covers"]).mean() <= 0.1 for r in ok) / len(rs),
                    "pair_coverage": float(np.mean([r["all"]["covers"] for r in ok])),
                    "median_width": float(np.median(width)), "mean_width": float(np.mean(width))})
    return out


def main():
    ap = folders(__doc__)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--series", type=int, default=200, help="simulated series per T; twice as many for the study at T = 19")
    a = ap.parse_args()
    panel, factor = load_panel(), read_factors(a.results, "main_p1")
    write_csv(a.results / "panel_pairs.csv", chosen_pairs(panel, factor))
    write_csv(a.results / "panel_observed.csv", all_observed_pairs(panel, factor))
    write_csv(a.results / "panel_edges.csv", influential_edges(panel))
    print("observed non-null pairs of the fitted system:",
          sum(abs(fitted_system(panel).true_effects(H)[j, i]) > TAU_EFFECT for i, j in panel.observed_pairs()))
    levels = (("none", 0.0), ("missing", 0.2), ("missing", 0.5))
    power = [(T, s, levels[:2], [(20261120, x, T) for x in (3, 4, 5)], factor) for T in SIZES[1] for s in range(a.series)]
    short = [(19, s, levels, [(20261115, x) for x in (9, 10, 11)], factor) for s in range(2 * a.series)]
    with ProcessPoolExecutor(a.workers) as pool:
        write_csv(a.results / "panel_power.csv", sign_recovery([r for rs in pool.map(simulate_panel, power, chunksize=4) for r in rs]))
        write_csv(a.results / "panel_short.csv", short_series([r for rs in pool.map(simulate_panel, short, chunksize=4) for r in rs]))


if __name__ == "__main__":
    main()
