"""The STRIDE interval, its variant without stated counts, and the residual-bootstrap plug-in.

Every method has the signature ``method(data, skel, p, H, n_boot, rng) -> IntervalResult`` and sees only the data, the
assumed skeleton and the damage stated with it. The interval returned is the raw one (c = 1); ``rescale`` applies the
calibrated factor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .effects import cumulative, irf
from .estimator import (Fit, Term, all_lag_terms, bootstrap_effects, design, fit_equations, percentile_interval,
                        skeleton_terms, too_few)
from .skeleton import Edge, Skeleton, creates_cycle, stated_counts

TAU = 6.6083          # rows per regressor below which lag blocks are opened selectively
OPEN_FACTOR = 3.0     # at least OPEN_FACTOR * k_missing pairs are opened
ALPHA_OPEN = 0.10     # every pair with a screening p-value below this level is opened
Q_REPAIR = 0.10       # Benjamini-Hochberg level for restoring contemporaneous edges
T_CRIT = 1.645        # |t| above which a contemporaneous edge is a candidate for reversal
ALPHA_GATE = 0.10     # variant without counts: level of the global test for missing edges
FLIP_PROB = 0.20      # variant without counts: probability of reversing a candidate edge


@dataclass
class IntervalResult:
    status: str                    # "ok", or the reason why there is no interval
    C: np.ndarray | None = None    # point estimate, C[j, i] for the effect of i on j
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    draws: np.ndarray | None = None  # effects on the bootstrap series, (draw, j, i)
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def joint_band(res: IntervalResult, share: float = 0.0, level: float = 0.90) -> IntervalResult:
    """Band C +- q * sd whose q bounds, on the bootstrap draws and with probability ``level``, the share of missed pairs.

    ``share=0`` is the sup-t band; ``share=0.1`` lets a tenth of the pairs lie outside (generalized familywise error).
    """
    if not res.ok:
        return res
    mean, sd = res.draws.mean(axis=0), res.draws.std(axis=0, ddof=1)
    use = ~np.eye(len(sd), dtype=bool) & (sd > 0)
    t = np.sort(np.abs(res.draws[:, use] - mean[use]) / sd[use], axis=1)[:, ::-1]
    q = float(np.quantile(t[:, math.floor(share * t.shape[1] + 1e-12)], level))
    return IntervalResult("ok", res.C, res.C - q * sd, res.C + q * sd, res.draws, {**res.info, "q": q})


def rescale(res: IntervalResult, c: float | None) -> IntervalResult:
    """Multiply the half-width by c about the midpoint. ``c=None`` or infinite means abstention."""
    if not res.ok:
        return res
    if c is None or not math.isfinite(c):
        return IntervalResult("abstain")
    mid, half = (res.lo + res.hi) / 2, (res.hi - res.lo) / 2
    return IntervalResult("ok", res.C, mid - c * half, mid + c * half, res.draws, {**res.info, "c": c})


def plugin(data, skel: Skeleton, p: int, H: int, n_boot: int, rng) -> IntervalResult:
    """Structural VAR on the assumed skeleton with a residual-bootstrap percentile interval."""
    fit = fit_equations(data, [skeleton_terms(skel, j, p) for j in range(skel.n)], p)
    if not fit.ok:
        return IntervalResult("underdetermined")
    draws = bootstrap_effects(data, fit, H, n_boot, rng)
    if too_few(draws, n_boot):
        return IntervalResult("bootstrap_failed")
    return IntervalResult("ok", cumulative(irf(fit.B, H), H), *percentile_interval(draws), draws)


# ---------------------------------------------------------------------------------------- step 1: screening

def normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def f_pvalue(F: float, k: int, dof: int) -> float:
    """Upper tail of F(k, dof) by a normal approximation of the cube root of F."""
    if not np.isfinite(F) or F <= 0:
        return 1.0
    a, b = 2 / (9 * k), 2 / (9 * max(dof, 1))
    r = F ** (1 / 3)
    return normal_sf(((1 - b) * r - (1 - a)) / math.sqrt(a + b * r * r))


def screen_pairs(data: np.ndarray, skel: Skeleton, p: int) -> list[tuple[float, int, int]]:
    """(p-value, u, v) of every non-adjacent pair, smallest first.

    Three tests in the structural equations of the skeleton are combined with a Sidak correction: the lag block of u
    in the equation of v, the lag block of v in the equation of u, and the correlation of the two residuals.
    Raises ValueError when an equation is underdetermined.
    """
    T, n = data.shape
    rows = np.arange(p, T)
    m = len(rows)
    lags = np.stack([data[rows - lag] for lag in range(1, p + 1)], axis=2)   # (m, n, p)
    residuals, dof = np.zeros((m, n)), np.zeros(n, dtype=int)
    block_p: dict[Edge, float] = {}                                          # (source, equation) -> p-value
    for j in range(n):
        X = np.column_stack([np.ones(m), design(data, skeleton_terms(skel, j, p), p)])
        if X.shape[1] + p + 2 > m:
            raise ValueError("underdetermined")
        Q, _ = np.linalg.qr(X)
        y = data[rows, j]
        r = y - Q @ (Q.T @ y)
        rss = float(r @ r)
        residuals[:, j], dof[j] = r, m - X.shape[1]
        sources = [u for u in range(n) if u != j and not skel.is_adjacent(u, j)]
        if not sources:
            continue
        L = lags[:, sources, :].reshape(m, -1)
        Z = (L - Q @ (Q.T @ L)).reshape(m, len(sources), p)
        ZtZ, Ztr = np.einsum("mcp,mcq->cpq", Z, Z), np.einsum("mcp,m->cp", Z, r)
        for c, u in enumerate(sources):
            try:
                gain = float(Ztr[c] @ np.linalg.solve(ZtZ[c], Ztr[c]))
            except np.linalg.LinAlgError:
                block_p[u, j] = 1.0
                continue
            d2 = dof[j] - p
            block_p[u, j] = f_pvalue((gain / p) / (max(rss - gain, 1e-12) / max(d2, 1)), p, d2)
    out = []
    for u in range(n):
        for v in range(u + 1, n):
            if skel.is_adjacent(u, v):
                continue
            ru, rv = residuals[:, u], residuals[:, v]
            norm = math.sqrt(float(ru @ ru) * float(rv @ rv))
            r = float(ru @ rv) / norm if norm > 0 else 0.0
            z = math.atanh(max(min(r, 0.999999), -0.999999)) * math.sqrt(max(min(dof[u], dof[v]) - 1, 1))
            smallest = min(block_p[u, v], block_p[v, u], 2 * normal_sf(abs(z)))
            out.append((1 - (1 - smallest) ** 3, u, v))
    return sorted(out)


def select_open(data, skel: Skeleton, p: int, k_missing: int) -> list[Edge]:
    """The non-adjacent pairs whose lag blocks are opened."""
    tests = screen_pairs(data, skel, p)
    significant = sum(1 for pv, _, _ in tests if pv < ALPHA_OPEN)
    K = min(len(tests), max(math.ceil(OPEN_FACTOR * k_missing), significant))
    return [(u, v) for _, u, v in tests[:K]]


# --------------------------------------------------------------------------- step 2: equations with opened lags

def opened_terms(skel: Skeleton, opened: list[Edge], j: int, p: int) -> list[Term]:
    """Terms of the skeleton plus the lag blocks of the opened pairs that touch j, without duplicates."""
    terms = skeleton_terms(skel, j, p)
    extra = sorted({i for u, v in opened for i, w in ((u, v), (v, u)) if w == j})
    lagged = [t for t in terms if t[1] > 0] + [(i, lag) for i in extra for lag in range(1, p + 1)]
    return list(dict.fromkeys(lagged + [t for t in terms if t[1] == 0]))


def rows_per_regressor(skel: Skeleton, T: int, p: int) -> float:
    """The ratio compared with TAU: rows per regressor when every lag of every node is included."""
    return (T - p) / (1 + skel.n * p + len(skel.oriented) / skel.n)


# ------------------------------------------------------------------------- steps 3 and 4: repair and reversal

def repair_candidates(residuals: np.ndarray, skel: Skeleton, cap: int) -> list[Edge]:
    """Non-adjacent pairs with correlated residuals (Benjamini-Hochberg), strongest first, at most ``cap``."""
    if cap <= 0:
        return []
    m, n = residuals.shape
    with np.errstate(divide="ignore", invalid="ignore"):      # an equation without residual degrees of freedom gives nan
        corr = np.corrcoef(residuals.T)

    def pvalue(r):
        z = math.atanh(max(min(r, 0.999999), -0.999999)) * math.sqrt(max(m - 3, 1))
        return math.erfc(abs(z) / math.sqrt(2))

    tests = sorted((pvalue(corr[u, v]), u, v) for u in range(n) for v in range(u + 1, n) if not skel.is_adjacent(u, v))
    keep = max((rank for rank, (pv, _, _) in enumerate(tests, 1) if pv <= Q_REPAIR * rank / len(tests)), default=0)
    return [(u, v) for _, u, v in tests[:keep]][:cap]


def reversal_pool(data, fit: Fit, k: int) -> list[Edge]:
    """Assumed contemporaneous edges with |t| > T_CRIT, or the k largest |t| when fewer than k pass."""
    p = fit.B.shape[0] - 1
    ranked = []
    for j, terms in enumerate(fit.terms):
        if not any(lag == 0 for _, lag in terms):
            continue
        X = np.column_stack([np.ones(len(data) - p), design(data, terms, p)])
        s2 = (fit.residuals[:, j] ** 2).sum() / max(fit.dof[j], 1.0)
        cov = s2 * np.linalg.pinv(X.T @ X)
        ranked += [(abs(fit.B[0, j, i]) / np.sqrt(cov[c + 1, c + 1]), (i, j))
                   for c, (i, lag) in enumerate(terms) if lag == 0]
    ranked.sort(reverse=True)
    significant = [e for t, e in ranked if t > T_CRIT]
    return significant if len(significant) >= k else [e for _, e in ranked[: max(k, 1)]]


def flip(skel: Skeleton, edge: Edge) -> bool:
    """Reverse an edge in place unless that closes a cycle; returns whether it was reversed."""
    u, v = edge
    trial = (skel.oriented - {(u, v)}) | {(v, u)}
    if creates_cycle(trial, skel.n):
        return False
    skel.oriented = trial
    return True


def reverse_k(skel: Skeleton, pool: list[Edge], k: int, rng) -> None:
    done = 0
    for idx in rng.permutation(len(pool)):
        if done == k:
            break
        done += flip(skel, pool[idx])


def restore(skel: Skeleton, pairs: list[Edge], rng) -> None:
    """Add the restored edges in place, each with a random direction that keeps the graph acyclic."""
    for u, v in pairs:
        first = (u, v) if rng.random() < 0.5 else (v, u)
        for e in (first, first[::-1]):
            if not creates_cycle(skel.oriented | {e}, skel.n):
                skel.oriented.add(e)
                break


# ------------------------------------------------------------------------------------------------ the procedure

def _interval(data, base: Skeleton, p, H, n_boot, rng, *, terms, select, reselect, cap, pool_of, draw, average):
    """Steps 2 to 5, shared by the two variants.

    terms(skel, opened)    regressors of every equation
    select(series)         pairs to open, or None when nothing is selected
    pool_of(fit)           edges that may be reversed
    draw(pairs, pool)      a skeleton with drawn reversals and restored edges
    average(pairs, pool)   whether the point estimate is the mean of the draws
    """
    try:
        opened = select(data)
    except ValueError:
        return IntervalResult("underdetermined")
    fit0 = fit_equations(data, terms(base, opened), p)
    if not fit0.ok:
        return IntervalResult("underdetermined")
    restored = repair_candidates(fit0.residuals, base, cap)
    pool = pool_of(fit0)
    fit = fit_equations(data, terms(draw(restored, pool), opened), p) if restored else fit0
    if not fit.ok:
        return IntervalResult("underdetermined")

    def refit(x):
        if not (opened is not None and reselect):
            return fit_equations(x, terms(draw(restored, pool), opened), p)
        try:                                            # repeat the selection on the pseudo-series
            op = select(x)
        except ValueError:
            op = opened
        f0 = fit_equations(x, terms(base, op), p)
        if not f0.ok:
            return f0
        again = repair_candidates(f0.residuals, base, cap)
        return fit_equations(x, terms(draw(again, pool), op), p) if again or pool else f0

    structural = opened is not None or bool(restored) or bool(pool)
    draws = bootstrap_effects(data, fit, H, n_boot, rng, refit if structural else None)
    if too_few(draws, n_boot):
        return IntervalResult("bootstrap_failed")
    C = draws.mean(axis=0) if average(restored, pool, opened) else cumulative(irf(fit.B, H), H)
    return IntervalResult("ok", C, *percentile_interval(draws), draws,
                          {"n_restored": len(restored), "n_opened": None if opened is None else len(opened),
                           "selective": opened is not None})


def stride(data, skel: Skeleton, p: int, H: int, n_boot: int, rng, *, reselect: bool = True) -> IntervalResult:
    """The STRIDE interval before calibration.

    The stated damage decides what is relaxed. Without stated missing or reversed edges the result is ``plugin``.
    ``reselect=False`` makes the selection once on the data instead of on every pseudo-series.
    """
    counts, n, T = stated_counts(skel.damage), skel.n, len(data)
    k_missing, k_reversed = counts["missing"], counts["reversed"]
    ratio = rows_per_regressor(skel, T, p)
    selective = k_missing > 0 and ratio < TAU

    def terms(s, opened):
        if selective:
            return [opened_terms(s, opened, j, p) for j in range(n)]
        return [(all_lag_terms if k_missing else skeleton_terms)(s, j, p) for j in range(n)]

    def draw(restored, pool):
        s = skel.copy()
        if k_reversed:
            reverse_k(s, pool, k_reversed, rng)
        restore(s, restored, rng)
        return s

    res = _interval(data, skel, p, H, n_boot, rng, terms=terms,
                    select=lambda x: select_open(x, skel, p, k_missing) if selective else None,
                    reselect=reselect, cap=k_missing,
                    pool_of=lambda fit: reversal_pool(data, fit, k_reversed) if k_reversed else [],
                    draw=draw, average=lambda restored, pool, opened: bool(restored or k_reversed) or opened is not None)
    res.info["ratio"] = ratio
    return res


def _missing_evidence(data, skel: Skeleton, p: int) -> tuple[float, int, int]:
    """Global p-value for missing edges, Benjamini-Hochberg count, and count from the share of large p-values."""
    try:
        pv = np.array([t[0] for t in screen_pairs(data, skel, p)])
    except (ValueError, np.linalg.LinAlgError):
        return 1.0, 0, 0
    if len(pv) == 0:
        return 1.0, 0, 0
    m = len(pv)
    passed = np.flatnonzero(pv <= 0.10 * np.arange(1, m + 1) / m)
    null_share = min(1.0, float((pv > 0.5).sum()) / (0.5 * m))
    return (float(1 - (1 - pv[0]) ** m), int(passed[-1]) + 1 if len(passed) else 0,
            int(np.floor(m * (1 - null_share) + 0.5)))


def stride_no_counts(data, skel: Skeleton, p: int, H: int, n_boot: int, rng) -> IntervalResult:
    """STRIDE without any stated count: the number of missing edges is estimated from the screening tests, and each
    significant contemporaneous edge is reversed with probability FLIP_PROB in every draw."""
    n = skel.n
    base = Skeleton(n, set(skel.oriented), set(skel.undetermined))       # the stated damage is dropped here
    p_global, n_bh, n_storey = _missing_evidence(data, base, p)
    is_open = p_global <= ALPHA_GATE

    def terms(s, opened):
        return [opened_terms(s, opened, j, p) if is_open else skeleton_terms(s, j, p) for j in range(n)]

    def draw(restored, pool):
        s = base.copy()
        for idx in rng.permutation(len(pool)):
            if rng.random() < FLIP_PROB:
                flip(s, pool[idx])
        restore(s, restored, rng)
        return s

    return _interval(data, base, p, H, n_boot, rng, terms=terms,
                     select=lambda x: select_open(x, base, p, max(n_bh, 1)) if is_open else None,
                     reselect=True, cap=max(n_bh, n_storey, 1) if is_open else 0,
                     pool_of=lambda fit: reversal_pool(data, fit, 0), draw=draw,
                     average=lambda restored, pool, opened: is_open)
