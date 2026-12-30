"""Reference methods of the comparison at the same guarantee level, adapted to an SVAR with a given skeleton.

They have the same signature as ``stride`` and do not use the stated damage.
"""
from __future__ import annotations

import hashlib
import json
import math
from statistics import NormalDist

import numpy as np

from .effects import cumulative, irf
from .estimator import (all_lag_terms, bootstrap_effects, design, fit_equations, percentile_interval, skeleton_terms,
                        too_few)
from .method import IntervalResult, f_pvalue, normal_sf, plugin
from .skeleton import Skeleton, creates_cycle


def _content_rng(label: str, data, skel: Skeleton, p: int, H: int, n_boot: int, **extra) -> np.random.Generator:
    """A generator seeded by the input itself, so a method gives the same interval whenever it sees the same input.
    ``label`` separates the streams of the methods; changing it changes the draws."""
    record = {"o": sorted(map(list, skel.oriented)), "u": sorted(sorted(q) for q in skel.undetermined),
              "n": skel.n, "p": p, "H": H, "B": n_boot, **extra}
    h = hashlib.sha256(label.encode())
    h.update(np.ascontiguousarray(data, dtype=float).tobytes())
    h.update(json.dumps(record, sort_keys=True).encode())
    return np.random.default_rng(int.from_bytes(h.digest()[:8], "little"))


def full_var(data, skel: Skeleton, p: int, H: int, n_boot: int, rng) -> IntervalResult:
    """Full VAR: lags of every node in every equation plus the contemporaneous assumed parents."""
    fit = fit_equations(data, [all_lag_terms(skel, j, p) for j in range(skel.n)], p)
    if not fit.ok:
        return IntervalResult("underdetermined")
    draws = bootstrap_effects(data, fit, H, n_boot, rng)
    if too_few(draws, n_boot):
        return IntervalResult("bootstrap_failed")
    return IntervalResult("ok", cumulative(irf(fit.B, H), H), *percentile_interval(draws))


# ------------------------------------------------------------------------------------------- BVAR-Minnesota

def _ar_scale(x: np.ndarray, p: int) -> float:
    """Residual standard deviation of a univariate autoregression of order p."""
    X = np.column_stack([np.ones(len(x) - p)] + [x[p - k: len(x) - k] for k in range(1, p + 1)])
    y = x[p:]
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.sqrt(r @ r / max(len(y) - p - 1, 1)))


def _log_gamma_prior(x: float, mode: float = 0.2, sd: float = 0.4) -> float:
    scale = (-mode + math.sqrt(mode * mode + 4 * sd * sd)) / 2
    shape = 1 + mode / scale
    return (shape - 1) * math.log(x) - x / scale - math.lgamma(shape) - shape * math.log(scale)


def bvar_minnesota(data, skel: Skeleton, p: int, H: int, n_boot: int, rng=None, *,
                   lambdas=(0.05, 0.1, 0.2, 0.3, 0.5, 1.0), thetas=(0.01, 0.03, 0.1, 0.3, 1.0),
                   a0: float = 1.5) -> IntervalResult:
    """Bayesian VAR with a conjugate Normal-inverse-gamma Minnesota prior per structural equation.

    The coefficient of x_i at lag l has prior variance sigma_j^2 (lambda / l)^2 / s_i^2, times theta when i != j and
    the pair is not in the skeleton. Contemporaneous assumed parents get a flat prior. lambda and theta maximise the
    marginal likelihood of all equations with a gamma hyperprior on lambda. The interval is the 2.5 to 97.5 percentile
    range over ``n_boot`` posterior draws.
    """
    rng = _content_rng("bvar_v2", data, skel, p, H, n_boot, d=skel.damage)
    T, n = data.shape
    dof = T - p - 1
    s = np.array([_ar_scale(data[:, i], p) for i in range(n)])
    equations = []
    for j in range(n):
        terms = all_lag_terms(skel, j, p)
        X = design(data, terms, p)
        X = X - X.mean(axis=0)
        y = data[p:, j] - data[p:, j].mean()
        equations.append((terms, X.T @ X, X.T @ y, float(y @ y)))

    def posterior(j, lam, th):
        terms, XtX, Xty, yty = equations[j]
        v0 = np.array([1e4 / s[i] ** 2 if lag == 0 else
                       (lam / lag) ** 2 / s[i] ** 2 * (1.0 if i == j or skel.is_adjacent(i, j) else th)
                       for i, lag in terms])
        L = np.linalg.cholesky(XtX + np.diag(1.0 / v0))
        mean = np.linalg.solve(L.T, np.linalg.solve(L, Xty))
        b0, a = s[j] ** 2 / 2.0, a0 + dof / 2.0
        b = b0 + 0.5 * max(yty - float(Xty @ mean), 1e-12)
        logdet = -2.0 * np.log(np.diag(L)).sum() - np.log(v0).sum()
        log_ml = (math.lgamma(a) - math.lgamma(a0) + a0 * math.log(b0) - a * math.log(b)
                  + 0.5 * logdet - 0.5 * dof * math.log(2 * math.pi))
        return mean, L, a, b, log_ml

    best, best_value = None, -np.inf
    for lam in lambdas:
        for th in thetas:
            try:
                value = sum(posterior(j, lam, th)[4] for j in range(n)) + _log_gamma_prior(lam)
            except np.linalg.LinAlgError:
                continue
            if value > best_value:
                best, best_value = (lam, th), value
    if best is None:
        return IntervalResult("underdetermined")
    post = [posterior(j, *best) for j in range(n)]

    def effects(betas):
        B = np.zeros((p + 1, n, n))
        for j, (terms, *_) in enumerate(equations):
            for (i, lag), b in zip(terms, betas[j]):
                B[lag, j, i] = b
        return cumulative(irf(B, H), H)

    draws = []
    for _ in range(n_boot):
        betas = []
        for mean, L, a, b, _ml in post:
            sigma2 = b / rng.gamma(a)
            betas.append(mean + math.sqrt(sigma2) * np.linalg.solve(L.T, rng.normal(size=len(mean))))
        draws.append(effects(betas))
    return IntervalResult("ok", effects([m for m, *_ in post]), *percentile_interval(np.array(draws)),
                          {"lambda": best[0], "theta": best[1]})


# ------------------------------------------------------------------------------- post-selection: PSel-Union, PSel

def _structural_pvalues(data, skel: Skeleton, p: int) -> dict[tuple[int, int], float]:
    """One p-value per pair from the structural equations with all lags. A pair of the skeleton is tested by the Wald
    tests of all its terms in both equations, another pair by its two lag blocks and the residual correlation."""
    T, n = data.shape
    m = T - p
    fits = []
    for j in range(n):
        terms = all_lag_terms(skel, j, p)
        if len(terms) + 2 > m:
            raise ValueError("underdetermined")
        X = np.column_stack([np.ones(m), design(data, terms, p)])
        XtX_inv = np.linalg.inv(X.T @ X)
        beta = XtX_inv @ X.T @ data[p:, j]
        r = data[p:, j] - X @ beta
        dof = m - X.shape[1]
        fits.append((terms, beta, XtX_inv * (r @ r / dof), r, dof))

    def wald(source, eq, contemporaneous):
        terms, beta, cov, _, dof = fits[eq]
        idx = [1 + c for c, (i, lag) in enumerate(terms) if i == source and (lag > 0 or contemporaneous)]
        F = float(beta[idx] @ np.linalg.solve(cov[np.ix_(idx, idx)], beta[idx])) / len(idx)
        return f_pvalue(F, len(idx), dof)

    out = {}
    for u in range(n):
        for v in range(u + 1, n):
            if skel.is_adjacent(u, v):
                ps = [wald(u, v, True), wald(v, u, True)]
            else:
                r = float(np.clip(np.corrcoef(fits[u][3], fits[v][3])[0, 1], -0.999999, 0.999999))
                z = math.atanh(r) * math.sqrt(max(min(fits[u][4], fits[v][4]) - 1, 1))
                ps = [wald(u, v, False), wald(v, u, False), 2 * normal_sf(abs(z))]
            out[u, v] = 1 - (1 - min(ps)) ** len(ps)
    return out


def _perturbed_graphs(z: np.ndarray, pairs, crit: float, cap: int, rng, n_perturb: int = 100, by_pairs: bool = True):
    """The selected graph and the most frequent graphs selected after adding N(0, 1) noise to every z-score."""
    def graph(values):
        return frozenset(q for q, keep in zip(pairs, values > crit) if keep)

    counts: dict[frozenset, int] = {}
    for _ in range(n_perturb):
        g = graph(z + rng.normal(size=len(z)))
        counts[g] = counts.get(g, 0) + 1
    base = graph(z)
    order = sorted(counts.items(), key=lambda kv: (-kv[1], sorted(kv[0])) if by_pairs else -kv[1])
    return [base] + [g for g, _ in order if g != base][: cap - 1]


def _with_directions(graph, skel: Skeleton) -> tuple[Skeleton, list[tuple[int, int]]]:
    """The selected pairs with the directions of the skeleton, and the pairs the skeleton does not direct."""
    s, rest = Skeleton(skel.n), []
    for u, v in graph:
        if (u, v) in skel.oriented:
            s.oriented.add((u, v))
        elif (v, u) in skel.oriented:
            s.oriented.add((v, u))
        else:
            rest.append((u, v))
    return s, rest


def psel_union(data, skel: Skeleton, p: int, H: int, n_boot: int, rng=None, *, cap: int = 16) -> IntervalResult:
    """PSel-Union: selection by structural tests, repeated on perturbed z-scores; union of the bootstrap intervals over
    the retained graphs. A pair without a stated direction is fitted in both directions. Every member uses ``n_boot``
    draws."""
    rng = _content_rng("pselect_v3", data, skel, p, H, n_boot)
    n = skel.n
    try:
        pv = _structural_pvalues(data, skel, p)
    except (ValueError, np.linalg.LinAlgError):
        return IntervalResult("underdetermined")
    inv = NormalDist().inv_cdf
    z = np.array([inv(1 - min(max(x, 1e-15), 1 - 1e-15) / 2) for x in pv.values()])
    members = []                                                             # (is the unperturbed graph, skeleton)
    for g_idx, g in enumerate(_perturbed_graphs(z, list(pv), inv(0.975), cap, rng)):
        directed, rest = _with_directions(sorted(g), skel)
        if not rest:
            members.append((g_idx == 0, directed))
            continue
        forward = rng.random(len(rest)) < 0.5
        for choice in (forward, ~forward):
            s = directed.copy()
            for (u, v), f in zip(rest, choice):
                first = (u, v) if f else (v, u)
                for e in (first, first[::-1]):
                    if not creates_cycle(s.oriented | {e}, n):
                        s.oriented.add(e)
                        break
            members.append((g_idx == 0, s))
    los, his, base = [], [], []
    for is_base, s in members:
        fit = fit_equations(data, [skeleton_terms(s, j, p) for j in range(n)], p)
        if not fit.ok:
            continue
        draws = bootstrap_effects(data, fit, H, n_boot, rng)
        if too_few(draws, n_boot):
            continue
        lo, hi = percentile_interval(draws)
        los.append(lo)
        his.append(hi)
        if is_base:
            base.append(irf(fit.B, H))
    if not base:
        return IntervalResult("underdetermined")
    return IntervalResult("ok", cumulative(np.mean(base, axis=0), H), np.min(los, axis=0), np.max(his, axis=0),
                          {"n_members": len(members)})


def _reduced_form_scores(data, p: int) -> np.ndarray:
    """Per pair, the largest of the two Granger z-scores and the absolute residual partial-correlation z-score, all from
    the reduced-form VAR."""
    T, n = data.shape
    m, k = T - p, n * p
    if k + 2 > m:
        raise ValueError("underdetermined")
    rows = np.arange(p, T)
    X = np.column_stack([np.ones(m)] + [data[rows - lag, i] for lag in range(1, p + 1) for i in range(n)])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ data[rows]
    U = data[rows] - X @ beta
    s2 = (U ** 2).sum(axis=0) / (m - k - 1)
    c = 2 / (9 * p)
    G = np.zeros((n, n))
    for i in range(n):
        idx = [1 + (lag - 1) * n + i for lag in range(1, p + 1)]
        V_inv = np.linalg.inv(XtX_inv[np.ix_(idx, idx)])
        for j in range(n):
            b = beta[idx, j]
            G[j, i] = ((b @ V_inv @ b / s2[j] / p) ** (1 / 3) - (1 - c)) / np.sqrt(c)
    P = np.linalg.pinv(np.cov(U.T))
    d = np.sqrt(np.diag(P))
    Z = np.arctanh(np.clip(-P / np.outer(d, d), -0.999999, 0.999999)) * np.sqrt(max(m - k - n - 1, 1))
    return np.array([max(G[v, u], G[u, v], abs(Z[u, v])) for u in range(n) for v in range(u + 1, n)])


def psel(data, skel: Skeleton, p: int, H: int, n_boot: int, rng, *, cap: int = 16) -> IntervalResult:
    """PSel: selection on reduced-form z-scores. A pair without a stated direction enters with its lags only, and the
    ``n_boot`` draws are shared among the graphs, with at least 10 each."""
    n = skel.n
    try:
        z = _reduced_form_scores(data, p)
    except ValueError:
        return IntervalResult("underdetermined")
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    graphs = _perturbed_graphs(z, pairs, 1.96, cap, rng, by_pairs=False)
    results = []
    for g in graphs:
        s, rest = _with_directions(g, skel)
        s.undetermined = {frozenset(q) for q in rest}
        results.append(plugin(data, s, p, H, max(10, n_boot // len(graphs)), rng))
    if not results[0].ok:
        return results[0]
    ok = [r for r in results if r.ok]
    return IntervalResult("ok", results[0].C, np.min([r.lo for r in ok], axis=0), np.max([r.hi for r in ok], axis=0),
                          {"n_graphs": len(graphs)})


# ------------------------------------------------------------------------------- TLP: targeted local projections

MIN_DOF = 5          # residual degrees of freedom that a local projection must keep
RADIUS_CAP = 0.98    # the bootstrap VAR is shrunk to this companion radius


def _lp_responses(x, parents, q: int, H: int) -> np.ndarray:
    """Local projections of x_{j,t+h} on x_{i,t}, the assumed parents of i, an intercept and lags 1..q of every node.
    Shocks without enough degrees of freedom give NaN."""
    T, n = x.shape
    rows = np.arange(q, T - H)
    W = np.column_stack([np.ones(len(rows))] + [x[rows - lag] for lag in range(1, q + 1)])
    Q, _ = np.linalg.qr(W)
    Y = np.concatenate([x[rows + h] for h in range(H + 1)], axis=1)
    Zr, Yr = x[rows] - Q @ (Q.T @ x[rows]), Y - Q @ (Q.T @ Y)
    out = np.full((H + 1, n, n), np.nan)
    for i in range(n):
        columns = [i] + parents[i]
        if len(rows) - W.shape[1] - len(columns) >= 1:
            out[:, :, i] = np.linalg.lstsq(Zr[:, columns], Yr, rcond=None)[0][0].reshape(H + 1, n)
    return out


class _BlockBootstrapVAR:
    """Unrestricted reduced-form VAR(p) with a moving-block residual bootstrap."""

    def __init__(self, x: np.ndarray, p: int):
        T, n = x.shape
        X = np.column_stack([np.ones(T - p)] + [x[np.arange(p, T) - lag] for lag in range(1, p + 1)])
        beta = np.linalg.lstsq(X, x[p:], rcond=None)[0]
        r = x[p:] - X @ beta
        self.ok = T - p - X.shape[1] >= 1
        self.A = [beta[1 + n * (k - 1): 1 + n * k].T for k in range(1, p + 1)]
        self.c = beta[0]
        companion = np.zeros((n * p, n * p))
        companion[:n] = np.hstack(self.A)
        companion[n:, : n * (p - 1)] = np.eye(n * (p - 1))
        radius = float(np.max(np.abs(np.linalg.eigvals(companion))))
        if radius >= RADIUS_CAP:
            self.A = [a * (RADIUS_CAP / radius) ** (k + 1) for k, a in enumerate(self.A)]
            self.c = (np.eye(n) - sum(self.A)) @ x.mean(axis=0)
        self.residuals = (r - r.mean(axis=0)) * np.sqrt((T - p) / max(T - p - X.shape[1], 1))
        self.start, self.p = x[:p], p

    def simulate(self, T: int, rng) -> np.ndarray:
        m, n = self.residuals.shape
        block, need = max(1, round(T ** (1 / 3))), T - self.p
        starts = rng.integers(0, m - block + 1, size=math.ceil(need / block))
        e = np.concatenate([self.residuals[s: s + block] for s in starts])[:need]
        x = np.empty((T, n))
        x[: self.p] = self.start
        for t in range(self.p, T):
            acc = self.c + e[t - self.p]
            for k in range(self.p):
                acc = acc + self.A[k] @ x[t - 1 - k]
            x[t] = acc
        return x


def tlp(data, skel: Skeleton, p: int, H: int, n_boot: int, rng) -> IntervalResult:
    """TLP: local projections shrunk towards the plug-in model on the skeleton, with an MSE-optimal weight per horizon
    and pair. The interval is symmetric, from a one-level VAR-sieve bootstrap."""
    T, n = data.shape
    parents = [sorted(u for u, v in skel.oriented if v == i) for i in range(n)]
    widest = max(map(len, parents))
    q = next((q for q in range(p + 1, 0, -1) if T - H - q - (2 + widest + n * q) >= MIN_DOF), 1)
    terms = [skeleton_terms(skel, j, p) for j in range(n)]

    def both(x):
        fit = fit_equations(x, terms, p)
        if not fit.ok:
            return None
        target = irf(fit.B, H)
        lp = _lp_responses(x, parents, q, H)
        return np.where(np.isnan(lp), target, lp), target

    first = both(data)
    generator = _BlockBootstrapVAR(data, p)
    if first is None or not generator.ok:
        return IntervalResult("underdetermined")
    draws, tries = [], 0
    while len(draws) < n_boot and tries < 3 * n_boot:
        tries += 1
        x = generator.simulate(T, rng)
        r = both(x) if np.all(np.isfinite(x)) else None
        if r is not None:
            draws.append(r)
    if too_few(draws, n_boot):
        return IntervalResult("bootstrap_failed")
    lp_b, target_b = np.array([d[0] for d in draws]), np.array([d[1] for d in draws])
    var_lp = lp_b.var(axis=0, ddof=1)
    cov = ((lp_b - lp_b.mean(axis=0)) * (target_b - target_b.mean(axis=0))).sum(axis=0) / (len(draws) - 1)

    def combine(lp, target):
        d2 = (lp - target) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            w = 1.0 - (var_lp - cov) / d2
        w = np.clip(np.nan_to_num(np.where(d2 <= 1e-12, 0.0, w), nan=0.0), 0.0, 1.0)
        return w * lp + (1 - w) * target

    C = combine(*first).sum(axis=0)
    C_b = combine(lp_b, target_b).sum(axis=1)
    half = np.quantile(np.abs(C_b - C_b.mean(axis=0)), 0.95, axis=0)
    return IntervalResult("ok", C, C - half, C + half)
