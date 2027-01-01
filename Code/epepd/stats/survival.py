"""Survival analysis for censored equivalence horizons.

Equivalence horizons are right-censored at the end of the common observation window and, because
performance is measured only at reference tests, interval-censored between consecutive tests. Two
estimators are provided:

* :func:`kaplan_meier` for (point time, event) data, with Greenwood standard errors, the median
  (reported as "not reached" when the survival curve never falls to 0.5) and the restricted mean;
* :func:`turnbull` for interval-censored data ``(L, R]``, the non-parametric maximum-likelihood
  estimator of Turnbull (1976) computed by the self-consistency (EM) algorithm.

``S(t)`` is the probability that a pair is still equivalent at elapsed time ``t``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def kaplan_meier(time, event, weights=None) -> pd.DataFrame:
    """Kaplan-Meier estimate. Ties: events are processed before censorings at the same time.

    ``weights`` (non-negative) allow resampling multiplicities (vertex bootstrap).
    Returns a table with columns ``t, n_risk, n_event, n_censor, S, se`` (Greenwood).
    """
    time = np.asarray(time, float)
    event = np.asarray(event, bool)
    w = np.ones_like(time) if weights is None else np.asarray(weights, float)
    if np.any(time < 0):
        raise ValueError("negative survival times")
    ut = np.unique(time)
    rows = []
    S, gw = 1.0, 0.0
    n_risk_total = w.sum()
    for t in ut:
        at = time == t
        d = float(w[at & event].sum())
        c = float(w[at & ~event].sum())
        n = n_risk_total
        if n <= 0:
            break
        if d > 0:
            S *= 1.0 - d / n
            if n - d > 0:
                gw += d / (n * (n - d))
        rows.append(dict(t=t, n_risk=n, n_event=d, n_censor=c, S=S, se=S * np.sqrt(gw)))
        n_risk_total -= d + c
    out = pd.DataFrame(rows)
    return pd.concat([pd.DataFrame([dict(t=0.0, n_risk=w.sum(), n_event=0.0, n_censor=0.0, S=1.0, se=0.0)]), out],
                     ignore_index=True) if (len(out) == 0 or out.t.iloc[0] > 0) else out


def km_value(km: pd.DataFrame, t: float) -> float:
    """Right-continuous step function value S(t)."""
    idx = np.searchsorted(km.t.to_numpy(), t, side="right") - 1
    return float(km.S.iloc[max(idx, 0)]) if idx >= 0 else 1.0


def km_median(km: pd.DataFrame) -> float:
    """Smallest t with S(t) <= 0.5; ``np.inf`` ("not reached") if the curve stays above 0.5."""
    hit = km[km.S <= 0.5]
    return float(hit.t.iloc[0]) if len(hit) else np.inf


def km_quantile(km: pd.DataFrame, q: float) -> float:
    """Time by which a fraction ``q`` of pairs has lost equivalence (``S <= 1 - q``)."""
    hit = km[km.S <= 1.0 - q]
    return float(hit.t.iloc[0]) if len(hit) else np.inf


def km_rmst(km: pd.DataFrame, tau: float) -> float:
    """Restricted mean equivalence time up to ``tau`` (area under the KM curve)."""
    t = km.t.to_numpy()
    S = km.S.to_numpy()
    grid = np.r_[t[t < tau], tau]
    vals = np.r_[S[t < tau]]
    if len(vals) == 0:
        return float(tau)
    if t[0] > 0:
        grid = np.r_[0.0, grid]
        vals = np.r_[1.0, vals]
    return float(np.sum(np.diff(grid) * vals))


def km_loglog_ci(km: pd.DataFrame, t: float, level: float = 0.95) -> tuple[float, float]:
    """Log-log (complementary log-log) confidence interval of the Kaplan-Meier ``S(t)``.

    Uses the Greenwood variance, ``Var[log(-log S)] = sum d/(n(n-d)) / log(S)^2``, which keeps the
    interval within (0, 1). Intended for unweighted data with independent units (e.g. disjoint pairs).
    Returns ``(nan, nan)`` when ``S(t)`` is 0 or 1.
    """
    from scipy.stats import norm

    k = km[km.t <= t + 1e-12]
    S = float(k.S.iloc[-1]) if len(k) else 1.0
    if not (0.0 < S < 1.0):
        return (np.nan, np.nan)
    d, n = k.n_event.to_numpy(float), k.n_risk.to_numpy(float)
    m = (d > 0) & (n - d > 0)
    gw = float(np.sum(d[m] / (n[m] * (n[m] - d[m]))))
    z = float(norm.ppf(0.5 + level / 2))
    half = z * np.sqrt(gw) / abs(np.log(S))
    return float(S ** np.exp(half)), float(S ** np.exp(-half))


def turnbull_bounds(tb: pd.DataFrame, t: float) -> tuple[float, float]:
    """Bounds of the Turnbull survival function at ``t``.

    The NPMLE assigns probability mass to innermost intervals ``(q, p]`` but not to positions within
    them, so ``S(t)`` is not identified when an interval with positive mass contains ``t``. The lower
    bound counts every such interval as failed by ``t`` (``q < t``), the upper bound only those that
    end at or before ``t`` (``p <= t``). The two coincide when no interval with mass straddles ``t``.
    """
    q, p, s = tb.q.to_numpy(float), tb.p.to_numpy(float), tb.mass.to_numpy(float)
    upper = 1.0 - float(s[p <= t].sum())
    lower = 1.0 - float(s[(q < t) | (p <= t)].sum())
    return lower, upper


def turnbull(L, R, max_iter: int = 5000, tol: float = 1e-10, weights=None) -> pd.DataFrame:
    """Turnbull NPMLE for interval-censored data ``(L_i, R_i]`` (``R_i = inf`` for right censoring).

    Exact observations are given with ``L_i == R_i`` and are treated as ``[t, t]``.
    Returns the innermost intervals ``(q_j, p_j]`` with their probability masses and the survival
    function evaluated at the right ends, ``S(p_j) = 1 - sum_{k <= j} s_k``. Optional non-negative
    ``weights`` give a weighted (pseudo-)likelihood, e.g. equal total weight per cell pair.
    """
    L = np.asarray(L, float)
    R = np.asarray(R, float)
    wts = np.ones(len(L)) if weights is None else np.asarray(weights, float)
    keep = wts > 0
    L, R, wts = L[keep], R[keep], wts[keep]
    if np.any(R < L):
        raise ValueError("R must be >= L")
    exact = L == R
    # Endpoint ordering: left ends (exclusive) after right ends at equal values; exact points are
    # represented as tiny closed intervals.
    pts = []
    for l, r, e in zip(L, R, exact):
        pts.append((l, 1 if not e else 0, "L"))
        pts.append((r, 0 if not e else 1, "R"))
    pts.sort(key=lambda x: (x[0], x[1]))
    q, p = [], []
    for (v1, _, k1), (v2, _, k2) in zip(pts[:-1], pts[1:]):
        if k1 == "L" and k2 == "R":
            q.append(v1)
            p.append(v2)
    q, p = np.array(q), np.array(p)
    # alpha_ij = 1 if innermost interval j lies within observation interval i
    A = np.zeros((len(L), len(q)), bool)
    degenerate = q == p
    for i, (l, r, e) in enumerate(zip(L, R, exact)):
        if e:
            A[i] = degenerate & (q == l)
        else:
            # (q, p] within (l, r]; a degenerate innermost interval {t} lies in (l, r] iff l < t <= r
            A[i] = np.where(degenerate, (q > l) & (p <= r), (q >= l) & (p <= r))
    if np.any(A.sum(axis=1) == 0):
        raise RuntimeError("an observation contains no innermost interval")
    s = np.full(len(q), 1.0 / len(q))
    for _ in range(max_iter):
        denom = A @ s
        s_new = (A * s).T @ (wts / denom) / wts.sum()
        if np.max(np.abs(s_new - s)) < tol:
            s = s_new
            break
        s = s_new
    return pd.DataFrame(dict(q=q, p=p, mass=s, S=1.0 - np.cumsum(s)))
