"""Dependence-aware resampling for pair-level (dyadic) statistics.

Pairs that share a cell are not independent observations. The *vertex bootstrap* (Snijders and
Borgatti, 1999) therefore resamples cells with replacement and keeps every pair whose two members
were drawn, weighting each pair by the product of the multiplicities of its two cells. Pairs of a
cell with a copy of itself are excluded. Cluster (group) bootstraps resample experimental groups
instead of cells when cells of a group share a protocol.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def vertex_weights(pairs: pd.DataFrame, n_boot: int, rng: np.random.Generator, col_a: str = "cell_a",
                   col_b: str = "cell_b", cluster_of: dict | None = None):
    """Yield the pair weights of ``n_boot`` vertex-bootstrap resamples, one vector per resample.

    Each resample draws the cells (or, with ``cluster_of``, the clusters) with replacement; a pair
    receives the product of the multiplicities of its two cells, and zero if both members are the
    same drawn unit (cell bootstrap only).
    """
    a = pairs[col_a].to_numpy()
    b = pairs[col_b].to_numpy()
    units_a = np.array([cluster_of[x] for x in a]) if cluster_of else a
    units_b = np.array([cluster_of[x] for x in b]) if cluster_of else b
    units = np.unique(np.r_[units_a, units_b])
    index = {u: k for k, u in enumerate(units)}
    ia = np.array([index[u] for u in units_a])
    ib = np.array([index[u] for u in units_b])
    for _ in range(n_boot):
        mult = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units)).astype(float)
        w = mult[ia] * mult[ib]
        if cluster_of is None:
            w = np.where(ia == ib, 0.0, w)
        yield w


def vertex_bootstrap(pairs: pd.DataFrame, stat: Callable[[pd.DataFrame, np.ndarray], float], n_boot: int,
                     rng: np.random.Generator, col_a: str = "cell_a", col_b: str = "cell_b",
                     cluster_of: dict | None = None) -> np.ndarray:
    """Bootstrap distribution of ``stat(pairs, weights)``.

    ``stat`` receives the full pair table and a weight vector (zero for pairs not drawn).
    With ``cluster_of`` (cell -> cluster), clusters are resampled instead of cells.
    """
    out = np.empty(n_boot)
    for r, w in enumerate(vertex_weights(pairs, n_boot, rng, col_a, col_b, cluster_of)):
        out[r] = stat(pairs, w) if w.sum() > 0 else np.nan
    return out


def vertex_bootstrap_multi(pairs: pd.DataFrame, stat: Callable[[pd.DataFrame, np.ndarray], np.ndarray], n_boot: int,
                           rng: np.random.Generator, col_a: str = "cell_a", col_b: str = "cell_b",
                           cluster_of: dict | None = None) -> np.ndarray:
    """Like :func:`vertex_bootstrap` for a vector-valued statistic: every component is evaluated on
    the same resampled cells, so that differences between components (paired comparisons) have a
    valid bootstrap distribution. Returns an array of shape ``(n_boot, k)``."""
    out = []
    k = None
    for w in vertex_weights(pairs, n_boot, rng, col_a, col_b, cluster_of):
        if w.sum() > 0:
            v = np.atleast_1d(np.asarray(stat(pairs, w), float))
            k = len(v)
            out.append(v)
        else:
            out.append(None)
    k = k or 1
    return np.array([np.full(k, np.nan) if v is None else v for v in out])


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return (np.nan, np.nan)
    a = (1 - level) / 2
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))


def wilson_ci(k: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion k / n (independent units, e.g. disjoint pairs)."""
    from scipy.stats import norm

    if n <= 0:
        return (np.nan, np.nan)
    z = float(norm.ppf(0.5 + level / 2))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def order_statistic_band(samples: np.ndarray, level: float = 0.90) -> tuple[np.ndarray, np.ndarray, float]:
    """Distribution-free two-sided prediction band from ``n`` exchangeable samples (along axis 0).

    Returns the k-th smallest and the k-th largest values, ``k = floor((1 - level) / 2 (n + 1))``, and
    the probability ``(n + 1 - 2k) / (n + 1)`` (``>= level``, ties aside) that a new draw exchangeable
    with the samples falls inside the band. Interpolated sample quantiles of a small set cover less
    than their nominal level; this construction is exact for any ``n >= 2 / (1 - level) - 1``
    (19 samples for a 90 % band) and raises ``ValueError`` for fewer.
    """
    S = np.sort(np.asarray(samples, float), axis=0)
    n = S.shape[0]
    k = int(np.floor((1.0 - level) / 2.0 * (n + 1) + 1e-9))
    if k < 1:
        raise ValueError(f"{n} samples are too few for a two-sided {level:.0%} band "
                         f"(need {int(np.ceil(2.0 / (1.0 - level) - 1 - 1e-9))})")
    return S[k - 1], S[n - k], (n + 1 - 2 * k) / (n + 1)


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    w = np.asarray(w, float)
    x = np.asarray(x, float)
    m = np.isfinite(x) & (w > 0)
    return float(np.sum(w[m] * x[m]) / np.sum(w[m])) if m.any() else np.nan


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    m = np.isfinite(x) & (w > 0)
    if not m.any():
        return np.nan
    order = np.argsort(x[m])
    xs, ws = x[m][order], w[m][order]
    cw = np.cumsum(ws) / ws.sum()
    return float(xs[np.searchsorted(cw, q, side="left").clip(0, len(xs) - 1)])
