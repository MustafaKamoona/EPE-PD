"""Measurement-dependent predictive ambiguity (MPA).

A *measurement* ``M_k`` (for example, capacity only; capacity and resistance; capacity, resistance
and electrode-balance features) restricts the set of internal electrochemical states that are
consistent with the observation. With a prior set of admissible states ``X_0`` and the consistency
set ``C_k`` of measurement ``k``, the feasible sets are defined by explicit intersection,

    X_k = X_{k-1} ∩ C_k ,

which makes them nested by construction (``X_0 ⊇ X_1 ⊇ ...``). The *prognostic diameter*

    diam_k(H) = sup_{x, x' in X_k} sup_{0 <= tau <= H} || W (y(tau; x) - y(tau; x')) ||_p

is the largest prognostic divergence between two states that the measurement cannot tell apart; it
is non-increasing in ``k`` because the sets are nested. With a finite sample of states it is
computed exactly for that sample and is a lower bound of the diameter of the underlying set; since
this bound grows with the sample size, ``pairwise_divergence_quantile`` provides a size-consistent
summary (a high quantile of the divergence between two members) for comparing sets of different sizes.

Exact evaluation
----------------
* ``p = inf``: the weighted Chebyshev diameter of a point set is
  ``max_k w_k (max_i y_ik - min_i y_ik)`` (component ranges), computed in O(N m).
* ``p = 2``: the diameter of a point set equals that of its convex hull; it is computed exactly
  over the hull vertices (all points when the hull is degenerate or N is small).
Trajectory-level diameters use ``sup_tau sup_{x,x'} = sup_{x,x'} sup_tau`` and grid nodes only
(piecewise-affine trajectories on a common grid).
"""
from __future__ import annotations

import numpy as np

from .divergence import weighted_norm


def _diameter_points(Y: np.ndarray, w: np.ndarray, p: float) -> float:
    Y = np.asarray(Y, float)
    if Y.shape[0] < 2:
        return 0.0
    Z = Y * w
    if np.isinf(p):
        return float(np.max(Z.max(axis=0) - Z.min(axis=0)))
    if p == 2:
        P = Z
        if Z.shape[0] > 64 and Z.shape[1] in (2, 3):
            try:
                from scipy.spatial import ConvexHull

                P = Z[ConvexHull(Z).vertices]
            except Exception:  # degenerate (flat) sets: fall back to all points
                P = Z
        return float(_max_pairwise(P, 2.0))
    return float(_max_pairwise(Z, p))


def _max_pairwise(Z: np.ndarray, p: float, chunk: int = 2048) -> float:
    best = 0.0
    n = Z.shape[0]
    ones = np.ones(Z.shape[1])
    for i0 in range(0, n, chunk):
        block = Z[i0:i0 + chunk]
        d = weighted_norm(block[:, None, :] - Z[None, :, :], ones, p)
        best = max(best, float(d.max()))
    return best


def prognostic_diameter(Y: np.ndarray, weights, p: float = 2.0) -> float:
    """Prognostic diameter of a sampled feasible set.

    ``Y`` is either ``(N, m)`` (performance of N states at a single time) or ``(N, n, m)``
    (trajectories of N states on a common grid of n nodes); in the latter case the result is the
    trajectory-level diameter ``max_tau diam(tau)``.
    """
    Y = np.asarray(Y, float)
    w = np.asarray(weights, float)
    if Y.ndim == 2:
        return _diameter_points(Y, w, p)
    if Y.ndim != 3:
        raise ValueError("Y must have shape (N, m) or (N, n, m)")
    return float(max(_diameter_points(Y[:, j, :], w, p) for j in range(Y.shape[1])))


def diameter_profile(Y: np.ndarray, weights, p: float = 2.0) -> np.ndarray:
    """Diameter at every grid node for trajectories ``(N, n, m)``."""
    Y = np.asarray(Y, float)
    w = np.asarray(weights, float)
    return np.array([_diameter_points(Y[:, j, :], w, p) for j in range(Y.shape[1])])


def pairwise_divergence_quantile(Y: np.ndarray, weights, q: float = 0.95, p: float = np.inf, n_pairs: int = 2000,
                                 rng: np.random.Generator | int | None = 0) -> float:
    """``q``-quantile of the divergence between two distinct members of a sampled feasible set.

    The sample diameter (``prognostic_diameter``) is the largest pairwise divergence; it grows with
    the number of sampled states, so sets of different sizes are not comparable through it. This
    quantile converges as the sample grows (``q = 1`` returns the sample diameter). ``Y`` has shape
    ``(N, m)``, ``(N, n, m)`` or ``(N, ..., m)`` (for example ``(N, n_futures, n, m)``): the divergence
    of a pair is the weighted ``p``-norm over the last axis, maximized over the remaining axes (grid
    nodes, futures). All pairs are used when there are at most ``n_pairs``; otherwise ``n_pairs``
    random pairs of distinct members. Returns ``nan`` for fewer than two members.
    """
    Y = np.asarray(Y, float)
    w = np.asarray(weights, float)
    n = Y.shape[0]
    if n < 2:
        return np.nan
    if n * (n - 1) // 2 <= n_pairs:
        a, b = np.triu_indices(n, 1)
    else:
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        a = gen.integers(n, size=n_pairs)
        b = gen.integers(n - 1, size=n_pairs)
        b = b + (b >= a)                                     # distinct members
    diff = Y[a] - Y[b]
    if np.isinf(p):
        d = np.abs(diff * w).reshape(len(a), -1).max(axis=1)
    else:
        d = weighted_norm(diff, w, p).reshape(len(a), -1).max(axis=1)
    return float(np.quantile(d, q))


def chebyshev_radius_inf(Y: np.ndarray, weights) -> tuple[float, np.ndarray]:
    """Weighted Chebyshev (inf-norm) radius and center of a point set ``(N, m)``.

    For the weighted inf-norm the minimal enclosing ball is attained at the mid-range point and its
    radius is half of the diameter.
    """
    Y = np.asarray(Y, float)
    w = np.asarray(weights, float)
    lo, hi = Y.min(axis=0), Y.max(axis=0)
    return float(0.5 * np.max(w * (hi - lo))), 0.5 * (lo + hi)


def nested_masks(constraints: list[np.ndarray], prior: np.ndarray | None = None) -> list[np.ndarray]:
    """Feasible-set masks ``X_0, X_1, ...`` by explicit intersection of consistency masks.

    ``constraints[k]`` marks the sampled states consistent with measurement ``k + 1``. The returned
    list starts with the prior mask ``X_0`` and is nested by construction.
    """
    if not constraints and prior is None:
        raise ValueError("nothing to intersect")
    n = len(constraints[0]) if constraints else len(prior)
    X = np.ones(n, bool) if prior is None else np.asarray(prior, bool).copy()
    out = [X.copy()]
    for c in constraints:
        c = np.asarray(c, bool)
        if c.shape != X.shape:
            raise ValueError("constraint masks must have the same length as the sample")
        X = X & c
        out.append(X.copy())
    return out


def relative_ambiguity_reduction(diameters: np.ndarray) -> np.ndarray:
    """``Gamma_k = 1 - diam_k / diam_0`` (``nan`` if ``diam_0 = 0``)."""
    d = np.asarray(diameters, float)
    if d[0] <= 0:
        return np.full_like(d, np.nan)
    return 1.0 - d / d[0]


def _cross_extremes(Ya: np.ndarray, Yb: np.ndarray, w: np.ndarray, p: float, chunk: int = 512):
    """``(min, max)`` over pairs (i in a, j in b) of ``max_tau ||w (Ya_i(tau) - Yb_j(tau))||_p``."""
    lo, hi = np.inf, 0.0
    for i0 in range(0, Ya.shape[0], chunk):
        A = Ya[i0:i0 + chunk]                                # (ca, n, m)
        d = weighted_norm(A[:, None, :, :] - Yb[None, :, :, :], w, p)   # (ca, nb, n)
        dmax = d.max(axis=-1)
        lo = min(lo, float(dmax.min()))
        hi = max(hi, float(dmax.max()))
    return lo, hi


def certify_pair(Ya: np.ndarray, Yb: np.ndarray, weights, eps: float, p: float = 2.0) -> dict:
    """Certify predictive (non-)equivalence of two cells from their feasible-state samples.

    ``Ya`` and ``Yb`` are trajectories ``(N_a, n, m)`` and ``(N_b, n, m)`` of the states that are
    consistent with the measurements of cell ``a`` and cell ``b`` (common grid). The pair is

    * ``equivalent``       if every consistent combination satisfies ``D_max <= eps``;
    * ``non-equivalent``   if every consistent combination violates the tolerance;
    * ``undetermined``     otherwise (the measurements do not decide the question).

    Certification is exact for the samples and conditional on the sampled feasible sets covering
    the true feasible sets; an empty sample returns ``inconsistent``.
    """
    Ya = np.asarray(Ya, float)
    Yb = np.asarray(Yb, float)
    if Ya.ndim == 2:
        Ya = Ya[:, None, :]
    if Yb.ndim == 2:
        Yb = Yb[:, None, :]
    if Ya.shape[0] == 0 or Yb.shape[0] == 0:
        return {"status": "inconsistent", "D_min": np.nan, "D_max": np.nan}
    w = np.asarray(weights, float)
    lo, hi = _cross_extremes(Ya, Yb, w, p)
    if hi <= eps:
        status = "equivalent"
    elif lo > eps:
        status = "non-equivalent"
    else:
        status = "undetermined"
    return {"status": status, "D_min": lo, "D_max": hi}
