"""Prognostic divergence between two performance trajectories.

Let ``y_a(tau)`` and ``y_b(tau)`` be the normalized performance vectors of two cells (or two
simulated electrochemical states) at elapsed time ``tau`` after the assessment, under a common
future operating protocol, and let ``W = diag(w)`` collect the reciprocal tolerance scales of the
indicators. The functions below implement

* instantaneous divergence        D(tau)       = || W (y_a(tau) - y_b(tau)) ||_p
* incremental divergence          D_inc(tau)   = || W ([y_a(tau)-y_a(0)] - [y_b(tau)-y_b(0)]) ||_p
* component-wise divergence       D_k(tau)     = w_k |y_a,k(tau) - y_b,k(tau)|
* maximum divergence              D_max(H)     = sup_{0<=tau<=H} D(tau)
* time-averaged divergence        D_bar(H)     = (1/H) int_0^H D(tau) dtau

All functions operate on the *difference* trajectory ``dY = Y_a - Y_b`` sampled on a common grid
(see :func:`epepd.framework.trajectories.align_pair`). Between grid nodes ``dY`` is affine, so
``D`` is convex on every segment; consequently the supremum over ``[0, H]`` is attained at a grid
node or at ``H`` itself (exact result, no sub-sampling required).
"""
from __future__ import annotations

import numpy as np


def weighted_norm(dY: np.ndarray, weights: np.ndarray, p: float = 2.0) -> np.ndarray:
    """Weighted p-norm along the last axis: ``|| w * dY ||_p`` (``p`` may be ``np.inf``)."""
    z = np.asarray(dY, float) * np.asarray(weights, float)
    if np.isinf(p):
        return np.max(np.abs(z), axis=-1)
    if p == 2:
        return np.sqrt(np.sum(z * z, axis=-1))
    if p == 1:
        return np.sum(np.abs(z), axis=-1)
    if p <= 0:
        raise ValueError("p must be positive")
    return np.sum(np.abs(z) ** p, axis=-1) ** (1.0 / p)


def divergence(Ya: np.ndarray, Yb: np.ndarray, weights, p: float = 2.0) -> np.ndarray:
    """Instantaneous prognostic divergence on a common grid (array of length ``n``)."""
    return weighted_norm(np.asarray(Ya, float) - np.asarray(Yb, float), weights, p)


def incremental_divergence(Ya: np.ndarray, Yb: np.ndarray, weights, p: float = 2.0) -> np.ndarray:
    """Divergence of the degradation increments relative to the assessment (``D_inc(0) = 0``).

    Removes the initial performance offset between the two cells, so that it measures whether the
    cells *degrade* differently from the assessment onwards. By the triangle inequality
    ``D(tau) <= D(0) + D_inc(tau)`` and ``D_inc(tau) <= D(tau) + D(0)``.
    """
    Ya = np.asarray(Ya, float)
    Yb = np.asarray(Yb, float)
    return weighted_norm((Ya - Ya[0]) - (Yb - Yb[0]), weights, p)


def component_divergence(Ya: np.ndarray, Yb: np.ndarray, weights) -> np.ndarray:
    """Weighted absolute difference of every indicator, shape ``(n, m)``."""
    return np.abs(np.asarray(Ya, float) - np.asarray(Yb, float)) * np.asarray(weights, float)


def _difference_at(t: np.ndarray, dY: np.ndarray, tau: float) -> np.ndarray:
    return np.array([np.interp(tau, t, dY[:, k]) for k in range(dY.shape[1])])


def max_divergence(t: np.ndarray, dY: np.ndarray, weights, p: float = 2.0, H: float | None = None) -> float:
    """Exact maximum divergence over ``[0, H]`` for a piecewise-affine difference trajectory.

    ``t`` must start at 0; ``H`` defaults to ``t[-1]`` and may not exceed it.
    """
    t = np.asarray(t, float)
    dY = np.asarray(dY, float)
    if dY.ndim == 1:
        dY = dY[:, None]
    if H is None:
        H = t[-1]
    if H < 0 or H > t[-1] * (1 + 1e-12):
        raise ValueError("H must lie within the observed window [0, t[-1]]")
    inside = t <= H
    D_nodes = weighted_norm(dY[inside], weights, p)
    D_end = weighted_norm(_difference_at(t, dY, H)[None, :], weights, p)[0]
    return float(max(D_nodes.max(), D_end))


def running_max(D: np.ndarray) -> np.ndarray:
    """Running maximum of nodal divergence values (``D_max`` evaluated at every grid node)."""
    return np.maximum.accumulate(np.asarray(D, float))


def _segment_integral_norm(a: np.ndarray, b: np.ndarray, w: np.ndarray, p: float, n_sub: int) -> float:
    """Integral over s in [0, 1] of ||w*(a + b s)||_p by composite Gauss-Legendre quadrature.

    The integrand is convex and Lipschitz; kinks (only possible for p = inf, or for p = 2 when the
    segment passes through zero) are handled by splitting the segment into ``n_sub`` panels.
    """
    xg, wg = np.polynomial.legendre.leggauss(8)
    edges = np.linspace(0.0, 1.0, n_sub + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo)
        vals = weighted_norm(a[None, :] + s[:, None] * b[None, :], w, p)
        total += 0.5 * (hi - lo) * np.dot(wg, vals)
    return float(total)


def time_averaged_divergence(t: np.ndarray, dY: np.ndarray, weights, p: float = 2.0,
                             H: float | None = None, n_sub: int = 16) -> float:
    """Time-averaged divergence ``(1/H) int_0^H D(tau) dtau`` for a piecewise-affine difference.

    The integral of the norm of an affine function is evaluated by composite Gauss-Legendre
    quadrature on each grid segment (relative error below 1e-9 for smooth segments; verified against
    the closed-form integral in the test suite).
    """
    t = np.asarray(t, float)
    dY = np.asarray(dY, float)
    if dY.ndim == 1:
        dY = dY[:, None]
    w = np.asarray(weights, float)
    if H is None:
        H = t[-1]
    if H <= 0:
        raise ValueError("H must be positive for a time average")
    if H > t[-1] * (1 + 1e-12):
        raise ValueError("H exceeds the observed window")
    total = 0.0
    for j in range(len(t) - 1):
        t0, t1 = t[j], t[j + 1]
        if t0 >= H:
            break
        t1c = min(t1, H)
        y0 = dY[j]
        y1 = _difference_at(t, dY, t1c) if t1c < t1 else dY[j + 1]
        L = t1c - t0
        total += L * _segment_integral_norm(y0, y1 - y0, w, p, n_sub)
    return float(total / H)
