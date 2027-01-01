"""Predictive equivalence, equivalence horizon and robust (protocol-family) divergence.

Definitions (README, section "The EPE-PD framework")
---------------------------------------------------
Two cells ``a`` and ``b`` are *epsilon-predictively equivalent over the horizon H* under a protocol
``pi`` when ``D_ab(tau; pi) <= eps`` for every ``tau`` in ``[0, H]``. The *equivalence horizon* is

    T_eps(a, b; pi) = inf { tau >= 0 : D_ab(tau; pi) > eps },

the first time at which the tolerance is exceeded. Over a family of protocols ``Pi`` the *robust*
divergence is ``D_rob(tau) = sup_pi D_ab(tau; pi)`` and the robust horizon is
``T_rob = inf_pi T_eps(a, b; pi)``.

Observation model
-----------------
Performance is only measured at discrete reference-performance tests and only up to the end of the
common observation window ``H_obs``. Every horizon is therefore reported together with its censoring
status:

* ``initial_violation``  ``D(0) > eps``: the cells are not equivalent at the assessment, ``T = 0``;
* ``event``              the first exceedance is observed inside ``(0, H_obs]``; it is bracketed by
                         the grid nodes ``(T_lower, T_upper]`` (interval censoring) and the point
                         estimate ``T`` assumes piecewise-affine performance between nodes;
* ``censored``           no exceedance up to ``H_obs``: ``T >= H_obs`` (right censoring).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .divergence import weighted_norm


@dataclass(frozen=True)
class HorizonResult:
    """Equivalence horizon of one pair at one tolerance."""

    T: float                  # point estimate (event) or censoring time (no event)
    T_lower: float            # last node with all D <= eps before the exceedance (or H_obs if censored)
    T_upper: float            # first node with D > eps (np.inf if censored)
    event: bool               # exceedance observed within [0, H_obs]
    censored: bool            # right-censored at H_obs
    initial_violation: bool   # D(0) > eps
    H_obs: float              # end of the common observation window
    eps: float

    def as_dict(self) -> dict:
        return asdict(self)


def equivalence_indicator(D: np.ndarray, eps: float) -> np.ndarray:
    """Running indicator ``1{ D(s) <= eps for all s <= tau }`` evaluated at the grid nodes."""
    D = np.asarray(D, float)
    return np.logical_and.accumulate(D <= eps)


def _crossing_in_segment(y0: np.ndarray, y1: np.ndarray, w: np.ndarray, p: float, eps: float,
                         tol: float = 1e-12, max_iter: int = 200) -> float:
    """Unique s in (0, 1] with ||w(y0 + s (y1 - y0))||_p = eps, given D(0) <= eps < D(1).

    The norm of an affine function is convex in ``s``; its sublevel set ``{s : D(s) <= eps}`` is an
    interval containing 0 and excluding 1, so the crossing is unique and bisection converges.
    """
    lo, hi = 0.0, 1.0
    d = y1 - y0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if weighted_norm((y0 + mid * d)[None, :], w, p)[0] <= eps:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def equivalence_horizon(t: np.ndarray, dY: np.ndarray, weights, eps: float, p: float = 2.0,
                        H_obs: float | None = None, confirm: int = 1) -> HorizonResult:
    """Equivalence horizon of a pair from its difference trajectory ``dY = Y_a - Y_b``.

    Parameters
    ----------
    t, dY
        Common grid (``t[0] = 0``) and performance difference (shape ``(n, m)``).
    weights
        Reciprocal tolerance scales of the indicators.
    eps
        Tolerance (in units of the weighted norm; with tolerance-scale weights ``eps = 1`` means
        "one tolerance scale").
    p
        Norm order (``np.inf`` or 2).
    H_obs
        End of the observation window (defaults to ``t[-1]``).
    confirm
        Number of consecutive grid nodes that must exceed ``eps`` before an exceedance is accepted
        (``confirm = 1`` is the plain definition; ``confirm = 2`` guards against isolated
        measurement outliers and is used only as a sensitivity analysis). An unconfirmed final
        exceedance is treated as censored.
    """
    t = np.asarray(t, float)
    dY = np.asarray(dY, float)
    if dY.ndim == 1:
        dY = dY[:, None]
    w = np.asarray(weights, float)
    if H_obs is None:
        H_obs = float(t[-1])
    if eps < 0:
        raise ValueError("eps must be non-negative")
    D = weighted_norm(dY, w, p)
    above = D > eps
    if confirm > 1:
        # node j counts as an exceedance only if nodes j .. j+confirm-1 all exceed eps
        ok = above.copy()
        for k in range(1, confirm):
            shifted = np.zeros_like(above)
            shifted[:-k] = above[k:]
            ok &= shifted
        above = ok
    if above[0]:
        return HorizonResult(0.0, 0.0, 0.0, True, False, True, H_obs, float(eps))
    idx = np.flatnonzero(above)
    if idx.size == 0:
        return HorizonResult(H_obs, H_obs, np.inf, False, True, False, H_obs, float(eps))
    j = int(idx[0])
    # Node j - 1 satisfies D <= eps: with confirm = 1 by construction; with confirm > 1 because an
    # exceedance at j - 1 followed by the confirmed run starting at j would itself be confirmed.
    # Earlier, unconfirmed isolated exceedances are deliberately ignored under the confirm rule.
    s = _crossing_in_segment(dY[j - 1], dY[j], w, p, eps)
    T = t[j - 1] + s * (t[j] - t[j - 1])
    return HorizonResult(float(T), float(t[j - 1]), float(t[j]), True, False, False, H_obs, float(eps))


def equivalence_horizons(t, dY, weights, eps_values, p: float = 2.0, H_obs: float | None = None,
                         confirm: int = 1) -> list[HorizonResult]:
    """Equivalence horizons for an array of tolerances (monotone non-decreasing in ``eps``)."""
    return [equivalence_horizon(t, dY, weights, float(e), p, H_obs, confirm) for e in np.atleast_1d(eps_values)]


def robust_divergence(grids: list[np.ndarray], diffs: list[np.ndarray], weights, p: float = 2.0,
                      t_eval: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Robust divergence ``max_pi D(tau; pi)`` over a finite protocol family.

    Each protocol contributes its own grid and difference trajectory. The robust divergence is
    evaluated on ``t_eval`` (default: union of all grids up to the shortest window). Because only
    a finite sample of the protocol family is available, the result is a lower bound of the
    supremum over the full family.
    """
    H = min(float(g[-1]) for g in grids)
    if t_eval is None:
        t_eval = np.unique(np.concatenate([np.asarray(g, float)[np.asarray(g) <= H] for g in grids] + [[0.0, H]]))
    Ds = []
    for g, d in zip(grids, diffs):
        d = np.asarray(d, float)
        if d.ndim == 1:
            d = d[:, None]
        di = np.column_stack([np.interp(t_eval, g, d[:, k]) for k in range(d.shape[1])])
        Ds.append(weighted_norm(di, weights, p))
    return t_eval, np.max(np.vstack(Ds), axis=0)


def robust_horizon(results: list[HorizonResult]) -> HorizonResult:
    """Robust equivalence horizon ``min_pi T_eps(pi)`` from per-protocol horizons.

    If the earliest observed exceedance precedes the earliest censoring time it is the robust
    horizon (event). Otherwise the robust horizon is only known to lie in ``[H_c, T_e]`` (or
    ``[H_c, inf)`` without any exceedance) and is reported as censored at ``H_c``.
    """
    if not results:
        raise ValueError("no protocol results")
    eps = results[0].eps
    events = [r for r in results if r.event]
    H_c = min((r.H_obs for r in results if r.censored), default=np.inf)
    H_all = min(r.H_obs for r in results)
    if events:
        first = min(events, key=lambda r: r.T)
        if first.T <= H_c:
            return HorizonResult(first.T, first.T_lower, first.T_upper, True, False,
                                 first.initial_violation, H_all, eps)
        return HorizonResult(H_c, H_c, first.T_upper, False, True, False, H_all, eps)
    return HorizonResult(H_c, H_c, np.inf, False, True, False, H_all, eps)
