"""Alignment of performance trajectories on a common elapsed-time grid.

A trajectory is a pair ``(t, Y)`` where ``t`` (shape ``(n,)``) holds strictly increasing elapsed
times since the prediction origin (``t[0] == 0``) and ``Y`` (shape ``(n, m)``) holds the ``m``
normalized performance indicators observed at those times. Between observation times the trajectory
is represented by linear interpolation; no extrapolation beyond the last observation is performed.
"""
from __future__ import annotations

import numpy as np


def _check_trajectory(t: np.ndarray, Y: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if t.ndim != 1 or Y.shape[0] != t.shape[0]:
        raise ValueError(f"{name}: t must be 1-D and Y must have len(t) rows")
    if t.size == 0:
        raise ValueError(f"{name}: empty trajectory")
    if not np.all(np.isfinite(t)):
        raise ValueError(f"{name}: non-finite times")
    if abs(t[0]) > 1e-12:
        raise ValueError(f"{name}: the first time must be the origin (0), got {t[0]}")
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"{name}: times must be strictly increasing")
    if not np.all(np.isfinite(Y)):
        raise ValueError(f"{name}: performance values must be finite (remove incomplete samples first)")
    return t, Y


def interpolate_rows(t: np.ndarray, Y: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    """Linearly interpolate every column of ``Y`` at ``t_new`` (which must lie within ``[t[0], t[-1]]``)."""
    t = np.asarray(t, float)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    t_new = np.asarray(t_new, float)
    tol = 1e-9 * max(1.0, abs(t[-1]))
    if np.any(t_new < t[0] - tol) or np.any(t_new > t[-1] + tol):
        raise ValueError("interpolation outside the observed range (extrapolation is not permitted)")
    t_new = np.clip(t_new, t[0], t[-1])
    return np.column_stack([np.interp(t_new, t, Y[:, k]) for k in range(Y.shape[1])])


def align_pair(t_a, Y_a, t_b, Y_b, horizon: float | None = None):
    """Place two trajectories on their union grid over the common observation window.

    Parameters
    ----------
    t_a, Y_a, t_b, Y_b
        Trajectories of cells (or simulated states) ``a`` and ``b``; times are elapsed times since
        their respective prediction origins.
    horizon
        Optional upper limit of the window. The window is ``[0, min(t_a[-1], t_b[-1], horizon)]``.

    Returns
    -------
    t : ndarray (n,)
        Union of both sampling grids inside the window, including the window end point.
    Ya, Yb : ndarray (n, m)
        Linearly interpolated trajectories on ``t``.
    H_obs : float
        End of the common window (the right-censoring time of any horizon computed from it).
    """
    t_a, Y_a = _check_trajectory(t_a, Y_a, "trajectory a")
    t_b, Y_b = _check_trajectory(t_b, Y_b, "trajectory b")
    if Y_a.shape[1] != Y_b.shape[1]:
        raise ValueError("trajectories have different numbers of performance indicators")
    H_obs = min(t_a[-1], t_b[-1])
    if horizon is not None:
        H_obs = min(H_obs, float(horizon))
    grid = np.union1d(t_a[t_a <= H_obs], t_b[t_b <= H_obs])
    grid = np.union1d(grid, [0.0, H_obs])
    return grid, interpolate_rows(t_a, Y_a, grid), interpolate_rows(t_b, Y_b, grid), float(H_obs)
