"""Knee point and knee onset of capacity-fade trajectories.

A capacity trajectory q(x) (x = equivalent full cycles or time) is described by continuous
piecewise-linear functions fitted by least squares with the breakpoints found by exhaustive search
over the measured abscissae:

* one breakpoint (hinge model)  -> knee point x_k, slopes before/after (b1, b2);
* two breakpoints               -> knee onset x_o (first breakpoint), knee point (second).

This is the limiting form (zero transition width) of the Bacon-Watts and double Bacon-Watts models
used for knee identification in battery-aging trajectories. A knee is declared when the hinge model
improves on a straight line significantly (F-test, one additional parameter for the breakpoint
location is counted, p < ``alpha``) and the slope magnitude increases by more than ``min_ratio``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class KneeResult:
    has_knee: bool
    knee_point: float          # x at the breakpoint of the hinge model (nan without knee)
    knee_onset: float          # first breakpoint of the two-breakpoint model (nan without knee)
    slope_before: float
    slope_after: float
    p_value: float
    n: int


def _fit_basis(x: np.ndarray, y: np.ndarray, breaks) -> tuple[float, np.ndarray]:
    A = np.column_stack([np.ones_like(x), x] + [np.maximum(x - b, 0.0) for b in breaks])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(np.sum((y - A @ coef) ** 2)), coef


def hinge_fit(x, y, min_pts: int = 3) -> tuple[float, float, np.ndarray]:
    """Best single-breakpoint continuous piecewise-linear fit; returns (breakpoint, SSE, coef)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    best = (np.nan, np.inf, None)
    for b in x[min_pts - 1: len(x) - min_pts + 1]:
        sse, coef = _fit_basis(x, y, [b])
        if sse < best[1]:
            best = (float(b), sse, coef)
    return best


def double_hinge_fit(x, y, min_pts: int = 3) -> tuple[tuple[float, float], float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    cand = x[min_pts - 1: len(x) - min_pts + 1]
    best = ((np.nan, np.nan), np.inf)
    for i, b1 in enumerate(cand):
        for b2 in cand[i + 1:]:
            sse, _ = _fit_basis(x, y, [b1, b2])
            if sse < best[1]:
                best = ((float(b1), float(b2)), sse)
    return best


def detect_knee(x, y, alpha: float = 0.01, min_ratio: float = 3.0, min_pts: int = 3) -> KneeResult:
    """Knee detection on a monotone-in-x trajectory (NaNs removed)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    order = np.argsort(x)
    x, y = x[order], y[order]
    n = len(x)
    if n < 2 * min_pts + 1:
        return KneeResult(False, np.nan, np.nan, np.nan, np.nan, np.nan, n)
    sse_lin, coef_lin = _fit_basis(x, y, [])
    b, sse_h, coef = hinge_fit(x, y, min_pts)
    # F-test: hinge model has 4 effective parameters (intercept, two slopes, breakpoint) vs 2
    df1, df2 = 2, n - 4
    F = ((sse_lin - sse_h) / df1) / (sse_h / df2) if sse_h > 0 and df2 > 0 else np.inf
    p = float(stats.f.sf(F, df1, df2)) if np.isfinite(F) else 0.0
    s1, s2 = float(coef[1]), float(coef[1] + coef[2])
    has = (p < alpha) and (abs(s2) > min_ratio * abs(s1)) and (s2 < s1)
    onset = np.nan
    if has and n >= 3 * min_pts:
        (o1, o2), _ = double_hinge_fit(x, y, min_pts)
        onset = o1 if np.isfinite(o1) else b
    return KneeResult(bool(has), b if has else np.nan, float(min(onset, b)) if has else np.nan, s1, s2, p, n)
