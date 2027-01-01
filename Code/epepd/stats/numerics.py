"""Numerically stable comparisons with data-derived thresholds.

A threshold estimated as an order statistic or sample quantile of a discrete feature can coincide
exactly with other observed values. Recomputing such values along different arithmetic paths (for
example, differences of rounded ratios) leaves discrepancies of a few units in the last place, so a
plain ``x > threshold`` classifies values that are equal in exact arithmetic as exceedances. The
comparisons below treat values within a small tolerance of the threshold as ties.
"""
from __future__ import annotations

import numpy as np

#: Default relative tolerance: far above double-precision rounding (~1e-16 relative, a few 1e-14
#: after a handful of operations) and far below any physically meaningful difference.
RTOL = 1e-9


def tie_tolerance(threshold: float, rtol: float = RTOL, atol: float = 1e-12) -> float:
    """Absolute tolerance used to identify ties with ``threshold``."""
    return max(atol, rtol * abs(float(threshold)))


def strictly_exceeds(x, threshold: float, rtol: float = RTOL, atol: float = 1e-12) -> np.ndarray:
    """``x > threshold`` with values within :func:`tie_tolerance` of the threshold treated as ties
    (not exceeding)."""
    return np.asarray(x, float) > float(threshold) + tie_tolerance(threshold, rtol, atol)


def reaches(x, threshold: float, rtol: float = RTOL, atol: float = 1e-12) -> np.ndarray:
    """``x >= threshold`` with values within :func:`tie_tolerance` below the threshold treated as ties
    (reaching it)."""
    return np.asarray(x, float) >= float(threshold) - tie_tolerance(threshold, rtol, atol)


def n_ties(x, threshold: float, rtol: float = RTOL, atol: float = 1e-12) -> int:
    """Number of values within :func:`tie_tolerance` of ``threshold``."""
    return int(np.sum(np.abs(np.asarray(x, float) - float(threshold)) <= tie_tolerance(threshold, rtol, atol)))
