"""Model-free electrochemical features of low-rate voltage curves (differential voltage analysis).

The differential voltage ``dV/dQ`` of a slow discharge has peaks at the phase transitions of the
electrodes; distances between graphite peaks scale with the negative-electrode capacity, and shifts
of the peak pattern relative to the end points reflect electrode slippage (lithium loss). The
features below require no electrode potential data and are used where measured half-cell potentials
are unavailable (Bayreuth, Stanford).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, savgol_filter


def dvdq(Q: np.ndarray, V: np.ndarray, n_grid: int = 400, window_frac: float = 0.04):
    """Smoothed differential voltage on a uniform charge grid. Returns (Q_grid, V_grid, dVdQ)."""
    Q = np.asarray(Q, float)
    V = np.asarray(V, float)
    order = np.argsort(Q)
    Q, V = Q[order], V[order]
    keep = np.r_[True, np.diff(Q) > 0]
    Q, V = Q[keep], V[keep]
    g = np.linspace(Q[0], Q[-1], n_grid)
    Vg = np.interp(g, Q, V)
    win = max(7, int(window_frac * n_grid) | 1)
    Vs = savgol_filter(Vg, win, 3)
    d = np.gradient(Vs, g)
    return g, Vs, d


def dva_features(Q: np.ndarray, V: np.ndarray, discharge: bool = True, interior=(0.08, 0.92)) -> dict:
    """Positions and heights of the main |dV/dQ| peaks in the interior of the curve.

    Positions are reported in normalized charge (fraction of the curve capacity, from the start of
    the branch) and in Ah. The two most prominent interior peaks are returned in order of position.
    """
    g, Vs, d = dvdq(Q, V)
    a = np.abs(d)
    Qt = g[-1] - g[0]
    z = (g - g[0]) / Qt
    m = (z > interior[0]) & (z < interior[1])
    idx = np.flatnonzero(m)
    pk, prop = find_peaks(a[idx], prominence=0.02 * np.nanmax(a[idx]))
    out = dict(Q_total=float(Qt), V_mean=float(np.trapz(Vs, g) / Qt), dvdq_median=float(np.median(a[m])))
    if len(pk):
        best = np.argsort(prop["prominences"])[::-1][:2]
        sel = np.sort(idx[pk[best]])
        for k, j in enumerate(sel, start=1):
            out[f"peak{k}_z"] = float(z[j])
            out[f"peak{k}_Q"] = float(g[j] - g[0])
            out[f"peak{k}_h"] = float(a[j])
        if len(sel) == 2:
            out["peak_dQ"] = float(g[sel[1]] - g[sel[0]])
    return out
