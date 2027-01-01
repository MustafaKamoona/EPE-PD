"""Pair-level prognostic-divergence analysis shared by the experimental investigations.

A *pair record* compares two performance trajectories after a common prediction origin. The
function :func:`analyse_pair` aligns the trajectories, evaluates the divergence summaries and the
equivalence horizons for a grid of tolerances, and returns one flat dictionary that is stored in the
results tables. Weights are reciprocal tolerance scales, so ``eps = 1`` means that at least one
indicator (inf-norm) or the root-sum-square of the scaled indicators (2-norm) has reached one
tolerance scale.
"""
from __future__ import annotations

import numpy as np

from ..framework import (align_pair, divergence, equivalence_horizon, incremental_divergence, max_divergence,
                         time_averaged_divergence)

DEFAULT_EPS = (0.5, 1.0, 2.0, 3.0)


def common_origin(t_a, t_b, window: float = 3.0) -> tuple[int, int] | None:
    """First pair of co-timed tests of two cells: among all index pairs ``(i, j)`` with
    ``|t_a[i] - t_b[j]| <= window``, the one with the earliest common time ``max(t_a[i], t_b[j])``
    (ties: the smaller time difference, then the smaller indices); ``None`` if the cells were never
    tested together.

    Replicate cells share their protocol, so their increments are comparable only from a common age:
    the prediction origin of a replicate pair is the first test at which both cells were measured
    together, not the first test of each cell (which can be weeks apart when one record starts later).
    """
    t_a, t_b = np.asarray(t_a, float), np.asarray(t_b, float)
    if t_a.size == 0 or t_b.size == 0:
        return None
    dt = np.abs(t_a[:, None] - t_b[None, :])
    ok = dt <= window
    if not ok.any():
        return None
    later = np.maximum(t_a[:, None], t_b[None, :])
    cand = np.argwhere(ok & (later == later[ok].min()))          # row-major: smaller indices first
    i, j = min(cand.tolist(), key=lambda ij: dt[ij[0], ij[1]])
    return int(i), int(j)


def analyse_pair(t_a, Y_a, t_b, Y_b, weights, p=np.inf, eps_values=DEFAULT_EPS, horizon=None,
                 incremental=True, confirm: int = 1) -> dict:
    t, A, B, H = align_pair(t_a, Y_a, t_b, Y_b, horizon)
    dY = A - B
    w = np.asarray(weights, float)
    D = divergence(A, B, w, p)
    out = dict(H_obs=H, n_nodes=len(t), D0=float(D[0]), Dmax=max_divergence(t, dY, w, p),
               Dbar=time_averaged_divergence(t, dY, w, p) if H > 0 else float(D[0]), D_end=float(D[-1]))
    comp = np.abs(dY) * w
    out["argmax_component"] = int(np.argmax(comp.max(axis=0)))
    for k in range(dY.shape[1]):
        out[f"Dmax_comp{k}"] = float(comp[:, k].max())
        out[f"d_end_comp{k}"] = float(dY[-1, k])
    if incremental:
        Dinc = incremental_divergence(A, B, w, p)
        dinc = (A - A[0]) - (B - B[0])
        out["Dinc_max"] = max_divergence(t, dinc, w, p)
        out["Dinc_end"] = float(Dinc[-1])
    for e in eps_values:
        r = equivalence_horizon(t, dY, w, e, p, H, confirm=confirm)
        tag = f"{e:g}"
        out.update({f"T_{tag}": r.T, f"TL_{tag}": r.T_lower, f"TU_{tag}": r.T_upper, f"event_{tag}": r.event,
                    f"init_{tag}": r.initial_violation})
        if incremental:
            ri = equivalence_horizon(t, dinc, w, e, p, H, confirm=confirm)
            out.update({f"Tinc_{tag}": ri.T, f"TLinc_{tag}": ri.T_lower, f"TUinc_{tag}": ri.T_upper,
                        f"eventinc_{tag}": ri.event})
    return out


def divergence_curve(t_a, Y_a, t_b, Y_b, weights, p=np.inf, horizon=None):
    """Divergence and incremental divergence on the union grid (for figures)."""
    t, A, B, H = align_pair(t_a, Y_a, t_b, Y_b, horizon)
    return t, divergence(A, B, weights, p), incremental_divergence(A, B, weights, p)
