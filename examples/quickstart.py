"""EPE-PD quick start: divergence, equivalence horizons and survival on synthetic trajectories.

Runs in a few seconds and needs neither the raw datasets nor the archived results:

    python examples/quickstart.py

The trajectories below are SYNTHETIC illustrations (not measurements). Each cell is described by
the performance vector y = [q, r, e]: capacity and energy relative to their initial values, and
resistance relative to its initial value. Divergence is measured in units of the application
tolerances s = [1 %, 5 %, 1 %] with the maximum norm, as in the EPE-PD analyses.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from epepd.config import rng  # noqa: E402
from epepd.framework import (align_pair, divergence, equivalence_horizon,  # noqa: E402
                             incremental_divergence, max_divergence)
from epepd.stats.survival import kaplan_meier, km_loglog_ci, km_rmst, km_value  # noqa: E402

TOL = np.array([0.01, 0.05, 0.01])        # application tolerances of q, r, e
W = 1.0 / TOL                             # weights: divergence in tolerance units
P = np.inf                                # maximum norm
EPS = 1.0                                 # equivalence threshold (one tolerance unit)


def synthetic_cell(t: np.ndarray, q0: float, r0: float, fade: float, growth: float) -> np.ndarray:
    """Illustrative trajectory: square-root-of-time capacity and energy fade, linear resistance growth."""
    q = q0 - fade * np.sqrt(t / 100.0)
    r = r0 + growth * t / 100.0
    e = q - 0.002 * (r - 1.0)
    return np.column_stack([q, r, e])


def main() -> None:
    # Two cells matched at the prediction origin (equal capacity, 3 % resistance offset), tested on
    # different schedules (elapsed days since the origin).
    t_a = np.array([0.0, 30, 60, 90, 120, 150, 200, 250, 300])
    t_b = np.array([0.0, 25, 55, 95, 130, 160, 210, 260])
    Y_a = synthetic_cell(t_a, q0=0.950, r0=1.00, fade=0.010, growth=0.020)
    Y_b = synthetic_cell(t_b, q0=0.950, r0=1.03, fade=0.016, growth=0.035)

    t, Ya, Yb, H_obs = align_pair(t_a, Y_a, t_b, Y_b, horizon=300.0)
    D_abs = divergence(Ya, Yb, W, P)                     # absolute divergence D(tau)
    D_inc = incremental_divergence(Ya, Yb, W, P)         # incremental divergence D_inc(tau)
    dY_inc = (Ya - Ya[0]) - (Yb - Yb[0])

    print("Aligned common window: 0 to", H_obs, "days on", len(t), "nodes")
    print(f"Absolute divergence at the origin D(0)      = {D_abs[0]:.2f} tolerance units")
    print(f"Maximum incremental divergence up to 200 d   = {max_divergence(t, dY_inc, W, P, H=200.0):.2f}")
    print(f"Bound |D - D_inc| <= D(0) holds on the grid: {bool(np.all(np.abs(D_abs - D_inc) <= D_abs[0] + 1e-12))}")

    h_inc = equivalence_horizon(t, dY_inc, W, EPS, P, H_obs=H_obs)
    h_abs = equivalence_horizon(t, Ya - Yb, W, EPS, P, H_obs=H_obs)
    print(f"Incremental equivalence horizon: {h_inc.T:.1f} d (event={h_inc.event}, bracket "
          f"[{h_inc.T_lower:.0f}, {h_inc.T_upper:.0f}] d)")
    print(f"Absolute equivalence horizon:    {h_abs.T:.1f} d (initial violation={h_abs.initial_violation})")

    # A synthetic population of 40 pairs with random kinetic differences: Kaplan-Meier estimate of
    # the probability of remaining incrementally equivalent, with right censoring at the end of
    # each pair's common observation window.
    gen = rng("quickstart_synthetic_population")
    times, events = [], []
    for _ in range(40):
        fade_b = 0.010 + abs(gen.normal(0.0, 0.006))
        growth_b = 0.020 + abs(gen.normal(0.0, 0.015))
        t_end = float(gen.choice([150.0, 200.0, 250.0, 300.0]))
        tt = np.arange(0.0, t_end + 1.0, 25.0)
        A = synthetic_cell(tt, 0.95, 1.0, 0.010, 0.020)
        B = synthetic_cell(tt, 0.95, 1.0, fade_b, growth_b)
        h = equivalence_horizon(tt, (A - A[0]) - (B - B[0]), W, EPS, P)
        times.append(h.T)
        events.append(h.event)
    km = kaplan_meier(np.array(times), np.array(events))
    lo, hi = km_loglog_ci(km, 200.0)
    print(f"Synthetic population: S(200 d) = {km_value(km, 200.0):.2f} [{lo:.2f}, {hi:.2f}], "
          f"RMST(200 d) = {km_rmst(km, 200.0):.0f} d, events = {int(np.sum(events))}/40")


if __name__ == "__main__":
    main()
