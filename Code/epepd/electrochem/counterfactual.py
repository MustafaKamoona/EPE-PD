"""Model-based counterfactual futures of measured electrochemical states.

An *origin* is a measured reference test of a cell. Its state has two parts:

* the observable electrode state ``O``: electrode capacities and cyclable lithium from the
  degradation-mode analysis (C_p, C_n, n_Li), the measured 10-s resistance profile over SoC and the
  measured normalized performance y(0) = [q, r, e];
* the latent kinetic state ``K``: the model state at the origin (consumed lithium, passivation
  state, active-material losses, exposures), reconstructed by simulating the measured history of the
  cell with the calibrated degradation model, together with the cell constants of the model (BoL
  negative-electrode capacity, lithium inventory of the anchor test).

Under a future schedule (common to the cells that are compared), the degradation model is run from
``K`` and its increments are mapped to performance through the observation model anchored at ``O``:

    n_Li(tau) = n_Li^O - [L + L_n](tau) + [L + L_n](0)
    C_x(tau)  = C_x^O (1 - m_x(tau)) / (1 - m_x(0)),                 x = p, n
    R(tau)    = R^O + rho . [g(tau) - g(0)]                          (state resistance law)
    y(tau)    = [Q(tau) / Q_ref, R50(tau) / R_ref, E(tau) / E_ref]

with g the state regressors of :func:`epepd.electrochem.rom.state_regressors`. Mixed origins
(``O`` of one cell with ``K`` of another) attribute a divergence to the observable and the latent
parts of the state (two-factor Shapley decomposition, :func:`shapley_two_factor`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import degradation as dg
from . import performance as pf
from . import rom

R_COLS = rom.R_COLS
SOC_COLS = rom.SOC_COLS


@dataclass
class Observable:
    C_p: float
    C_n: float
    n_Li: float
    R_profile: np.ndarray
    soc_points: np.ndarray
    R50: float
    y0: np.ndarray                        # measured [q, r, e] at the origin


@dataclass
class Latent:
    state: dg.State
    C_n0: float
    n_Li1: float


@dataclass
class Origin:
    cell_id: str
    group: int
    rpt_index: int
    t_days: float
    Ah: float
    O: Observable
    K: Latent
    info: dict = field(default_factory=dict)


def origins_from_cells(cells: list, p: dg.Params, rpt: pd.DataFrame, dmaf: pd.DataFrame, refs: dict) -> list[Origin]:
    """Origins at every analyzed (DMA) pre-knee RPT with a resistance profile and R50."""
    key = rom.KEY
    r = rpt.set_index(key)
    d = dmaf.set_index(key)
    out = []
    for c in cells:
        marks = rom.run(c, p)
        for i in c.i_dma:
            k = c.keys[int(i)]
            x, z = r.loc[k], d.loc[k]
            R = x[R_COLS].to_numpy(float)
            if np.isfinite(R).sum() < 2 or not np.isfinite(x.R50):
                continue
            soc = x[SOC_COLS].to_numpy(float)
            soc = np.where(np.isfinite(soc), soc, [0.2, 0.5, 0.8])
            y0 = np.array([x.Q_C2 / refs["Q_ref_Ah"], x.R50 / refs["R_ref_Ohm"], x.E_C2 / refs["E_ref_Wh"]])
            O = Observable(float(z.C_p), float(z.C_n), float(z.n_Li), R, soc, float(x.R50), y0)
            K = Latent(marks[int(i)].copy(), float(c.C_n0), float(c.n_Li1))
            out.append(Origin(c.cell_id, c.group, int(i), float(c.t[int(i)]), float(c.Ah[int(i)]), O, K,
                              dict(dma_rmse_mV=float(z.get("rmse_mV", np.nan)), key=tuple(k))))
    return out


def mixed(o_obs: Origin, o_lat: Origin) -> Origin:
    """Origin with the observable state of ``o_obs`` and the latent state of ``o_lat``."""
    return replace(o_obs, K=o_lat.K, cell_id=f"{o_obs.cell_id}|K:{o_lat.cell_id}")


def future_performance(o: Origin, p: dg.Params, schedule: list, rho_state: np.ndarray, P: pf.Potentials,
                       obs: dict, V_full: float, refs: dict, n_points: int = 600, law: str = "state") -> np.ndarray:
    """Model performance [q, r, e] at the marks of ``schedule`` (first mark = origin).

    ``rho_state`` holds the coefficients of the resistance law ``law`` ("state": regressors of
    :func:`rom.state_regressors`; "exposure": exposure accumulators). Rows are NaN where the
    simulated state admits no electrode composition (outside the domain of the model)."""
    marks, _ = dg.simulate(schedule, p, s0=o.K.state, C_n0=o.K.C_n0)
    K0 = o.K.state
    if law == "state":
        reg = lambda s: rom.state_regressors(s, o.K.n_Li1)
    elif law == "exposure":
        reg = lambda s: s.exposures()
    else:
        raise ValueError(law)
    g0 = reg(K0)
    Y = np.full((len(marks), 3), np.nan)
    for j, s in enumerate(marks):
        n_Li = o.O.n_Li - ((s.L + s.L_n) - (K0.L + K0.L_n))
        C_p = o.O.C_p * (1 - s.m_p) / (1 - K0.m_p)
        C_n = o.O.C_n * (1 - s.m_n) / (1 - K0.m_n)
        dR = float((reg(s) - g0) @ rho_state)
        try:
            s0 = pf.full_state(P, C_p, C_n, n_Li, V_full=V_full, branch="avg")
        except ValueError:
            continue
        res = pf.discharge(P, C_p, C_n, n_Li, o.O.R_profile + dR, k_R=obs["k_R"], tau_p=obs.get("tau_p", 0.0),
                           tau_n=obs.get("tau_n", 0.0), s_start=s0, soc_points=o.O.soc_points, n=n_points)
        Y[j] = (res["Q"] / refs["Q_ref_Ah"], (o.O.R50 + dR) / refs["R_ref_Ohm"], res["E"] / refs["E_ref_Wh"])
    return Y


def nominal_rates(rpt: pd.DataFrame, rpt_ah: float | None = None) -> pd.DataFrame:
    """Throughput per cycling day of every protocol and throughput per reference test, estimated
    from the measured cumulative throughput between consecutive valid tests (medians)."""
    v = rpt[rpt.valid].sort_values(["cell_id", "t_days"]).copy()
    v["dt"] = v.groupby("cell_id").t_days.diff()
    v["dA"] = v.groupby("cell_id").Ah_cum.diff()
    v = v[(v.dt > 1.0) & (v.dA > 0)]
    if rpt_ah is None:                    # calendar group: throughput of the reference tests only
        rpt_ah = float(v[v.group == 6].dA.median())
    rows = []
    for g, d in v.groupby("group"):
        pr = dg.PROTOCOLS[int(g)]
        cd, sd = pr["cycle_days"], pr["store_days"]
        duty = 1.0 if np.isinf(cd) else (0.0 if cd == 0 else cd / (cd + sd))
        rate = float((d.dA / d.dt).median())
        spacing = float(d.dt.median())
        cyc = (rate - rpt_ah / spacing) / duty if duty > 0 else 0.0
        rows.append(dict(group=int(g), duty=duty, Ah_per_day=rate, rpt_spacing_days=spacing, Ah_per_rpt=rpt_ah,
                         Ah_per_cycling_day=max(cyc, 0.0)))
    return pd.DataFrame(rows)


def common_schedule(group: int, rates: pd.DataFrame, horizon: float, step: float, rpt_every: float = 50.0,
                    scale: float = 1.0) -> list:
    """Nominal future schedule of protocol ``group`` (marks every ``step`` days, reference-test
    throughput every ``rpt_every`` days; ``scale`` multiplies the cycling throughput)."""
    r = rates.set_index("group").loc[group]
    return dg.protocol_schedule(group, horizon, scale * float(r.Ah_per_cycling_day), rpt_every_days=rpt_every,
                                ah_per_rpt=float(r.Ah_per_rpt), mark_every_days=step)


def divergence_metrics(Ya: np.ndarray, Yb: np.ndarray, t: np.ndarray, w: np.ndarray, horizons, eps_values,
                       y0a: np.ndarray | None = None, y0b: np.ndarray | None = None) -> dict:
    """Incremental (and anchored absolute) divergence of two model trajectories on grid ``t``
    (inf-norm): maxima over [0, H], component maxima and equivalence horizons (grid crossing with
    linear interpolation; censored at t[-1])."""
    from ..framework.divergence import max_divergence
    from ..framework.equivalence import equivalence_horizon
    dinc = (Ya - Ya[0]) - (Yb - Yb[0])
    out = {}
    ok = np.all(np.isfinite(dinc), axis=1)
    if not ok.all():                                  # truncate at the first infeasible node
        n = int(np.argmin(ok))                        # index of the first False
        if n < 2:
            return dict(valid_until=0.0)
        t, dinc = t[:n], dinc[:n]
    out["valid_until"] = float(t[-1])
    for H in horizons:
        if H <= t[-1] + 1e-9:
            out[f"Dinc_H{int(H)}"] = max_divergence(t, dinc, w, np.inf, H)
            for k, name in enumerate(("q", "r", "e")):
                out[f"Dinc_{name}_H{int(H)}"] = float(np.max(np.abs(dinc[t <= H + 1e-9, k])) * w[k])
    for eps in eps_values:
        hr = equivalence_horizon(t, dinc, w, eps, np.inf)
        out[f"Tinc_{eps:g}"] = hr.T
        out[f"eventinc_{eps:g}"] = hr.event
    if y0a is not None and y0b is not None:
        dabs = (y0a - y0b) + dinc
        out["D0"] = float(np.max(np.abs(dabs[0]) * w))
        for H in horizons:
            if H <= t[-1] + 1e-9:
                out[f"D_H{int(H)}"] = max_divergence(t, dabs, w, np.inf, H)
        for eps in eps_values:
            hr = equivalence_horizon(t, dabs, w, eps, np.inf)
            out[f"T_{eps:g}"] = hr.T
            out[f"event_{eps:g}"] = hr.event
            out[f"init_{eps:g}"] = hr.initial_violation
    return out


def shapley_two_factor(f_O: float, f_K: float, f_OK: float) -> tuple[float, float]:
    """Two-factor Shapley attribution of f_OK = f({O, K}) with f(empty) = 0:
    phi_O = (f_O + f_OK - f_K) / 2, phi_K = (f_K + f_OK - f_O) / 2 (phi_O + phi_K = f_OK)."""
    return 0.5 * (f_O + f_OK - f_K), 0.5 * (f_K + f_OK - f_O)
