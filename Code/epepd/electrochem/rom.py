"""Cell-level interface of the degradation model: data assembly, calibration, predictions.

The degradation model (:mod:`.degradation`) evolves the electrode-level state and the exposure
accumulators of a cell over its measured history (elapsed time and throughput between reference
tests, protocol of its group). This module

* assembles the calibration data of a cell (degradation modes from the pseudo-OCV analysis,
  50 % SoC pulse resistance, C/2 capacity and energy at every pre-knee reference test);
* predicts the degradation modes relative to the first analyzed test of the cell, so that
  cells whose first analyzed test is not at the beginning of life are handled consistently
  (the simulation always starts at t = 0 and the first analyzed test is the reference);
* fits the resistance-growth law (non-negative least squares) on exposures or on the state;
* maps a model state to C/2 capacity and energy with the observation model, anchored at the
  measured electrode state and resistance profile of the reference test.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, nnls

from . import degradation as dg
from . import performance as pf

MODES = ["LLI", "LAM_PE", "LAM_NE"]
KEY = ["cell_id", "file_label", "anchor_seg"]
R_COLS = ["R10_dis_20", "R10_dis_50", "R10_dis_80"]
SOC_COLS = ["soc_dis_20", "soc_dis_50", "soc_dis_80"]

# calibrated parameters of the two model structures (gamma = 0: no SEI renewal memory)
FIT_SEI = ["k_rest", "k_float", "k_cyc", "k_cv", "ell_init", "a_p", "a_n", "b_p", "b_n"]
FIT_SEI_RENEWAL = FIT_SEI + ["gamma"]
LOWER = dict(k_rest=1e-4, k_float=1e-4, k_cyc=1e-4, k_cv=0.2, gamma=0.0, ell_init=1e-3, a_p=0.0, a_n=0.0,
             b_p=0.0, b_n=0.0, theta_n=0.0)
UPPER = dict(k_rest=0.2, k_float=0.2, k_cyc=0.5, k_cv=5.0, gamma=0.5, ell_init=1.0, a_p=0.01, a_n=0.01,
             b_p=20.0, b_n=20.0, theta_n=1.0)
UNITS = dict(k_rest="Ah d^-1/2", k_float="Ah d^-1/2", k_cyc="Ah d^-1/2", k_cv="-", gamma="Ah^-1", ell_init="Ah",
             a_p="EFC^-1", a_n="EFC^-1", b_p="-", b_n="-", theta_n="-")
MEANING = dict(
    k_rest="SEI growth constant, storage at 90 % SoC",
    k_float="SEI growth constant, float at 4.2 V",
    k_cyc="SEI growth constant during cycling (CC charge)",
    k_cv="multiplier of the cycling SEI constant for CC-CV charging",
    gamma="SEI renewal per Ah of throughput (passivation memory)",
    ell_init="initial passivation state (lithium in the intact SEI)",
    a_p="PE active-material loss per equivalent full cycle",
    a_n="NE active-material loss per equivalent full cycle",
    b_p="PE active-material loss per SEI lithium loss (per Q_nom)",
    b_n="NE active-material loss per SEI lithium loss (per Q_nom)",
    theta_n="lithiation of lost graphite (fixed)")
EXPOSURE_NAMES = ["t_rest", "t_float", "Q_cc", "Q_cccv"]


@dataclass
class CellData:
    cell_id: str
    group: int
    t: np.ndarray                 # days since the start of the first record, every pre-knee valid RPT
    Ah: np.ndarray                # cumulative throughput (Ah)
    i_dma: np.ndarray             # indices (into t) of RPTs with a degradation-mode analysis
    modes: np.ndarray             # (n_dma, 3) measured LLI, LAM_PE, LAM_NE relative to the first DMA RPT
    C_p1: float                   # measured electrode state at the first DMA RPT (Ah)
    C_n1: float
    n_Li1: float
    s_p1: float                   # full-state compositions at the first DMA RPT
    s_n1: float
    i_R: np.ndarray               # indices with a valid 50 % SoC pulse resistance
    R50: np.ndarray               # (Ohm) at i_R
    Q: np.ndarray                 # measured C/2 capacity at every RPT (Ah)
    E: np.ndarray                 # measured C/2 energy (Wh)
    R_profile1: np.ndarray        # 10-s resistances at 20/50/80 % SoC at the first DMA RPT (Ohm)
    soc_points1: np.ndarray
    keys: list = field(default_factory=list)
    schedule: list = field(default_factory=list)
    C_n0: float = 3.2             # BoL NE capacity used for the trapped-lithium term


def cell_data(rpt: pd.DataFrame, dmaf: pd.DataFrame, regimes: pd.DataFrame) -> list[CellData]:
    """Calibration data of every cell (pre-knee valid RPTs; cells with >= 3 DMA RPTs)."""
    r = rpt[rpt.valid].merge(regimes, on=KEY, how="left")
    r = r[r.regime == "pre-knee"].merge(dmaf[KEY + ["C_p", "C_n", "n_Li", "s_p0", "s_n0"]], on=KEY, how="left")
    out = []
    for cid, g in r.groupby("cell_id"):
        g = g.sort_values("t_days").reset_index(drop=True)
        i_dma = np.flatnonzero(g.C_p.notna().to_numpy())
        if len(i_dma) < 3:
            continue
        f = g.iloc[i_dma[0]]
        modes = np.column_stack([1 - g.n_Li.to_numpy()[i_dma] / f.n_Li, 1 - g.C_p.to_numpy()[i_dma] / f.C_p,
                                 1 - g.C_n.to_numpy()[i_dma] / f.C_n])
        i_R = np.flatnonzero(g.R50.notna().to_numpy())
        Rp = f[R_COLS].to_numpy(float)
        if np.isfinite(Rp).sum() < 2:                    # use the nearest RPT with a resistance profile
            ok = g[R_COLS].notna().sum(axis=1) >= 2
            j = int(np.argmin(np.where(ok, np.abs(g.t_days - f.t_days), np.inf)))
            Rp = g.loc[j, R_COLS].to_numpy(float)
            sp = g.loc[j, SOC_COLS].to_numpy(float)
        else:
            sp = f[SOC_COLS].to_numpy(float)
        sp = np.where(np.isfinite(sp), sp, [0.2, 0.5, 0.8])
        grp = int(g.group.iloc[0])
        cd = CellData(cid, grp, g.t_days.to_numpy(float), g.Ah_cum.to_numpy(float), i_dma, modes,
                      float(f.C_p), float(f.C_n), float(f.n_Li), float(f.s_p0), float(f.s_n0), i_R,
                      g.R50.to_numpy(float)[i_R], g.Q_C2.to_numpy(float), g.E_C2.to_numpy(float), Rp, sp,
                      keys=[tuple(x) for x in g[KEY].to_numpy()])
        cd.schedule = dg.schedule_from_times(grp, cd.t, cd.Ah)
        out.append(cd)
    return out


def truncate_cell(c: CellData, t_max: float, min_dma: int = 3) -> CellData | None:
    """Copy of the cell data restricted to the RPTs at t <= t_max (None if fewer than ``min_dma``
    analyzed RPTs remain). The anchor (first analyzed RPT) is unchanged."""
    n = int(np.sum(c.t <= t_max))
    keep = c.i_dma < n
    if keep.sum() < min_dma:
        return None
    kr = c.i_R < n
    out = replace(c, t=c.t[:n].copy(), Ah=c.Ah[:n].copy(), i_dma=c.i_dma[keep].copy(), modes=c.modes[keep].copy(),
                  i_R=c.i_R[kr].copy(), R50=c.R50[kr].copy(), Q=c.Q[:n].copy(), E=c.E[:n].copy(), keys=list(c.keys[:n]))
    out.schedule = dg.schedule_from_times(c.group, out.t, out.Ah)
    return out


def run(c: CellData, p: dg.Params) -> list:
    """States at every RPT of the cell (simulation from t = 0).

    The BoL negative-electrode capacity is not measured (the first analyzed RPT may lie after the
    start of the test); it is defined self-consistently for the parameters ``p`` as
    C_n0 = C_n1 / (1 - m_n(t_1)), with m_n(t_1) the simulated LAM_NE at the first analyzed RPT.
    Because the SEI and active-material states do not depend on C_n0 and the trapped lithium is
    exactly L_n = theta_n C_n0 m_n, this needs a single simulation. The value is stored in ``c.C_n0``.
    """
    marks, _ = dg.simulate(c.schedule, p, C_n0=1.0)
    c.C_n0 = c.C_n1 / (1.0 - marks[c.i_dma[0]].m_n)
    for s in marks:
        s.L_n = p.theta_n * c.C_n0 * s.m_n
    return marks


def relative_modes(c: CellData, marks: list) -> np.ndarray:
    """Model LLI, LAM_PE, LAM_NE at the DMA RPTs relative to the first DMA RPT."""
    m1 = marks[c.i_dma[0]]
    out = []
    for i in c.i_dma:
        s = marks[i]
        out.append((((s.L + s.L_n) - (m1.L + m1.L_n)) / c.n_Li1,
                    1 - (1 - s.m_p) / (1 - m1.m_p),
                    1 - (1 - s.m_n) / (1 - m1.m_n)))
    return np.array(out)


def predict_modes(c: CellData, p: dg.Params) -> np.ndarray:
    return relative_modes(c, run(c, p))


def residuals(x, names, cells: list[CellData], sigma: np.ndarray, base: dg.Params) -> np.ndarray:
    p = base.with_vector(names, x)
    r = []
    for c in cells:
        S = predict_modes(c, p)
        r.append(((S[1:] - c.modes[1:]) / sigma).ravel())
    return np.concatenate(r)


def calibrate(cells: list[CellData], sigma: np.ndarray, names, starts: list[dg.Params], base: dg.Params | None = None,
              max_nfev: int = 300) -> tuple[dg.Params, object, list]:
    """Weighted least squares from several starting points; returns the best fit, its result
    object and the costs of all starts (multi-start check of the optimum)."""
    base = base or dg.Params()
    lo = np.array([LOWER[n] for n in names])
    hi = np.array([UPPER[n] for n in names])
    best, costs = None, []
    for s0 in starts:
        x0 = np.clip(s0.as_vector(names), lo + 1e-9, hi - 1e-9)
        scale = np.maximum(np.abs(x0), 1e-4)
        r = least_squares(residuals, x0, bounds=(lo, hi), x_scale=scale, args=(names, cells, sigma, base),
                          max_nfev=max_nfev, xtol=1e-9, ftol=1e-9, method="trf")
        costs.append(float(r.cost))
        if best is None or r.cost < best.cost:
            best = r
    return base.with_vector(names, best.x), best, costs


def set_bol_capacity(cells: list[CellData], p: dg.Params) -> None:
    """Set ``c.C_n0`` of every cell for the parameters ``p`` (see :func:`run`)."""
    for c in cells:
        run(c, p)


# --------------------------------------------------------------------------- resistance growth

def exposure_increments(c: CellData, marks: list) -> np.ndarray:
    """Exposure increments since the first resistance measurement of the cell (rows: i_R)."""
    X = np.array([marks[i].exposures() for i in c.i_R])
    return X - X[0]


def state_regressors(s: dg.State, n_Li1: float) -> np.ndarray:
    """Regressors of the state resistance law: lithium consumed (fraction of the cell's lithium
    inventory n_Li1) and the active-area loss terms 1/(1-m) - 1 of both electrodes (the current
    density on the remaining active area grows as 1/(1-m))."""
    return np.array([(s.L + s.L_n) / n_Li1, 1 / (1 - s.m_p) - 1, 1 / (1 - s.m_n) - 1])


def state_increments(c: CellData, marks: list) -> np.ndarray:
    """State regressors since the first resistance measurement (rows: i_R)."""
    X = np.array([state_regressors(marks[i], c.n_Li1) for i in c.i_R])
    return X - X[0]


def resistance_design(cells: list[CellData], p: dg.Params, law: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xs, ys, ids = [], [], []
    for c in cells:
        if len(c.i_R) < 2:
            continue
        marks = run(c, p)
        X = exposure_increments(c, marks) if law == "exposure" else state_increments(c, marks)
        Xs.append(X[1:])
        ys.append((c.R50 - c.R50[0])[1:])
        ids += [c.cell_id] * (len(c.i_R) - 1)
    return np.vstack(Xs), np.concatenate(ys), np.array(ids)


def fit_resistance(cells: list[CellData], p: dg.Params, law: str) -> np.ndarray:
    """Non-negative least squares without intercept (resistance cannot decrease with exposure)."""
    X, y, _ = resistance_design(cells, p, law)
    ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    scale = np.maximum(np.abs(X[ok]).max(axis=0), 1e-12)
    coef, _ = nnls(X[ok] / scale, y[ok])
    return coef / scale


def predict_dR(c: CellData, marks: list, coef: np.ndarray, law: str, idx=None) -> np.ndarray:
    """Resistance increase since the first DMA RPT at the RPT indices ``idx`` (default: all)."""
    idx = np.arange(len(marks)) if idx is None else np.asarray(idx)
    ref = marks[c.i_dma[0]]
    if law == "exposure":
        X = np.array([marks[i].exposures() - ref.exposures() for i in idx])
    else:
        r0 = state_regressors(ref, c.n_Li1)
        X = np.array([state_regressors(marks[i], c.n_Li1) - r0 for i in idx])
    return X @ coef


# --------------------------------------------------------------------------- performance

def anchored_state(c: CellData, marks: list, i: int) -> tuple[float, float, float]:
    """(C_p, C_n, n_Li) at RPT i from the measured state at the first DMA RPT and the simulated
    changes since then."""
    m1, s = marks[c.i_dma[0]], marks[i]
    n_Li = c.n_Li1 - ((s.L + s.L_n) - (m1.L + m1.L_n))
    C_p = c.C_p1 * (1 - s.m_p) / (1 - m1.m_p)
    C_n = c.C_n1 * (1 - s.m_n) / (1 - m1.m_n)
    return C_p, C_n, n_Li


def predict_performance(c: CellData, marks: list, dR: np.ndarray, P: pf.Potentials, obs: dict, V_full: float,
                        idx=None) -> tuple[np.ndarray, np.ndarray]:
    """C/2 capacity and energy at the RPT indices ``idx`` from the simulated state; resistance
    profile = measured profile of the first DMA RPT + predicted increase (uniform over SoC).

    A simulated state without a composition that satisfies lithium conservation within the
    electrode windows (possible only far outside the calibration domain) is physically
    infeasible; its capacity and energy are returned as NaN."""
    idx = np.arange(len(marks)) if idx is None else np.asarray(idx)
    Qs, Es = [], []
    for k, i in enumerate(idx):
        C_p, C_n, n_Li = anchored_state(c, marks, i)
        try:
            s0 = pf.full_state(P, C_p, C_n, n_Li, V_full=V_full, branch="avg")
        except ValueError:
            Qs.append(np.nan)
            Es.append(np.nan)
            continue
        o = pf.discharge(P, C_p, C_n, n_Li, c.R_profile1 + dR[k], k_R=obs["k_R"], tau_p=obs.get("tau_p", 0.0),
                         tau_n=obs.get("tau_n", 0.0), s_start=s0, soc_points=c.soc_points1)
        Qs.append(o["Q"])
        Es.append(o["E"])
    return np.array(Qs), np.array(Es)
