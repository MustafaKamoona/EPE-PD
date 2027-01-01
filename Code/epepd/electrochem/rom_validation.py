"""Validation utilities of the reduced-order degradation model (Oxford data).

* loading of the calibration data, the mode uncertainty and the observation-model parameters;
* :func:`predict_cells`: predictions of the degradation modes, the 50 % SoC resistance increase
  and the C/2 capacity and energy at every reference test of a set of cells, for one parameter
  vector, one pair of resistance-law coefficient vectors and one observation-model fold;
* :func:`summarize`: error statistics of a prediction table (increments since the first analyzed
  reference test of each cell, so that the observation offset of the anchor cancels).

All increments are expressed in percentage points of the dataset reference values
(Q_ref, E_ref, R_ref).

Resistance increments. R50 is measured only in the pulse tests, which in the Oxford data begin
5-96 days after the first analyzed reference test (the anchor) of most cells. Measured and
predicted resistance increments are therefore both taken since the reference pulse test of
:func:`reference_rpt` (the anchor itself when its R50 was measured or can be interpolated in time);
the predicted increase since the anchor, which drives the capacity and energy predictions, is
shifted by its value at that test (:func:`referenced_dR`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_PROCESSED, RESULTS
from . import degradation as dg
from . import performance as pf
from . import rom

LAWS = ("exposure", "state")
PERF_LAWS = LAWS + ("measured",)      # "measured": diagnostic with the measured resistance increase


def mode_sigma(path: Path | None = None) -> np.ndarray:
    """Uncertainty of a relative degradation mode: sqrt(2) x median block-bootstrap SD."""
    b = pd.read_csv(path or RESULTS / "oxford" / "dma_bootstrap.csv")
    return np.sqrt(2) * np.array([b.n_Li_sd_rel.median(), b.C_p_sd_rel.median(), b.C_n_sd_rel.median()])


def load_obs_params(path: Path | None = None, variant: str = "SPM-R") -> dict:
    """Observation-model parameters per fold (``all_groups`` and ``logo_G<g>``) and V_full_eff."""
    j = json.loads((path or RESULTS / "oxford" / "observation_model.json").read_text())
    return dict(params=j["parameters"][variant], V_full=j["full_state_rule"]["V_full_eff"])


def avg_potentials() -> pf.Potentials:
    """Half-cell potentials averaged over the charge and discharge branches (all six slots)."""
    P = pf.Potentials.from_half_cells()
    return pf.Potentials(P.U_p_avg, P.U_n_avg, P.U_p_avg, P.U_n_avg, P.U_p_avg, P.U_n_avg)


def load_cells(processed: Path | None = None) -> list:
    """Pre-knee calibration data of every Oxford cell (:func:`rom.cell_data`)."""
    d = processed or DATA_PROCESSED
    rpt = pd.read_parquet(d / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(d / "oxford_dma.parquet")
    reg = pd.read_csv(d / "oxford_regimes.csv")
    return rom.cell_data(rpt, dmaf, reg)


def reference_rpt(c, i1: int) -> int:
    """RPT whose R50 is the reference of the resistance increments since RPT ``i1``: ``i1`` itself
    when its R50 was measured or lies between two pulse tests (time interpolation), otherwise the
    nearest pulse test (the first one when ``i1`` precedes every pulse test)."""
    iR = np.asarray(c.i_R, int)
    if len(iR) == 0 or int(i1) in set(iR.tolist()):
        return int(i1)
    tR, t1 = c.t[iR], c.t[i1]
    if len(iR) >= 2 and tR[0] <= t1 <= tR[-1]:
        return int(i1)
    return int(iR[0]) if t1 < tR[0] else int(iR[-1])


def referenced_dR(c, marks: list, coef: np.ndarray, law: str, idx, i1: int) -> np.ndarray:
    """Predicted R50 increase since the reference pulse test of :func:`reference_rpt` at the RPTs
    ``idx`` (the increase since the anchor ``i1``, shifted by its value at the reference test)."""
    dR = rom.predict_dR(c, marks, coef, law, idx)
    i_ref = reference_rpt(c, i1)
    if i_ref != int(i1):
        dR = dR - rom.predict_dR(c, marks, coef, law, [i_ref])[0]
    return dR


def reference_resistance(c, i1: int) -> float:
    """R50 at the reference pulse test of RPT i1 (:func:`reference_rpt`): measured at i1, else
    interpolated in time between pulse tests, else that of the nearest pulse test (NaN without
    pulse tests)."""
    R_at = dict(zip(c.i_R.tolist(), c.R50.tolist()))
    if i1 in R_at:
        return float(R_at[i1])
    if len(c.i_R) >= 2:
        return float(np.interp(c.t[i1], c.t[c.i_R], c.R50))
    if len(c.i_R) == 1:
        return float(c.R50[0])
    return np.nan


def measured_dR(c, idx, i1: int) -> np.ndarray:
    """Measured R50 increase since the reference pulse test of RPT i1 (:func:`reference_rpt`) at the
    RPTs idx (NaN where R50 was not measured, including i1 when it precedes the reference test)."""
    R_at = dict(zip(c.i_R.tolist(), c.R50.tolist()))
    Rref = reference_resistance(c, i1)
    if not np.isfinite(Rref) or len(c.i_R) < 2:
        return np.full(len(idx), np.nan)
    i_ref = reference_rpt(c, i1)
    return np.array([0.0 if int(i) == i_ref else R_at.get(int(i), np.nan) - Rref for i in idx])


def predict_cells(cells, p: dg.Params, coefs: dict, P: pf.Potentials, obs: dict, V_full: float, fold: str,
                  structure: str, perf_laws=PERF_LAWS) -> pd.DataFrame:
    """Predictions at every RPT (from the first analyzed one) of the given cells.

    ``coefs`` maps each resistance law to its coefficient vector. Columns: identifiers, time,
    throughput, measured Q, E, R50 and modes; the reference pulse test of the resistance increments
    (rpt_ref, tau_ref_days) and its R50 (R50_ref); predicted modes, resistance increase since the
    reference pulse test (dR_pred_<law>, each law) and Q, E (each law in ``perf_laws``); simulated
    state (sim_*) including the exposure accumulators.
    """
    rows = []
    for c in cells:
        marks = rom.run(c, p)
        S = rom.relative_modes(c, marks)
        dma_pos = {int(i): k for k, i in enumerate(c.i_dma)}
        i1 = int(c.i_dma[0])
        i_ref = reference_rpt(c, i1)
        idx = np.arange(i1, len(marks))
        dR = {law: rom.predict_dR(c, marks, coefs[law], law, idx) for law in LAWS}     # since the anchor
        shift = {law: (rom.predict_dR(c, marks, coefs[law], law, [i_ref])[0] if i_ref != i1 else 0.0) for law in LAWS}
        dR_meas = measured_dR(c, idx, i1)                                              # since the reference test
        # diagnostic with the measured resistance: before the first pulse test, the increase since the
        # anchor is bridged by the state law
        dR["measured"] = dR_meas + shift["state"]
        dR["measured"][0] = 0.0                                                        # the anchor itself
        QE = {}
        for law in perf_laws:
            ok = np.isfinite(dR[law])
            Qp, Ep = np.full(len(idx), np.nan), np.full(len(idx), np.nan)
            if ok.any():
                q_, e_ = rom.predict_performance(c, marks, dR[law][ok], P, obs, V_full, idx[ok])
                Qp[ok], Ep[ok] = q_, e_
            QE[law] = (Qp, Ep)
        R_at = dict(zip(c.i_R.tolist(), c.R50.tolist()))
        Rref = reference_resistance(c, i1)
        for k, i in enumerate(idx):
            row = dict(structure=structure, fold=fold, cell_id=c.cell_id, group=c.group, rpt_index=int(i),
                       t_days=c.t[i], tau_days=c.t[i] - c.t[i1], Ah=c.Ah[i], dEFC=(c.Ah[i] - c.Ah[i1]) / (2 * dg.Q_NOM),
                       Q_meas=c.Q[i], E_meas=c.E[i], Q_meas1=c.Q[i1], E_meas1=c.E[i1],
                       R50_meas=R_at.get(int(i), np.nan), R50_ref=Rref, rpt_ref=i_ref,
                       tau_ref_days=c.t[i_ref] - c.t[i1], C_n0=c.C_n0)
            for law in perf_laws:
                Qp, Ep = QE[law]
                row[f"Q_pred_{law}"], row[f"E_pred_{law}"] = Qp[k], Ep[k]
                row[f"Q_pred1_{law}"], row[f"E_pred1_{law}"] = Qp[0], Ep[0]
            for law in LAWS:
                row[f"dR_pred_{law}"] = dR[law][k] - shift[law]                         # since the reference test
            row["dR_pred_measured"] = dR_meas[k]
            s = marks[i]
            row.update(sim_L=s.L, sim_ell=s.ell, sim_m_p=s.m_p, sim_m_n=s.m_n, sim_L_n=s.L_n,
                       **{f"sim_{n}": v for n, v in zip(dg.EXPOSURES, s.exposures())})
            if int(i) in dma_pos:
                j = dma_pos[int(i)]
                for m, name in enumerate(rom.MODES):
                    row[f"{name}_meas"] = c.modes[j, m]
                    row[f"{name}_pred"] = S[j, m]
            rows.append(row)
    return pd.DataFrame(rows)


def _rmse(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan


def summarise(pr: pd.DataFrame, Q_ref: float, E_ref: float, R_ref: float, perf_laws=PERF_LAWS) -> dict:
    """Error statistics (pp) of a prediction table, excluding the anchor RPT of every cell."""
    out = dict(n_rpt=int(len(pr)), n_cells=int(pr.cell_id.nunique()))
    d = pr[pr.rpt_index > pr.groupby("cell_id").rpt_index.transform("min")]
    for name in rom.MODES:
        e = (d[f"{name}_pred"] - d[f"{name}_meas"]).dropna() * 100
        out[f"rmse_{name}_pp"] = _rmse(e)
        out[f"bias_{name}_pp"] = float(e.mean()) if len(e) else np.nan
    for law in perf_laws:
        dq = 100 * ((d[f"Q_pred_{law}"] - d[f"Q_pred1_{law}"]) - (d.Q_meas - d.Q_meas1)) / Q_ref
        de = 100 * ((d[f"E_pred_{law}"] - d[f"E_pred1_{law}"]) - (d.E_meas - d.E_meas1)) / E_ref
        out.update({f"rmse_dq_{law}_pp": _rmse(dq), f"mae_dq_{law}_pp": float(dq.abs().mean()),
                    f"bias_dq_{law}_pp": float(dq.mean()), f"rmse_de_{law}_pp": _rmse(de),
                    f"mae_de_{law}_pp": float(de.abs().mean()), f"bias_de_{law}_pp": float(de.mean())})
    for law in LAWS:
        er = (d.R50_ref + d[f"dR_pred_{law}"] - d.R50_meas).dropna() / R_ref * 100
        out[f"rmse_dr_{law}_pp"] = _rmse(er)
        out[f"bias_dr_{law}_pp"] = float(er.mean()) if len(er) else np.nan
    # persistence references (no change since the first analyzed RPT)
    out["rmse_dq_persistence_pp"] = _rmse(100 * (d.Q_meas - d.Q_meas1) / Q_ref)
    out["rmse_de_persistence_pp"] = _rmse(100 * (d.E_meas - d.E_meas1) / E_ref)
    out["rmse_dr_persistence_pp"] = _rmse(100 * (d.R50_meas - d.R50_ref) / R_ref)
    for name in rom.MODES:
        out[f"rmse_{name}_persistence_pp"] = _rmse(100 * d[f"{name}_meas"].dropna())
    return out
