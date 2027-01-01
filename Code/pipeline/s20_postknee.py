"""Stage 20 - Oxford group 5 (continuous C/2 cycling): the knee and post-knee degradation.

The degradation model is calibrated on pre-knee data only (stage 13 identifies a knee in the three
cells of group 5 and in no other cell). This stage examines the knee separately:

(a) trajectories through the knee: capacity, resistance, energy, rate capability k24 and the
    degradation modes against EFC, with the knee onset and knee point of every cell;
(b) replicate divergence through the knee: D_inc(EFC) of the three replicate pairs from their first
    co-timed test (common age; EFC on the absolute scale of the pair), the EFC at which D_inc first exceeds 1, 2 and 3 relative to the earliest knee onset of the
    pair, and the contribution of knee-timing dispersion (difference of the onsets times the
    post-knee fade rate);
(c) diagnostics at matched capacity before the knee (q = 0.97, 0.95, 0.93, interpolated within each
    cell) against the remaining EFC to the knee onset (descriptive: three cells);
(d) the pre-knee degradation model extrapolated through the knee: prediction error of q, r and e
    against EFC relative to the onset (domain of validity), and the growth of the residual as an
    indicator of the regime change.

Outputs (Results/postknee): g5_trajectories.csv, g5_pair_divergence.csv, g5_pair_summary.csv,
         g5_matched_diagnostics.csv, g5_model_extrapolation.csv, postknee.json
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.analysis import common_origin  # noqa: E402
from epepd.config import DATA_METADATA, DATA_PROCESSED, RESULTS, ensure_dirs  # noqa: E402
from epepd.electrochem import degradation as dg  # noqa: E402
from epepd.electrochem import rom  # noqa: E402
from epepd.electrochem import rom_validation as rv  # noqa: E402
from epepd.framework import align_pair  # noqa: E402

OUT = RESULTS / "postknee"
SCALES = np.array([0.01, 0.05, 0.01])
W = 1.0 / SCALES
Q_LEVELS = (0.97, 0.95, 0.93)
CO_TEST_DAYS = 3.0          # RPTs within 3 d are co-timed (cells tested together)
KEY = rom.KEY


def log(msg: str) -> None:
    print(msg, flush=True)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    traj = pd.read_parquet(RESULTS / "oxford" / "trajectories.parquet")
    reg = pd.read_csv(DATA_PROCESSED / "oxford_regimes.csv")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    g5 = traj[traj.group == 5].merge(reg, on=KEY, how="left")
    g5 = g5.drop(columns=[c for c in ("LLI", "LAM_PE", "LAM_NE", "rmse_mV") if c in g5]) \
        .merge(dmaf[KEY + ["LLI", "LAM_PE", "LAM_NE", "rmse_mV"]], on=KEY, how="left")
    g5["k24"] = g5.Q_C2 / g5.Q_C24_dis
    knees = pd.read_csv(RESULTS / "oxford" / "knee_analysis.csv")
    knees = knees[knees.group == 5].set_index("cell_id")
    return g5.sort_values(["cell_id", "EFC"]).reset_index(drop=True), knees


def pair_divergence(g5: pd.DataFrame, knees: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = {c: g.reset_index(drop=True) for c, g in g5.groupby("cell_id")}
    curves, summ = [], []
    for a, b in combinations(sorted(cells), 2):
        A, B = cells[a], cells[b]
        # common origin: first co-timed RPTs (common age); then the EFC axis (continuous cycling: EFC is
        # the natural clock), expressed on the absolute EFC scale of the pair so that it is comparable
        # with the knee onsets
        o = common_origin(A.t_days.to_numpy(), B.t_days.to_numpy(), CO_TEST_DAYS)
        if o is None:
            continue
        A, B = A.iloc[o[0]:].reset_index(drop=True), B.iloc[o[1]:].reset_index(drop=True)
        efc0 = 0.5 * (A.EFC.iloc[0] + B.EFC.iloc[0])
        ta, tb = A.EFC.to_numpy() - A.EFC.iloc[0], B.EFC.to_numpy() - B.EFC.iloc[0]
        tg, Ya, Yb, H = align_pair(ta, A[["q", "r", "e"]].to_numpy(), tb, B[["q", "r", "e"]].to_numpy())
        tg = tg + efc0
        dinc = ((Ya - Ya[0]) - (Yb - Yb[0])) * W
        D = np.max(np.abs(dinc), axis=1)
        onset = min(knees.loc[a, "knee_onset"], knees.loc[b, "knee_onset"])
        for x, d, c in zip(tg, D, np.abs(dinc)):
            curves.append(dict(cell_a=a, cell_b=b, EFC=x, Dinc=d, Dq=c[0], Dr=c[1], De=c[2], efc_minus_onset=x - onset))
        rec = dict(cell_a=a, cell_b=b, onset_a=knees.loc[a, "knee_onset"], onset_b=knees.loc[b, "knee_onset"],
                   knee_a=knees.loc[a, "knee_point"], knee_b=knees.loc[b, "knee_point"],
                   d_onset=abs(knees.loc[a, "knee_onset"] - knees.loc[b, "knee_onset"]), H_obs_EFC=H)
        for eps in (1.0, 2.0, 3.0):
            above = np.flatnonzero(D > eps)
            if len(above):
                j = above[0]
                x = tg[j] if j == 0 else tg[j - 1] + (eps - D[j - 1]) / (D[j] - D[j - 1]) * (tg[j] - tg[j - 1])
                rec[f"EFC_cross_{eps:g}"] = float(x)
                rec[f"EFC_cross_{eps:g}_minus_onset"] = float(x - onset)
            else:
                rec[f"EFC_cross_{eps:g}"] = np.nan
                rec[f"EFC_cross_{eps:g}_minus_onset"] = np.nan
        pre = tg <= onset
        rec["Dinc_max_before_onset"] = float(D[pre].max()) if pre.any() else np.nan
        rec["Dinc_max"] = float(D.max())
        slope_after = np.mean([knees.loc[a, "slope_after"], knees.loc[b, "slope_after"]])
        rec["timing_dispersion_q_pp"] = float(100 * abs(slope_after) * rec["d_onset"])
        summ.append(rec)
    return pd.DataFrame(curves), pd.DataFrame(summ)


def matched_diagnostics(g5: pd.DataFrame, knees: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, g in g5.groupby("cell_id"):
        g = g.dropna(subset=["q"]).sort_values("EFC")
        for ql in Q_LEVELS:
            j = np.flatnonzero(g.q.to_numpy() <= ql)
            if len(j) == 0 or j[0] == 0:
                continue
            i1, i0 = j[0], j[0] - 1
            f = (g.q.iloc[i0] - ql) / (g.q.iloc[i0] - g.q.iloc[i1])
            row = dict(cell_id=c, q_level=ql)
            for col in ("EFC", "t_days", "r", "e", "k24", "LLI", "LAM_PE", "LAM_NE", "rmse_mV"):
                v0, v1 = g[col].iloc[i0], g[col].iloc[i1]
                row[col] = float(v0 + f * (v1 - v0)) if np.isfinite(v0) and np.isfinite(v1) else np.nan
            row["regime"] = g.regime.iloc[i0]
            row["EFC_to_onset"] = knees.loc[c, "knee_onset"] - row["EFC"]
            row["EFC_to_knee"] = knees.loc[c, "knee_point"] - row["EFC"]
            rows.append(row)
    return pd.DataFrame(rows)


def model_extrapolation(knees: pd.DataFrame, refs: dict) -> pd.DataFrame:
    """Pre-knee model run through the knee (all valid RPTs of group 5)."""
    rp = json.loads((RESULTS / "model" / "rom_parameters.json").read_text())
    structure = rp["selection"]["selected"]
    p = dg.Params(**rp[structure]["all"])
    rho = np.array(rp[structure]["resistance"]["state"])
    obsj = rv.load_obs_params()
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    reg = pd.read_csv(DATA_PROCESSED / "oxford_regimes.csv")
    reg_all = reg.assign(regime="pre-knee")                # include every RPT in the cell data
    cells = [c for c in rom.cell_data(rpt[rpt.group == 5], dmaf, reg_all)]
    cells_pre = {c.cell_id: c for c in rom.cell_data(rpt[rpt.group == 5], dmaf, reg)}
    P = rv.avg_potentials()
    rows = []
    for c in cells:
        # the anchor and its state are those of the pre-knee cell data (identical first analyzed RPT)
        marks = rom.run(c, p)
        i1 = int(c.i_dma[0])
        idx = np.arange(i1, len(c.t))
        dR = rom.predict_dR(c, marks, rho, "state", idx)
        Q, E = rom.predict_performance(c, marks, dR, P, obsj["params"]["all_groups"], obsj["V_full"], idx)
        Rref = rv.reference_resistance(c, i1)
        dR_ref = rv.referenced_dR(c, marks, rho, "state", idx, i1)    # since the reference pulse test
        R_at = dict(zip(c.i_R.tolist(), c.R50.tolist()))
        regime = reg.set_index(KEY).loc[[tuple(c.keys[int(i)]) for i in idx], "regime"].to_numpy()
        efc = c.Ah[idx] / (2 * dg.Q_NOM)
        for k, i in enumerate(idx):
            rows.append(dict(cell_id=c.cell_id, rpt_index=int(i), EFC=float(efc[k]), t_days=float(c.t[i]),
                             regime=regime[k], efc_minus_onset=float(efc[k] - knees.loc[c.cell_id, "knee_onset"]),
                             dq_meas_pp=100 * (c.Q[i] - c.Q[i1]) / refs["Q_ref_Ah"],
                             dq_pred_pp=100 * (Q[k] - Q[0]) / refs["Q_ref_Ah"],
                             de_meas_pp=100 * (c.E[i] - c.E[i1]) / refs["E_ref_Wh"],
                             de_pred_pp=100 * (E[k] - E[0]) / refs["E_ref_Wh"],
                             dr_meas_pp=100 * (R_at.get(int(i), np.nan) - Rref) / refs["R_ref_Ohm"],
                             dr_pred_pp=100 * dR_ref[k] / refs["R_ref_Ohm"], n_pre_knee=len(cells_pre[c.cell_id].t)))
    D = pd.DataFrame(rows)
    D["err_dq_pp"] = D.dq_pred_pp - D.dq_meas_pp
    D["err_de_pp"] = D.de_pred_pp - D.de_meas_pp
    D["err_dr_pp"] = D.dr_pred_pp - D.dr_meas_pp
    return D


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    g5, knees = load()
    g5.to_csv(OUT / "g5_trajectories.csv", index=False)
    curves, summ = pair_divergence(g5, knees)
    curves.to_csv(OUT / "g5_pair_divergence.csv", index=False)
    summ.to_csv(OUT / "g5_pair_summary.csv", index=False)
    pd.set_option("display.width", 250)
    log(summ.round(2).to_string())
    M = matched_diagnostics(g5, knees)
    M.to_csv(OUT / "g5_matched_diagnostics.csv", index=False)
    log(M.round(4).to_string())
    X = model_extrapolation(knees, refs)
    X.to_csv(OUT / "g5_model_extrapolation.csv", index=False)
    by = X.groupby("regime").agg(n=("err_dq_pp", "size"), rmse_dq=("err_dq_pp", lambda e: float(np.sqrt(np.nanmean(e ** 2)))),
                                 rmse_de=("err_de_pp", lambda e: float(np.sqrt(np.nanmean(e ** 2)))),
                                 rmse_dr=("err_dr_pp", lambda e: float(np.sqrt(np.nanmean(e ** 2)))),
                                 n_infeasible=("dq_pred_pp", lambda x: int(x.isna().sum()))).reset_index()
    log(by.round(2).to_string())
    info = dict(knees=knees[["knee_onset", "knee_point", "slope_before", "slope_after", "slope_ratio", "q_at_onset",
                             "q_at_knee", "t_at_onset", "t_at_knee"]].reset_index().to_dict(orient="records"),
                onset_EFC_mean=float(knees.knee_onset.mean()), onset_EFC_sd=float(knees.knee_onset.std(ddof=1)),
                onset_EFC_cv=float(knees.knee_onset.std(ddof=1) / knees.knee_onset.mean()),
                knee_EFC_mean=float(knees.knee_point.mean()), knee_EFC_sd=float(knees.knee_point.std(ddof=1)),
                model_error_by_regime=by.to_dict(orient="records"))
    (OUT / "postknee.json").write_text(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
