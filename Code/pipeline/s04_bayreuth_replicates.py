"""Stage 4 - Bayreuth: prognostic divergence of replicate cells under identical protocols.

Every one of the 24 aging conditions was applied to two cells from the same production batch.
Both cells of a pair start from the same nominal state and follow the same future protocol, so their
in-situ performance trajectories are a direct experimental test of predictive equivalence at
matched initial health. Each cell belongs to exactly one pair, hence pairs are statistically
independent.

Performance vector (in-situ, at the aging temperature and rate), normalized by the mean of the two
cells at the first aging cycle:
    q  discharge capacity, e  discharge energy, r  30-s discharge resistance after the 10 min rest.
Tolerance scales: 1 % (q), 1 % (e), 5 % (r).
The 10-min rest before the in-situ discharge of every aging cycle is distinct from the rests of
the 25 degC check-ups (3 h before the charge pulse and 1.83 h before the discharge pulse).

Kaplan-Meier summary at 70 aging cycles: S(70) with a log-log (Greenwood) 95 % interval, the
censoring-aware divergence probability 1 - S(70), the risk set and the censoring before cycle 70,
and, separately, the observed fraction of pairs with an event and its Wilson interval.

Outputs: Results/bayreuth/{replicate_pairs.csv, replicate_curves.parquet, km_*.csv, noise.csv,
         checkup_features.csv, eol_matched_capacity_pairs.csv}
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.analysis import analyse_pair, divergence_curve  # noqa: E402
from epepd.analysis.curve_features import dva_features  # noqa: E402
from epepd.config import DATA_PROCESSED, RESULTS, ensure_dirs  # noqa: E402
from epepd.stats import kaplan_meier, km_loglog_ci, km_median, km_rmst, km_value, wilson_ci  # noqa: E402

SCALES = np.array([0.01, 0.01, 0.05])
WEIGHTS = 1.0 / SCALES
OUT = RESULTS / "bayreuth"


def cell_trajectories(cyc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    a = cyc[cyc.is_ageing_cycle].sort_values(["cell", "t_start_h"])
    out = {}
    for c, g in a.groupby("cell"):
        g = g.reset_index(drop=True)
        g["k"] = np.arange(len(g))                     # aging cycles since the first one (5 h each)
        out[c] = g
    return out


def noise_floor(traj: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Cycle-to-cycle measurement noise: robust SD of first differences of detrended series."""
    rows = []
    for c, g in traj.items():
        rec = {"cell": c}
        for col in ("Q_dis", "E_dis", "R_30s"):
            x = g[col].to_numpy()
            x = x / np.nanmean(x[:3])
            d2 = x[2:] - 2 * x[1:-1] + x[:-2]          # second differences remove smooth trends
            rec[f"noise_{col}"] = float(1.4826 * np.nanmedian(np.abs(d2 - np.nanmedian(d2))) / np.sqrt(6))
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    cyc = pd.read_parquet(DATA_PROCESSED / "bayreuth_cycles.parquet")
    meta = pd.read_csv(DATA_PROCESSED / "bayreuth_meta.csv")
    traj = cell_trajectories(cyc)
    noise = noise_floor(traj)
    noise.to_csv(OUT / "noise.csv", index=False)

    rows, curves = [], []
    for (T, cr), g in meta.groupby(["T_degC", "c_rate"]):
        cells = sorted(g.cell)
        if len(cells) != 2:
            continue
        a, b = cells
        ga, gb = traj[a], traj[b]
        ref = {col: 0.5 * (ga[col].iloc[0] + gb[col].iloc[0]) for col in ("Q_dis", "E_dis", "R_30s")}
        Y = {c: np.column_stack([traj[c]["Q_dis"] / ref["Q_dis"], traj[c]["E_dis"] / ref["E_dis"],
                                 traj[c]["R_30s"] / ref["R_30s"]]) for c in (a, b)}
        t = {c: traj[c]["k"].to_numpy(float) for c in (a, b)}
        for p, ptag in ((np.inf, "inf"), (2.0, "2")):
            res = analyse_pair(t[a], Y[a], t[b], Y[b], WEIGHTS, p=p)
            rows.append(dict(T_degC=T, c_rate=cr, cell_a=a, cell_b=b, norm=ptag,
                             q0_a=Y[a][0, 0], q0_b=Y[b][0, 0], fade_a=1 - traj[a].Q_dis.iloc[-1] / traj[a].Q_dis.iloc[0],
                             fade_b=1 - traj[b].Q_dis.iloc[-1] / traj[b].Q_dis.iloc[0], **res))
        tg, D, Dinc = divergence_curve(t[a], Y[a], t[b], Y[b], WEIGHTS, np.inf)
        curves.append(pd.DataFrame(dict(T_degC=T, c_rate=cr, cell_a=a, cell_b=b, k=tg, D=D, Dinc=Dinc)))
        for c in (a, b):
            curves.append(pd.DataFrame(dict(T_degC=T, c_rate=cr, cell_a=a, cell_b=b, member=c, k=t[c],
                                            q=Y[c][:, 0], e=Y[c][:, 1], r=Y[c][:, 2])))
    pairs = pd.DataFrame(rows)
    pairs["fade_diff_pp"] = 100 * (pairs.fade_a - pairs.fade_b).abs()
    pairs.to_csv(OUT / "replicate_pairs.csv", index=False)
    pd.concat(curves, ignore_index=True).to_parquet(OUT / "replicate_curves.parquet", index=False)

    # Kaplan-Meier of equivalence horizons (pairs independent), per tolerance
    km_rows = []
    for ptag in ("inf", "2"):
        P = pairs[pairs.norm == ptag]
        for e in ("0.5", "1", "2", "3"):
            for kind in ("", "inc"):
                Tcol = f"T{kind}_{e}"
                Ecol = f"event{kind}_{e}" if kind else f"event_{e}"
                km = kaplan_meier(P[Tcol], P[Ecol].astype(bool))
                km.assign(norm=ptag, eps=float(e), kind=kind or "absolute").to_csv(
                    OUT / f"km_{ptag}_{kind or 'abs'}_{e}.csv", index=False)
                T_, E_ = P[Tcol].to_numpy(float), P[Ecol].astype(bool).to_numpy()
                S70 = km_value(km, 70.0)
                lo, hi = km_loglog_ci(km, 70.0)
                wlo, whi = wilson_ci(int(E_.sum()), len(P))
                km_rows.append(dict(norm=ptag, eps=float(e), kind=kind or "absolute", n=len(P),
                                    events=int(E_.sum()), median=km_median(km), rmst_70=km_rmst(km, 70.0),
                                    S_70=S70, S_70_loglog_ci_lo=lo, S_70_loglog_ci_hi=hi,
                                    divergence_prob_70=1.0 - S70, divergence_prob_70_ci_lo=1.0 - hi if np.isfinite(hi) else np.nan,
                                    divergence_prob_70_ci_hi=1.0 - lo if np.isfinite(lo) else np.nan,
                                    n_risk_70=int(np.sum(T_ >= 70.0 - 1e-9)),
                                    n_censored_before_70=int(np.sum(~E_ & (T_ < 70.0 - 1e-9))),
                                    last_event=float(T_[E_].max()) if E_.any() else np.nan,
                                    observed_event_fraction=float(E_.mean()), observed_fraction_wilson_lo=wlo,
                                    observed_fraction_wilson_hi=whi))
    pd.DataFrame(km_rows).to_csv(OUT / "km_summary.csv", index=False)

    # Check-up features (25 degC): capacity, pulse resistance, DVA of the 0.05C discharge
    chk = pd.read_parquet(DATA_PROCESSED / "bayreuth_checkups.parquet")
    pul = pd.read_parquet(DATA_PROCESSED / "bayreuth_pulses.parquet")
    crv = pd.read_parquet(DATA_PROCESSED / "bayreuth_curves.parquet")
    feats = []
    for (c, st), g in crv[crv.branch == "pocv_dis"].groupby(["cell", "stage"]):
        f = dva_features(g.Q.to_numpy(), g.V.to_numpy())
        feats.append(dict(cell=c, stage=st, **f))
    feats = pd.DataFrame(feats)
    pr = pul.pivot_table(index=["cell", "stage"], columns="direction", values="R_10s", aggfunc="first")
    pr.columns = [f"R10_{c}" for c in pr.columns]
    pr1 = pul.pivot_table(index=["cell", "stage"], columns="direction", values="R_0.1s", aggfunc="first")
    pr1.columns = [f"R0p1_{c}" for c in pr1.columns]
    cf = chk.merge(feats, on=["cell", "stage"], how="left").merge(pr.reset_index(), on=["cell", "stage"], how="left")
    cf = cf.merge(pr1.reset_index(), on=["cell", "stage"], how="left").merge(meta[["cell", "T_degC", "c_rate"]], on="cell")
    cf.to_csv(OUT / "checkup_features.csv", index=False)

    # End-of-life state ambiguity: all cross-condition pairs with matched 25 degC capacity
    eol = cf[cf.stage == "eol"].set_index("cell")
    bol = cf[cf.stage == "bol"].set_index("cell")
    q_ref = bol.Q_cccv.median()
    r_ref = bol.R10_discharge.median()
    mp = []
    for a, b in combinations(eol.index, 2):
        dq = (eol.Q_cccv[a] - eol.Q_cccv[b]) / q_ref
        mp.append(dict(cell_a=a, cell_b=b, same_condition=bool((eol.T_degC[a] == eol.T_degC[b]) and (eol.c_rate[a] == eol.c_rate[b])),
                       dq=dq, dr=(eol.R10_discharge[a] - eol.R10_discharge[b]) / r_ref,
                       dpeak1=eol.get("peak1_z", pd.Series(np.nan, index=eol.index))[a] - eol.get("peak1_z", pd.Series(np.nan, index=eol.index))[b],
                       dVmean=eol.V_mean[a] - eol.V_mean[b], T_a=eol.T_degC[a], T_b=eol.T_degC[b]))
    pd.DataFrame(mp).to_csv(OUT / "eol_matched_capacity_pairs.csv", index=False)

    summ = pairs[pairs.norm == "inf"][["T_degC", "c_rate", "cell_a", "cell_b", "D0", "Dmax", "Dinc_max", "T_1", "event_1",
                                       "fade_diff_pp", "argmax_component"]]
    print(summ.round(3).to_string())
    print(pd.DataFrame(km_rows).round(3).to_string())
    print("noise (median over cells):", noise.drop(columns="cell").median().round(5).to_dict())
    # rests: aging cycles (rest before the in-situ discharge, at the aging temperature) and the
    # pulse tests of the 25 degC check-ups
    ag = cyc[cyc.is_ageing_cycle]
    pul_rest = pul.groupby(["stage", "direction"]).rest_before_h.agg(["min", "max"]).reset_index()
    rests = dict(ageing_cycle_rest_before_discharge_min=dict(min=float(ag.rest_before_h.min() * 60),
                                                             max=float(ag.rest_before_h.max() * 60), n=int(len(ag))),
                 ageing_cycles_per_cell=ag.groupby("cell").size().value_counts().sort_index().to_dict(),
                 checkup_pulse_rest_before_h=[{k: (float(v) if not isinstance(v, str) else v) for k, v in r.items()}
                                              for r in pul_rest.to_dict("records")])
    (OUT / "summary.json").write_text(json.dumps(dict(n_pairs=int(len(pairs) / 2), scales=SCALES.tolist(), rests=rests),
                                                 indent=1, default=str))


if __name__ == "__main__":
    main()
