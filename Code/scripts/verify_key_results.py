"""Independent verification of the key reported numerical results of EPE-PD.

Usage (from the project root, after the pipeline)::

    python Code/scripts/verify_key_results.py

Every check recomputes a reported value from the saved record-level results with code that is
independent of the pipeline functions that produced the reported value (plain NumPy/pandas, or a
third-party implementation: statsmodels for Kaplan-Meier and Wilson intervals, scikit-learn for ROC
AUC, SciPy for the Kolmogorov-Smirnov test), and compares it with

* the reported value (``REPORTED``, at the reported precision), and
* the value in the pipeline's summary file (``pipeline``), where one exists.

A check passes when the independent value rounds to the reported value (tolerance: half a unit of
the last printed digit) and agrees with the pipeline value to 1e-6 (relative). Results are written to
``Results/verification/key_results_verification.csv``; the exit code is 1 if any check fails.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))
from epepd.config import RESULTS as R  # noqa: E402  (EPEPD_RESULTS, default Results/)

W = 1.0 / np.array([0.01, 0.05, 0.01])          # tolerance scales of q, r, e
CO_TEST_DAYS = 3.0                              # tests within 3 d are co-timed (cells tested together)
CHECKS: list[dict] = []

# Reported values (value, decimals). Percentages in %.
REPORTED = {
    "rep_pairs": (25, 0), "rep_excluded": (2, 0), "rep_pairs_noG5": (22, 0),
    "rep_median_H200": (0.80, 2), "rep_share_gt1_H200": (36, 0),
    "rep_S100": (0.68, 2), "rep_S200": (56, 0), "rep_RMST200": (148, 0),
    "shift_S100": (0.65, 2), "shift_RMST200": (137, 0), "period_S100": (0.41, 2), "period_RMST200": (100, 0),
    "ox_L2": (88.9, 1), "ox_L3": (92.0, 1), "ox_L4": (92.3, 1), "ox_pairs": (1095, 0), "ox_cell_pairs": (342, 0),
    "ox_gain_L3_L2": (3.1, 1),
    "stanford_primary": (9.3, 1), "stanford_soc0_50_100": (15.7, 1), "stanford_soc25_50_75_100": (26.5, 1),
    "stanford_all_five_soc": (29.9, 1), "stanford_pairs": (204, 0),
    "bayreuth_share": (25, 0), "bayreuth_lo": (12, 0), "bayreuth_hi": (45, 0), "bayreuth_S70": (0.750, 3),
    "bayreuth_eol_n": (17, 0), "bayreuth_eol_pairs": (106, 0), "bayreuth_eol_share": (16.0, 1),
    "rom_dq": (2.54, 2), "rom_LLI": (1.15, 2), "rom_LAM_PE": (1.07, 2), "rom_LAM_NE": (2.06, 2),
    "rom_dr_state": (15.4, 1), "rom_dr_exposure": (17.5, 1),
    "cf_pairs": (977, 0), "cf_cell_pairs": (326, 0),
    "cf_equiv_same": (100.0, 1), "cf_equiv_period": (98.5, 1), "cf_equiv_cross": (92.0, 1), "cf_equiv_all": (93.2, 1),
    "cf_abs_all": (13.3, 1),
    "shapley_cross": (60.9, 1), "shapley_cross_g6": (77.7, 1), "shapley_cross_nog6": (57.3, 1),
    "shapley_same": (22.8, 1), "shapley_period": (14.1, 1), "shapley_cross_min": (48.0, 1),
    "shapley_cross_max": (71.8, 1),
    "bench_diff_model_soh_H100": (0.20, 2),
    "het_cells": (24, 0), "het_sd_us": (0.09, 2), "het_sd_ul": (0.02, 2), "het_sd_ur": (0.11, 2),
    "ks_het_H200": (0.40, 2), "ks_init_H200": (0.12, 2), "ks_noise_H200": (0.07, 2),
    "ks_noise_q_H200": (0.015, 3), "ks_het_q_H200": (0.91, 2),
    "sobol_top1": (0.32, 2), "sobol_top2": (0.30, 2), "sobol_median": (0.37, 2), "sobol_share_gt1": (14, 0),
    "auc_stoch_H100": (0.63, 2), "auc_stoch_H200": (0.63, 2), "auc_model_H100": (0.73, 2), "auc_model_H200": (0.66, 2), "auc_soh_H100": (0.53, 2), "auc_soh_H200": (0.56, 2),
    "mpa_support": (387, 0), "mpa_P_L1": (0.65, 2), "mpa_P_L4": (0.72, 2), "mpa_P_Hst": (0.88, 2),
    "mpa_P_L4H": (0.93, 2), "mpa_d_L4_L1": (0.070, 3), "mpa_d_Hst_L1": (0.19, 2),
    "mpa_sens_support": (388, 0), "mpa_sens_maxdiff": (0.008, 3),
    "mpa_rc_origins_all": (211, 0), "mpa_rc_origins": (90, 0), "mpa_rc_cells": (25, 0),
    "mpa_cov_L1": (0.73, 2), "mpa_cov_L4": (0.69, 2), "mpa_cov_pe_L1": (0.82, 2), "mpa_cov_pe_L4": (0.78, 2),
    "mpa_cov_cal_L1": (0.87, 2), "mpa_cov_cal_L4": (0.87, 2),
}


def check(name: str, source: str, independent: float, key: str | None, pipeline: float | None = None,
          scale: float = 1.0, reported: tuple | None = None) -> None:
    """Record one comparison. ``scale`` converts the independent value to the printed unit (e.g. 100 for %);
    ``key`` names the printed value in REPORTED (``reported`` gives an exact target instead, e.g. 0)."""
    rep, dec = REPORTED[key] if key is not None else reported
    v = float(independent) * scale
    ok_rep = bool(abs(v - rep) <= 0.5 * 10 ** (-dec) + 1e-9)
    ok_pipe = True if pipeline is None else abs(float(pipeline) * scale - v) <= 1e-6 * max(1.0, abs(v))
    CHECKS.append(dict(check=name, source=source, reported=rep, independent=round(v, dec + 3),
                       pipeline=None if pipeline is None else round(float(pipeline) * scale, dec + 3),
                       match_reported=ok_rep, match_pipeline=ok_pipe, status="PASS" if ok_rep and ok_pipe else "FAIL"))


# ------------------------------------------------------------------ measured divergence (Oxford)

def first_cotimed(t_a: np.ndarray, t_b: np.ndarray, window: float = CO_TEST_DAYS):
    """Brute force: the pair of tests within ``window`` days with the earliest later time (ties: the
    smaller time difference); None if the cells were never tested together."""
    best = None
    for i, x in enumerate(t_a):
        for j, y in enumerate(t_b):
            if abs(x - y) <= window:
                key = (max(x, y), abs(x - y), i, j)
                if best is None or key < best:
                    best = key
    return None if best is None else (best[2], best[3])


def dinc_max(t_a, Y_a, t_b, Y_b, H):
    """D_inc,max(H): union grid, linear interpolation, weighted max-norm (plain NumPy)."""
    Hc = min(t_a[-1], t_b[-1])
    if Hc < H:
        return np.nan
    grid = np.union1d(np.union1d(t_a[t_a <= H], t_b[t_b <= H]), [0.0, H])
    A = np.column_stack([np.interp(grid, t_a, Y_a[:, k]) for k in range(3)])
    B = np.column_stack([np.interp(grid, t_b, Y_b[:, k]) for k in range(3)])
    d = (A - A[0]) - (B - B[0])
    return float(np.max(np.max(np.abs(d) * W, axis=1)))


def dense_max(t_a, Y_a, t_b, Y_b, H, step=0.05):
    """Brute-force maximum on a dense grid (checks that the maximum is attained at a node)."""
    g = np.arange(0.0, H + 1e-9, step)
    A = np.column_stack([np.interp(g, t_a, Y_a[:, k]) for k in range(3)])
    B = np.column_stack([np.interp(g, t_b, Y_b[:, k]) for k in range(3)])
    d = (A - A[0]) - (B - B[0])
    return float(np.max(np.max(np.abs(d) * W, axis=1)))


def oxford_replicates() -> None:
    tr = pd.read_parquet(R / "oxford" / "trajectories.parquet")
    tr = tr[tr.valid & tr[["q", "r", "e"]].notna().all(axis=1)].sort_values(["cell_id", "t_days"])
    pr = pd.read_parquet(R / "oxford" / "pairs_0.0025.parquet")
    rep = pr[(pr.design == "replicate") & (pr.norm == "inf")].set_index(["cell_a", "cell_b"])
    cells = {c: g.reset_index(drop=True) for c, g in tr.groupby("cell_id")}
    group = {c: int(g.group.iloc[0]) for c, g in cells.items()}
    rows, excluded, origin_mismatch, dense, diffs = [], 0, 0, [], []
    for a, b in combinations(sorted(cells), 2):
        if group[a] != group[b]:
            continue
        ga, gb = cells[a], cells[b]
        o = first_cotimed(ga.t_days.to_numpy(), gb.t_days.to_numpy())
        if o is None:
            excluded += 1
            continue
        i, j = o
        r = rep.loc[(a, b)]
        origin_mismatch += int((int(r.i_a), int(r.i_b)) != (i, j))
        ta = ga.t_days.to_numpy()[i:] - ga.t_days.iloc[i]
        tb = gb.t_days.to_numpy()[j:] - gb.t_days.iloc[j]
        Ya, Yb = ga[["q", "r", "e"]].to_numpy()[i:], gb[["q", "r", "e"]].to_numpy()[j:]
        v = dinc_max(ta, Ya, tb, Yb, 200.0)
        rows.append(dict(cell_a=a, cell_b=b, group=group[a], mine=v))
        if np.isfinite(v):
            dense.append(dense_max(ta, Ya, tb, Yb, 200.0) - v)
            diffs.append(abs(v - r.Dincmax_H200))
    mine = pd.DataFrame(rows)
    check("Oxford replicate pairs with a common origin", "Sec. 3.4", len(mine), "rep_pairs", len(rep))
    check("Oxford replicate pairs never tested together (excluded)", "Sec. 3.4", excluded, "rep_excluded")
    check("Oxford replicates: origins differing from the pipeline (brute-force first co-timed tests)",
          "pairs_0.0025.parquet", origin_mismatch, None, reported=(0, 0))
    check("Oxford replicates: max |D_inc,max(200 d) independent - pipeline|", "pairs_0.0025.parquet",
          max(diffs), None, reported=(0.0, 6))
    check("Oxford replicates: dense-grid max - node max of D_inc,max(200 d) (Proposition 4)", "trajectories.parquet",
          max(dense), None, reported=(0.0, 6))
    non5 = mine[mine.group != 5]
    meas = pd.read_csv(R / "heterogeneity" / "replicate_measured.csv")
    check("Oxford replicate pairs without G5 (stochastic validation)", "Sec. 3.7", len(non5), "rep_pairs_noG5",
          len(meas))
    check("Oxford replicates (G5 excluded): median D_inc,max(200 d)", "Sec. 4.4", non5.mine.median(),
          "rep_median_H200", meas.Dinc_H200.median())
    check("Oxford replicates (G5 excluded): share with D_inc,max(200 d) > 1 (%)", "Sec. 4.4", (non5.mine > 1).mean(),
          "rep_share_gt1_H200", (meas.Dinc_H200 > 1).mean(), scale=100)

    # Kaplan-Meier of the replicate horizons with statsmodels (eps = 1, incremental, max-norm)
    from statsmodels.duration.survfunc import SurvfuncRight
    rp = rep.reset_index()
    sf = SurvfuncRight(rp["Tinc_1"].to_numpy(float), rp["eventinc_1"].to_numpy(int))
    t, s = sf.surv_times, sf.surv_prob

    def S_at(x):
        k = np.searchsorted(t, x, side="right") - 1
        return 1.0 if k < 0 else float(s[k])

    knots = np.r_[0.0, t[t < 200.0], 200.0]
    rmst = float(sum(S_at(knots[i]) * (knots[i + 1] - knots[i]) for i in range(len(knots) - 1)))
    hs = pd.read_csv(R / "oxford" / "horizon_summary.csv")
    row = hs[(hs.design == "replicate") & (hs.norm.astype(str) == "inf") & (hs.kind == "inc")
             & (hs.eps == 1.0)].iloc[0]
    check("Oxford replicates: S(100 d), Kaplan-Meier (statsmodels)", "Sec. 4.3", S_at(100.0), "rep_S100", row.S100)
    check("Oxford replicates: S(200 d) (%)", "Abstract, Sec. 4.3", S_at(200.0), "rep_S200", row.S200, scale=100)
    check("Oxford replicates: RMST over 200 d (days)", "Sec. 4.3, Conclusions", rmst, "rep_RMST200", row.RMST200)

    # matched designs with several origins per cell pair: weighted Kaplan-Meier, every cell pair has weight one
    for design, k_s, k_r in (("shifted", "shift_S100", "shift_RMST200"), ("period", "period_S100", "period_RMST200")):
        d = pr[(pr.design == design) & (pr.norm == "inf")]
        w = 1.0 / d.groupby(["cell_a", "cell_b"]).cell_a.transform("size").to_numpy(float)
        sf = SurvfuncRight(d["Tinc_1"].to_numpy(float), d["eventinc_1"].to_numpy(int), freq_weights=w)
        t, s = sf.surv_times, sf.surv_prob
        knots = np.r_[0.0, t[t < 200.0], 200.0]
        rmst = float(sum(S_at(knots[i]) * (knots[i + 1] - knots[i]) for i in range(len(knots) - 1)))
        row = hs[(hs.design == design) & (hs.norm.astype(str) == "inf") & (hs.kind == "inc") & (hs.eps == 1.0)
                 & (hs.delta == 0.0025)].iloc[0]
        check(f"Oxford {design}: S(100 d), weighted Kaplan-Meier (statsmodels)", "Sec. 4.3", S_at(100.0), k_s, row.S100)
        check(f"Oxford {design}: RMST over 200 d (days)", "Sec. 4.3", rmst, k_r, row.RMST200)


def oxford_state_ambiguity() -> None:
    """Complete case: matched state pairs with every L2-L4 feature measured in both states."""
    sp = pd.read_csv(R / "oxford" / "state_pairs.csv")
    tol = json.loads((R / "oxford" / "state_ambiguity.json").read_text())["tolerances"]
    m = sp[sp.dq.abs() <= 0.0025]
    z = pd.DataFrame({f: m[f"d_{f}"].abs() / tol[f] for f in tol})       # z-scores recomputed from differences
    complete = z.notna().all(axis=1)
    feats = {"L2": ["dR", "Rp"], "L3": ["dR", "Rp", "v", "k24"], "L4": list(tol)}
    S = pd.read_csv(R / "oxford" / "state_ambiguity_summary.csv")
    zc = z[complete]
    share = {}
    for lev, key in (("L2", "ox_L2"), ("L3", "ox_L3"), ("L4", "ox_L4")):
        share[lev] = float((zc[feats[lev]].max(axis=1) > 1).mean())
        pipe = S[(S.delta == 0.0025) & (S.design == "all") & (S.level == lev)].frac_nonequivalent.iloc[0]
        check(f"Oxford matched states, complete case (delta 0.25 pp): non-equivalent at {lev} (%)", "Sec. 4.2",
              share[lev], key, pipe, scale=100)
    check("Oxford matched states, complete case: number of observations", "Sec. 4.2", int(complete.sum()),
          "ox_pairs", int(m.complete.sum()))
    mc = m[complete.to_numpy()]
    n_cp = len({tuple(sorted(x)) for x in zip(mc.cell_a, mc.cell_b)})
    check("Oxford matched states, complete case: physical cell pairs", "Sec. 4.2", n_cp, "ox_cell_pairs")
    check("Oxford: gain L3 - L2 in the non-equivalent share (pp, observations)", "Sec. 4.2",
          share["L3"] - share["L2"], "ox_gain_L3_L2", scale=100)
    # a missing feature never counts as equivalence: incomplete observations are outside the primary share
    check("Oxford: incomplete observations entering the primary share", "state_pairs.csv",
          int((~complete).sum() - (~m.complete.astype(bool)).sum()), None, reported=(0, 0))


# ------------------------------------------------------------------ other datasets

STANFORD_SETS = {"primary_soc50_100": (50, 100), "soc0_50_100": (0, 50, 100),
                 "soc25_50_75_100": (25, 50, 75, 100), "all_five_soc": (0, 25, 50, 75, 100)}


def stanford_bayreuth() -> None:
    from statsmodels.duration.survfunc import SurvfuncRight
    from statsmodels.stats.proportion import proportion_confint
    m = pd.read_csv(R / "stanford" / "matched_pairs.csv")
    m = m[m.dSOH.abs() <= 0.0025]
    tol = json.loads((R / "stanford" / "summary.json").read_text())["tolerances"]
    S = pd.read_csv(R / "stanford" / "summary.csv")
    check("Stanford SOH-matched pairs (19 cells)", "Sec. 4.2", len(m), "stanford_pairs")
    for fs, socs in STANFORD_SETS.items():
        f = [f"{k}_{x}_rel" for x in socs for k in ("R0", "Rp")]
        z = pd.DataFrame({c: m[f"d_{c}"].abs() / tol[c] for c in f})
        zc = z[z.notna().all(axis=1)]                    # complete case
        pipe = S[(S.feature_set == fs) & (S.delta == 0.0025)].frac_nonequivalent.iloc[0]
        check(f"Stanford SOH-matched pairs: non-equivalent ({fs}) (%)", "Sec. 4.2, Table S2",
              (zc.max(axis=1) > 1).mean(), f"stanford_{fs.replace('primary_soc50_100', 'primary')}", pipe, scale=100)
    b = pd.read_csv(R / "bayreuth" / "replicate_pairs.csv")
    b = b[b.norm.astype(str) == "inf"]
    k, n = int((b.Dinc_max > 1).sum()), len(b)
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    check("Bayreuth replicate pairs diverging within 70 cycles (%)", "Sec. 4.3", k / n, "bayreuth_share", scale=100)
    check("Bayreuth: Wilson interval, lower bound (%)", "Sec. 4.3", lo, "bayreuth_lo", scale=100)
    check("Bayreuth: Wilson interval, upper bound (%)", "Sec. 4.3", hi, "bayreuth_hi", scale=100)
    sf = SurvfuncRight(b["Tinc_1"].to_numpy(float), b["eventinc_1"].to_numpy(int))
    t, sv = sf.surv_times, sf.surv_prob
    kk = np.searchsorted(t, 70.0, side="right") - 1
    km = pd.read_csv(R / "bayreuth" / "km_summary.csv")
    pipe = km[(km.norm.astype(str) == "inf") & (km.kind == "inc") & (km.eps == 1.0)].S_70.iloc[0]
    check("Bayreuth replicates: Kaplan-Meier S(70 cycles) (statsmodels)", "Sec. 4.3",
          1.0 if kk < 0 else float(sv[kk]), "bayreuth_S70", pipe)
    # end-of-test ambiguity: tie-robust strict exceedance of the replicate 95th percentile
    e = pd.read_csv(R / "bayreuth" / "eol_pairs.csv")
    thr = float(np.percentile(e[e.replicate].Dz, 95))
    es = pd.read_csv(R / "bayreuth" / "eol_ambiguity_summary.csv")
    check("Bayreuth EoL: replicate 95th percentile of Dz (NumPy) - pipeline threshold", "eol_ambiguity_summary.csv",
          thr - es.threshold_Dz.iloc[0], None, reported=(0.0, 9))
    c = e[~e.replicate & (e.dq.abs() <= 0.0025)]
    n_res = int((c.Dz > thr * (1 + 1e-9)).sum())
    row = es[np.isclose(es.delta, 0.0025)].iloc[0]
    check("Bayreuth EoL: capacity-matched cross-condition pairs", "Sec. 4.2", len(c), "bayreuth_eol_pairs",
          row.n_pairs)
    check("Bayreuth EoL: pairs strictly above the replicate threshold", "Sec. 4.2", n_res, "bayreuth_eol_n",
          row.n_resolved)
    check("Bayreuth EoL: non-equivalent share (%)", "Sec. 4.2", n_res / len(c), "bayreuth_eol_share",
          row.frac_resolved, scale=100)


# ------------------------------------------------------------------ models

def model_validation() -> None:
    L = pd.read_parquet(R / "model" / "rom_logo_predictions.parquet")
    ref = json.loads((ROOT / "Data" / "Metadata" / "oxford_reference_values.json").read_text())
    Qref, Rref = ref["Q_ref_Ah"], ref["R_ref_Ohm"]
    d = L[(L.structure == "SEI+renewal") & (L.fold != "in-sample") & (L.tau_days > 0)]
    S = pd.read_csv(R / "model" / "rom_validation_summary.csv")
    s = S[(S.structure == "SEI+renewal") & (S.set == "leave-one-group-out")].iloc[0]
    rmse = lambda e: float(np.sqrt(np.nanmean(np.square(e))))
    dq = rmse((d.Q_pred_state - d.Q_pred1_state - (d.Q_meas - d.Q_meas1)) / Qref * 100)
    check("ROM LOGO: RMSE of capacity change (pp)", "Sec. 4.1", dq, "rom_dq", s.rmse_dq_state_pp)
    for k in ("LLI", "LAM_PE", "LAM_NE"):
        check(f"ROM LOGO: RMSE of {k} (pp)", "Sec. 4.1", rmse((d[f"{k}_pred"] - d[f"{k}_meas"]) * 100), f"rom_{k}",
              s[f"rmse_{k}_pp"])
    for law in ("state", "exposure"):
        dr = rmse((d.R50_ref + d[f"dR_pred_{law}"] - d.R50_meas).dropna() / Rref * 100)
        check(f"ROM LOGO: RMSE of resistance change, {law} law (%)", "Sec. 4.1", dr, f"rom_dr_{law}",
              s[f"rmse_dr_{law}_pp"])
    # measured and predicted resistance increments share the reference pulse test: zero error there
    at_ref = L[(L.rpt_index == L.rpt_ref) & L.R50_meas.notna()]
    check("ROM: max |predicted - measured R50| at the reference pulse test (mOhm)", "rom_logo_predictions.parquet",
          float((at_ref.R50_ref + at_ref.dR_pred_state - at_ref.R50_meas).abs().max()) * 1e3, None,
          reported=(0.0, 6))


def cell_pair_key(a, b) -> str:
    return " | ".join(sorted((a, b)))


def counterfactual() -> None:
    """Worst case over the futures per origin pair; each physical cell pair weighted equally."""
    P = pd.read_parquet(R / "counterfactual" / "cf_pairs.parquet")
    P = P[P.dq0.abs() <= 0.0025]
    single = P[P.future != 0].groupby(["i", "j"]).Dinc_H200.max()           # worst case over the futures
    robust = P[P.future == 0].set_index(["i", "j"]).Dinc_H200
    check("Counterfactual: max |robust D_inc,max(200 d) - max over single futures|", "cf_pairs.parquet",
          float((robust - single.reindex(robust.index)).abs().max()), None, reported=(0.0, 9))
    rob = P[P.future == 0].copy()
    rob["cp"] = [cell_pair_key(a, b) for a, b in zip(rob.cell_a, rob.cell_b)]
    absw = P[P.future != 0].groupby(["i", "j"]).D_H200.max()
    rob["abs_H200"] = absw.reindex(pd.MultiIndex.from_frame(rob[["i", "j"]])).to_numpy()
    check("Counterfactual: number of origin pairs (delta 0.25 pp)", "Sec. 3.6", len(rob), "cf_pairs")
    check("Counterfactual: number of physical cell pairs", "Sec. 3.6", rob.cp.nunique(), "cf_cell_pairs")
    E = pd.read_csv(R / "counterfactual" / "cf_equivalence.csv")
    E = E[np.isclose(E.delta, 0.0025) & (E.weighting == "cell pair")].set_index("subset")

    def share(d, col, le=True):
        w = 1.0 / d.groupby("cp").cp.transform("size")
        x = d[col]
        ok = x.notna()
        return float((w[ok] * ((x[ok] <= 1) if le else (x[ok] > 1))).sum() / w[ok].sum())

    for des, key in (("same group", "cf_equiv_same"), ("period", "cf_equiv_period"), ("cross", "cf_equiv_cross"),
                     ("all", "cf_equiv_all")):
        d = rob if des == "all" else rob[rob.design == des]
        check(f"Counterfactual: incremental equivalence at 200 d, worst-case future, cell-pair weighted, {des} (%)",
              "Table 5", share(d, "Dinc_H200"), key, E.loc[des, "inc_equiv_H200"], scale=100)
    check("Counterfactual: absolute equivalence at 200 d, worst-case future, cell-pair weighted, all (%)", "Table 5",
          share(rob, "abs_H200"), "cf_abs_all", E.loc["all", "abs_equiv_H200"], scale=100)
    dec = pd.read_csv(R / "counterfactual" / "cf_decomposition.csv")
    cells = rob.set_index(["i", "j"])[["cp"]]
    dec = dec.join(cells, on=["i", "j"])
    g6 = (dec.group_a == 6) | (dec.group_b == 6)
    A = pd.read_csv(R / "counterfactual" / "cf_attribution_sensitivity.csv")
    A = A[A.variant.str.startswith("selected") & (A.weighting == "cell pair")].set_index("subset")
    for name, mask, key in (("cross", dec.design == "cross", "shapley_cross"),
                            ("cross, with a G6 cell", (dec.design == "cross") & g6, "shapley_cross_g6"),
                            ("cross, without G6", (dec.design == "cross") & ~g6, "shapley_cross_nog6"),
                            ("same group", dec.design == "same group", "shapley_same"),
                            ("period", dec.design == "period", "shapley_period")):
        d = dec[mask].dropna(subset=["D"])
        w = 1.0 / d.groupby("cp").cp.transform("size")
        check(f"Shapley share of the latent state, cell-pair weighted, {name} (%)", "Abstract, Sec. 4.5, Table S8",
              float((w * d.phi_K).sum() / (w * d.D).sum()), key, A.loc[name, "share_K"], scale=100)
    # additivity of the two-factor Shapley decomposition
    check("Shapley: max |phi_O + phi_K - D|", "cf_decomposition.csv", float((dec.phi_O + dec.phi_K - dec.D).abs().max()),
          None, reported=(0.0, 9))


def heterogeneity_and_sobol() -> None:
    from scipy.stats import kstest
    het = json.loads((R / "heterogeneity" / "heterogeneity.json").read_text())
    M = pd.read_csv(R / "heterogeneity" / "cell_multipliers.csv")
    # method-of-moments covariance recomputed (pooled within-group covariance - mean estimation covariance,
    # eigenvalues clipped at zero)
    cols = ["log_us", "log_ul", "log_ur"]
    d = M[~M.group.isin([5, 6])].dropna(subset=cols)
    d = d[d.groupby("group").cell_id.transform("size") >= 2]
    X = d[cols].to_numpy() - d.groupby("group")[cols].transform("mean").to_numpy()
    S_w = X.T @ X / (len(d) - d.group.nunique())
    E = np.diag([np.mean(d.se_log_us ** 2), np.mean(d.se_log_ul ** 2), np.mean(d.se_log_ur ** 2)])
    E[0, 1] = E[1, 0] = np.mean(d.cov_sl)
    w, V = np.linalg.eigh(S_w - E)
    C = (V * np.clip(w, 0, None)) @ V.T
    check("Cells in the heterogeneity estimate", "Sec. 5.3", len(d), "het_cells", het["n_cells"])
    for k, key in enumerate(("het_sd_us", "het_sd_ul", "het_sd_ur")):
        check(f"Heterogeneity SD of {cols[k]} (method of moments, recomputed)", "Sec. 4.4", np.sqrt(C[k, k]), key,
              het["heterogeneity_sd"][k])
    # PIT of the measured replicate divergence recomputed from the simulations, KS test with SciPy
    sim = pd.read_parquet(R / "heterogeneity" / "replicate_sim.parquet")
    meas = pd.read_csv(R / "heterogeneity" / "replicate_measured.csv").set_index(["cell_a", "cell_b"])
    for variant, col, key, comp in (("heterogeneity + initial state + noise", "Dinc_H200", "ks_het_H200", None),
                                    ("initial state + noise", "Dinc_H200", "ks_init_H200", None),
                                    ("noise only", "Dinc_H200", "ks_noise_H200", None),
                                    ("noise only", "Dinc_q_H200", "ks_noise_q_H200", "q"),
                                    ("heterogeneity + initial state + noise", "Dinc_q_H200", "ks_het_q_H200", "q")):
        pit = []
        for (a, b), g in sim[sim.variant == variant].groupby(["cell_a", "cell_b"]):
            m = meas.loc[(a, b), col]
            x = g[col].to_numpy(float)
            x = x[np.isfinite(x)]
            if np.isfinite(m) and len(x):
                pit.append(np.mean(x < m) + 0.5 * np.mean(x == m))
        p = kstest(pit, "uniform").pvalue
        pipe = (het["ks_pit_uniform_pvalues"][f"{variant}|H200"] if comp is None
                else het["ks_pit_uniform_pvalues_components"][f"{variant}|H200|{comp}"])
        check(f"KS p of the PIT, {variant}, {col} (SciPy, recomputed)", "Sec. 4.4, Table S4", p, key, pipe)
    # Jansen total-effect index recomputed from the saved Saltelli design (SALib layout, no second order)
    smp = pd.read_parquet(R / "sensitivity" / "sobol_samples.parquet")
    idx = pd.read_csv(R / "sensitivity" / "sobol_indices.csv")
    idx = idx[(idx.output == "Dinc") & (idx.N == idx.N.max())].sort_values("ST", ascending=False)
    inputs = pd.read_csv(R / "sensitivity" / "sobol_indices.csv").query("output == 'Dinc'").input.drop_duplicates().tolist()
    D = len(inputs)
    Y = smp.Dinc.to_numpy(float).reshape(-1, D + 2)
    Y = np.where(np.isfinite(Y), Y, np.nanmedian(Y))
    sens = json.loads((R / "sensitivity" / "sensitivity.json").read_text())
    check("Sobol design: median counterfactual D_inc,max(200 d)", "Sec. 4.7", np.median(Y), "sobol_median")
    check("Sobol design: share of samples with D_inc,max(200 d) > 1 (%)", "Sec. 4.7", np.mean(Y > 1), "sobol_share_gt1",
          sens["frac_Dinc_gt1"], scale=100)
    A, B = Y[:, 0], Y[:, -1]
    var = np.var(np.r_[A, B])
    for rank, (name, key) in enumerate(zip(idx.input.iloc[:2], ("sobol_top1", "sobol_top2"))):
        i = inputs.index(name)
        ST = 0.5 * np.mean((A - Y[:, 1 + i]) ** 2) / var
        check(f"Sobol total index, rank {rank + 1}: {name} (Jansen, recomputed)", "Sec. 4.7", ST, key,
              idx[idx.input == name].ST.iloc[0])


def attribution_sensitivity() -> None:
    """Latent Shapley share of different-protocol pairs across model structures (stage 16b), recomputed
    from the per-record attribution with equal weight per physical cell pair."""
    P = pd.read_parquet(R / "counterfactual" / "cf_attribution_sensitivity_pairs.parquet")
    S = pd.read_csv(R / "counterfactual" / "cf_attribution_sensitivity.csv")
    cp = pd.read_parquet(R / "counterfactual" / "cf_pairs.parquet", columns=["i", "j", "cell_a", "cell_b", "future"])
    cp = cp[cp.future == 0].drop_duplicates(["i", "j"]).set_index(["i", "j"])
    cp["cp"] = [cell_pair_key(a, b) for a, b in zip(cp.cell_a, cp.cell_b)]
    c = P[P.design == "cross"].dropna(subset=["D"]).join(cp[["cp"]], on=["i", "j"])

    def share(d):
        w = 1.0 / d.groupby("cp").cp.transform("size")
        return 100 * float((w * d.phi_K).sum() / (w * d.D).sum())

    sh = c.groupby("variant").apply(share)
    pipe = 100 * S[(S.subset == "cross") & (S.weighting == "cell pair")].set_index("variant").share_K
    check("Attribution: smallest latent share of different-protocol pairs over model structures", "Sec. 4.5",
          sh.min(), "shapley_cross_min", pipe.min())
    check("Attribution: largest latent share of different-protocol pairs over model structures", "Sec. 4.5",
          sh.max(), "shapley_cross_max", pipe.max())


def benchmark() -> None:
    from sklearn.metrics import roc_auc_score
    Rr = pd.read_parquet(R / "benchmark" / "records.parquet")
    M = pd.read_csv(R / "benchmark" / "benchmark_metrics.csv")
    hs = (50, 100, 200)
    for h in (100, 200):
        lab = f"y_H{h}"
        cols = [c for c in Rr if c.startswith("s_") and not any(c.endswith(f"_H{x}") for x in hs)]
        cols += [c for c in Rr if c.startswith("s_") and c.endswith(f"_H{h}")]
        sup = Rr[Rr[[lab] + cols].notna().all(axis=1)]
        w = 1.0 / sup.groupby("pair").pair.transform("size")
        for score, key in (("EPE-PD stochastic", f"auc_stoch_H{h}"), ("EPE-PD model", f"auc_model_H{h}"),
                           ("SOH-only", f"auc_soh_H{h}")):
            col = f"s_{score}_H{h}" if score.startswith("EPE-PD") else f"s_{score}"
            auc = roc_auc_score(sup[lab].astype(bool), sup[col], sample_weight=w)
            pipe = M[(M.label == "D > 1") & (M.horizon == h) & (M.score == score) & (M.support == "common")].auc.iloc[0]
            check(f"Benchmark AUC, {score}, D_inc,max({h} d) > 1 (scikit-learn)", "Sec. 4.8", auc, key, pipe)
        if h == 100:
            a_m = roc_auc_score(sup[lab].astype(bool), sup[f"s_EPE-PD model_H{h}"], sample_weight=w)
            a_s = roc_auc_score(sup[lab].astype(bool), sup["s_SOH-only"], sample_weight=w)
            PD = pd.read_csv(R / "benchmark" / "benchmark_paired.csv")
            pipe = PD[(PD.label == "D > 1") & (PD.horizon == h) & (PD.score_a == "EPE-PD model")
                      & (PD.score_b == "SOH-only")]["diff"].iloc[0]
            check("Benchmark: paired AUC difference, deterministic - SOH, 100 d (common support)", "Table S14",
                  a_m - a_s, "bench_diff_model_soh_H100", pipe)


def mpa() -> None:
    T = pd.read_parquet(R / "mpa" / "mpa_targets.parquet")
    info = json.loads((R / "mpa" / "mpa.json").read_text())
    S = pd.read_csv(R / "mpa" / "mpa_summary.csv").set_index("level")
    n = T.pivot(index="target", columns="level", values="n")
    support = n.index[(n >= info["min_n"]).all(axis=1)]
    check("MPA: targets with >= min_n members at every level (common support)", "Sec. 3.8", len(support),
          "mpa_support", info["n_support"])
    sup = T[T.target.isin(support)]
    for lev, key in (("L1", "mpa_P_L1"), ("L4", "mpa_P_L4"), ("Hst", "mpa_P_Hst"), ("L4+Hst", "mpa_P_L4H")):
        check(f"MPA: median P_equiv on the common support, {lev}", "Sec. 4.6",
              sup[sup.level == lev].P_equiv.median(), key, S.loc[lev, "median_P_equiv"])
    PD = pd.read_csv(R / "mpa" / "mpa_paired.csv")
    P = sup.pivot(index="target", columns="level", values="P_equiv")
    for lev, ref, key in (("L4", "L1", "mpa_d_L4_L1"), ("Hst", "L1", "mpa_d_Hst_L1")):
        pipe = PD[(PD.metric == "P_equiv") & (PD.level == lev) & (PD.reference == ref)].median_paired_diff.iloc[0]
        check(f"MPA: median paired difference of P_equiv, {lev} - {ref}", "Sec. 4.6",
              (P[lev] - P[ref]).median(), key, pipe)
    # the baseline sensitivity variant (noise x1, baseline tolerance) uses its own noise realization
    sens = pd.read_csv(R / "mpa" / "mpa_sensitivity.csv")
    base = sens[(sens.noise_scale == 1.0) & np.isclose(sens.tol_mult, info["tol_mult"])].set_index("level")
    check("MPA sensitivity: supported targets of the baseline variant (independent noise realization)",
          "Suppl. S10", base.n_targets_supported.iloc[0], "mpa_sens_support")
    check("MPA sensitivity: largest |median P_equiv, baseline variant - main analysis| over the levels",
          "Suppl. S10", (base.median_P_equiv - S.median_P_equiv.reindex(base.index)).abs().max(), "mpa_sens_maxdiff")
    Rc = pd.read_parquet(R / "mpa" / "mpa_realcell.parquet")
    RS = pd.read_csv(R / "mpa" / "mpa_realcell_summary.csv")
    het = Rc[Rc.variant == "heterogeneity"]
    key_cols = ["cell_id", "t_origin"]
    check("MPA real cells: pre-knee origins with at least H_check days of measured future", "Sec. 3.8",
          len(het[key_cols].drop_duplicates()), "mpa_rc_origins_all",
          RS[(RS.variant == "heterogeneity") & (RS.subset == "common") & (RS.level == "L1")].n_origins_all.iloc[0])
    # primary set: origins with a band at L4 in each of the three band variants (intersection)
    variants = ("heterogeneity", "heterogeneity + protocol error", "heterogeneity, calibrated")
    sets = []
    for v in variants:
        d = Rc[(Rc.variant == v) & (Rc.level == "L4") & (Rc.n >= info["n_min_band"])]
        sets.append(set(map(tuple, d[key_cols].drop_duplicates().itertuples(index=False))))
    inter = set.intersection(*sets)
    CI = pd.read_csv(R / "figure_data" / "mpa_realcell_ci.csv")
    CI = CI[CI.subset == "intersection"].set_index(["variant", "level"])
    check("MPA real cells: origins of the primary set (band at every level in all three variants)", "Sec. 4.6",
          len(inter), "mpa_rc_origins", CI.loc[("heterogeneity", "L4"), "n_origins"])
    check("MPA real cells: cells of the primary set", "Sec. 4.6", len({c for c, _ in inter}), "mpa_rc_cells",
          CI.loc[("heterogeneity", "L4"), "n_cells"])
    # nominal level of the order-statistic band, recomputed from the member counts
    band = Rc[Rc.n >= info["n_min_band"]]
    k = np.floor((1 - info["band_level"]) / 2 * (band.n + 1) + 1e-9)
    check("MPA real cells: nominal level (n + 1 - 2k) / (n + 1) of the band, largest difference", "Suppl. S10",
          np.abs((band.n + 1 - 2 * k) / (band.n + 1) - band.nominal).max(), None, reported=(0.0, 6))
    inside = pd.MultiIndex.from_frame(Rc[key_cols]).isin(list(inter))
    for v, tag in zip(variants, ("", "_pe", "_cal")):
        for lev in ("L1", "L4"):
            d = Rc[inside & (Rc.variant == v) & (Rc.level == lev)]
            check(f"MPA real cells: mean coverage, {v}, {lev} (primary set)", "Sec. 4.6, Fig. 6",
                  d.coverage.mean(), f"mpa_cov{tag}_{lev}", CI.loc[(v, lev), "coverage"])
    LAM = pd.read_csv(R / "mpa" / "mpa_realcell_calibration.csv")
    check("MPA real cells: calibrated folds use at least three calibration groups", "Suppl. S11",
          int(LAM.dropna(subset=["lambda_q"]).n_cal_groups.min() >= 3), None, reported=(1, 0))


def main() -> int:
    for f in (oxford_replicates, oxford_state_ambiguity, stanford_bayreuth, model_validation, counterfactual,
              heterogeneity_and_sobol, attribution_sensitivity, benchmark, mpa):
        try:
            f()
        except Exception as exc:                       # a failing check group is reported, not hidden
            CHECKS.append(dict(check=f.__name__, source="", reported=None, independent=None, pipeline=None,
                               match_reported=False, match_pipeline=False, status=f"ERROR: {exc!r}"))
    out = pd.DataFrame(CHECKS)
    (R / "verification").mkdir(parents=True, exist_ok=True)
    out.to_csv(R / "verification" / "key_results_verification.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print(out[["check", "reported", "independent", "pipeline", "status"]].to_string(index=False))
    n_fail = int((out.status != "PASS").sum())
    print(f"\n{len(out) - n_fail} of {len(out)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
