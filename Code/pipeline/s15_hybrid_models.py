"""Stage 15 - Oxford: physics-informed and hybrid electrochemical / data-driven prediction.

Question: does data-driven learning, used instead of or on top of the electrochemical reduced-order
model (ROM, stage 14), improve the prediction of the future evolution of the performance vector for
an aging protocol that was never seen in training?

Targets (every pre-knee RPT after the first analyzed RPT of a cell; increments since that RPT):
    dq = 100 dQ_C2 / Q_ref,   de = 100 dE_C2 / E_ref,   dr = 100 dR50 / R_ref      (pp)
Predictors (none of them uses the held-out protocol):
    persistence    no change
    ROM            electrochemical model (selected structure and resistance law of stage 14)
    GBM, GP        gradient-boosted trees / Gaussian process on the information known at the
                   anchor: planned exposure increments, protocol descriptors, anchor state
    GBM-mono       GBM with physical shape constraints (capacity and energy non-increasing,
                   resistance non-decreasing in elapsed time, throughput and every exposure)
    hybrid-GBM     ROM + GBM of the ROM residual (inputs: the above + ROM outputs and states)
    hybrid-GP      ROM + zero-mean GP of the ROM residual (reverts to the ROM away from data)
    physfeat-GBM   GBM of the target on the above + ROM outputs and states
Scenarios:
    A  protocol extrapolation: leave-one-group-out (LOGO)
    B  protocol and horizon extrapolation: every model (ROM included) is trained on the data at
       t <= T_CUT only and evaluated on the held-out group at t > T_CUT
Nesting: in the hybrid and physics-feature models, the ROM outputs of a training row come from a
ROM calibrated without the row's own group (inner LOGO), so that residual targets and features are
out-of-sample in training as in testing. GBM hyperparameters are selected by inner LOGO.
Intervals: 90 % LOGO-jackknife intervals: half-width = q x (1 + tau / TAU_S), q the
ceil((1 - alpha)(n + 1))-th smallest of |error| / (1 + tau / TAU_S) over the out-of-fold
predictions of the other groups.
Comparison uncertainty: cell bootstrap within groups (B = N_BOOT) of RMSE(model) - RMSE(ROM).

Outputs (Results/hybrid): hybrid_predictions.parquet, hybrid_summary.csv, hybrid_by_group.csv,
         hybrid_by_horizon.csv, hybrid_plausibility.csv, hybrid.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from epepd.config import DATA_METADATA, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.electrochem import degradation as dg  # noqa: E402
from epepd.electrochem import rom  # noqa: E402
from epepd.electrochem import rom_validation as rv  # noqa: E402

OUT = RESULTS / "hybrid"
T_CUT = 200.0
TAU_S = 100.0
ALPHA = 0.10
N_BOOT = 2000
N_JOBS = max(1, min(14, (os.cpu_count() or 2) - 2))
TARGETS = ("dq", "de", "dr")
MODELS = ("persistence", "ROM", "GBM", "GP", "GBM-mono", "hybrid-GBM", "hybrid-GP", "physfeat-GBM")
GBM_GRID = [dict(learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=10),
            dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10),
            dict(learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=30),
            dict(learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=30)]
EXPO = ["tau_days", "dEFC", "dx_t_rest", "dx_t_float", "dx_Q_cc", "dx_Q_cccv"]
KNOWN = EXPO + ["rate", "cccv", "float", "duty", "period", "t1", "EFC1", "q1", "r1", "nLi1", "Cp1", "Cn1"]
PHYS = ["rom_dq", "rom_de", "rom_dr", "ph_dLtot", "ph_dmp", "ph_dmn", "ph_ell", "ph_dell"]
HORIZON_BINS = [0, 100, 300, 600, np.inf]
REV_TOL = {"dq": 0.5, "de": 0.5, "dr": 2.0}      # pp; reversal of a trajectory beyond the tolerance


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- rows

def protocol_descriptors(group: int) -> dict:
    pr = dg.PROTOCOLS[group]
    cd, sd = pr["cycle_days"], pr["store_days"]
    if np.isinf(cd):
        duty, period = 1.0, 0.0
    elif cd == 0:
        duty, period = 0.0, 0.0
    else:
        duty, period = cd / (cd + sd), cd + sd
    return dict(rate=pr["rate"], cccv=float(pr["charge"] == "CCCV"), float=float(pr["storage"] == "float"),
                duty=duty, period=period)


def anchor_features(c, refs) -> dict:
    i1 = int(c.i_dma[0])
    R1 = rv.reference_resistance(c, i1)
    R0 = float(c.R50[0]) if len(c.R50) else np.nan
    return dict(t1=c.t[i1], EFC1=c.Ah[i1] / (2 * dg.Q_NOM), q1=c.Q[i1] / refs["Q_ref_Ah"],
                r1=(R1 - R0) / refs["R_ref_Ohm"] if np.isfinite(R1) and np.isfinite(R0) else 0.0,
                nLi1=c.n_Li1, Cp1=c.C_p1, Cn1=c.C_n1)


def rows_from_predictions(pr: pd.DataFrame, cells_by_id: dict, refs: dict, law: str) -> pd.DataFrame:
    """Feature/target table from a :func:`rv.predict_cells` table (anchor rows excluded)."""
    Q_ref, E_ref, R_ref = refs["Q_ref_Ah"], refs["E_ref_Wh"], refs["R_ref_Ohm"]
    d = pr.copy()
    first = d.groupby("cell_id").rpt_index.transform("min")
    anc = d[d.rpt_index == first].set_index("cell_id")
    for n in dg.EXPOSURES:
        d[f"dx_{n}"] = d[f"sim_{n}"] - d.cell_id.map(anc[f"sim_{n}"])
    d["ph_dLtot"] = ((d.sim_L + d.sim_L_n) - d.cell_id.map(anc.sim_L + anc.sim_L_n)) / dg.Q_NOM
    d["ph_dmp"] = d.sim_m_p - d.cell_id.map(anc.sim_m_p)
    d["ph_dmn"] = d.sim_m_n - d.cell_id.map(anc.sim_m_n)
    d["ph_ell"] = d.sim_ell
    d["ph_dell"] = d.sim_ell - d.cell_id.map(anc.sim_ell)
    d["rom_dq"] = 100 * (d[f"Q_pred_{law}"] - d[f"Q_pred1_{law}"]) / Q_ref
    d["rom_de"] = 100 * (d[f"E_pred_{law}"] - d[f"E_pred1_{law}"]) / E_ref
    d["rom_dr"] = 100 * d[f"dR_pred_{law}"] / R_ref
    d["y_dq"] = 100 * (d.Q_meas - d.Q_meas1) / Q_ref
    d["y_de"] = 100 * (d.E_meas - d.E_meas1) / E_ref
    d["y_dr"] = 100 * (d.R50_meas - d.R50_ref) / R_ref
    for k, v in pd.DataFrame([dict(cell_id=cid, **protocol_descriptors(c.group), **anchor_features(c, refs))
                              for cid, c in cells_by_id.items()]).set_index("cell_id").items():
        d[k] = d.cell_id.map(v)
    d = d[d.rpt_index > first].reset_index(drop=True)
    keep = ["cell_id", "group", "rpt_index", "t_days"] + KNOWN + PHYS + [f"y_{t}" for t in TARGETS]
    return d[keep]


# ----------------------------------------------------------------------------- learners

def _gbm(cfg: dict, mono=None):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=300, l2_regularization=1.0, early_stopping=False, random_state=0,
                                         monotonic_cst=mono, **cfg)


def _gp_fit_predict(Xtr, ytr, Xte, zero_mean: bool) -> np.ndarray:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ys = float(np.std(ytr)) or 1.0
    yc = 0.0 if zero_mean else float(np.mean(ytr))
    k = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(A.shape[1]), (1e-2, 1e3)) + WhiteKernel(0.1, (1e-4, 10.0))
    gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=2, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(A, (ytr - yc) / ys)
    return gp.predict(B) * ys + yc


def monotone_constraints(features: list, target: str) -> list:
    sign = 1 if target == "dr" else -1
    return [sign if f in EXPO else 0 for f in features]


def fit_predict(model: str, train: pd.DataFrame, test: pd.DataFrame, target: str, cfg: dict | None) -> np.ndarray:
    """Prediction of the target increment for the test rows."""
    y = train[f"y_{target}"].to_numpy(float)
    if model == "persistence":
        return np.zeros(len(test))
    if model == "ROM":
        return test[f"rom_{target}"].to_numpy(float)
    feats = KNOWN if model in ("GBM", "GP", "GBM-mono") else KNOWN + PHYS
    Xtr, Xte = train[feats].to_numpy(float), test[feats].to_numpy(float)
    if model.startswith("hybrid"):
        y = y - train[f"rom_{target}"].to_numpy(float)
        base = test[f"rom_{target}"].to_numpy(float)
    else:
        base = 0.0
    if model in ("GP", "hybrid-GP"):
        return base + _gp_fit_predict(Xtr, y, Xte, zero_mean=model == "hybrid-GP")
    mono = monotone_constraints(feats, target) if model == "GBM-mono" else None
    m = _gbm(cfg, mono).fit(Xtr, y)
    return base + m.predict(Xte)


def select_gbm(model: str, train: pd.DataFrame, target: str) -> dict:
    """GBM hyperparameters by inner leave-one-group-out on the training groups."""
    groups = sorted(train.group.unique())
    best, best_err = GBM_GRID[0], np.inf
    for cfg in GBM_GRID:
        err = []
        for h in groups:
            tr, te = train[train.group != h], train[train.group == h]
            if len(te) == 0 or len(tr) < 20:
                continue
            err.append(fit_predict(model, tr, te, target, cfg) - te[f"y_{target}"].to_numpy(float))
        e = np.concatenate(err)
        rmse = float(np.sqrt(np.nanmean(e ** 2)))
        if rmse < best_err:
            best, best_err = cfg, rmse
    return best


# ----------------------------------------------------------------------------- one outer fold

def outer_fold(scenario: str, g: int, cells: list, sigma, names: list, p_start: dg.Params, obs: dict,
               V_full: float, law: str, refs: dict, t_cut: float | None):
    t0 = time.time()
    P = rv.avg_potentials()
    by_id = {c.cell_id: c for c in cells}
    groups = sorted(set(c.group for c in cells))

    def train_cells(exclude: set) -> list:
        out = []
        for c in cells:
            if c.group in exclude:
                continue
            cc = rom.truncate_cell(c, t_cut) if t_cut is not None else c
            if cc is not None:
                out.append(cc)
        return out

    # outer ROM (calibrated without group g; on t <= t_cut in scenario B)
    tr_cells = train_cells({g})
    starts = [p_start] if t_cut is None else [p_start, dg.Params(**{**p_start.to_dict(), "gamma": 0.001})]
    p_g, res_g, _ = rom.calibrate(tr_cells, sigma, names, starts)
    coefs = {lw: rom.fit_resistance(tr_cells, p_g, lw) for lw in rv.LAWS}
    te_cells = [c for c in cells if c.group == g]
    pr_te = rv.predict_cells(te_cells, p_g, coefs, P, obs, V_full, f"G{g}", scenario, perf_laws=(law,))
    test = rows_from_predictions(pr_te, by_id, refs, law)
    if t_cut is not None:
        test = test[test.t_days > t_cut].reset_index(drop=True)
    # inner ROMs: out-of-sample ROM outputs for the training rows
    train_parts = []
    for h in groups:
        if h == g:
            continue
        cal = train_cells({g, h})
        p_h, _, _ = rom.calibrate(cal, sigma, names, [p_g])
        coefs_h = {lw: rom.fit_resistance(cal, p_h, lw) for lw in rv.LAWS}
        h_cells = [c for c in cells if c.group == h]
        pr_h = rv.predict_cells(h_cells, p_h, coefs_h, P, obs, V_full, f"G{g}/G{h}", scenario, perf_laws=(law,))
        rows_h = rows_from_predictions(pr_h, by_id, refs, law)
        if t_cut is not None:
            rows_h = rows_h[rows_h.t_days <= t_cut]
        train_parts.append(rows_h)
    train = pd.concat(train_parts, ignore_index=True)
    # physically infeasible ROM states (no admissible electrode composition) give NaN ROM outputs;
    # such training rows are removed for every learner (identical training sets), and test rows
    # with NaN ROM outputs are excluded from the comparison (common support, see evaluate)
    n_nan_train = int((~np.isfinite(train[PHYS]).all(axis=1)).sum())
    n_nan_test = int((~np.isfinite(test[PHYS]).all(axis=1)).sum())
    train = train[np.isfinite(train[PHYS]).all(axis=1)].reset_index(drop=True)
    phys_ok = np.isfinite(test[PHYS]).all(axis=1).to_numpy()
    out = test[["cell_id", "group", "rpt_index", "t_days", "tau_days"] + [f"y_{t}" for t in TARGETS]].copy()
    out.insert(0, "scenario", scenario)
    cfgs = {}
    if len(test):
        for target in TARGETS:
            trn = train[np.isfinite(train[f"y_{target}"])]
            tst_ok = np.isfinite(test[f"y_{target}"]).to_numpy() & phys_ok
            for model in MODELS:
                cfg = select_gbm(model, trn, target) if "GBM" in model else None
                if cfg is not None:
                    cfgs[f"{model}|{target}"] = cfg
                yhat = np.full(len(test), np.nan)
                if tst_ok.any():
                    yhat[tst_ok] = fit_predict(model, trn, test[tst_ok], target, cfg)
                out[f"pred_{target}_{model}"] = yhat
    info = dict(scenario=scenario, group=g, rom_params=p_g.to_dict(), rom_cost=float(res_g.cost), n_train=len(train),
                n_test=len(test), n_infeasible_rom_train=n_nan_train, n_infeasible_rom_test=n_nan_test,
                gbm_configs=cfgs, seconds=time.time() - t0)
    return out, info


# ----------------------------------------------------------------------------- evaluation

def jackknife_intervals(P: pd.DataFrame, target: str, model: str) -> tuple[np.ndarray, np.ndarray]:
    """90 % LOGO-jackknife interval half-widths for every row (NaN where no prediction)."""
    e = (P[f"pred_{target}_{model}"] - P[f"y_{target}"]).to_numpy(float)
    s = np.abs(e) / (1 + P.tau_days.to_numpy(float) / TAU_S)
    half = np.full(len(P), np.nan)
    for g in P.group.unique():
        other = (P.group != g).to_numpy() & np.isfinite(s)
        n = int(other.sum())
        if n < 10:
            continue
        k = int(np.ceil((1 - ALPHA) * (n + 1)))
        q = np.sort(s[other])[min(k, n) - 1]
        m = (P.group == g).to_numpy()
        half[m] = q * (1 + P.tau_days.to_numpy(float)[m] / TAU_S)
    cover = np.where(np.isfinite(half) & np.isfinite(e), (np.abs(e) <= half).astype(float), np.nan)
    return half, cover


def evaluate(P: pd.DataFrame, gen) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summ, byg, byh, plaus = [], [], [], []
    for sc in sorted(P.scenario.unique()):
        Ps = P[P.scenario == sc].reset_index(drop=True)
        cells = Ps.cell_id.unique()
        by_group_cells = {g: Ps[Ps.group == g].cell_id.unique() for g in Ps.group.unique()}
        # bootstrap samples of cells within groups (shared by all models: paired comparison)
        boots = []
        for _ in range(N_BOOT):
            boots.append(np.concatenate([gen.choice(v, len(v), replace=True) for v in by_group_cells.values()]))
        for target in TARGETS:
            y = Ps[f"y_{target}"].to_numpy(float)
            # common support: rows with a measured target and a prediction of every model
            ok_all = np.isfinite(y) & np.all([np.isfinite(Ps[f"pred_{target}_{m}"].to_numpy(float)) for m in MODELS], axis=0)
            e_rom = Ps[f"pred_{target}_ROM"].to_numpy(float) - y
            for model in MODELS:
                e = Ps[f"pred_{target}_{model}"].to_numpy(float) - y
                ok = ok_all
                half, cover = jackknife_intervals(Ps, target, model)
                cid = Ps.cell_id.to_numpy()
                sse = pd.Series(e[ok] ** 2).groupby(cid[ok]).sum()
                sse_rom = pd.Series(e_rom[ok] ** 2).groupby(cid[ok]).sum()
                cnt = pd.Series(np.ones(ok.sum())).groupby(cid[ok]).sum()
                diffs = []
                for smp in boots:
                    smp = [c for c in smp if c in cnt.index]
                    n = cnt.loc[smp].sum()
                    diffs.append(np.sqrt(sse.loc[smp].sum() / n) - np.sqrt(sse_rom.loc[smp].sum() / n))
                diffs = np.array(diffs)
                rm = float(np.sqrt(np.mean(e[ok] ** 2)))
                summ.append(dict(scenario=sc, target=target, model=model, n_rows=int(ok.sum()),
                                 n_cells=int(len(np.unique(cid[ok]))), rmse_pp=rm, mae_pp=float(np.mean(np.abs(e[ok]))),
                                 bias_pp=float(np.mean(e[ok])),
                                 rmse_minus_rom_pp=rm - float(np.sqrt(np.mean(e_rom[ok] ** 2))),
                                 diff_ci_lo=float(np.quantile(diffs, 0.025)), diff_ci_hi=float(np.quantile(diffs, 0.975)),
                                 p_better_than_rom=float(np.mean(diffs < 0)),
                                 coverage_90=float(np.nanmean(cover[ok])), mean_halfwidth_pp=float(np.nanmean(half[ok]))))
                for g, idx in Ps[ok].groupby("group").groups.items():
                    ee = e[idx]
                    byg.append(dict(scenario=sc, target=target, model=model, group=int(g), n_rows=len(idx),
                                    rmse_pp=float(np.sqrt(np.mean(ee ** 2))), bias_pp=float(np.mean(ee))))
                hb = pd.cut(Ps.tau_days, HORIZON_BINS, right=True)
                for b, idx in Ps[ok].groupby(hb[ok], observed=True).groups.items():
                    ee = e[idx]
                    byh.append(dict(scenario=sc, target=target, model=model, horizon_bin=str(b), n_rows=len(idx),
                                    rmse_pp=float(np.sqrt(np.mean(ee ** 2))), bias_pp=float(np.mean(ee)),
                                    coverage_90=float(np.nanmean(cover[idx]))))
                # physical plausibility: reversals of the predicted trajectory beyond REV_TOL
                pred = Ps[f"pred_{target}_{model}"]
                rev, npair = 0, 0
                for _, gc in Ps[ok].sort_values("tau_days").groupby("cell_id"):
                    d = np.diff(pred.loc[gc.index].to_numpy(float))
                    npair += len(d)
                    rev += int(np.sum(d < -REV_TOL[target])) if target == "dr" else int(np.sum(d > REV_TOL[target]))
                plaus.append(dict(scenario=sc, target=target, model=model, n_steps=npair, n_reversals=rev,
                                  frac_reversals=rev / npair if npair else np.nan))
            # reversals of the measured trajectories (noise reference)
            rev, npair = 0, 0
            for _, gc in Ps[ok_all].sort_values("tau_days").groupby("cell_id"):
                d = np.diff(gc[f"y_{target}"].to_numpy(float))
                npair += len(d)
                rev += int(np.sum(d < -REV_TOL[target])) if target == "dr" else int(np.sum(d > REV_TOL[target]))
            plaus.append(dict(scenario=sc, target=target, model="measured", n_steps=npair, n_reversals=rev,
                              frac_reversals=rev / npair if npair else np.nan))
    return pd.DataFrame(summ), pd.DataFrame(byg), pd.DataFrame(byh), pd.DataFrame(plaus)


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    cells = rv.load_cells()
    sigma = rv.mode_sigma()
    obsj = rv.load_obs_params()
    rp = json.loads((RESULTS / "model" / "rom_parameters.json").read_text())
    structure = rp["selection"]["selected"]
    law = rp["selection"]["resistance_law"]
    names = rom.FIT_SEI_RENEWAL if structure == "SEI+renewal" else rom.FIT_SEI
    groups = sorted(set(c.group for c in cells))
    log(f"structure {structure}, resistance law {law}; {len(cells)} cells; {N_JOBS} workers")
    t0 = time.time()
    tasks = []
    for sc, t_cut in (("A", None), ("B", T_CUT)):
        for g in groups:
            p_start = dg.Params(**rp[structure][f"logo_G{g}"]["params"])
            tasks.append((sc, g, p_start, t_cut))
    res = Parallel(n_jobs=N_JOBS, verbose=0)(delayed(outer_fold)(sc, g, cells, sigma, names, p_start,
                                                                 obsj["params"][f"logo_G{g}"], obsj["V_full"], law,
                                                                 refs, t_cut) for sc, g, p_start, t_cut in tasks)
    P = pd.concat([r[0] for r in res], ignore_index=True)
    infos = [r[1] for r in res]
    log(f"folds done in {time.time() - t0:.0f} s")
    P.to_parquet(OUT / "hybrid_predictions.parquet", index=False)
    summ, byg, byh, plaus = evaluate(P, rng("hybrid_cell_bootstrap"))
    summ.to_csv(OUT / "hybrid_summary.csv", index=False)
    byg.to_csv(OUT / "hybrid_by_group.csv", index=False)
    byh.to_csv(OUT / "hybrid_by_horizon.csv", index=False)
    plaus.to_csv(OUT / "hybrid_plausibility.csv", index=False)
    meta = dict(structure=structure, resistance_law=law, T_CUT=T_CUT, TAU_S=TAU_S, alpha=ALPHA, n_boot=N_BOOT,
                models=MODELS, known_features=KNOWN, physics_features=PHYS, gbm_grid=GBM_GRID, folds=infos)
    (OUT / "hybrid.json").write_text(json.dumps(meta, indent=1, default=float))
    pd.set_option("display.width", 250)
    log(summ.round(3).to_string())
    log(plaus.round(3).to_string())


if __name__ == "__main__":
    main()
