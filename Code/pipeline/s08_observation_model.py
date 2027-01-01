"""Stage 8 - Oxford: calibration and independent validation of the observation model.

The observation model (:mod:`epepd.electrochem.performance`) maps the electrochemical state of a
cell (electrode capacities C_p, C_n and cyclable lithium n_Li from the degradation-mode analysis of
the C/24 curves, the full-state compositions, and the 10-s pulse-resistance profile) to the C/2
reference discharge: terminal-voltage curve, capacity Q_C2 and energy E_C2.

Open-circuit potentials: branch-averaged half-cell potentials (the pseudo-equilibrium description
used by the degradation-mode analysis; the half-cell discharge branches contain the polarization
of the half cells themselves). Kinetic terms: effective resistance k_R R_10s(SoC) and quasi-steady
solid diffusion in both electrodes (time constants tau_p, tau_n).

Variants (nested)
  OCV-R   V = U_p - U_n - I k_R R_10s                (1 parameter)
  SPM-R   OCV-R with solid diffusion tau_p, tau_n    (3 parameters)
Calibration: least squares on the C/2 voltage curves (40 points between 2 % and 98 % of the
measured capacity) and on the capacity (1 mAh weighted as 1 mV) of the calibration groups.
Validation: leave-one-group-out; metrics on the held-out group. Labels are the measured C/2 curves,
capacities and energies, which the degradation-mode analysis does not use (it uses the C/24
curves). Only pre-knee RPTs are used (stage 13); transition/post-knee RPTs of Group 5 are evaluated
separately with the model calibrated on all pre-knee data (scope test).

Increment validation (the quantity used by the counterfactual simulations): for every held-out cell
the change of capacity and energy since its first validated RPT, predicted vs measured.

Full-state rule for forward simulations: the full state of a model state is the composition at
which the branch-averaged open-circuit voltage equals V_full,eff (median over all DMA full
states); its accuracy is checked against the DMA full states.

Numerical verification: grid refinement (800 / 1500 / 6000 points).

Outputs (Results/oxford): observation_model_predictions.parquet, observation_model_summary.csv,
         observation_model_curves.parquet, observation_model.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from epepd.config import DATA_PROCESSED, RESULTS, ensure_dirs  # noqa: E402
from epepd.electrochem import performance as pf  # noqa: E402

OUT = RESULTS / "oxford"
KEY = ["cell_id", "file_label", "anchor_seg"]
SOC_COLS = ["soc_dis_20", "soc_dis_50", "soc_dis_80"]
R_COLS = ["R10_dis_20", "R10_dis_50", "R10_dis_80"]
VARIANTS = {"OCV-R": ["k_R"], "SPM-R": ["k_R", "tau_p", "tau_n"]}
X0 = dict(k_R=1.5, tau_p=1000.0, tau_n=3000.0)
LO = dict(k_R=0.2, tau_p=0.0, tau_n=0.0)
HI = dict(k_R=5.0, tau_p=1e5, tau_n=1e5)
N_GRID_CAL, N_GRID = 800, 1500
N_V = 40


def avg_potentials() -> pf.Potentials:
    P = pf.Potentials.from_half_cells()
    return pf.Potentials(P.U_p_avg, P.U_n_avg, P.U_p_avg, P.U_n_avg, P.U_p_avg, P.U_n_avg)


def load_cases() -> tuple[pd.DataFrame, dict]:
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    reg = pd.read_csv(DATA_PROCESSED / "oxford_regimes.csv")
    curves = pd.read_parquet(DATA_PROCESSED / "oxford_curves.parquet")
    d = rpt[rpt.valid & (rpt.rpt_type == "full")].merge(
        dmaf[KEY + ["C_p", "C_n", "n_Li", "s_p0", "s_n0", "rmse_mV"]], on=KEY).merge(reg, on=KEY, how="left")
    d = d[d[R_COLS].notna().sum(axis=1) >= 2].reset_index(drop=True)
    cv = {}
    for k, g in curves[curves.branch.isin(["C2_dis", "pocv_dis"])].groupby(KEY + ["branch"]):
        cv[k] = (g.Q.to_numpy(), g.V.to_numpy())
    keep = [all((tuple(r[KEY]) + (b,)) in cv for b in ("C2_dis", "pocv_dis")) for _, r in d.iterrows()]
    return d[keep].reset_index(drop=True), cv


def _soc_points(r) -> np.ndarray:
    s = np.array([r.get(c, np.nan) for c in SOC_COLS], float)
    return np.where(np.isfinite(s), s, np.array([0.2, 0.5, 0.8]))


def simulate(P, r, prm: dict, n: int = N_GRID, s_start=None) -> dict:
    return pf.discharge(P, r.C_p, r.C_n, r.n_Li, r[R_COLS].to_numpy(float), k_R=prm["k_R"],
                        tau_p=prm.get("tau_p", 0.0), tau_n=prm.get("tau_n", 0.0), n=n,
                        s_start=(r.s_p0, r.s_n0) if s_start is None else s_start, soc_points=_soc_points(r))


def curve_residuals(o: dict, Qm: np.ndarray, Vm: np.ndarray) -> np.ndarray:
    grid = np.linspace(0.02 * Qm[-1], 0.98 * Qm[-1], N_V)
    v = np.interp(grid, o["curve_Q"], o["curve_V"], right=pf.V_MIN) - np.interp(grid, Qm, Vm)
    return np.r_[v * 1e3, (o["Q"] - Qm[-1]) * 1e3]


def calibrate(d: pd.DataFrame, cv: dict, P, names: list[str]) -> tuple[dict, dict]:
    rows = [(r, cv[tuple(r[KEY]) + ("C2_dis",)]) for _, r in d.iterrows()]

    def fun(x):
        prm = dict(zip(names, x))
        out = []
        for r, (Qm, Vm) in rows:
            out.append(curve_residuals(simulate(P, r, prm, n=N_GRID_CAL), Qm, Vm))
        return np.concatenate(out)

    x0 = np.array([X0[n] for n in names])
    res = least_squares(fun, x0, bounds=([LO[n] for n in names], [HI[n] for n in names]),
                        x_scale=np.maximum(np.abs(x0), 1.0), method="trf", max_nfev=200)
    J = res.jac
    dof = max(len(res.fun) - len(x0), 1)
    s2 = float(np.sum(res.fun ** 2) / dof)
    try:
        cov = s2 * np.linalg.inv(J.T @ J)
        se = np.sqrt(np.diag(cov))
        corr = cov / np.outer(se, se)
    except np.linalg.LinAlgError:
        se, corr = np.full(len(x0), np.nan), np.full((len(x0), len(x0)), np.nan)
    info = dict(cost=float(res.cost), nfev=int(res.nfev), status=int(res.status), rmse_residual=float(np.sqrt(s2)),
                se=dict(zip(names, se.tolist())), corr=corr.tolist(),
                cond_JTJ=float(np.linalg.cond(J.T @ J)) if np.all(np.isfinite(J)) else np.nan)
    return dict(zip(names, res.x.tolist())), info


def predict(d: pd.DataFrame, cv: dict, P, prm: dict, n: int = N_GRID, full_state_rule: float | None = None) -> pd.DataFrame:
    rows = []
    for _, r in d.iterrows():
        key = tuple(r[KEY])
        Qm, Vm = cv[key + ("C2_dis",)]
        s_start = None
        if full_state_rule is not None:
            s_start = pf.full_state(P, r.C_p, r.C_n, r.n_Li, V_full=full_state_rule, branch="avg")
        try:
            o = simulate(P, r, prm, n=n, s_start=s_start)
            ok = True
        except Exception:                      # recorded as a failure of the model evaluation
            o, ok = dict(Q=np.nan, E=np.nan, curve_Q=np.array([]), curve_V=np.array([])), False
        if ok and len(o["curve_Q"]) > 5:
            grid = np.linspace(0.02 * Qm[-1], 0.98 * min(Qm[-1], o["Q"]), 200)
            v_rmse = float(np.sqrt(np.mean((np.interp(grid, o["curve_Q"], o["curve_V"]) - np.interp(grid, Qm, Vm)) ** 2)) * 1e3)
        else:
            v_rmse = np.nan
        rows.append(dict(cell_id=r.cell_id, group=int(r.group), file_label=r.file_label, anchor_seg=int(r.anchor_seg),
                         regime=r.regime, t_days=r.t_days, EFC=r.EFC, q=r.q, Q_meas=r.Q_C2, E_meas=r.E_C2,
                         Q_pred=o["Q"], E_pred=o["E"], V_rmse_mV=v_rmse, ok=ok))
    out = pd.DataFrame(rows)
    out["err_Q_pct"] = 100 * (out.Q_pred - out.Q_meas) / out.Q_meas
    out["err_E_pct"] = 100 * (out.E_pred - out.E_meas) / out.E_meas
    # increments since the first evaluated RPT of each cell (pp of the dataset reference values)
    out = out.sort_values(["cell_id", "t_days"]).reset_index(drop=True)
    for x in ("Q", "E"):
        f_m = out.groupby("cell_id")[f"{x}_meas"].transform("first")
        f_p = out.groupby("cell_id")[f"{x}_pred"].transform("first")
        out[f"d{x}_meas"] = out[f"{x}_meas"] - f_m
        out[f"d{x}_pred"] = out[f"{x}_pred"] - f_p
    return out


def metrics(p: pd.DataFrame, Q_ref: float, E_ref: float) -> dict:
    e, f = p.err_Q_pct.dropna(), p.err_E_pct.dropna()
    inc = p.groupby("cell_id").filter(lambda g: len(g) > 1)
    inc = inc[inc.groupby("cell_id").cumcount() > 0]
    dq = 100 * (inc.dQ_pred - inc.dQ_meas) / Q_ref
    de = 100 * (inc.dE_pred - inc.dE_meas) / E_ref
    return dict(n=int(len(p)), n_cells=int(p.cell_id.nunique()), n_fail=int((~p.ok).sum()),
                bias_Q_pct=float(e.mean()), mae_Q_pct=float(e.abs().mean()), rmse_Q_pct=float(np.sqrt((e ** 2).mean())),
                bias_E_pct=float(f.mean()), mae_E_pct=float(f.abs().mean()), rmse_E_pct=float(np.sqrt((f ** 2).mean())),
                median_V_rmse_mV=float(p.V_rmse_mV.median()), p90_V_rmse_mV=float(p.V_rmse_mV.quantile(0.9)),
                n_increments=int(len(dq)), bias_dq_pp=float(dq.mean()) if len(dq) else np.nan,
                mae_dq_pp=float(dq.abs().mean()) if len(dq) else np.nan,
                rmse_dq_pp=float(np.sqrt((dq ** 2).mean())) if len(dq) else np.nan,
                mae_de_pp=float(de.abs().mean()) if len(de) else np.nan,
                rmse_de_pp=float(np.sqrt((de ** 2).mean())) if len(de) else np.nan)


def main():
    ensure_dirs()
    refs = json.loads((Path(DATA_PROCESSED).parent / "Metadata" / "oxford_reference_values.json").read_text())
    Q_ref, E_ref = refs["Q_ref_Ah"], refs["E_ref_Wh"]
    d_all, cv = load_cases()
    d = d_all[d_all.regime == "pre-knee"].reset_index(drop=True)
    P = avg_potentials()
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    u_full = np.asarray(P.U_p_avg(dmaf.s_p0.to_numpy()) - P.U_n_avg(dmaf.s_n0.to_numpy()), float)
    V_full_eff = float(np.median(u_full))
    print(f"{len(d)} pre-knee full RPTs with DMA state and resistance profile, {d.cell_id.nunique()} cells; "
          f"{len(d_all) - len(d)} transition/post-knee RPTs; V_full,eff = {V_full_eff:.4f} V")
    preds, summ, prm_all, cal_info = [], [], {}, {}
    for variant, names in VARIANTS.items():
        t0 = time.time()
        p_all, info_all = calibrate(d, cv, P, names)
        prm_all[variant] = dict(all_groups=p_all)
        cal_info[variant] = dict(all_groups=info_all)
        for g in sorted(d.group.unique()):
            tr, te = d[d.group != g], d[d.group == g]
            p_g, info_g = calibrate(tr, cv, P, names)
            prm_all[variant][f"logo_G{g}"] = p_g
            cal_info[variant][f"logo_G{g}"] = dict(cost=info_g["cost"], nfev=info_g["nfev"])
            pr = predict(te, cv, P, p_g)
            pr["variant"], pr["fold"] = variant, f"G{g}"
            preds.append(pr)
        P_val = pd.concat([p for p in preds if p.variant.iloc[0] == variant], ignore_index=True)
        summ.append(dict(variant=variant, set="leave-one-group-out validation", **metrics(P_val, Q_ref, E_ref)))
        for g, pg in P_val.groupby("group"):
            summ.append(dict(variant=variant, set=f"held-out G{g}", **metrics(pg, Q_ref, E_ref)))
        fit_all = predict(d, cv, P, p_all)
        summ.append(dict(variant=variant, set="in-sample (all groups)", **metrics(fit_all, Q_ref, E_ref)))
        # full-state rule instead of the DMA full state (forward-simulation setting)
        fs = predict(d, cv, P, p_all, full_state_rule=V_full_eff)
        summ.append(dict(variant=variant, set="in-sample, full-state rule", **metrics(fs, Q_ref, E_ref)))
        # scope test: transition and post-knee RPTs with the parameters of all pre-knee data
        for regime in ("transition", "post-knee"):
            dk = d_all[d_all.regime == regime]
            if len(dk):
                pk = predict(dk, cv, P, p_all)
                pk["variant"], pk["fold"] = variant, regime
                preds.append(pk)
                summ.append(dict(variant=variant, set=f"scope test: {regime}", **metrics(pk, Q_ref, E_ref)))
        prm_all[variant]["seconds"] = time.time() - t0
        print(variant, json.dumps(prm_all[variant], default=lambda v: round(v, 4)))
    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(OUT / "observation_model_predictions.parquet", index=False)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "observation_model_summary.csv", index=False)

    # numerical verification: grid refinement on a subsample
    best = "SPM-R"
    sub = d.groupby("group").head(3)
    grids = {n: predict(sub, cv, P, prm_all[best]["all_groups"], n=n) for n in (N_GRID_CAL, N_GRID, 6000)}
    numver = dict(n_cases=len(sub),
                  max_abs_dQ_800_vs_6000_mAh=float(np.nanmax(np.abs(grids[N_GRID_CAL].Q_pred - grids[6000].Q_pred)) * 1e3),
                  max_abs_dQ_1500_vs_6000_mAh=float(np.nanmax(np.abs(grids[N_GRID].Q_pred - grids[6000].Q_pred)) * 1e3),
                  max_abs_dE_1500_vs_6000_mWh=float(np.nanmax(np.abs(grids[N_GRID].E_pred - grids[6000].E_pred)) * 1e3),
                  n_failures=int((~pred.ok).sum()))
    # full-state rule vs DMA full state
    fs_rows = []
    for _, r in d.iterrows():
        sp, sn = pf.full_state(P, r.C_p, r.C_n, r.n_Li, V_full=V_full_eff, branch="avg")
        fs_rows.append((sp - r.s_p0, sn - r.s_n0))
    fs_rows = np.array(fs_rows)
    full_state_check = dict(V_full_eff=V_full_eff, V_full_iqr=[float(np.percentile(u_full, 25)), float(np.percentile(u_full, 75))],
                            median_abs_dsp0=float(np.median(np.abs(fs_rows[:, 0]))),
                            median_abs_dsn0=float(np.median(np.abs(fs_rows[:, 1]))))
    # curves for the validation figure: first and last pre-knee RPT of one cell per group (held-out parameters)
    rows = []
    for g, gg in d.groupby("group"):
        cid = sorted(gg.cell_id.unique())[0]
        sel = gg[gg.cell_id == cid].sort_values("t_days")
        for which, r in (("first", sel.iloc[0]), ("last", sel.iloc[-1])):
            key = tuple(r[KEY])
            for variant in VARIANTS:
                o = simulate(P, r, prm_all[variant][f"logo_G{g}"])
                Q, V = o["curve_Q"], o["curve_V"]
                idx = np.linspace(0, len(Q) - 1, min(len(Q), 300)).astype(int)
                rows.append(pd.DataFrame(dict(group=int(g), cell_id=cid, rpt=which, t_days=r.t_days, q=r.q,
                                              source=f"model {variant}", Q=np.asarray(Q)[idx], V=np.asarray(V)[idx])))
            for src, (Q, V) in (("measured C/2", cv[key + ("C2_dis",)]), ("measured C/24", cv[key + ("pocv_dis",)])):
                idx = np.linspace(0, len(Q) - 1, min(len(Q), 300)).astype(int)
                rows.append(pd.DataFrame(dict(group=int(g), cell_id=cid, rpt=which, t_days=r.t_days, q=r.q, source=src,
                                              Q=np.asarray(Q)[idx], V=np.asarray(V)[idx])))
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "observation_model_curves.parquet", index=False)
    (OUT / "observation_model.json").write_text(json.dumps(dict(
        parameters=prm_all, calibration=cal_info, numerical_verification=numver, full_state_rule=full_state_check,
        n_rpts_pre_knee=len(d), n_cells=int(d.cell_id.nunique()), n_rpts_transition_post_knee=int(len(d_all) - len(d)),
        potentials="branch-averaged half-cell potentials", start_state="DMA full state (validation)"), indent=1))
    cols = ["variant", "set", "n", "bias_Q_pct", "rmse_Q_pct", "bias_E_pct", "rmse_E_pct", "median_V_rmse_mV",
            "rmse_dq_pp", "rmse_de_pp"]
    print(S[cols].round(3).to_string())
    print(numver)
    print(full_state_check)


if __name__ == "__main__":
    main()
