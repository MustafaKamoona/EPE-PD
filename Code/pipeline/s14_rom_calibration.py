"""Stage 14 - Oxford: calibration, independent validation, identifiability and numerical
verification of the reduced-order degradation model.

Model: :mod:`epepd.electrochem.degradation` (SEI growth with an optional renewal memory, loss of
active material driven by throughput and coupled to SEI growth, exposure accumulators) with the
cell-level interface :mod:`epepd.electrochem.rom`.

Calibration data: degradation modes (LLI, LAM_PE, LAM_NE relative to the first analyzed RPT of each
cell) of all pre-knee valid RPTs (stage 13), weighted by their uncertainty (sigma from the block
bootstrap of the degradation-mode analysis, x sqrt(2) for a difference). Structures:
  SEI           gamma = 0 (the passivation state is a function of the observed lithium loss)
  SEI+renewal   gamma free (passivation memory that the degradation modes do not reveal)
Independent validation: leave-one-group-out (the held-out protocol is never seen in calibration;
the BoL electrode capacity of every cell is defined self-consistently for the parameters in use,
see :func:`epepd.electrochem.rom.run`). For the held-out cells, the model is run from t = 0 with
the measured time and throughput, and predicts (i) the degradation modes, (ii) the 50 % SoC
resistance increase with a resistance-growth law fitted on the calibration groups (exposure law or
state law), and (iii) the C/2 capacity and energy through the observation model of stage 8 (SPM-R,
parameters of the same fold), anchored at the measured state of the first analyzed RPT, with the
resistance increase of either law and, as an error-decomposition diagnostic, the measured one.
Labels: measured modes, R50, Q_C2, E_C2.

Identifiability: Jacobian of the weighted residuals at the optimum (singular values, condition
number, parameter correlations), profiles of the cost over gamma and k_cv, and the cell-level
bootstrap (cells resampled within groups, B = N_BOOT).

Numerical verification: exact storage solution vs. an implicit Runge-Kutta reference; Strang
splitting vs. reference with step halving (observed order); lithium conservation; state bounds;
computational cost.

Outputs (Results/model): rom_parameters.json, rom_parameter_table.csv, rom_logo_predictions.parquet,
         rom_validation_summary.csv, rom_identifiability.json, rom_profiles.csv,
         rom_bootstrap.csv, rom_numerical_verification.json; Models/Parameters/rom_<structure>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

from epepd.config import DATA_METADATA, DATA_PROCESSED, MODELS, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.electrochem import degradation as dg  # noqa: E402
from epepd.electrochem import performance as pf  # noqa: E402
from epepd.electrochem import rom  # noqa: E402
from epepd.electrochem import rom_validation as rv  # noqa: E402

OUT = RESULTS / "model"
STRUCTURES = {"SEI": rom.FIT_SEI, "SEI+renewal": rom.FIT_SEI_RENEWAL}
LAWS = rv.LAWS
PERF_LAWS = rv.PERF_LAWS
N_BOOT = 100
N_JOBS = max(1, min(14, (os.cpu_count() or 2) - 2))
STARTS = [
    dg.Params(k_rest=0.006, k_float=0.008, k_cyc=0.02, k_cv=1.5, ell_init=0.05, a_p=2e-4, a_n=3e-4, b_p=0.5, b_n=1.0,
              gamma=0.0),
    dg.Params(k_rest=0.01, k_float=0.015, k_cyc=0.01, k_cv=2.0, ell_init=0.2, a_p=1e-4, a_n=1e-4, b_p=1.0, b_n=2.0,
              gamma=0.01),
    dg.Params(k_rest=0.003, k_float=0.003, k_cyc=0.005, k_cv=3.0, ell_init=0.01, a_p=1e-4, a_n=3e-4, b_p=1.5, b_n=1.5,
              gamma=0.002),
]


def log(msg: str) -> None:
    print(msg, flush=True)


mode_sigma = rv.mode_sigma
load_obs_params = rv.load_obs_params
avg_potentials = rv.avg_potentials
load_cells = rv.load_cells
validate_cells = rv.predict_cells
summarise = rv.summarise


# ------------------------------------------------------------------------- parallel jobs

def fold_job(structure: str, names: list, g: int, cells: list, sigma, obs: dict, V_full: float):
    tr = [c for c in cells if c.group != g]
    te = [c for c in cells if c.group == g]
    p_g, res_g, costs_g = rom.calibrate(tr, sigma, names, STARTS[:2])
    coefs = {law: rom.fit_resistance(tr, p_g, law) for law in LAWS}
    pr = validate_cells(te, p_g, coefs, avg_potentials(), obs, V_full, f"G{g}", structure)
    info = dict(params=p_g.to_dict(), cost=float(res_g.cost), starts=costs_g, nfev=int(res_g.nfev),
                resistance={k: v.tolist() for k, v in coefs.items()})
    return g, info, pr


def boot_job(b: int, sample: list, sigma, names: list, p_sel: dg.Params):
    pb, rb, _ = rom.calibrate(sample, sigma, names, [p_sel], max_nfev=200)
    out = dict(b=b, cost=float(rb.cost), **{n: getattr(pb, n) for n in names})
    for law in LAWS:
        for k, v in enumerate(rom.fit_resistance(sample, pb, law)):
            out[f"rho_{law}_{k}"] = v
    return out


def profile_job(cells, sigma, names, p_opt: dg.Params, pname: str, v: float) -> dict:
    rest = [n for n in names if n != pname]
    base = p_opt.with_vector([pname], [v])
    _, res, _ = rom.calibrate(cells, sigma, rest, [base], base=base, max_nfev=200)
    return dict(parameter=pname, value=float(v), cost=float(res.cost))


# ------------------------------------------------------------------------- analyses

def jacobian_analysis(cells, sigma, names, p: dg.Params) -> dict:
    x = p.as_vector(names)
    h = np.maximum(np.abs(x) * 1e-4, 1e-8)
    r0 = rom.residuals(x, names, cells, sigma, p)
    J = np.zeros((len(r0), len(x)))
    for k in range(len(x)):
        xp, xm = x.copy(), x.copy()
        xp[k] += h[k]
        xm[k] = max(x[k] - h[k], 0.0)
        J[:, k] = (rom.residuals(xp, names, cells, sigma, p) - rom.residuals(xm, names, cells, sigma, p)) / (xp[k] - xm[k])
    Js = J * np.where(x != 0, x, 1.0)                     # sensitivities to relative parameter changes
    sv = np.linalg.svd(Js, compute_uv=False)
    dof = max(len(r0) - len(x), 1)
    s2 = float(r0 @ r0 / dof)
    active = np.array([(x[k] - rom.LOWER[n]) > 1e-6 * max(1, abs(x[k])) and (rom.UPPER[n] - x[k]) > 1e-6
                       for k, n in enumerate(names)])
    JA = J[:, active]
    cov = np.full((len(x), len(x)), np.nan)
    try:
        covA = s2 * np.linalg.inv(JA.T @ JA)
        ia = np.flatnonzero(active)
        cov[np.ix_(ia, ia)] = covA
    except np.linalg.LinAlgError:
        pass
    se = np.sqrt(np.diag(cov))
    corr = cov / np.outer(se, se)
    return dict(names=names, singular_values=sv.tolist(), condition_number=float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf,
                se=se.tolist(), at_bound=[n for n, a in zip(names, active) if not a], corr=corr.tolist(), s2=s2,
                n_residuals=int(len(r0)))


def numerical_verification(cells, p: dg.Params) -> dict:
    out = {}
    # (a) storage: exact solution vs. Radau reference
    s = dg.State(ell=p.ell_init)
    dg._store(s, p, 300.0, "rest", 3.2)
    f = lambda t, y: [p.k_rest ** 2 / (2 * y[1]), p.k_rest ** 2 / (2 * y[1])]
    ref = solve_ivp(f, (0, 300.0), [0.0, p.ell_init], method="Radau", rtol=1e-12, atol=1e-14)
    out["storage_exact_vs_radau_abs_err_Ah"] = float(abs(ref.y[0, -1] - s.L))

    # (b) cycling block with renewal: Strang splitting vs. Radau reference, step halving
    T, Q = 20.0, 20 * 9.0
    J = Q / T
    k = p.k_cyc
    gam = max(p.gamma, 0.002)                 # exercise the renewal term even when gamma = 0

    def rhs(t, y):
        return [k * k / (2 * y[1]), k * k / (2 * y[1]) - gam * J * y[1]]
    ell0 = max(p.ell_init, 1e-3)
    ref = solve_ivp(rhs, (0, T), [0.0, ell0], method="Radau", rtol=1e-12, atol=1e-14)
    pv = p.with_vector(["gamma"], [gam])
    errs = []
    for hmax in (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625):
        s = dg.State(ell=ell0)
        dg._cycle(s, pv, T, Q, "CC", 3.2, hmax)
        errs.append(dict(h_max=hmax, err_L=abs(s.L - ref.y[0, -1]), err_ell=abs(s.ell - ref.y[1, -1])))
    out["splitting_convergence"] = errs
    out["splitting_test_gamma"] = gam
    e = np.array([r["err_L"] for r in errs])
    with np.errstate(divide="ignore", invalid="ignore"):
        out["observed_order_L"] = (np.log2(e[:-1] / e[1:])).tolist()
    # (c) whole-history checks on every cell: step sensitivity; SEI lithium identity (gamma = 0:
    # ell = ell_init + L exactly; gamma > 0: the renewed amount ell_init + L - ell is non-negative
    # and non-decreasing); monotone lithium loss and LAM; bounds
    t0 = time.time()
    n_sim = 0
    id_err, renew_min, renew_dec, min_ell, max_m, mono = 0.0, np.inf, 0.0, np.inf, 0.0, 0.0
    dmodes = []
    for c in cells:
        m_ref = rom.run(c, p)
        m_fine, _ = dg.simulate(c.schedule, p, C_n0=1.0, h_max=0.03125)
        for s in m_fine:
            s.L_n = p.theta_n * c.C_n0 * s.m_n
        n_sim += 2
        dmodes.append(np.max(np.abs(rom.relative_modes(c, m_ref) - rom.relative_modes(c, m_fine))))
        ren = np.array([p.ell_init + s.L - s.ell for s in m_ref])
        if p.gamma == 0:
            id_err = max(id_err, float(np.max(np.abs(ren))))
        renew_min = min(renew_min, float(ren.min()))
        renew_dec = max(renew_dec, float(np.max(-np.diff(ren))) if len(ren) > 1 else 0.0)
        A = np.array([[s.L + s.L_n, s.m_p, s.m_n] for s in m_ref])
        mono = max(mono, float(np.max(-np.diff(A, axis=0))) if len(A) > 1 else 0.0)
        min_ell = min(min_ell, min(s.ell for s in m_ref))
        max_m = max(max_m, max(max(s.m_p, s.m_n) for s in m_ref))
    out["max_mode_change_hmax_0.25_vs_0.03125"] = float(np.max(dmodes))
    out["sei_identity_max_abs_err_Ah"] = id_err if p.gamma == 0 else None
    out["renewed_lithium_min_Ah"] = renew_min
    out["renewed_lithium_max_decrease_Ah"] = renew_dec
    out["max_decrease_of_lithium_loss_or_LAM"] = mono
    out["min_ell_Ah"] = float(min_ell)
    out["max_LAM_fraction"] = float(max_m)
    out["seconds_per_cell_history"] = (time.time() - t0) / n_sim
    return out


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    (MODELS / "Parameters").mkdir(parents=True, exist_ok=True)
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    cells = load_cells()
    sigma = mode_sigma()
    obsj = load_obs_params()
    P = avg_potentials()
    groups = sorted(set(c.group for c in cells))
    log(f"{len(cells)} cells, {sum(len(c.i_dma) for c in cells)} DMA RPTs; sigma = {sigma.round(4)}; {N_JOBS} workers")

    params, fits, preds, summary = {}, {}, [], []
    t_start = time.time()
    for structure, names in STRUCTURES.items():
        p_all, res, costs = rom.calibrate(cells, sigma, names, STARTS)
        params[structure] = dict(all=p_all.to_dict(), cost=float(res.cost), multistart_costs=costs,
                                 n_residuals=int(len(res.fun)), n_params=len(names), nfev=int(res.nfev))
        fits[structure] = p_all
        coefs_all = {law: rom.fit_resistance(cells, p_all, law) for law in LAWS}
        params[structure]["resistance"] = {k: v.tolist() for k, v in coefs_all.items()}
        log(f"{structure}: all-data cost {res.cost:.2f}, starts {np.round(costs, 2)} ({time.time() - t_start:.0f} s)")
        jobs = Parallel(n_jobs=N_JOBS)(delayed(fold_job)(structure, names, g, cells, sigma,
                                                         obsj["params"][f"logo_G{g}"], obsj["V_full"]) for g in groups)
        for g, info, pr in jobs:
            params[structure][f"logo_G{g}"] = info
            preds.append(pr)
            log(f"  {structure} fold G{g}: cost {info['cost']:.1f}, starts {np.round(info['starts'], 1)}")
        P_s = pd.concat([pr for g, info, pr in jobs], ignore_index=True)
        summary.append(dict(structure=structure, set="leave-one-group-out",
                            **summarise(P_s, refs["Q_ref_Ah"], refs["E_ref_Wh"], refs["R_ref_Ohm"])))
        for g, pg in P_s.groupby("group"):
            summary.append(dict(structure=structure, set=f"held-out G{g}",
                                **summarise(pg, refs["Q_ref_Ah"], refs["E_ref_Wh"], refs["R_ref_Ohm"])))
        ins = validate_cells(cells, p_all, coefs_all, P, obsj["params"]["all_groups"], obsj["V_full"], "in-sample",
                             structure)
        summary.append(dict(structure=structure, set="in-sample",
                            **summarise(ins, refs["Q_ref_Ah"], refs["E_ref_Wh"], refs["R_ref_Ohm"])))
        preds.append(ins)
        log(f"{structure}: validation done ({time.time() - t_start:.0f} s)")
    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(OUT / "rom_logo_predictions.parquet", index=False)
    S = pd.DataFrame(summary)
    S.to_csv(OUT / "rom_validation_summary.csv", index=False)
    log(S[S.set.isin(["leave-one-group-out", "in-sample"])].round(3).T.to_string())

    # model selection (criteria fixed before inspecting the results): leave-one-group-out RMSE of
    # the three degradation modes for the structure; of the 50 % SoC resistance for the law
    lg = S[S.set == "leave-one-group-out"].set_index("structure")
    score = lg[[f"rmse_{m}_pp" for m in rom.MODES]].mean(axis=1)
    selected = str(score.idxmin())
    params["selection"] = dict(criterion="mean leave-one-group-out RMSE of the three degradation modes",
                               scores=score.to_dict(), selected=selected)
    law_score = {law: float(lg.loc[selected, f"rmse_dr_{law}_pp"]) for law in LAWS}
    params["selection"]["resistance_law_criterion"] = "leave-one-group-out RMSE of the 50 % SoC resistance"
    params["selection"]["resistance_law_scores"] = law_score
    params["selection"]["resistance_law"] = min(law_score, key=law_score.get)
    p_sel = fits[selected]
    names = STRUCTURES[selected]

    # identifiability
    ident = {s: jacobian_analysis(cells, sigma, STRUCTURES[s], fits[s]) for s in STRUCTURES}
    (OUT / "rom_identifiability.json").write_text(json.dumps(ident, indent=1, default=float))
    tasks = [(STRUCTURES["SEI+renewal"], fits["SEI+renewal"], "gamma", v)
             for v in (0.0, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.006, 0.008, 0.012)]
    tasks += [(names, p_sel, "k_cv", v) for v in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)]
    tasks += [(names, p_sel, "ell_init", v) for v in (0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1)]
    prof = Parallel(n_jobs=N_JOBS)(delayed(profile_job)(cells, sigma, nm, po, pn, v) for nm, po, pn, v in tasks)
    pd.DataFrame(prof).to_csv(OUT / "rom_profiles.csv", index=False)
    log(f"profiles done ({time.time() - t_start:.0f} s)")

    # cell-level bootstrap of the selected structure (cells resampled within groups)
    gen = rng("rom_cell_bootstrap")
    by_group = {}
    for c in cells:
        by_group.setdefault(c.group, []).append(c)
    samples = []
    for b in range(N_BOOT):
        sample = []
        for g, cs in by_group.items():
            idx = gen.integers(0, len(cs), len(cs))
            sample += [cs[i] for i in idx]
        samples.append(sample)
    t0 = time.time()
    boots = Parallel(n_jobs=N_JOBS)(delayed(boot_job)(b, smp, sigma, names, p_sel) for b, smp in enumerate(samples))
    B = pd.DataFrame(boots)
    B.to_csv(OUT / "rom_bootstrap.csv", index=False)
    log(f"bootstrap {N_BOOT} refits in {time.time() - t0:.0f} s")

    # parameter table of the selected structure
    ia = ident[selected]
    rows = []
    for k, n in enumerate(names):
        fold_vals = [params[selected][f"logo_G{g}"]["params"][n] for g in groups]
        rows.append(dict(symbol=n, meaning=rom.MEANING[n], units=rom.UNITS[n], estimate=getattr(p_sel, n),
                         se_gauss_newton=ia["se"][k], boot_q025=float(B[n].quantile(0.025)),
                         boot_q975=float(B[n].quantile(0.975)), logo_min=float(np.min(fold_vals)),
                         logo_max=float(np.max(fold_vals)), lower_bound=rom.LOWER[n], upper_bound=rom.UPPER[n],
                         status="calibrated", source="this work (Oxford degradation modes)",
                         applicability="NCR18650BD (NCA/graphite), 24 degC, pre-knee"))
    rows.append(dict(symbol="theta_n", meaning=rom.MEANING["theta_n"], units="-", estimate=dg.Params().theta_n,
                     se_gauss_newton=np.nan, boot_q025=np.nan, boot_q975=np.nan, logo_min=np.nan, logo_max=np.nan,
                     lower_bound=0.0, upper_bound=1.0, status="fixed (assumption; sensitivity analysis)",
                     source="assumption", applicability="all"))
    for law in LAWS:
        labels = rom.EXPOSURE_NAMES if law == "exposure" else ["LLI_tot", "LAM_PE_area", "LAM_NE_area"]
        for k, lab in enumerate(labels):
            col = f"rho_{law}_{k}"
            rows.append(dict(symbol=f"rho_{law}_{lab}", meaning=f"resistance growth per unit {lab} ({law} law)",
                             units="Ohm per unit", estimate=params[selected]["resistance"][law][k], se_gauss_newton=np.nan,
                             boot_q025=float(B[col].quantile(0.025)), boot_q975=float(B[col].quantile(0.975)),
                             logo_min=float(np.min([params[selected][f"logo_G{g}"]["resistance"][law][k] for g in groups])),
                             logo_max=float(np.max([params[selected][f"logo_G{g}"]["resistance"][law][k] for g in groups])),
                             lower_bound=0.0, upper_bound=np.inf, status="calibrated (NNLS)",
                             source="this work (Oxford R50)", applicability="NCR18650BD, 24 degC"))
    pd.DataFrame(rows).to_csv(OUT / "rom_parameter_table.csv", index=False)

    numver = numerical_verification(cells, p_sel)
    numver["seconds_full_calibration_and_validation"] = time.time() - t_start
    numver["n_workers"] = N_JOBS
    (OUT / "rom_numerical_verification.json").write_text(json.dumps(numver, indent=1, default=float))
    (OUT / "rom_parameters.json").write_text(json.dumps(params, indent=1, default=float))
    for s in STRUCTURES:
        (MODELS / "Parameters" / f"rom_{s.replace('+', '_')}.json").write_text(json.dumps(dict(
            structure=s, parameters=fits[s].to_dict(), resistance=params[s]["resistance"],
            observation_model=dict(obsj["params"]["all_groups"], V_full_eff=obsj["V_full"]),
            mode_sigma=sigma.tolist()), indent=1))
    log(json.dumps(params["selection"], indent=1))
    log(json.dumps({k: v for k, v in numver.items() if k != "splitting_convergence"}, indent=1, default=float))


if __name__ == "__main__":
    main()
