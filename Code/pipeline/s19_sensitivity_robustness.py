"""Stage 19 - global sensitivity and robustness of prognostic divergence and equivalence.

(A) Global sensitivity (model-based). Output: the counterfactual divergence D_inc,max(200 d)
    (inf-norm) and its components between two cells that reach the same C/2 capacity q* through
    different histories and then follow a common future protocol. Inputs (uniform):
      dq*                                  capacity loss from the common initial state to the
                                           matching point (q* = q_model(initial) - dq*); defined
                                           relative to the model capacity of the initial state so
                                           that every history is actually run
      history a, history b, future f       generic protocols (duty = fraction of time cycling,
                                           CC-CV share of the charging, float share of the storage,
                                           C-rate -> throughput per cycling day). The duty is
                                           limited to the hull of the protocols validated before
                                           the knee, [0, 1/6] (calendar to the 1-in-6-days cycling
                                           of groups 1-4 and 7-10); continuous cycling (group 5)
                                           reaches the knee after ~90 d and lies outside the domain
                                           of the pre-knee model
      degradation-model parameters         bootstrap 2.5-97.5 % ranges; theta_n in [0.2, 0.8]
      resistance-law coefficients          bootstrap 2.5-97.5 % ranges
      kinetic multipliers of a and b       2.5-97.5 % quantiles of the heterogeneity distribution
                                           (stage 17; uniform on the quantile scale)
    Both cells start from the same measured initial state; the history of each cell is run until
    its capacity reaches q* (bisection; at most T_MAX days). First-order and total Sobol indices
    (Saltelli/Jansen estimators, SALib) with bootstrap confidence intervals; convergence with nested
    designs N = 128 ... N_SOBOL base samples.
(B) Robustness (one factor at a time) of the experimental and counterfactual results:
      tolerance scales (weights), norm and horizon of the experimental matched pairs (stage 6 data);
      degradation-model structure (SEI vs. SEI+renewal), resistance law (state vs. exposure) and
      theta_n (recalibrated at 0.2 and 0.8) for the counterfactual pairs (delta = 0.25 pp).

Outputs (Results/sensitivity): sobol_samples.parquet, sobol_indices.csv, sobol_convergence.csv,
         robust_weights.csv, robust_model_pairs.csv, robust_model.csv, sensitivity.json
``--summaries-only`` recomputes robust_model.csv from the saved robust_model_pairs.csv.

Environment variable EPEPD_SMOKE=1 runs a reduced design (N = 8, six pairs) into
Results/_smoke/sensitivity, to check the code path quickly.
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
from scipy.stats import norm  # noqa: E402

from epepd.config import DATA_METADATA, DATA_PROCESSED, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.electrochem import counterfactual as cf  # noqa: E402
from epepd.electrochem import degradation as dg  # noqa: E402
from epepd.electrochem import performance as pf  # noqa: E402
from epepd.electrochem import rom  # noqa: E402
from epepd.electrochem import rom_validation as rv  # noqa: E402
from epepd.framework import align_pair, max_divergence  # noqa: E402

SMOKE = os.environ.get("EPEPD_SMOKE") == "1"
OUT = RESULTS / ("_smoke/sensitivity" if SMOKE else "sensitivity")
N_SOBOL = 8 if SMOKE else 1024
N_CONV = (4, 8) if SMOKE else (128, 256, 512, 1024)
H, STEP = 200.0, 20.0
T_MAX, T_STEP = 3000.0, 50.0
DQ_STAR = (0.01, 0.04)                 # capacity loss to the matching point (model units)
Z_RANGE = (0.025, 0.975)               # quantile range of the kinetic multipliers
DUTY_MAX = 1.0 / 6.0                   # validated (pre-knee) range of the cycling duty
SCALES = np.array([0.01, 0.05, 0.01])
W = 1.0 / SCALES
N_JOBS = max(1, min(14, (os.cpu_count() or 2) - 2))
PROTOCOL_NAMES = ["duty", "cccv", "float", "rate"]
PARAM_NAMES = ["k_rest", "k_float", "k_cyc", "k_cv", "gamma", "a_p", "a_n", "b_p", "b_n"]


def log(msg: str) -> None:
    print(msg, flush=True)


def ah_per_cycling_day(rate: float, rates: pd.DataFrame) -> float:
    r = rates.set_index("group")
    lo, hi = float(r.loc[[2, 4], "Ah_per_cycling_day"].mean()), float(r.loc[[1, 3], "Ah_per_cycling_day"].mean())
    return lo + (hi - lo) * (rate - 0.25) / 0.25


def problem_definition(B: pd.DataFrame, het_sd: np.ndarray) -> dict:
    names, bounds = ["dq_star"], [list(DQ_STAR)]
    for who in ("a", "b", "f"):
        names += [f"{n}_{who}" for n in PROTOCOL_NAMES]
        bounds += [[0.0, DUTY_MAX], [0.0, 1.0], [0.0, 1.0], [0.25, 0.5]]
    for n in PARAM_NAMES:
        lo, hi = float(B[n].quantile(0.025)), float(B[n].quantile(0.975))
        names.append(n)
        bounds.append([lo, hi if hi > lo else lo * 1.01 + 1e-12])
    names.append("theta_n")
    bounds.append([0.2, 0.8])
    for k, lab in enumerate(("rho_LLI", "rho_LAMPE")):
        lo, hi = float(B[f"rho_state_{k}"].quantile(0.025)), float(B[f"rho_state_{k}"].quantile(0.975))
        names.append(lab)
        bounds.append([lo, hi if hi > lo else lo + 1e-6])
    names += ["z_us_a", "z_us_b", "z_ur_a", "z_ur_b"]
    bounds += [list(Z_RANGE)] * 4
    return dict(num_vars=len(names), names=names, bounds=bounds, het_sd=het_sd.tolist())


def q_of(o: cf.Origin, p: dg.Params, rho: np.ndarray, P, obs, V_full, refs) -> float:
    try:
        s0 = pf.full_state(P, o.O.C_p, o.O.C_n, o.O.n_Li, V_full=V_full, branch="avg")
    except ValueError:
        return np.nan
    d = pf.discharge(P, o.O.C_p, o.O.C_n, o.O.n_Li, o.O.R_profile, k_R=obs["k_R"], tau_p=obs.get("tau_p", 0.0),
                     tau_n=obs.get("tau_n", 0.0), s_start=s0, soc_points=o.O.soc_points, n=600)
    return d["Q"] / refs["Q_ref_Ah"]


def evolve(o: cf.Origin, p: dg.Params, rho: np.ndarray, schedule: list) -> cf.Origin:
    marks, _ = dg.simulate(schedule, p, s0=o.K.state, C_n0=o.K.C_n0)
    K0, s = o.K.state, marks[-1]
    n_Li = o.O.n_Li - ((s.L + s.L_n) - (K0.L + K0.L_n))
    C_p = o.O.C_p * (1 - s.m_p) / (1 - K0.m_p)
    C_n = o.O.C_n * (1 - s.m_n) / (1 - K0.m_n)
    dR = float((rom.state_regressors(s, o.K.n_Li1) - rom.state_regressors(K0, o.K.n_Li1)) @ rho)
    O = cf.Observable(C_p, C_n, n_Li, o.O.R_profile + dR, o.O.soc_points, o.O.R50 + dR, o.O.y0)
    return cf.Origin(o.cell_id, o.group, o.rpt_index, o.t_days, o.Ah, O, cf.Latent(s.copy(), o.K.C_n0, o.K.n_Li1))


def history_to_q(o0: cf.Origin, p, rho, prot: dict, q_star: float, rates, P, obs, V_full, refs):
    """State after the history ``prot`` at the time its capacity reaches q* (bisection between
    T_STEP-spaced checkpoints; T_MAX if never reached). Returns (origin, T, q, reached)."""
    ahd = ah_per_cycling_day(prot["rate"], rates)
    rpt_ah = float(rates.Ah_per_rpt.iloc[0])

    def sched(T):
        return dg.mixed_protocol_schedule(T, prot["duty"], prot["cccv"], prot["float"], ahd, rpt_ah)
    o_prev, T_prev, q_prev = o0, 0.0, q_of(o0, p, rho, P, obs, V_full, refs)
    if q_prev <= q_star:
        return o0, 0.0, q_prev, True
    T = 0.0
    while T < T_MAX - 1e-9:
        dT = min(T_STEP, T_MAX - T)
        o_new = evolve(o_prev, p, rho, sched(dT))
        q_new = q_of(o_new, p, rho, P, obs, V_full, refs)
        if not np.isfinite(q_new):
            return o_prev, T, q_prev, False
        if q_new <= q_star:
            lo, hi = 0.0, dT
            o_best, q_best = o_new, q_new
            for _ in range(5):
                mid = 0.5 * (lo + hi)
                o_mid = evolve(o_prev, p, rho, sched(mid))
                q_mid = q_of(o_mid, p, rho, P, obs, V_full, refs)
                if q_mid <= q_star:
                    hi, o_best, q_best = mid, o_mid, q_mid
                else:
                    lo = mid
            return o_best, T + hi, q_best, True
        o_prev, T, q_prev = o_new, T + dT, q_new
    return o_prev, T, q_prev, False


def model_eval(x: np.ndarray, names: list, o0: cf.Origin, p_ref: dg.Params, rates, obs, V_full, refs, het_sd,
               P=None) -> dict:
    P = P or rv.avg_potentials()
    v = dict(zip(names, x))
    p = dg.Params(**{**p_ref.to_dict(), **{n: float(v[n]) for n in PARAM_NAMES}, "theta_n": float(v["theta_n"])})
    rho = np.array([v["rho_LLI"], v["rho_LAMPE"], 0.0])
    q_star = q_of(o0, p, rho, P, obs, V_full, refs) - float(v["dq_star"])
    out = {"q_star": q_star}
    states = {}
    for who in ("a", "b"):
        ls = float(norm.ppf(v[f"z_us_{who}"]) * het_sd[0])
        lr = float(norm.ppf(v[f"z_ur_{who}"]) * het_sd[2])
        us = float(np.exp(ls))
        pw = dg.Params(**{**p.to_dict(), "k_rest": p.k_rest * us, "k_float": p.k_float * us, "k_cyc": p.k_cyc * us})
        rw = rho * float(np.exp(lr))
        prot = {n: v[f"{n}_{who}"] for n in PROTOCOL_NAMES}
        o, T, q, ok = history_to_q(o0, pw, rw, prot, q_star, rates, P, obs, V_full, refs)
        states[who] = (o, pw, rw)
        out.update({f"T_{who}": T, f"q_{who}": q, f"reached_{who}": ok, f"ell_{who}": o.K.state.ell})
    fut = {n: v[f"{n}_f"] for n in PROTOCOL_NAMES}
    sched = dg.mixed_protocol_schedule(H, fut["duty"], fut["cccv"], fut["float"], ah_per_cycling_day(fut["rate"], rates),
                                       float(rates.Ah_per_rpt.iloc[0]), mark_every_days=STEP)
    Ys = {}
    for who, (o, pw, rw) in states.items():
        Ys[who] = cf.future_performance(o, pw, sched, rw, P, obs, V_full, refs)
    t = np.arange(0.0, H + 1e-9, STEP)
    m = cf.divergence_metrics(Ys["a"], Ys["b"], t, W, (H,), (1.0,))
    out.update(Dinc=m.get(f"Dinc_H{int(H)}", np.nan), Dinc_q=m.get(f"Dinc_q_H{int(H)}", np.nan),
               Dinc_r=m.get(f"Dinc_r_H{int(H)}", np.nan), Dinc_e=m.get(f"Dinc_e_H{int(H)}", np.nan),
               valid_until=m.get("valid_until", 0.0))
    return out


def sobol_job(X: np.ndarray, names, o0, p_ref, rates, obs, V_full, refs, het_sd) -> list:
    P = rv.avg_potentials()
    return [model_eval(x, names, o0, p_ref, rates, obs, V_full, refs, het_sd, P) for x in X]


# ------------------------------------------------------------------------- robustness (B)

def experimental_weights(traj: pd.DataFrame) -> pd.DataFrame:
    """Fraction of matched pairs with D_inc,max(H) > 1 for alternative tolerance scales and norms."""
    pairs = pd.read_parquet(RESULTS / "oxford" / "pairs_0.0025.parquet")
    pairs = pairs[pairs.design.isin(["replicate", "shifted", "period"]) & (pairs.norm == "inf")]
    cells = {c: g.sort_values("t_days").reset_index(drop=True) for c, g in traj.groupby("cell_id")}
    variants = {"baseline [1, 5, 1] %": [0.01, 0.05, 0.01], "q, e x0.5": [0.005, 0.05, 0.005],
                "q, e x2": [0.02, 0.05, 0.02], "r x0.5": [0.01, 0.025, 0.01], "r x2": [0.01, 0.10, 0.01],
                "capacity only": [0.01, np.inf, np.inf], "q, e only": [0.01, np.inf, 0.01],
                "resistance only": [np.inf, 0.05, np.inf]}
    rows = []
    for _, r in pairs.iterrows():
        ga, gb = cells[r.cell_a], cells[r.cell_b]
        ta = ga.t_days.to_numpy()[r.i_a:] - ga.t_days.to_numpy()[r.i_a]
        tb = gb.t_days.to_numpy()[r.i_b:] - gb.t_days.to_numpy()[r.i_b]
        Ya, Yb = ga[["q", "r", "e"]].to_numpy()[r.i_a:], gb[["q", "r", "e"]].to_numpy()[r.i_b:]
        tg, A, Bm, Hobs = align_pair(ta, Ya, tb, Yb)
        dinc = (A - A[0]) - (Bm - Bm[0])
        for vname, s in variants.items():
            w = 1.0 / np.array(s, float)
            for pnorm, ptag in ((np.inf, "inf"), (2.0, "2")):
                rec = dict(design=r.design, pair=r.pair, variant=vname, norm=ptag)
                for Hf in (50.0, 100.0, 200.0):
                    rec[f"Dinc_H{int(Hf)}"] = max_divergence(tg, dinc, w, pnorm, Hf) if Hobs >= Hf else np.nan
                rows.append(rec)
    D = pd.DataFrame(rows)
    out = []
    for (des, v, nm), g in D.groupby(["design", "variant", "norm"]):
        w = 1.0 / g.groupby("pair").pair.transform("size")
        rec = dict(design=des, variant=v, norm=nm, n_records=len(g), n_pairs=g.pair.nunique())
        for Hf in (50, 100, 200):
            c = f"Dinc_H{Hf}"
            ok = g[c].notna()
            rec[f"frac_gt1_H{Hf}"] = float(np.sum(w[ok] * (g.loc[ok, c] > 1)) / np.sum(w[ok])) if ok.any() else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def counterfactual_variant(label: str, p: dg.Params, rho: np.ndarray, law: str, pairs: list, origins_fn, rates, obs,
                           V_full, refs) -> list:
    """Robust D_inc,max(200 d) over the futures of stage 16 for the given model variant."""
    P = rv.avg_potentials()
    origins = origins_fn(p)
    idx = {o_key(o): k for k, o in enumerate(origins)}
    futures = (1, 2, 3, 4, 6, 7, 8, 9, 10)
    t = np.arange(0.0, H + 1e-9, 10.0)
    cache = {}

    def Y(k_o, fut):
        if (k_o, fut) not in cache:
            cache[(k_o, fut)] = cf.future_performance(origins[k_o], p, cf.common_schedule(fut, rates, H, 10.0), rho, P,
                                                      obs, V_full, refs, law=law)
        return cache[(k_o, fut)]
    rows = []
    for ka, kb in pairs:
        ia, ib = idx.get(ka), idx.get(kb)
        if ia is None or ib is None:
            continue
        rob = 0.0
        for fut in futures:
            m = cf.divergence_metrics(Y(ia, fut), Y(ib, fut), t, W, (H,), ())
            rob = max(rob, m.get(f"Dinc_H{int(H)}", np.nan))
        rows.append(dict(variant=label, a=ka, b=kb, Dinc_rob_H200=rob))
    return rows


def o_key(o) -> tuple:
    return (o.cell_id, o.rpt_index)


def robust_model_summary(RM: pd.DataFrame, gen) -> pd.DataFrame:
    """Worst-case counterfactual D_inc,max(200 d) by model variant: median, 90th percentile and share
    above 1, with equal weight per origin pair and with equal weight per physical cell pair (primary,
    divided equally among its origin pairs); all pairs and without the storage cell (G6). 95 %
    vertex-bootstrap interval of the cell-pair-weighted share."""
    from ast import literal_eval

    from epepd.stats import percentile_ci, vertex_bootstrap_multi, weighted_quantile
    R = RM.copy()
    R["cell_a"] = [literal_eval(x)[0] if isinstance(x, str) else x[0] for x in R.a]
    R["cell_b"] = [literal_eval(x)[0] if isinstance(x, str) else x[0] for x in R.b]
    R["cell_pair"] = [" | ".join(sorted((a, b))) for a, b in zip(R.cell_a, R.cell_b)]
    R["with_g6"] = R.cell_a.str.contains("-G06-") | R.cell_b.str.contains("-G06-")
    rows = []
    for var, g0 in R.groupby("variant", sort=False):
        for subset, g in (("all", g0), ("without G6", g0[~g0.with_g6])):
            g = g.dropna(subset=["Dinc_rob_H200"]).reset_index(drop=True)
            v = g.Dinc_rob_H200.to_numpy(float)
            wc = 1.0 / g.cell_pair.map(g.cell_pair.value_counts()).to_numpy(float)
            B = vertex_bootstrap_multi(g, lambda d, wb: np.array([np.sum(wb * (v > 1)) / np.sum(wb),
                                                                  np.sum(wc * wb * (v > 1)) / np.sum(wc * wb)]),
                                       2000, gen)
            (lo, hi), (clo, chi) = percentile_ci(B[:, 0]), percentile_ci(B[:, 1])
            rows.append(dict(variant=var, subset=subset, n_pairs=len(g), n_cell_pairs=int(g.cell_pair.nunique()),
                             median=float(np.median(v)), q90=float(np.quantile(v, 0.9)), frac_gt1=float(np.mean(v > 1)),
                             frac_gt1_ci_lo=lo, frac_gt1_ci_hi=hi,
                             median_cell_pair=weighted_quantile(v, wc, 0.5), q90_cell_pair=weighted_quantile(v, wc, 0.9),
                             frac_gt1_cell_pair=float(np.sum(wc * (v > 1)) / wc.sum()), frac_gt1_cell_pair_ci_lo=clo,
                             frac_gt1_cell_pair_ci_hi=chi, n_boot=2000))
    return pd.DataFrame(rows)


def summaries_only():
    """Recompute robust_model.csv from the saved robust_model_pairs.csv (no simulation)."""
    RM = pd.read_csv(OUT / "robust_model_pairs.csv")
    summ = robust_model_summary(RM, rng("robust_model_vertex_bootstrap"))
    summ.to_csv(OUT / "robust_model.csv", index=False)
    pd.set_option("display.width", 250)
    log(summ.round(4).to_string())


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    rp = json.loads((RESULTS / "model" / "rom_parameters.json").read_text())
    structure = rp["selection"]["selected"]
    p_all = dg.Params(**rp[structure]["all"])
    obsj = rv.load_obs_params()
    obs, V_full = obsj["params"]["all_groups"], obsj["V_full"]
    het = json.loads((RESULTS / "heterogeneity" / "heterogeneity.json").read_text())
    het_sd = np.array(het["heterogeneity_sd"])
    B = pd.read_csv(RESULTS / "model" / "rom_bootstrap.csv")
    rates = pd.read_csv(RESULTS / "counterfactual" / "protocol_rates.csv")
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    cells = rv.load_cells()
    origins = cf.origins_from_cells(cells, p_all, rpt, dmaf, refs)
    # common initial state: the first analyzed test whose capacity is closest to the median BoL capacity
    first = {}
    for o in origins:
        if o.cell_id not in first or o.t_days < first[o.cell_id].t_days:
            first[o.cell_id] = o
    qs = np.array([o.O.y0[0] for o in first.values()])
    o0 = list(first.values())[int(np.argmin(np.abs(qs - np.median(qs))))]
    log(f"initial state: {o0.cell_id} at {o0.t_days:.1f} d, q = {o0.O.y0[0]:.4f}; heterogeneity SD {np.round(het_sd, 3)}")

    # (A) Sobol
    from SALib.analyze import sobol as sobol_analyze
    from SALib.sample import sobol as sobol_sample
    prob = problem_definition(B, het_sd)
    X = sobol_sample.sample({k: prob[k] for k in ("num_vars", "names", "bounds")}, N_SOBOL, calc_second_order=False,
                            seed=20261205)
    k = max(1, int(np.ceil(len(X) / (8 * N_JOBS))))
    parts = Parallel(n_jobs=N_JOBS)(delayed(sobol_job)(X[i:i + k], prob["names"], o0, p_all, rates, obs, V_full, refs,
                                                       het_sd) for i in range(0, len(X), k))
    Yd = pd.DataFrame([r for part in parts for r in part])
    samples = pd.concat([pd.DataFrame(X, columns=prob["names"]), Yd], axis=1)
    samples.to_parquet(OUT / "sobol_samples.parquet", index=False)
    log(f"Sobol design {X.shape} evaluated in {time.time() - t0:.0f} s; not reached: "
        f"{int((~Yd.reached_a.astype(bool)).sum() + (~Yd.reached_b.astype(bool)).sum())}; NaN outputs {int(Yd.Dinc.isna().sum())}")
    rows, conv = [], []
    D = prob["num_vars"]
    for out_name in ("Dinc", "Dinc_q", "Dinc_r", "Dinc_e"):
        y = Yd[out_name].to_numpy(float)
        y = np.where(np.isfinite(y), y, np.nanmedian(y))       # rare infeasible states: median imputation (counted)
        for n in N_CONV:
            Si = sobol_analyze.analyze({k_: prob[k_] for k_ in ("num_vars", "names", "bounds")}, y[:n * (D + 2)],
                                       calc_second_order=False, num_resamples=500, seed=1)
            for j, name in enumerate(prob["names"]):
                rec = dict(output=out_name, N=n, input=name, S1=Si["S1"][j], S1_conf=Si["S1_conf"][j], ST=Si["ST"][j],
                           ST_conf=Si["ST_conf"][j])
                conv.append(rec)
                if n == N_CONV[-1]:
                    rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT / "sobol_indices.csv", index=False)
    pd.DataFrame(conv).to_csv(OUT / "sobol_convergence.csv", index=False)
    top = pd.DataFrame(rows)
    log(top[top.output == "Dinc"].sort_values("ST", ascending=False).head(12).round(3).to_string())

    # (B1) experimental robustness to weights, norm and horizon
    traj = pd.read_parquet(RESULTS / "oxford" / "trajectories.parquet")
    RW = experimental_weights(traj)
    RW.to_csv(OUT / "robust_weights.csv", index=False)
    log(RW[RW.norm == "inf"].round(3).to_string())

    # (B2) counterfactual robustness to model structure, resistance law and theta_n
    cfp = pd.read_parquet(RESULTS / "counterfactual" / "cf_pairs.parquet")
    org = pd.read_csv(RESULTS / "counterfactual" / "origins.csv")
    base = cfp[(cfp.future == 0) & (cfp.dq0.abs() <= 0.0025)]
    keys = [((org.cell_id[i], int(org.rpt_index[i])), (org.cell_id[j], int(org.rpt_index[j]))) for i, j in zip(base.i, base.j)]
    if SMOKE:
        keys = keys[:6]
    sigma = rv.mode_sigma()
    variants = []
    for label, struct in (("SEI+renewal (selected)", "SEI+renewal"), ("SEI (no renewal)", "SEI")):
        pv = dg.Params(**rp[struct]["all"])
        variants.append((label, pv, np.array(rp[struct]["resistance"]["state"]), "state"))
    variants.append(("exposure resistance law", p_all, np.array(rp[structure]["resistance"]["exposure"]), "exposure"))
    names = rom.FIT_SEI_RENEWAL if structure == "SEI+renewal" else rom.FIT_SEI
    for th in (0.2, 0.8):
        start = dg.Params(**{**p_all.to_dict(), "theta_n": th})
        pt, res, _ = rom.calibrate(cells, sigma, names, [start], base=start)
        variants.append((f"theta_n = {th}", pt, rom.fit_resistance(cells, pt, "state"), "state"))
        log(f"theta_n = {th}: cost {res.cost:.1f} (selected structure: {rp[structure]['cost']:.1f})")

    def origins_fn_factory():
        def fn(p):
            return cf.origins_from_cells(rv.load_cells(), p, rpt, dmaf, refs)
        return fn
    jobs = []
    chunk = max(1, int(np.ceil(len(keys) / 3)))
    for label, pv, rho_v, law in variants:
        for i in range(0, len(keys), chunk):
            jobs.append((label, pv, rho_v, law, keys[i:i + chunk]))
    res = Parallel(n_jobs=N_JOBS)(delayed(counterfactual_variant)(label, pv, rho_v, law, ks, origins_fn_factory(), rates,
                                                                  obs, V_full, refs) for label, pv, rho_v, law, ks in jobs)
    RM = pd.DataFrame([r for part in res for r in part])
    RM.to_csv(OUT / "robust_model_pairs.csv", index=False)
    summ = robust_model_summary(RM, rng("robust_model_vertex_bootstrap"))
    summ.to_csv(OUT / "robust_model.csv", index=False)
    log(summ.round(3).to_string())
    # validated age range: the longest pre-knee age of any group (histories beyond it are extrapolated)
    mpa_info = RESULTS / "mpa" / "mpa.json"
    age_valid = max(json.loads(mpa_info.read_text())["pre_knee_age_limits"].values()) if mpa_info.exists() else np.nan
    t_hist = np.maximum(Yd.T_a.to_numpy(float), Yd.T_b.to_numpy(float)) + o0.t_days
    info = dict(problem=prob, N_SOBOL=N_SOBOL, N_CONV=N_CONV, initial_state=o0.cell_id, horizon=H, T_MAX=T_MAX,
                duty_max=DUTY_MAX, dq_star=DQ_STAR, z_range=Z_RANGE,
                n_not_reached=int((~Yd.reached_a.astype(bool)).sum() + (~Yd.reached_b.astype(bool)).sum()),
                n_nan=int(Yd.Dinc.isna().sum()), age_valid_days=float(age_valid),
                frac_history_beyond_validated_age=float(np.mean(t_hist > age_valid)),
                history_days_quantiles={str(q): float(np.quantile(t_hist - o0.t_days, q)) for q in (0.5, 0.9, 0.99, 1.0)},
                frac_Dinc_gt1=float(np.mean(Yd.Dinc.to_numpy(float) > 1.0)), seconds=time.time() - t0)
    log(f"history length (d): {info['history_days_quantiles']}; beyond validated age "
        f"{info['frac_history_beyond_validated_age']:.3f}; frac D_inc,max > 1 {info['frac_Dinc_gt1']:.3f}")
    (OUT / "sensitivity.json").write_text(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    summaries_only() if "--summaries-only" in sys.argv else main()
