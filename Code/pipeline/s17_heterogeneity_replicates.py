"""Stage 17 - Oxford: cell-to-cell kinetic heterogeneity and the sources of replicate divergence.

Question: identical protocols, identical histories and (nearly) identical initial states still
produce diverging replicate cells (stage 12). Which part of the measured divergence is explained by
(i) measurement noise, (ii) the measured differences of the initial electrochemical state and
(iii) cell-to-cell variability of the degradation kinetics?

(a) Kinetic heterogeneity. With the population parameters of the selected degradation model fixed,
    every cell receives three multipliers: u_s on the SEI growth constants (k_rest, k_float, k_cyc),
    u_l on the throughput-driven loss of active material (a_p, a_n) and u_r on the predicted
    resistance increase. log u_s and log u_l are fitted to the cell's degradation modes (weighted
    least squares, Gauss-Newton standard errors); log u_r as the mean log ratio of the measured to
    the predicted R50 increments, both taken since the reference pulse test (rom_validation.
    reference_rpt: the first pulse test follows the first analyzed test by 5-96 days in most
    cells). Heterogeneity covariance (method of moments): pooled within-group covariance of the
    log multipliers minus the mean estimation covariance (eigenvalues clipped at zero). Group means
    are not part of the heterogeneity (they are protocol-specific model error).
(b) Replicate divergence. For every measured replicate pair (same group; group 5 excluded because
    its knee occurs within the window, group 6 has one cell) the prediction origin is the first pair
    of co-timed tests (within CO_TEST_DAYS) with a complete measured performance vector, i.e. a
    common age; pairs never tested together are excluded. Each cell's measured history is simulated
    M times from its first analyzed test with random multipliers drawn from the heterogeneity
    distribution, mapped to performance at the measured test times (anchored at the measured initial
    state), perturbed by measurement noise resampled from the empirical interpolation residuals, and
    compared exactly like the measurements from the common origin (union grid, inf-norm,
    D_inc,max(H)). Variants: noise only (identical cells; independent and co-test-correlated
    noise), initial-state differences (+ noise), heterogeneity (+ initial state + noise), and
    heterogeneity without noise. Calibration of the stochastic description: probability integral
    transform (PIT) of every measured pair within its simulated distribution (total divergence and
    each output component, Kolmogorov-Smirnov test of uniformity), and the pooled
    fraction D_inc,max(H) > 1 (measured vs. simulated). A measured pair diverges *beyond
    measurement noise* when its D_inc,max(H) exceeds the 95 % quantile of its noise-only null.
(c) Measurement noise. Interpolation residuals of q, r, e (second differences scaled to one test).
    Cells of one group are tested together; their residuals at co-timed tests (within
    CO_TEST_DAYS) are strongly correlated (common test conditions). The correlation rho is
    estimated robustly, rho = 1 - s_diff^2 / (2 s^2) with median-absolute-deviation scales of the
    residual differences and of the residuals, and co-tested nodes of a simulated pair receive
    noise sqrt(rho) c + sqrt(1 - rho) u (c common, u individual, both resampled residuals); the
    noise of nodes that are not co-tested is independent.

Outputs (Results/heterogeneity): cell_multipliers.csv, heterogeneity.json, replicate_sim.parquet,
         replicate_validation.csv, replicate_pit.csv, replicate_measured.csv, noise_residuals.csv,
         noise_correlation.csv
"""
from __future__ import annotations

import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from epepd.analysis import common_origin  # noqa: E402
from epepd.config import DATA_METADATA, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.electrochem import degradation as dg  # noqa: E402
from epepd.electrochem import rom  # noqa: E402
from epepd.electrochem import rom_validation as rv  # noqa: E402
from epepd.framework import align_pair, max_divergence  # noqa: E402

OUT = RESULTS / "heterogeneity"
SCALES = np.array([0.01, 0.05, 0.01])
W = 1.0 / SCALES
HORIZONS = (50.0, 100.0, 200.0)
M_SIM = 400
N_JOBS = max(1, min(14, (os.cpu_count() or 2) - 2))
EXCLUDE_GROUPS = (5, 6)
CO_TEST_DAYS = 3.0
OUTPUTS = ("q", "r", "e")
VARIANTS = ("noise only (independent)", "noise only", "initial state + noise",
            "heterogeneity + initial state + noise", "heterogeneity + initial state (no noise)")


def log(msg: str) -> None:
    print(msg, flush=True)


def with_multipliers(p: dg.Params, ls: float, ll: float) -> dg.Params:
    us, ul = float(np.exp(ls)), float(np.exp(ll))
    return dg.Params(**{**p.to_dict(), "k_rest": p.k_rest * us, "k_float": p.k_float * us, "k_cyc": p.k_cyc * us,
                        "a_p": p.a_p * ul, "a_n": p.a_n * ul})


def fit_cell(c, p: dg.Params, sigma: np.ndarray, rho: np.ndarray) -> dict:
    def res(x):
        S = rom.predict_modes(c, with_multipliers(p, x[0], x[1]))
        return ((S[1:] - c.modes[1:]) / sigma).ravel()
    r = least_squares(res, np.zeros(2), bounds=([np.log(0.1)] * 2, [np.log(10.0)] * 2), xtol=1e-10, ftol=1e-10)
    J = r.jac
    dof = max(len(r.fun) - 2, 1)
    s2 = max(1.0, float(r.fun @ r.fun) / dof)
    try:
        cov = s2 * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    pc = with_multipliers(p, r.x[0], r.x[1])
    marks = rom.run(c, pc)
    i1 = int(c.i_dma[0])
    out = dict(cell_id=c.cell_id, group=c.group, n_modes=int(c.modes[1:].size), log_us=float(r.x[0]),
               log_ul=float(r.x[1]), se_log_us=float(np.sqrt(cov[0, 0])), se_log_ul=float(np.sqrt(cov[1, 1])),
               cov_sl=float(cov[0, 1]), chi2_dof=float(r.fun @ r.fun) / dof)
    # resistance multiplier: measured R50 increments vs predicted ones, both since the reference
    # pulse test (the first pulse test follows the anchor by 5-96 days in most cells)
    R_at = dict(zip(c.i_R.tolist(), c.R50.tolist()))
    Rref = rv.reference_resistance(c, i1)
    i_ref = rv.reference_rpt(c, i1)
    idx = [i for i in c.i_R if i > i_ref]
    if len(idx) >= 2 and np.isfinite(Rref):
        x = rv.referenced_dR(c, marks, rho, "state", idx, i1)
        y = np.array([R_at[i] - Rref for i in idx])
        ok = x > 0
        if ok.sum() >= 2:
            # multiplicative error model on the increments: log(y/x) ~ log u_r (robust to scale)
            pos = ok & (y > 0)
            if pos.sum() >= 2:
                z = np.log(y[pos] / x[pos])
                out.update(log_ur=float(np.mean(z)), se_log_ur=float(np.std(z, ddof=1) / np.sqrt(pos.sum())),
                           n_R=int(pos.sum()))
    return out


def heterogeneity_cov(M: pd.DataFrame) -> tuple[np.ndarray, dict]:
    cols = ["log_us", "log_ul", "log_ur"]
    d = M[~M.group.isin(EXCLUDE_GROUPS)].dropna(subset=cols)
    d = d[d.groupby("group").cell_id.transform("size") >= 2]
    resid = d[cols] - d.groupby("group")[cols].transform("mean")
    n, k = len(d), d.group.nunique()
    S_within = resid.T.to_numpy() @ resid.to_numpy() / max(n - k, 1)
    # mean estimation covariance (cross-covariances: s-l from the fit; r independent)
    E = np.diag([np.mean(d.se_log_us ** 2), np.mean(d.se_log_ul ** 2), np.mean(d.se_log_ur ** 2)])
    E[0, 1] = E[1, 0] = float(np.mean(d.cov_sl))
    C = S_within - E
    w, V = np.linalg.eigh(0.5 * (C + C.T))
    C_psd = (V * np.clip(w, 0, None)) @ V.T
    info = dict(n_cells=int(n), n_groups=int(k), within_cov=S_within.tolist(), estimation_cov=E.tolist(),
                heterogeneity_cov=C_psd.tolist(), heterogeneity_sd=np.sqrt(np.diag(C_psd)).tolist(),
                eigenvalues_raw=w.tolist(), columns=cols,
                group_means=d.groupby("group")[cols].mean().to_dict(orient="index"))
    return C_psd, info


def residual_series(traj: pd.DataFrame, col: str) -> dict:
    """Interpolation residual of every interior test of every cell: cell -> (t_days, residual, group)
    (second difference of the time-interpolated neighbors, scaled to a single measurement)."""
    out = {}
    for cid, g in traj.groupby("cell_id"):
        g = g.dropna(subset=[col]).sort_values("t_days")
        if len(g) < 3:
            continue
        x, y = g.t_days.to_numpy(float), g[col].to_numpy(float)
        dx = x[2:] - x[:-2]
        ok = dx > 0
        w = np.where(ok, (x[1:-1] - x[:-2]) / np.where(ok, dx, 1.0), 0.5)
        d = (y[1:-1] - ((1 - w) * y[:-2] + w * y[2:])) / np.sqrt(1 + w ** 2 + (1 - w) ** 2)
        out[cid] = (x[1:-1][ok], d[ok], int(g.group.iloc[0]))
    return out


def noise_residuals(traj: pd.DataFrame) -> dict:
    """Empirical noise of q, r, e: interpolation residuals pooled over cells (median-centered)."""
    out = {}
    for col in OUTPUTS:
        z = np.concatenate([v[1] for v in residual_series(traj, col).values()])
        out[col] = z - np.median(z)
    return out


def _mad(z: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(z - np.median(z))))


def noise_correlation(traj: pd.DataFrame) -> pd.DataFrame:
    """Correlation of the residuals of cells tested together (same group, tests within CO_TEST_DAYS),
    and for contrast of co-timed cells of different groups. rho_robust = 1 - s_diff^2 / (2 s^2)."""
    period = {frozenset((1, 3)), frozenset((2, 4)), frozenset((7, 8)), frozenset((9, 10))}
    rows = []
    for col in OUTPUTS:
        S = {c: v for c, v in residual_series(traj, col).items() if v[2] != 5}
        pairs = {"same group": [], "period": [], "cross": []}
        cells = sorted(S)
        for i, a in enumerate(cells):
            for b in cells[i + 1:]:
                ta, da, ga = S[a]
                tb, db, gb = S[b]
                kind = "same group" if ga == gb else ("period" if frozenset((ga, gb)) in period else "cross")
                for k, t in enumerate(ta):
                    m = int(np.argmin(np.abs(tb - t)))
                    if abs(tb[m] - t) < CO_TEST_DAYS:
                        pairs[kind].append((da[k], db[m]))
        for kind, v in pairs.items():
            P = np.asarray(v, float)
            if len(P) < 10:
                continue
            s1, sd = _mad(P.ravel()), _mad(P[:, 0] - P[:, 1])
            rows.append(dict(output=col, kind=kind, n=len(P), pearson=float(np.corrcoef(P[:, 0], P[:, 1])[0, 1]),
                             sd_single=s1, sd_diff=sd, rho_robust=float(1 - sd ** 2 / (2 * s1 ** 2))))
    return pd.DataFrame(rows)


def co_tested(t_abs_a: np.ndarray, t_abs_b: np.ndarray) -> np.ndarray:
    """For every node of leg a, the index of the co-tested node of leg b (-1 if none)."""
    idx = np.full(len(t_abs_a), -1)
    used = set()
    for k, t in enumerate(t_abs_a):
        m = int(np.argmin(np.abs(t_abs_b - t)))
        if abs(t_abs_b[m] - t) < CO_TEST_DAYS and m not in used:
            idx[k] = m
            used.add(m)
    return idx


def pair_noise(gen, nz: dict, rho: dict, n_a: int, n_b: int, match: np.ndarray | None):
    """Noise of the two legs of a pair: resampled residuals; co-tested nodes (``match``) share a
    common component so that the correlation of their noise is rho (per output)."""
    ea, eb = np.empty((n_a, 3)), np.empty((n_b, 3))
    for c, k in enumerate(OUTPUTS):
        ua, ub = gen.choice(nz[k], n_a), gen.choice(nz[k], n_b)
        if match is not None and rho.get(k, 0.0) > 0:
            m = match >= 0
            common = gen.choice(nz[k], int(m.sum()))
            r = float(rho[k])
            ua[m] = np.sqrt(r) * common + np.sqrt(1 - r) * ua[m]
            ub[match[m]] = np.sqrt(r) * common + np.sqrt(1 - r) * ub[match[m]]
        ea[:, c], eb[:, c] = ua, ub
    return ea, eb


def simulate_cell(c, p: dg.Params, rho: np.ndarray, draws: np.ndarray, P, obs: dict, V_full: float, refs: dict) -> np.ndarray:
    """Performance [q, r, e] at every RPT from the anchor for each multiplier draw: (M, n, 3)."""
    i1 = int(c.i_dma[0])
    idx = np.arange(i1, len(c.t))
    Rref = rv.reference_resistance(c, i1)
    out = np.full((len(draws), len(idx), 3), np.nan)
    for m, (ls, ll, lr) in enumerate(draws):
        pc = with_multipliers(p, ls, ll)
        marks = rom.run(c, pc)
        dR = np.exp(lr) * rom.predict_dR(c, marks, rho, "state", idx)                  # since the anchor
        dR_ref = np.exp(lr) * rv.referenced_dR(c, marks, rho, "state", idx, i1)        # since the reference test
        Q, E = rom.predict_performance(c, marks, dR, P, obs, V_full, idx)
        out[m, :, 0] = Q / refs["Q_ref_Ah"]
        out[m, :, 1] = (Rref + dR_ref) / refs["R_ref_Ohm"]
        out[m, :, 2] = E / refs["E_ref_Wh"]
    return out


def measured_performance(c, refs: dict) -> np.ndarray:
    """Measured [q, r, e] at every RPT from the cell's first analyzed test (r is NaN without a pulse)."""
    i1 = int(c.i_dma[0])
    R_at = dict(zip(c.i_R.tolist(), c.R50.tolist()))
    r = [R_at.get(int(i), np.nan) / refs["R_ref_Ohm"] for i in range(i1, len(c.t))]
    return np.column_stack([c.Q[i1:] / refs["Q_ref_Ah"], r, c.E[i1:] / refs["E_ref_Wh"]])


def cell_job(c, p, rho, draws_by_variant: dict, obs, V_full, refs) -> tuple[str, dict]:
    P = rv.avg_potentials()
    return c.cell_id, {v: simulate_cell(c, p, rho, d, P, obs, V_full, refs) for v, d in draws_by_variant.items()}


def pair_divergence(t_a, Ya, t_b, Yb) -> dict:
    """D_inc,max(H) and its component maxima (weighted) for every horizon; like the total, the
    component maxima include the linearly interpolated value at H (exact supremum over [0, H])."""
    tg, A, B, H = align_pair(t_a, Ya, t_b, Yb)
    dinc = (A - A[0]) - (B - B[0])
    out = {}
    for h in HORIZONS:
        ok = H >= h
        out[f"Dinc_H{int(h)}"] = max_divergence(tg, dinc, W, np.inf, h) if ok else np.nan
        sel = tg <= h + 1e-9
        for k, name in enumerate(OUTPUTS):
            if ok:
                end = abs(float(np.interp(h, tg, dinc[:, k])))
                out[f"Dinc_{name}_H{int(h)}"] = float(max(np.max(np.abs(dinc[sel, k])), end) * W[k])
            else:
                out[f"Dinc_{name}_H{int(h)}"] = np.nan
    return out


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    rp = json.loads((RESULTS / "model" / "rom_parameters.json").read_text())
    structure = rp["selection"]["selected"]
    p = dg.Params(**rp[structure]["all"])
    rho = np.array(rp[structure]["resistance"]["state"])
    obsj = rv.load_obs_params()
    obs, V_full = obsj["params"]["all_groups"], obsj["V_full"]
    cells = rv.load_cells()
    sigma = rv.mode_sigma()
    t0 = time.time()

    # (a) cell multipliers and heterogeneity covariance
    fits = Parallel(n_jobs=N_JOBS)(delayed(fit_cell)(c, p, sigma, rho) for c in cells)
    M = pd.DataFrame(fits)
    M.to_csv(OUT / "cell_multipliers.csv", index=False)
    C_u, info = heterogeneity_cov(M)
    log(M.round(3).to_string())
    log(f"heterogeneity SD (log u_s, log u_l, log u_r): {np.round(info['heterogeneity_sd'], 3)} ({time.time() - t0:.0f} s)")

    # (c) measurement noise and its correlation between co-tested cells
    traj = pd.read_parquet(RESULTS / "oxford" / "trajectories.parquet")
    noise = noise_residuals(traj)
    pd.DataFrame({k: pd.Series(v) for k, v in noise.items()}).to_csv(OUT / "noise_residuals.csv", index=False)
    NC = noise_correlation(traj)
    NC.to_csv(OUT / "noise_correlation.csv", index=False)
    rho_co = {r.output: float(np.clip(r.rho_robust, 0.0, 0.95)) for r in NC[NC.kind == "same group"].itertuples()}
    log(NC.round(3).to_string())
    log(f"co-test noise correlation used: {rho_co}")

    # (b) replicate pairs: measured divergence
    by_id = {c.cell_id: c for c in cells}
    rep_cells = [c for c in cells if c.group not in EXCLUDE_GROUPS]
    pairs = [(a.cell_id, b.cell_id) for a, b in combinations(rep_cells, 2) if a.group == b.group]
    meas = []
    for a, b in pairs:
        ca, cb = by_id[a], by_id[b]
        Ya, Yb = measured_performance(ca, refs), measured_performance(cb, refs)
        ta_abs, tb_abs = ca.t[ca.i_dma[0]:], cb.t[cb.i_dma[0]:]
        fa, fb = np.all(np.isfinite(Ya), axis=1), np.all(np.isfinite(Yb), axis=1)
        # common origin: the first co-timed tests with a complete measured performance vector (common age)
        o = common_origin(ta_abs[fa], tb_abs[fb], CO_TEST_DAYS)
        if o is None:
            log(f"replicate pair {a} / {b}: never tested together (no co-timed complete test); excluded")
            continue
        ja, jb = int(np.flatnonzero(fa)[o[0]]), int(np.flatnonzero(fb)[o[1]])
        ka, kb = fa.copy(), fb.copy()
        ka[:ja], kb[:jb] = False, False
        d = pair_divergence(ta_abs[ka] - ta_abs[ja], Ya[ka], tb_abs[kb] - tb_abs[jb], Yb[kb])
        meas.append(dict(cell_a=a, cell_b=b, group=ca.group, t_origin_a=float(ta_abs[ja]),
                         t_origin_b=float(tb_abs[jb]), mask_a=ka, mask_b=kb, **d))
    log(f"{len(meas)} measured replicate pairs")

    # (b) simulations: multiplier draws per cell and variant
    gen = rng("replicate_heterogeneity_sim")
    zero = np.zeros((M_SIM, 3))
    draws = {}
    for c in rep_cells:
        het = gen.multivariate_normal(np.zeros(3), C_u, size=M_SIM)
        draws[c.cell_id] = {"det": zero[:1], "het": het}
    jobs = Parallel(n_jobs=N_JOBS)(delayed(cell_job)(c, p, rho, draws[c.cell_id], obs, V_full, refs) for c in rep_cells)
    sims = dict(jobs)
    log(f"simulations done ({time.time() - t0:.0f} s)")
    rows = []
    noise_gen = rng("replicate_noise")
    nz = {k: np.asarray(v) for k, v in noise.items()}
    for mrec in meas:
        a, b = mrec["cell_a"], mrec["cell_b"]
        ca, cb = by_id[a], by_id[b]
        ia, ib = int(ca.i_dma[0]), int(cb.i_dma[0])
        ta_abs, tb_abs = ca.t[ia:][mrec["mask_a"]], cb.t[ib:][mrec["mask_b"]]
        ta, tb = ta_abs - ta_abs[0], tb_abs - tb_abs[0]     # elapsed time since the common origin
        match = co_tested(ta_abs, tb_abs)                 # replicate cells are tested together
        self_match = np.arange(len(ta))                   # identical cells, identical tests
        det_a, det_b = sims[a]["det"][0][mrec["mask_a"]], sims[b]["det"][0][mrec["mask_b"]]
        for m in range(M_SIM):
            ha, hb = sims[a]["het"][m][mrec["mask_a"]], sims[b]["het"][m][mrec["mask_b"]]
            ea_i, eb_i = pair_noise(noise_gen, nz, rho_co, len(ta), len(ta), None)
            ea_s, eb_s = pair_noise(noise_gen, nz, rho_co, len(ta), len(ta), self_match)
            ea, eb = pair_noise(noise_gen, nz, rho_co, len(ta), len(tb), match)
            ea2, eb2 = pair_noise(noise_gen, nz, rho_co, len(ta), len(tb), match)
            for variant, (A, B, tA, tB) in {
                "noise only (independent)": (det_a + ea_i, det_a + eb_i, ta, ta),
                "noise only": (det_a + ea_s, det_a + eb_s, ta, ta),
                "initial state + noise": (det_a + ea, det_b + eb, ta, tb),
                "heterogeneity + initial state + noise": (ha + ea2, hb + eb2, ta, tb),
                "heterogeneity + initial state (no noise)": (ha, hb, ta, tb),
            }.items():
                if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
                    continue
                rows.append(dict(cell_a=a, cell_b=b, group=mrec["group"], m=m, variant=variant,
                                 **pair_divergence(tA, A, tB, B)))
    S = pd.DataFrame(rows)
    S.to_parquet(OUT / "replicate_sim.parquet", index=False)
    Mm = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("mask")} for r in meas])
    # validation summaries
    val, pit = [], []
    for h in HORIZONS:
        col = f"Dinc_H{int(h)}"
        mv = Mm[col].dropna()
        comp = {f"median_{k}": float(Mm[f"Dinc_{k}_H{int(h)}"].median()) for k in OUTPUTS}
        val.append(dict(source="measured", horizon=h, n_pairs=int(len(mv)), median=float(mv.median()),
                        q90=float(mv.quantile(0.9)), frac_gt1=float((mv > 1).mean()), **comp))
        mcols = {col: "meas", **{f"Dinc_{k}_H{int(h)}": f"meas_{k}" for k in OUTPUTS}}
        for variant in VARIANTS:
            sv = S[S.variant == variant].merge(Mm[["cell_a", "cell_b", *mcols]].rename(columns=mcols),
                                               on=["cell_a", "cell_b"])
            sv = sv[np.isfinite(sv[col]) & np.isfinite(sv.meas)]
            comp = {f"median_{k}": float(sv[f"Dinc_{k}_H{int(h)}"].median()) for k in OUTPUTS}
            val.append(dict(source=variant, horizon=h, n_pairs=int(sv[["cell_a", "cell_b"]].drop_duplicates().shape[0]),
                            median=float(sv[col].median()), q90=float(sv[col].quantile(0.9)),
                            frac_gt1=float((sv[col] > 1).mean()), **comp))
            for (a, b), g in sv.groupby(["cell_a", "cell_b"]):
                rec = dict(variant=variant, horizon=h, cell_a=a, cell_b=b, meas=float(g.meas.iloc[0]),
                           pit=float((g[col] < g.meas.iloc[0]).mean() + 0.5 * (g[col] == g.meas.iloc[0]).mean()),
                           sim_median=float(g[col].median()), sim_q95=float(g[col].quantile(0.95)))
                for k in OUTPUTS:                     # calibration of each output component
                    ck, mk = f"Dinc_{k}_H{int(h)}", float(g[f"meas_{k}"].iloc[0])
                    rec[f"pit_{k}"] = float((g[ck] < mk).mean() + 0.5 * (g[ck] == mk).mean())
                pit.append(rec)
    V = pd.DataFrame(val)
    PIT = pd.DataFrame(pit)
    # divergence beyond measurement noise: measured value above the 95 % quantile of its noise-only null
    beyond = {}
    for h in HORIZONS:
        g = PIT[(PIT.variant == "noise only") & (PIT.horizon == h)]
        beyond[f"H{int(h)}"] = dict(n_pairs=int(len(g)), frac_beyond_noise_95=float((g.meas > g.sim_q95).mean()))
    V.to_csv(OUT / "replicate_validation.csv", index=False)
    PIT.to_csv(OUT / "replicate_pit.csv", index=False)
    Mm.to_csv(OUT / "replicate_measured.csv", index=False)
    from scipy.stats import kstest
    ks = {f"{v}|H{int(h)}": float(kstest(g.pit, "uniform").pvalue) for (v, h), g in PIT.groupby(["variant", "horizon"])}
    ks_comp = {f"{v}|H{int(h)}|{k}": float(kstest(g[f"pit_{k}"].dropna(), "uniform").pvalue)
               for (v, h), g in PIT.groupby(["variant", "horizon"]) for k in OUTPUTS}
    info.update(structure=structure, M_SIM=M_SIM, ks_pit_uniform_pvalues=ks, ks_pit_uniform_pvalues_components=ks_comp,
                excluded_groups=list(EXCLUDE_GROUPS),
                noise_sd_robust={k: float(1.4826 * np.median(np.abs(v))) for k, v in nz.items()},
                noise_correlation_cotested=rho_co, co_test_days=CO_TEST_DAYS, beyond_noise=beyond,
                seconds=time.time() - t0)
    (OUT / "heterogeneity.json").write_text(json.dumps(info, indent=1, default=float))
    pd.set_option("display.width", 250)
    log(V.round(3).to_string())
    log(json.dumps(ks, indent=1))
    log(json.dumps(ks_comp, indent=1))
    log(json.dumps(beyond, indent=1))


if __name__ == "__main__":
    main()
