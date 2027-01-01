"""Stage 18 - measurement-dependent predictive ambiguity (MPA) with a virtual population.

Evidence type: model-based (virtual population generated with the validated degradation model,
its parameter uncertainty and the cell-to-cell heterogeneity of stage 17); the independent check
against measured futures (part C) is experimental.

(A) Virtual population (VP). Each member: the measured initial state of a real cell (observable
    and latent state at its first analyzed test), a bootstrap parameter vector of the selected model
    (parameter uncertainty), random kinetic multipliers (heterogeneity), a history under one Oxford
    protocol of random length within the validated (pre-knee) age range of that protocol, and the
    resulting state. Stored: true diagnostics at the origin, history descriptors and the model
    futures under the common protocols FUTURES (horizon 300 d, step 20 d).
    Diagnostics (information levels, cumulative):
      L1  q                      C/2 capacity
      L2  + dR                   50 % SoC resistance increase since BoL
      L3  + v, k24               mean C/2 voltage, rate capability Q_C2 / Q_C24
      L4  + nLi, Cp, Cn          degradation-mode analysis
      Hst q + protocol and age   usage history instead of electrochemical diagnostics
      L4+Hst                     both
    Diagnostics are anchored on the measurements of the base state, exactly as the performance
    predictions: the capacity, mean voltage and rate capability of a member are the measured
    values of its base cell plus the model-predicted changes since the base state (the
    observation model has systematic offsets of a few per cent in absolute capacity); resistance
    increase and degradation modes are anchored by construction.
    (Multi-SoC resistance cannot add information in the model, whose resistance growth is uniform
    over SoC; its experimental value is assessed on the measured states in stage 21.)
(B) Feasible sets and ambiguity. Measurement noise (Gaussian, SD of stage 11) is added to the
    diagnostics of every member. For a target member x*, the feasible set of level k is
      F_k(x*) = {x : |d_j(x) - d_j(x*)| <= 3 sqrt(2) sigma_j for every diagnostic j of level k}
    (history: same protocol and |age - age*| <= 25 d); the sets are nested by construction.
    Per target and level: |F_k|; the predictive-equivalence probability
    P_k = P(D_inc,max(H) <= 1 | x in F_k) (worst case over the futures, target excluded); the
    worst-case and 95 % quantile divergence from the target R_k, Q95_k; the error of the
    feasible-set median prediction; and two estimates of the prognostic diameter Gamma_k: the sample
    range (largest divergence between two members, a lower bound of the diameter that grows with the
    number of members) and Gamma95_k, the 95 % quantile of the divergence between two members, which
    converges as the population grows and is comparable between levels with different set sizes.
    Summaries are taken over a fixed common support: the targets with at least MIN_N members at every
    level (the smallest set is L4 + history). Target-bootstrap intervals of the medians and paired
    level differences. Monte Carlo convergence: nested subsamples of the VP (N = 5000 ... N_VP) with
    replicate orderings, summarized over the same fixed support; sensitivity to the noise level and
    the tolerance multiplier (each variant summarized over its own support).
(C) Independent check with real cells (training folds): for every pre-knee origin of group g with at
    least H_CHECK days of measured future, the feasible sets are taken from a VP built only from the
    cells outside group g: ROM, observation model, heterogeneity and between-group covariances,
    measurement-noise model and diagnostic noise SD all re-estimated without g (stage 17 fold
    estimates), and base states of the training cells only; history and future under protocol g.
    The feasible-set median and a distribution-free 90 % band of the future increments are compared
    with the measured increments (error, coverage with measurement noise, band width) for every
    information level. The band is formed by order statistics of the noisy member futures (k-th
    smallest and k-th largest, k = floor(0.05 (n + 1))), so that a measured future exchangeable with
    the members falls inside it with probability (n + 1 - 2k) / (n + 1) >= 0.90 (the nominal level,
    stored per record) for any n >= N_MIN_BAND; sets with fewer members are reported as unsupported.
    Levels are compared over the common set of origins supported at L4 (and hence at L1-L3, by
    nesting). Two VP variants: kinetic heterogeneity only, and heterogeneity plus protocol-level model
    error (the between-group covariance of the group-mean kinetic multipliers, corrected for the
    within-group contribution), which a prediction for an unseen protocol incurs.
    Group-wise conformal calibration (heterogeneity variant): for outer group g and every other group
    h, an inner VP without the cells of g and h (N_VP_CAL members) gives the nonconformity scores
    |measured - band center| / band half-width of the origins of h; the band-scale factor of fold g
    (per level and output) is their group-balanced 90 % quantile (at least MIN_CAL_GROUPS groups), so
    that neither the outcomes nor the cells of group g enter its own calibration. The calibrated band
    is the band center +/- lambda x half-width. Effect of the population size: the outer bands are
    also evaluated on the first N_VP_CAL members. `python s18_mpa_virtual_population.py
    --realcell-only` recomputes part (C) alone.

Virtual populations are generated in chunks of CHUNK members with checkpoints in Results/mpa/cache
(removed after a complete run); every member is generated from its own seed, so the result does not
depend on the chunking and the first members of a larger population equal those of a smaller one.

Outputs (Results/mpa): vp_members.parquet, vp_futures.npy (single precision), mpa_targets.parquet,
         mpa_summary.csv, mpa_paired.csv, mpa_convergence.csv, mpa_sensitivity.csv,
         mpa_realcell.parquet, mpa_realcell_inner.parquet, mpa_realcell_summary.csv,
         mpa_realcell_calibration.csv, mpa.json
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

from epepd.config import DATA_METADATA, DATA_PROCESSED, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.electrochem import counterfactual as cf  # noqa: E402
from epepd.electrochem import degradation as dg  # noqa: E402
from epepd.electrochem import performance as pf  # noqa: E402
from epepd.electrochem import rom  # noqa: E402
from epepd.electrochem import rom_validation as rv  # noqa: E402
from epepd.framework.ambiguity import pairwise_divergence_quantile  # noqa: E402
from epepd.stats import order_statistic_band  # noqa: E402

OUT = RESULTS / "mpa"
CACHE = OUT / "cache"
N_VP = 200_000
CHUNK = 20_000
N_TARGETS = 400
TARGET_POOL = 500                                     # targets: among the first members (in every subsample)
MIN_N = 10                                            # members at every level (common support of the ladder)
N_PAIRS = 2000                                        # member pairs for the pairwise diameter quantile
N_BOOT = 2000
FUTURES = (1, 6, 9)
HORIZON, STEP = 300.0, 20.0
H_EVAL = 200.0
SCALES = np.array([0.01, 0.05, 0.01])
W = 1.0 / SCALES
DIAG = ["q", "dR", "v", "k24", "nLi", "Cp", "Cn"]
LEVELS = {"L1": ["q"], "L2": ["q", "dR"], "L3": ["q", "dR", "v", "k24"], "L4": DIAG,
          "Hst": ["q"], "L4+Hst": DIAG}
HISTORY_LEVELS = ("Hst", "L4+Hst")
AGE_TOL = 25.0
TOL_MULT = 3.0 * np.sqrt(2.0)
N_SUB = (5000, 10000, 20000, 50000, 100000, 200000)
N_REP = 5
N_VP_FOLD = 40_000
BAND_LEVEL = 0.90
N_MIN_BAND = 19                                       # smallest set with a distribution-free 90 % band
H_CHECK = 100.0
N_JOBS = max(1, min(14, (os.cpu_count() or 2) - 2))


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------------------------ VP

def with_multipliers(p: dg.Params, ls: float, ll: float) -> dg.Params:
    us, ul = float(np.exp(ls)), float(np.exp(ll))
    return dg.Params(**{**p.to_dict(), "k_rest": p.k_rest * us, "k_float": p.k_float * us, "k_cyc": p.k_cyc * us,
                        "a_p": p.a_p * ul, "a_n": p.a_n * ul})


def evolve(o: cf.Origin, p: dg.Params, rho: np.ndarray, schedule: list) -> cf.Origin:
    """Origin after running ``schedule`` from ``o`` (observable state anchored on ``o``)."""
    marks, _ = dg.simulate(schedule, p, s0=o.K.state, C_n0=o.K.C_n0)
    K0, s = o.K.state, marks[-1]
    n_Li = o.O.n_Li - ((s.L + s.L_n) - (K0.L + K0.L_n))
    C_p = o.O.C_p * (1 - s.m_p) / (1 - K0.m_p)
    C_n = o.O.C_n * (1 - s.m_n) / (1 - K0.m_n)
    dR = float((rom.state_regressors(s, o.K.n_Li1) - rom.state_regressors(K0, o.K.n_Li1)) @ rho)
    O = cf.Observable(C_p, C_n, n_Li, o.O.R_profile + dR, o.O.soc_points, o.O.R50 + dR, np.full(3, np.nan))
    return cf.Origin(o.cell_id, o.group, o.rpt_index, o.t_days, o.Ah, O, cf.Latent(s.copy(), o.K.C_n0, o.K.n_Li1),
                     dict(o.info))


def diagnostics(o: cf.Origin, R50_bol: float, P, obs: dict, V_full: float, refs: dict, mref: dict) -> dict | None:
    try:
        s0 = pf.full_state(P, o.O.C_p, o.O.C_n, o.O.n_Li, V_full=V_full, branch="avg")
    except ValueError:
        return None
    kw = dict(k_R=obs["k_R"], tau_p=obs.get("tau_p", 0.0), tau_n=obs.get("tau_n", 0.0), s_start=s0,
              soc_points=o.O.soc_points, n=600)
    d2 = pf.discharge(P, o.O.C_p, o.O.C_n, o.O.n_Li, o.O.R_profile, I=1.5, **kw)
    d24 = pf.discharge(P, o.O.C_p, o.O.C_n, o.O.n_Li, o.O.R_profile, I=0.125, **kw)
    if d2["Q"] <= 0 or d24["Q"] <= 0:
        return None
    return dict(q=d2["Q"] / refs["Q_ref_Ah"], dR=(o.O.R50 - R50_bol) / refs["R_ref_Ohm"],
                v=(d2["E"] / d2["Q"]) / (refs["E_ref_Wh"] / refs["Q_ref_Ah"]), k24=d2["Q"] / d24["Q"],
                nLi=o.O.n_Li / mref["n_Li"], Cp=o.O.C_p / mref["C_p"], Cn=o.O.C_n / mref["C_n"],
                y_r=o.O.R50 / refs["R_ref_Ohm"], y_e=d2["E"] / refs["E_ref_Wh"])


ANCHORED = ("q", "v", "k24")


def base_offsets(base: list, P, obs: dict, V_full: float, refs: dict, mref: dict) -> dict:
    """Measured minus model value of the anchored diagnostics at every base state (cell -> dict)."""
    st = pd.read_csv(RESULTS / "oxford" / "state_features.csv").set_index(["cell_id", "file_label", "anchor_seg"])
    out = {}
    for o in base:
        k = o.info.get("key")
        d = diagnostics(o, o.O.R50, P, obs, V_full, refs, mref)
        if k is None or k not in st.index or d is None:
            continue
        m = st.loc[k]
        off = {f: float(m[f]) - d[f] for f in ANCHORED}
        if all(np.isfinite(v) for v in off.values()):
            out[o.cell_id] = off
    return out


def vp_members(seeds, base: list, p_list: list, rho_list: list, C_u, rates, tmax: dict, futures, obs, V_full,
               refs, mref, hist_groups, offsets: dict) -> list:
    P = rv.avg_potentials()
    out = []
    for seed in seeds:
        gen = np.random.default_rng(seed)
        for _ in range(20):                                   # redraw if the state is infeasible
            ib = int(gen.integers(len(base)))
            ip = int(gen.integers(len(p_list)))
            u = gen.multivariate_normal(np.zeros(3), C_u)
            h = int(gen.choice(hist_groups))
            T = float(gen.uniform(0.0, tmax[h]))
            p = with_multipliers(p_list[ip], u[0], u[1])
            rho = rho_list[ip] * float(np.exp(u[2]))
            o0 = base[ib]
            o = evolve(o0, p, rho, cf.common_schedule(h, rates, T, T)) if T > 1.0 else o0
            d = diagnostics(o, o0.O.R50, P, obs, V_full, refs, mref)
            if d is None:
                continue
            for f in ANCHORED:                                 # anchor on the measured base state
                d[f] += offsets[o0.cell_id][f]
            o.O.y0 = np.array([d["q"], d["y_r"], d["y_e"]])
            Fs = np.stack([cf.future_performance(o, p, cf.common_schedule(k, rates, HORIZON, STEP), rho, P, obs, V_full,
                                                 refs, n_points=600) for k in futures])
            out.append((dict(seed=int(seed), base_cell=o0.cell_id, base_group=o0.group, param_index=ip,
                             log_us=float(u[0]), log_ul=float(u[1]), log_ur=float(u[2]), hist_group=h, age=T,
                             ell=o.K.state.ell, **{k: v for k, v in d.items() if k in DIAG}), Fs))
            break
    return out


def build_vp(n: int, label: str, base, p_list, rho_list, C_u, rates, tmax, futures, obs, V_full, refs, mref,
             offsets: dict, hist_groups=tuple(range(1, 11)), chunk: int = CHUNK, tag: str | None = None):
    """Members from the seeds of ``label``, generated in chunks with checkpoints in CACHE (file names from
    ``tag``, default ``label``: variants that share the seeds need distinct tags).
    Returns (meta, F) with F: (N, n_futures, n_nodes, 3)."""
    seeds = np.random.SeedSequence(int.from_bytes(label.encode(), "little") % (2 ** 63)).generate_state(n, np.uint64)
    seeds = [int(s) for s in seeds]
    CACHE.mkdir(parents=True, exist_ok=True)
    metas, Fs = [], []
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        stem = f"{tag or label}_{c0}_{c1}"
        f_meta, f_F = CACHE / f"{stem}.parquet", CACHE / f"{stem}.npy"
        if f_meta.exists() and f_F.exists():
            metas.append(pd.read_parquet(f_meta))
            Fs.append(np.load(f_F))
            continue
        part = seeds[c0:c1]
        k = max(1, int(np.ceil(len(part) / (6 * N_JOBS))))
        parts = Parallel(n_jobs=N_JOBS)(delayed(vp_members)(part[i:i + k], base, p_list, rho_list, C_u, rates, tmax,
                                                             futures, obs, V_full, refs, mref, hist_groups, offsets)
                                        for i in range(0, len(part), k))
        rows, F = [], []
        for p_ in parts:
            for r, f in p_:
                rows.append(r)
                F.append(f)
        m, F = pd.DataFrame(rows), np.stack(F)
        m.to_parquet(f_meta, index=False)
        np.save(f_F, F)
        metas.append(m)
        Fs.append(F)
    return pd.concat(metas, ignore_index=True), np.concatenate(Fs)


# ------------------------------------------------------------------------------------ MPA

def increments(F: np.ndarray, t: np.ndarray, H: float) -> np.ndarray:
    """Weighted increment trajectories on [0, H]: (N, n_futures, n_nodes(H), 3)."""
    m = t <= H + 1e-9
    return (F[:, :, m, :] - F[:, :, :1, :]) * W


def feasible_mask(D: np.ndarray, tol: np.ndarray, i: int, hist: np.ndarray | None, ages: np.ndarray | None,
                  pool: np.ndarray) -> np.ndarray:
    ok = np.all(np.abs(D[pool] - D[i]) <= tol, axis=1)
    if hist is not None:
        ok &= (hist[pool] == hist[i]) & (np.abs(ages[pool] - ages[i]) <= AGE_TOL)
    return pool[ok]


def target_metrics(Z: np.ndarray, i: int, members: np.ndarray, eps: float = 1.0,
                   gen: np.random.Generator | None = None) -> dict:
    """Ambiguity metrics of target i over the members (target excluded where it matters).
    Z: (N, n_f, n_nodes, 3) weighted increments; robust over futures = max over the future axis."""
    others = members[members != i]
    out = dict(n=int(len(members)))
    if len(members) >= 2:
        A = Z[members]
        rng_ = A.max(axis=0) - A.min(axis=0)               # (n_f, n_nodes, 3)
        out["Gamma"] = float(rng_.max())
        out["Gamma_by_future"] = rng_.max(axis=(1, 2))
        # A is already weighted (W): unit weights; robust divergence = max over futures, nodes, components
        out["Gamma95"] = pairwise_divergence_quantile(A, np.ones(A.shape[-1]), q=0.95, p=np.inf, n_pairs=N_PAIRS,
                                                      rng=gen if gen is not None else int(i))
    else:
        out["Gamma"] = 0.0
        out["Gamma_by_future"] = np.zeros(Z.shape[1])
        out["Gamma95"] = np.nan
    if len(others) >= 1:
        Dx = np.abs(Z[others] - Z[i]).max(axis=(2, 3))     # (n_others, n_f): D_inc,max per future
        Dr = Dx.max(axis=1)                                # robust over futures
        out.update(R=float(Dr.max()), Q95=float(np.quantile(Dr, 0.95)), P_equiv=float(np.mean(Dr <= eps)),
                   P_equiv_by_future=np.mean(Dx <= eps, axis=0))
        med = np.median(Z[others], axis=0)
        out["err_median"] = float(np.abs(med - Z[i]).max())
    else:
        out.update(R=np.nan, Q95=np.nan, P_equiv=np.nan, P_equiv_by_future=np.full(Z.shape[1], np.nan),
                   err_median=np.nan)
    return out


def run_mpa(Dn: np.ndarray, Z: np.ndarray, meta: pd.DataFrame, targets: np.ndarray, pool: np.ndarray, sig: np.ndarray,
            tol_mult: float = TOL_MULT) -> pd.DataFrame:
    rows = []
    hist, ages = meta.hist_group.to_numpy(), meta.age.to_numpy()
    for i in targets:
        for j_lev, (lev, feats) in enumerate(LEVELS.items()):
            cols = [DIAG.index(f) for f in feats]
            tol = tol_mult * sig[cols]
            mem = feasible_mask(Dn[:, cols], tol, i, hist if lev in HISTORY_LEVELS else None, ages, pool)
            m = target_metrics(Z, i, mem, gen=np.random.default_rng([int(i), j_lev]))
            r = dict(target=int(i), level=lev, **{k: v for k, v in m.items() if not k.endswith("by_future")})
            for j, k in enumerate(FUTURES):
                r[f"Gamma_G{k}"] = float(m["Gamma_by_future"][j])
                r[f"P_equiv_G{k}"] = float(m["P_equiv_by_future"][j])
            rows.append(r)
    return pd.DataFrame(rows)


def supported_targets(T: pd.DataFrame, min_n: int = MIN_N) -> np.ndarray:
    """Targets with at least ``min_n`` members (target included) at every level; L4 + history is the
    smallest set, since L4+Hst is contained in every other level's set."""
    return np.sort(T[(T.level == "L4+Hst") & (T.n >= min_n)].target.unique())


def summarise_mpa(T: pd.DataFrame, support: np.ndarray | None = None, min_n: int = MIN_N, n_boot: int = 0,
                  seed: int = 0) -> pd.DataFrame:
    """Per-level summary over the targets in ``support`` (default: the supported targets of T); with
    ``n_boot`` > 0, percentile intervals of the medians of P_equiv and Gamma95 (targets resampled)."""
    if support is None:
        support = supported_targets(T, min_n)
    rows = []
    for lev, g in T.groupby("level", sort=False):
        gg = g[g.target.isin(support)]
        r = dict(level=lev, n_targets=len(g), n_targets_supported=len(gg), median_n=float(g.n.median()),
                 median_n_supported=float(gg.n.median()) if len(gg) else np.nan,
                 frac_sparse=float((g.n < min_n).mean()), n_supported_here=int((gg.n >= min_n).sum()))
        for col in ["Gamma", "Gamma95", "R", "Q95", "P_equiv", "err_median"] + [f"Gamma_G{k}" for k in FUTURES] + \
                   [f"P_equiv_G{k}" for k in FUTURES]:
            r[f"median_{col}"] = float(gg[col].median()) if len(gg) else np.nan
            r[f"mean_{col}"] = float(gg[col].mean()) if len(gg) else np.nan
        if n_boot and len(gg):
            gen = np.random.default_rng([seed, len(rows)])
            for col in ("P_equiv", "Gamma95"):
                v = gg[col].to_numpy(float)
                v = v[np.isfinite(v)]
                bs = np.median(v[gen.integers(len(v), size=(n_boot, len(v)))], axis=1)
                r[f"median_{col}_lo"], r[f"median_{col}_hi"] = (float(x) for x in np.percentile(bs, [2.5, 97.5]))
        rows.append(r)
    S = pd.DataFrame(rows)
    g1 = S.set_index("level").loc["L1"]
    for col in ("Gamma", "Gamma95", "Q95", "err_median"):
        S[f"ARR_{col}"] = 1 - S[f"median_{col}"] / g1[f"median_{col}"]
    return S


PAIRED = (("L2", "L1"), ("L3", "L2"), ("L4", "L3"), ("L4", "L1"), ("Hst", "L1"), ("L4+Hst", "L4"),
          ("L4+Hst", "Hst"), ("L4+Hst", "L1"))


def paired_ladder(T: pd.DataFrame, support: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """Paired comparison of two levels over the same targets: difference of the medians and median
    paired difference, with percentile intervals from resampling the targets; share of targets whose
    value increased (decreased)."""
    rows = []
    for col in ("P_equiv", "Gamma95"):
        Pv = T[T.target.isin(support)].pivot(index="target", columns="level", values=col).reindex(columns=list(LEVELS))
        for a, b in PAIRED:
            x, y = Pv[a].to_numpy(float), Pv[b].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            if len(x) == 0:
                rows.append(dict(metric=col, level=a, reference=b, n_targets=0))
                continue
            d = x - y
            ib = np.random.default_rng([seed, len(rows)]).integers(len(x), size=(n_boot, len(x)))
            dm = np.median(x[ib], axis=1) - np.median(y[ib], axis=1)
            md = np.median(d[ib], axis=1)
            rows.append(dict(metric=col, level=a, reference=b, n_targets=int(len(x)),
                             median_level=float(np.median(x)), median_reference=float(np.median(y)),
                             diff_of_medians=float(np.median(x) - np.median(y)),
                             diff_of_medians_lo=float(np.percentile(dm, 2.5)),
                             diff_of_medians_hi=float(np.percentile(dm, 97.5)),
                             median_paired_diff=float(np.median(d)), median_paired_diff_lo=float(np.percentile(md, 2.5)),
                             median_paired_diff_hi=float(np.percentile(md, 97.5)), mean_paired_diff=float(d.mean()),
                             frac_increase=float((d > 0).mean()), frac_decrease=float((d < 0).mean())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ real cells

def real_diagnostics(refs: dict) -> pd.DataFrame:
    st = pd.read_csv(RESULTS / "oxford" / "state_features.csv")
    return st[["cell_id", "file_label", "anchor_seg", "group", "t_days", "q", "dR", "v", "k24", "nLi", "Cp", "Cn"]]


def realcell_check(g: int, meta_g: pd.DataFrame, F_g: np.ndarray, t: np.ndarray, targets: pd.DataFrame,
                   traj: pd.DataFrame, sig: np.ndarray, noise: dict, seed: int) -> list:
    """Feasible-set predictions of the measured futures of the origins in ``targets`` (group g)."""
    gen = np.random.default_rng(seed)
    Dn = meta_g[DIAG].to_numpy(float) + gen.standard_normal((len(meta_g), len(DIAG))) * sig
    Finc = F_g[:, 0] - F_g[:, 0, :1]                       # (N, n_nodes, 3) increments under protocol g
    rows = []
    for _, o in targets.iterrows():
        fut = traj[(traj.cell_id == o.cell_id) & (traj.t_days >= o.t_days - 1e-6)].sort_values("t_days")
        fut = fut[fut.regime == "pre-knee"] if "regime" in fut else fut
        tau = fut.t_days.to_numpy() - o.t_days
        Y = fut[["q", "r", "e"]].to_numpy(float)
        keep = (tau <= HORIZON + 1e-9) & np.all(np.isfinite(Y), axis=1)
        tau, Y = tau[keep], Y[keep]
        if len(tau) < 2 or tau[-1] < H_CHECK or tau[0] > 1e-6:
            continue
        dY = Y - Y[0]
        d_t = np.array([o[f] for f in DIAG], float)
        j = np.clip(np.searchsorted(t, tau, side="right") - 1, 0, len(t) - 2)       # linear interpolation in time
        w = ((tau - t[j]) / (t[j + 1] - t[j]))[None, :, None]
        for lev, feats in LEVELS.items():
            if lev in HISTORY_LEVELS:
                continue                                    # the real cell's history is its own protocol
            cols = [DIAG.index(f) for f in feats]
            mem = np.flatnonzero(np.all(np.abs(Dn[:, cols] - d_t[cols]) <= TOL_MULT * sig[cols], axis=1))
            r = dict(group=g, cell_id=o.cell_id, t_origin=o.t_days, level=lev, n=int(len(mem)), n_nodes=int(len(tau)))
            if len(mem) >= N_MIN_BAND:
                A = Finc[mem]
                P_ = A[:, j, :] * (1.0 - w) + A[:, j + 1, :] * w                     # (n, n_tau, 3)
                # measurement noise of the two measurements forming each increment (empirical residuals)
                nz = np.stack([gen.choice(noise[k], size=(len(mem), len(tau))) - gen.choice(noise[k], size=(len(mem), 1))
                               for k in ("q", "r", "e")], axis=2)
                lo, hi, nominal = order_statistic_band(P_ + nz, level=BAND_LEVEL)
                med = np.median(P_, axis=0)
                inside = (dY >= lo) & (dY <= hi)
                # band-scale nonconformity of every node and output (for the conformal calibration):
                # |measured - band center| / band half-width; the band is covered where z <= 1
                hw = np.maximum(0.5 * (hi - lo), 1e-12)
                z = np.abs(dY - 0.5 * (hi + lo)) / hw
                for k, c in enumerate(("q", "r", "e")):
                    r[f"z_{c}"] = z[1:, k].tolist()
                    r[f"hw_{c}"] = hw[1:, k].tolist()
                err = (med - dY) * W
                r.update(nominal=float(nominal), err_Dmax=float(np.abs(err[1:]).max()),
                         rmse_dq_pp=float(np.sqrt(np.mean((100 * (med - dY)[1:, 0]) ** 2))),
                         rmse_dr_pp=float(np.sqrt(np.mean((100 * (med - dY)[1:, 1]) ** 2))),
                         rmse_de_pp=float(np.sqrt(np.mean((100 * (med - dY)[1:, 2]) ** 2))),
                         coverage=float(inside[1:].mean()), width_q_pp=float(np.mean(100 * (hi - lo)[1:, 0])),
                         width_r_pp=float(np.mean(100 * (hi - lo)[1:, 1])), width_e_pp=float(np.mean(100 * (hi - lo)[1:, 2])))
            rows.append(r)
    return rows


REALCELL_GROUPS = (1, 2, 3, 4, 6, 7, 8, 9, 10)          # group 5: pre-knee future shorter than H_CHECK
N_VP_CAL = 20_000                                       # members of the inner (calibration) populations
MIN_CAL_GROUPS = 3                                      # calibration groups needed for a calibrated band
VARIANT_TAGS = {"heterogeneity": "het", "heterogeneity + protocol error": "het_prot"}


def fold_population(S: tuple, protocol: int, n: int, label: str, variants: tuple, fold: dict, B: pd.DataFrame,
                    names: list, p_all: dg.Params, rho_all: np.ndarray, rates, tmax: dict, rpt, dmaf, refs, mref,
                    cells: list) -> dict:
    """Virtual populations for a held-out prediction: every quantity from the cells outside S (stage 17
    fold estimates): ROM parameters (bootstrap spread of stage 14 carried over as ratios), base states
    of the training cells only, heterogeneity and between-group covariances, observation model.
    Returns variant -> (meta, F) with the history and the future under ``protocol``."""
    pf_ = dg.Params(**fold["rom"]["params"])
    ratio = [{n_: float(row[n_]) / getattr(p_all, n_) if getattr(p_all, n_) > 0 else 1.0 for n_ in names}
             for _, row in B.iterrows()]
    p_fold = [dg.Params(**{**pf_.to_dict(), **{n_: getattr(pf_, n_) * r[n_] for n_ in names}}) for r in ratio]
    rho_f = np.array(fold["rom"]["resistance"]["state"])
    rho_list = [np.array([row[f"rho_state_{k}"] for k in range(3)], float) for _, row in B.iterrows()]
    rho_fold = [rho_f * np.where(rho_all > 0, rl / np.where(rho_all > 0, rho_all, 1), 1.0) for rl in rho_list]
    train = [c for c in cells if c.group not in S]
    origins = cf.origins_from_cells(train, pf_, rpt, dmaf, refs)
    first = {}
    for o in origins:
        if o.cell_id not in first or o.t_days < first[o.cell_id].t_days:
            first[o.cell_id] = o
    base = list(first.values())
    offsets = base_offsets(base, rv.avg_potentials(), fold["obs"], rv.load_obs_params()["V_full"], refs, mref)
    base = [o for o in base if o.cell_id in offsets]
    C_u = np.array(fold["heterogeneity_cov"])
    C_b = np.array(fold["between_group_cov"])
    covs = {"heterogeneity": C_u, "heterogeneity + protocol error": C_u + C_b}
    out = {}
    for v in variants:
        # the variants share the seeds (common random numbers); checkpoints are kept apart by the tag
        out[v] = build_vp(n, label, base, p_fold, rho_fold, covs[v], rates, tmax, (int(protocol),), fold["obs"],
                          rv.load_obs_params()["V_full"], refs, mref, offsets, hist_groups=(int(protocol),),
                          tag=f"{label}_{VARIANT_TAGS[v]}")
    return out


def calibrated_scale(C: pd.DataFrame, level: float = BAND_LEVEL) -> dict:
    """Band-scale factor lambda per output: the group-balanced ``level`` quantile of the calibration
    nonconformity scores (each calibration group weight 1, shared equally by its origins, and each
    origin's weight shared equally by its nodes). Returns {output: lambda}."""
    lam = {}
    for c in ("q", "r", "e"):
        z, w = [], []
        n_o = C.groupby("group").size()
        for _, r in C.iterrows():
            zz = np.asarray(r[f"z_{c}"], float)
            if len(zz) == 0:
                continue
            z.append(zz)
            w.append(np.full(len(zz), 1.0 / (n_o[r.group] * len(zz))))
        z, w = np.concatenate(z), np.concatenate(w)
        o = np.argsort(z)
        cw = np.cumsum(w[o]) / np.sum(w)
        lam[c] = float(z[o][np.searchsorted(cw, level)])
    return lam


def apply_scale(r: pd.Series, lam: dict) -> dict:
    """Coverage and widths of the band of record ``r`` with its half-width scaled by lambda."""
    ins, out = [], {}
    for c in ("q", "r", "e"):
        z, hw = np.asarray(r[f"z_{c}"], float), np.asarray(r[f"hw_{c}"], float)
        ins.append(z <= lam[c])
        out[f"width_{c}_pp"] = float(np.mean(100 * 2 * lam[c] * hw))
    out["coverage"] = float(np.mean(np.stack(ins, axis=1)))
    return out


def realcell_section(refs, rp, structure, names, B, rates, rpt, dmaf, reg, mref, cells, tmax, t) -> dict:
    """Part (C): held-out real-cell check with training-fold populations, and its group-wise conformal
    calibration.

    Outer folds: for every group g, populations without the cells of g (fold estimates of stage 17),
    history and future under protocol g, evaluated on the pre-knee origins of g (both VP variants).
    Calibration (heterogeneity variant): for every outer group g and every other group h, an inner
    population without the cells of g and h, evaluated on the origins of h; the band-scale factor of
    outer fold g (per level and output) is the group-balanced 90 % quantile of the inner scores, so
    that no outcome, cell or population quantity of group g enters its own calibration."""
    t0 = time.time()
    p_all = dg.Params(**rp[structure]["all"])
    rho_all = np.array(rp[structure]["resistance"]["state"])
    traj = pd.read_parquet(RESULTS / "oxford" / "trajectories.parquet").merge(reg, on=rom.KEY, how="left")
    rd = real_diagnostics(refs).merge(reg, on=rom.KEY, how="left")
    rd = rd[rd.regime == "pre-knee"]
    groups = [g for g in REALCELL_GROUPS if g in set(rd.group.astype(int))]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import s17_fold_estimates as s17f
    common_args = (B, names, p_all, rho_all, rates, tmax, rpt, dmaf, refs, mref, cells)

    def check(S, protocol, n, label, variants, role, outer):
        fold = s17f.load_fold(S)
        sig = np.array([fold["diag_noise_sd"][f] for f in DIAG], float)
        pops = fold_population(S, protocol, n, label, variants, fold, *common_args)
        rows = []
        for v, (meta_g, F_g) in pops.items():
            rr = realcell_check(int(protocol), meta_g, F_g, t, rd[rd.group == protocol], traj, sig, fold["noise"],
                                seed=int(protocol))
            for r in rr:
                r.update(variant=v, role=role, outer=int(outer), excluded=s17f.fold_key(S))
            rows += rr
            if role == "test" and v == "heterogeneity":
                # the first N_VP_CAL members (= a population of the calibration size): effect of the size
                rr = realcell_check(int(protocol), meta_g.iloc[:N_VP_CAL], F_g[:N_VP_CAL], t, rd[rd.group == protocol],
                                    traj, sig, fold["noise"], seed=int(protocol))
                for r in rr:
                    r.update(variant=f"heterogeneity (N {N_VP_CAL})", role="size check", outer=int(outer),
                             excluded=s17f.fold_key(S))
                rows += rr
        return rows

    rows = []
    for g in groups:                                          # outer folds (held-out check)
        rows += check((g,), g, N_VP_FOLD, f"rc_fold_{g}", tuple(VARIANT_TAGS), "test", g)
        log(f"real-cell check G{g} ({time.time() - t0:.0f} s)")
    for g in groups:                                          # inner folds (calibration of outer fold g)
        for h in groups:
            if h != g:
                rows += check(tuple(sorted((g, h))), h, N_VP_CAL, f"rc_cal_{min(g, h)}_{max(g, h)}_p{h}",
                              ("heterogeneity",), "calibration", g)
        log(f"calibration scores of outer fold G{g} ({time.time() - t0:.0f} s)")
    R = pd.DataFrame(rows)
    R["supported"] = R.n >= N_MIN_BAND
    # calibrated bands of the test records (heterogeneity variant), per outer fold and level
    lam_rows, cal = [], []
    test = R[(R.role == "test") & (R.variant == "heterogeneity") & R.supported]
    for (g, lev), d in test.groupby(["outer", "level"]):
        C = R[(R.role == "calibration") & (R.outer == g) & (R.level == lev) & R.supported]
        if C.group.nunique() < MIN_CAL_GROUPS:
            lam_rows.append(dict(outer=int(g), level=lev, n_cal_origins=len(C), n_cal_groups=int(C.group.nunique())))
            continue                                          # too few calibration groups: no calibrated band
        lam = calibrated_scale(C)
        lam_rows.append(dict(outer=int(g), level=lev, n_cal_origins=len(C), n_cal_groups=int(C.group.nunique()),
                             **{f"lambda_{c}": v for c, v in lam.items()}))
        for i, r in d.iterrows():
            x = apply_scale(r, lam)
            cal.append(dict(r.drop([c for c in r.index if c.startswith(("z_", "hw_"))]).to_dict(),
                            variant="heterogeneity, calibrated", **x))
    R = pd.concat([R, pd.DataFrame(cal)], ignore_index=True)
    LAM = pd.DataFrame(lam_rows)
    LAM.to_csv(OUT / "mpa_realcell_calibration.csv", index=False)
    key = ["variant", "cell_id", "t_origin"]
    T = R[R.role.isin(["test", "size check"])].copy()
    common = T[(T.level == "L4") & T.supported][key].assign(common=True)
    T = T.merge(common, on=key, how="left")
    T["common"] = T.common.fillna(False).astype(bool)
    T.drop(columns=[c for c in T.columns if c.startswith(("z_", "hw_"))]).to_parquet(OUT / "mpa_realcell.parquet",
                                                                                     index=False)
    R[R.role == "calibration"].drop(columns=[c for c in R.columns if c.startswith(("z_", "hw_"))]).to_parquet(
        OUT / "mpa_realcell_inner.parquet", index=False)
    lev_order = {k: i for i, k in enumerate(LEVELS)}
    summ = []
    for (var, lev), g in T.groupby(["variant", "level"]):
        for subset, d in (("supported", g[g.supported]), ("common", g[g.common])):
            summ.append(dict(variant=var, level=lev, subset=subset, n_origins_all=len(g),
                             frac_supported=float(g.supported.mean()), median_n=float(g.n.median()),
                             n_origins=len(d), n_cells=int(d.cell_id.nunique()), coverage=float(d.coverage.mean()),
                             nominal=float(d.nominal.mean()), median_err_Dmax=float(d.err_Dmax.median()),
                             rmse_dq_pp=float(d.rmse_dq_pp.median()), rmse_dr_pp=float(d.rmse_dr_pp.median()),
                             rmse_de_pp=float(d.rmse_de_pp.median()), width_q_pp=float(d.width_q_pp.median()),
                             width_r_pp=float(d.width_r_pp.median()), width_e_pp=float(d.width_e_pp.median())))
    RS = pd.DataFrame(summ)
    RS = RS.sort_values(["variant", "subset", "level"], key=lambda s: s.map(lev_order) if s.name == "level" else s)
    RS.to_csv(OUT / "mpa_realcell_summary.csv", index=False)
    pd.set_option("display.width", 250)
    log(RS.round(3).to_string())
    log(LAM.round(3).to_string())
    return dict(groups=list(groups), N_VP_fold=N_VP_FOLD, N_VP_cal=N_VP_CAL, n_min_band=N_MIN_BAND,
                band_level=BAND_LEVEL, H_check=H_CHECK, populations="training folds (stage 17 fold estimates)",
                calibration="group-wise conformal band scale, inner folds without the outer group",
                seconds=time.time() - t0)


def realcell_only():
    """Recompute part (C) alone (the main population and parts A-B are not regenerated)."""
    ensure_dirs()
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    rp = json.loads((RESULTS / "model" / "rom_parameters.json").read_text())
    structure = rp["selection"]["selected"]
    names = rom.FIT_SEI_RENEWAL if structure == "SEI+renewal" else rom.FIT_SEI
    B = pd.read_csv(RESULTS / "model" / "rom_bootstrap.csv")
    rates = pd.read_csv(RESULTS / "counterfactual" / "protocol_rates.csv")
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    reg = pd.read_csv(DATA_PROCESSED / "oxford_regimes.csv")
    mref = dict(n_Li=float((dmaf.n_Li / dmaf.n_Li_rel).median()), C_p=float((dmaf.C_p / dmaf.C_p_rel).median()),
                C_n=float((dmaf.C_n / dmaf.C_n_rel).median()))
    cells = rv.load_cells()
    tmax = {int(g): float(d.t_days.max()) for g, d in
            rpt[rpt.valid].merge(reg, on=rom.KEY).query("regime == 'pre-knee'").groupby("group")}
    t = np.arange(0.0, HORIZON + 1e-9, STEP)
    info = realcell_section(refs, rp, structure, names, B, rates, rpt, dmaf, reg, mref, cells, tmax, t)
    p = OUT / "mpa.json"
    full = json.loads(p.read_text())
    full["realcell"] = info
    for k in ("N_VP_fold", "n_min_band", "band_level", "H_check"):
        full[k] = info[k]
    p.write_text(json.dumps(full, indent=1, default=float))
    for f in CACHE.glob("rc_*"):                               # checkpoints of a complete run
        f.unlink()


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    rp = json.loads((RESULTS / "model" / "rom_parameters.json").read_text())
    structure = rp["selection"]["selected"]
    p_all = dg.Params(**rp[structure]["all"])
    rho_all = np.array(rp[structure]["resistance"]["state"])
    obsj = rv.load_obs_params()
    het = json.loads((RESULTS / "heterogeneity" / "heterogeneity.json").read_text())
    C_u = np.array(het["heterogeneity_cov"])
    rates = pd.read_csv(RESULTS / "counterfactual" / "protocol_rates.csv")
    B = pd.read_csv(RESULTS / "model" / "rom_bootstrap.csv")
    names = rom.FIT_SEI_RENEWAL if structure == "SEI+renewal" else rom.FIT_SEI
    p_list = [dg.Params(**{**p_all.to_dict(), **{n: float(row[n]) for n in names}}) for _, row in B.iterrows()]
    rho_list = [np.array([row[f"rho_state_{k}"] for k in range(3)], float) for _, row in B.iterrows()]
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    reg = pd.read_csv(DATA_PROCESSED / "oxford_regimes.csv")
    mref = dict(n_Li=float((dmaf.n_Li / dmaf.n_Li_rel).median()), C_p=float((dmaf.C_p / dmaf.C_p_rel).median()),
                C_n=float((dmaf.C_n / dmaf.C_n_rel).median()))
    cells = rv.load_cells()
    # base states: the first analyzed test of every cell (observable and latent state)
    origins = cf.origins_from_cells(cells, p_all, rpt, dmaf, refs)
    first = {}
    for o in origins:
        if o.cell_id not in first or o.t_days < first[o.cell_id].t_days:
            first[o.cell_id] = o
    base = list(first.values())
    tmax = {int(g): float(d.t_days.max()) for g, d in
            rpt[rpt.valid].merge(reg, on=rom.KEY).query("regime == 'pre-knee'").groupby("group")}
    st = json.loads((RESULTS / "oxford" / "state_ambiguity.json").read_text())
    sig = np.array([st["noise_sd"][f] for f in DIAG], float)
    offsets = base_offsets(base, rv.avg_potentials(), obsj["params"]["all_groups"], obsj["V_full"], refs, mref)
    dropped = [o.cell_id for o in base if o.cell_id not in offsets]
    base = [o for o in base if o.cell_id in offsets]
    off_tab = pd.DataFrame(offsets).T
    log(f"{structure}; base states {len(base)} (without measured anchor: {dropped}); pre-knee age limits {tmax}; "
        f"noise SD {np.round(sig, 4)}")
    log("measured - model at the base states (median, IQR):\n"
        + off_tab.describe().loc[["50%", "25%", "75%"]].round(4).to_string())
    # protocol-level model error: between-group covariance of the group-mean multipliers (stage 17)
    cols = ["log_us", "log_ul", "log_ur"]
    gm = pd.DataFrame(het["group_means"]).T[cols].astype(float)
    Mcell = pd.read_csv(RESULTS / "heterogeneity" / "cell_multipliers.csv")
    n_g = Mcell[Mcell.group.isin([int(g) for g in gm.index])].groupby("group").size()
    S_w = np.array(het["within_cov"])
    C_b = np.cov(gm.to_numpy().T, ddof=1) - S_w * float(np.mean(1.0 / n_g.to_numpy()))
    w_, V_ = np.linalg.eigh(0.5 * (C_b + C_b.T))
    C_between = (V_ * np.clip(w_, 0, None)) @ V_.T
    log(f"between-group SD of the log multipliers: {np.round(np.sqrt(np.diag(C_between)), 3)}")

    # (A) virtual population
    meta, F = build_vp(N_VP, "vp_main", base, p_list, rho_list, C_u, rates, tmax, FUTURES, obsj["params"]["all_groups"],
                       obsj["V_full"], refs, mref, offsets)
    meta.to_parquet(OUT / "vp_members.parquet", index=False)
    np.save(OUT / "vp_futures.npy", F.astype(np.float32))            # analyses below use double precision
    log(f"VP: {len(meta)} members ({time.time() - t_start:.0f} s); infeasible future nodes {int(np.isnan(F).sum() / 3)}")
    t = np.arange(0.0, HORIZON + 1e-9, STEP)
    good = np.all(np.isfinite(F[:, :, t <= H_EVAL + 1e-9, :]), axis=(1, 2, 3))
    Z = increments(F, t, H_EVAL)
    gen = rng("mpa_noise")
    Dn = meta[DIAG].to_numpy(float) + gen.standard_normal((len(meta), len(DIAG))) * sig

    # (B) ambiguity at full size; targets drawn among the first TARGET_POOL members (present in all subsamples)
    tg = rng("mpa_targets")
    cand = np.flatnonzero(good[:TARGET_POOL])
    targets = tg.choice(cand, size=min(N_TARGETS, len(cand)), replace=False)
    pool = np.flatnonzero(good)
    T = run_mpa(Dn, Z, meta, targets, pool, sig)
    support = supported_targets(T)
    T["supported"] = T.target.isin(support)
    T.to_parquet(OUT / "mpa_targets.parquet", index=False)
    S = summarise_mpa(T, support, n_boot=N_BOOT, seed=20261205)
    S.to_csv(OUT / "mpa_summary.csv", index=False)
    PD = paired_ladder(T, support, seed=20261205)
    PD.to_csv(OUT / "mpa_paired.csv", index=False)
    pd.set_option("display.width", 250)
    log(f"common support: {len(support)} of {len(targets)} targets with >= {MIN_N} members at every level "
        f"({time.time() - t_start:.0f} s)")
    log(S.reindex(columns=["level", "median_n", "median_n_supported", "median_P_equiv", "median_P_equiv_lo",
                           "median_P_equiv_hi", "median_Gamma95", "median_Gamma", "median_Q95"]).round(3).to_string())
    log(PD.round(3).to_string())

    # Monte Carlo convergence: nested subsamples, replicate orderings, fixed support of the full population
    conv = []
    for rep in range(N_REP):
        order = np.r_[np.arange(TARGET_POOL), TARGET_POOL + rng(f"mpa_order_{rep}").permutation(len(meta) - TARGET_POOL)]
        for n in N_SUB:
            if n >= len(meta):
                Tn = T                                     # the full population: identical for every ordering
            else:
                sub = order[:n]
                sub = sub[good[sub]]
                Tn = run_mpa(Dn, Z, meta, targets, np.sort(sub), sig)
            Sn = summarise_mpa(Tn, support)
            Sn.insert(0, "N", min(n, len(meta)))
            Sn.insert(0, "replicate", rep)
            conv.append(Sn)
        log(f"convergence replicate {rep} done ({time.time() - t_start:.0f} s)")
    pd.concat(conv, ignore_index=True).to_csv(OUT / "mpa_convergence.csv", index=False)

    # sensitivity: noise level and tolerance multiplier (each variant over its own support)
    sens = []
    for noise_scale in (0.5, 1.0, 2.0):
        for mult in (2.0 * np.sqrt(2), 3.0 * np.sqrt(2), 4.0 * np.sqrt(2)):
            g2 = rng(f"mpa_noise_{noise_scale}")
            Dn2 = meta[DIAG].to_numpy(float) + g2.standard_normal((len(meta), len(DIAG))) * sig * noise_scale
            Ts = run_mpa(Dn2, Z, meta, targets, pool, sig * noise_scale, tol_mult=mult)
            Ss = summarise_mpa(Ts)
            Ss.insert(0, "tol_mult", mult)
            Ss.insert(0, "noise_scale", noise_scale)
            sens.append(Ss)
    pd.concat(sens, ignore_index=True).to_csv(OUT / "mpa_sensitivity.csv", index=False)
    log(f"sensitivity done ({time.time() - t_start:.0f} s)")
    del Z, F

    # (C) independent check with real cells (training-fold VPs, futures under protocol g)
    rc_info = realcell_section(refs, rp, structure, names, B, rates, rpt, dmaf, reg, mref, cells, tmax, t)
    info = dict(structure=structure, N_VP=N_VP, n_members=int(len(meta)), n_good=int(good.sum()),
                n_targets=int(len(targets)), target_pool=TARGET_POOL, min_n=MIN_N, n_support=int(len(support)),
                n_pairs=N_PAIRS, n_boot=N_BOOT, subsample_sizes=N_SUB, n_orderings=N_REP,
                futures=FUTURES, horizon=HORIZON, step=STEP, H_eval=H_EVAL, diagnostics=DIAG, levels=LEVELS,
                noise_sd=sig.tolist(), tol_mult=TOL_MULT, age_tol=AGE_TOL, pre_knee_age_limits=tmax,
                N_VP_fold=N_VP_FOLD, n_min_band=N_MIN_BAND, band_level=BAND_LEVEL, H_check=H_CHECK,
                mode_reference=mref, heterogeneity_cov=C_u.tolist(), between_group_cov=C_between.tolist(),
                base_states=[o.cell_id for o in base], base_without_anchor=dropped,
                anchor_offsets=offsets, realcell=rc_info, seconds=time.time() - t_start)
    (OUT / "mpa.json").write_text(json.dumps(info, indent=1, default=float))
    for f in CACHE.glob("*"):                                 # checkpoints of a complete run
        f.unlink()
    CACHE.rmdir()


if __name__ == "__main__":
    realcell_only() if "--realcell-only" in sys.argv else main()
