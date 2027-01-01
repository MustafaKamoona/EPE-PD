"""Stage 21 - benchmark: prediction of the future non-equivalence of SOH-matched cells, and the
cross-dataset assessment.

Task (Oxford, experimental labels). Records: the matched pairs of stage 6 with a common future
protocol (designs replicate, shifted, period; delta = 0.25 pp; inf-norm); group 5 is excluded (its
knee dominates the future, stage 20). Two experimental labels for H = 50, 100, 200 days (records
observed for at least H days):
    "D > 1"           the measured D_inc,max(H) exceeds the tolerance (eps = 1);
    "beyond noise"    the measured D_inc,max(H) exceeds the 95 % quantile of the record's own
                      noise-only null (identical cells observed at the record's test times, with
                      the measurement-noise model of stage 17: resampled residuals, correlated
                      between co-tested cells of a group).
Every score uses only information available at the prediction origin:
    SOH-only            |dq0| (capacity difference at the origin)
    resistance          |d dR| / tol  (offset-robust resistance increase since the first pulse test)
    voltage             max(|dv| / tol_v, |dk24| / tol_k24)
    degradation modes   max(|dnLi|, |dCp|, |dCn|) / tol
    state distance      max over all of the above (information level L4)
    history             |d age| (days), |d EFC|
    logistic            logistic regression on all standardized differences (grouped cross-validation)
    noise-only prob.    P(D_inc,max(H) > 1) for identical cells at the record's test times (no model)
    EPE-PD model        model-predicted D_inc,max(H) (degradation model of stage 14 calibrated without
                        the cell's group; observation model of stage 8; simulated measured histories)
    EPE-PD stochastic   P(D_inc,max(H) > threshold) with the cell-to-cell heterogeneity and the
                        measurement noise (threshold 1, or for the "beyond noise" label the 95 %
                        quantile of the score's own noise-only null)
Metrics: weighted ROC AUC and PR AUC (weight 1 / records of the cell pair), balanced accuracy,
sensitivity, specificity and F1 where a threshold is defined (model score: D > 1; probabilities:
0.5), Brier score of the probabilities, 95 % vertex-bootstrap confidence intervals (B = N_BOOT).
Grouped cross-validation of the logistic regression: the test fold of group g holds the records with
a cell of group g; the training records contain no cell of group g.

Training-fold estimation. Every quantity used by the model-based and noise-based scores of a record
is estimated without the groups of its two cells (exclusion set S = {group_a, group_b}; stage 17 fold
estimates): ROM and observation-model parameters, the heterogeneity covariance, the noise residuals
and the co-test noise correlation. The "beyond noise" label is a fixed target definition and uses
the full-data noise model of stage 17; the scores use the fold noise model only. Paired AUC
differences are computed on exactly the common support of the AUC table (records where the label
and every score of the table exist), with all differences of a label and horizon evaluated on the
same vertex-bootstrap resamples (N_BOOT_PAIRED). AUCs within the shifted and period designs are
reported as a diagnostic of design confounding (prevalence and test schedules differ between
designs). The grouped cross-validation of the logistic regression can produce AUCs below 0.5 when
the prevalence differs between groups (pooled out-of-fold predictions); the AUC of an intercept-only
model under the same procedure is reported as a diagnostic on both supports.

Cross-dataset assessment (Bayreuth replicate pairs, Stanford matched states): consistent summary of
stages 4, 9, 10 and 11, and for the 24 Bayreuth replicate pairs the association between the initial
difference D0 and the later divergence D_inc,max (Spearman, AUC for D_inc,max > 1). The Bayreuth
replicate pairs are disjoint (one pair per test condition), so their proportions carry Wilson 95 %
intervals. `python s21_benchmark.py --crossdataset-only` refreshes this part alone, and
`--paired-only` recomputes the paired comparisons and diagnostics from the saved records.

Outputs (Results/benchmark): records.parquet, benchmark_metrics.csv, benchmark_paired.csv,
benchmark_by_design.csv, benchmark_diagnostics.csv, crossdataset.csv, benchmark.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import s17_fold_estimates as s17f  # noqa: E402
import s17_heterogeneity_replicates as s17  # noqa: E402
from epepd.config import DATA_METADATA, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.electrochem import degradation as dg  # noqa: E402
from epepd.electrochem import rom_validation as rv  # noqa: E402
from epepd.framework import align_pair, max_divergence  # noqa: E402
from epepd.stats import percentile_ci, vertex_bootstrap, vertex_bootstrap_multi, wilson_ci  # noqa: E402
from epepd.stats.metrics import average_precision, balanced_accuracy, brier, roc_auc  # noqa: E402

OUT = RESULTS / "benchmark"
SCALES = np.array([0.01, 0.05, 0.01])
W = 1.0 / SCALES
HORIZONS = (50, 100, 200)
M_SIM = 200
M_NULL = 400
N_BOOT = 1000
N_BOOT_PAIRED = 2000
N_JOBS = max(1, min(14, (os.cpu_count() or 2) - 2))
KEY = ["cell_id", "file_label", "anchor_seg"]
FEATS = ["dR", "v", "k24", "nLi", "Cp", "Cn"]
SCORES = ["SOH-only", "resistance", "voltage", "degradation modes", "state distance", "history (age)",
          "history (EFC)", "logistic", "noise-only probability", "EPE-PD model", "EPE-PD stochastic"]
PROB_SCORES = ("logistic", "noise-only probability", "EPE-PD stochastic")
LABELS = {"D > 1": "y", "beyond noise": "ybn"}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_records() -> pd.DataFrame:
    P = pd.read_parquet(RESULTS / "oxford" / "pairs_0.0025.parquet")
    P = P[P.design.isin(["replicate", "shifted", "period"]) & (P.norm == "inf")]
    P = P[(P.group_a != 5) & (P.group_b != 5)].reset_index(drop=True)
    return P


def origin_features(P: pd.DataFrame, traj: pd.DataFrame) -> pd.DataFrame:
    """Standardized absolute differences of the diagnostics at the two origins (tolerances of stage 11)."""
    st = pd.read_csv(RESULTS / "oxford" / "state_features.csv")
    tol = json.loads((RESULTS / "oxford" / "state_ambiguity.json").read_text())["tolerances"]
    cells = {c: g.sort_values("t_days").reset_index(drop=True) for c, g in traj.groupby("cell_id")}
    stk = st.set_index(KEY)
    rows = []
    for r in P.itertuples():
        ra, rb = cells[r.cell_a].iloc[int(r.i_a)], cells[r.cell_b].iloc[int(r.i_b)]
        ka, kb = tuple(ra[KEY]), tuple(rb[KEY])
        fa = stk.loc[ka] if ka in stk.index else None
        fb = stk.loc[kb] if kb in stk.index else None
        rec = dict(t_a=float(ra.t_days), t_b=float(rb.t_days))
        for f in FEATS:
            rec[f"d_{f}"] = abs(float(fa[f]) - float(fb[f])) / tol[f] if fa is not None and fb is not None else np.nan
        rows.append(rec)
    out = pd.concat([P.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["s_SOH-only"] = out.dq0.abs()
    out["s_resistance"] = out.d_dR
    out["s_voltage"] = out[["d_v", "d_k24"]].max(axis=1, skipna=False)
    out["s_degradation modes"] = out[["d_nLi", "d_Cp", "d_Cn"]].max(axis=1, skipna=False)
    out["s_state distance"] = out[[f"d_{f}" for f in FEATS]].max(axis=1, skipna=False)
    out["s_history (age)"] = out.dage.abs()
    out["s_history (EFC)"] = (out.efc0_a - out.efc0_b).abs()
    return out


def simulate_cells(cells, folds: dict, need: list, refs: dict) -> dict:
    """Deterministic (draw 0) and heterogeneous (draws 1..M_SIM) simulations of the measured history of
    every (cell, exclusion set) in ``need``, with the ROM, observation model and heterogeneity
    covariance estimated without the groups of the set (``folds``: set -> stage 17 fold estimates)."""
    V_full = rv.load_obs_params()["V_full"]
    by_id = {c.cell_id: c for c in cells}
    tasks = []
    for cell, S in need:
        f = folds[S]
        gen = rng(f"benchmark_heterogeneity_draws_{cell}_{s17f.fold_key(S)}")
        draws = np.vstack([np.zeros((1, 3)), gen.multivariate_normal(np.zeros(3), np.array(f["heterogeneity_cov"]),
                                                                     size=M_SIM)])
        tasks.append(((cell, S), by_id[cell], dg.Params(**f["rom"]["params"]),
                      np.array(f["rom"]["resistance"]["state"]), draws, f["obs"]))
    res = Parallel(n_jobs=N_JOBS)(delayed(_sim)(k, c, p, rho, d, obs, V_full, refs) for k, c, p, rho, d, obs in tasks)
    return dict(res)


def _sim(key, c, p, rho, draws, obs, V_full, refs):
    Y = s17.simulate_cell(c, p, rho, draws, rv.avg_potentials(), obs, V_full, refs)
    i1 = int(c.i_dma[0])
    return key, dict(keys=[tuple(k) for k in c.keys[i1:]], Y=Y)


def _dinc(ta, A, tb, B, horizons) -> dict:
    tg, A_, B_, Hc = align_pair(ta, A, tb, B)
    d = (A_ - A_[0]) - (B_ - B_[0])
    return {h: (max_divergence(tg, d, W, np.inf, h) if Hc >= h else np.nan) for h in horizons}


def noise_null(gen, ta, tb, match, noise: dict, rho_co: dict) -> dict:
    """D_inc,max(H) of identical cells observed at the record's test times (M_NULL noise draws)."""
    Z_a, Z_b = np.zeros((len(ta), 3)), np.zeros((len(tb), 3))
    null = {h: [] for h in HORIZONS}
    for _ in range(M_NULL):
        ea, eb = s17.pair_noise(gen, noise, rho_co, len(ta), len(tb), match)
        for h, v in _dinc(ta, Z_a + ea, tb, Z_b + eb, HORIZONS).items():
            null[h].append(v)
    return {h: np.asarray(v, float) for h, v in null.items()}


def score_records(chunk: pd.DataFrame, legs_meas: dict, sims: dict, noise_lab: dict, rho_lab: dict,
                  noise: dict, rho_co: dict, seed: int) -> list:
    """Label null and noise-only, deterministic-model and stochastic-model scores of the records in
    ``chunk`` (all with the same exclusion set; ``sims``, ``noise`` and ``rho_co`` of that set).

    ``legs_meas[(cell, i)]`` = (absolute test times, keys) of the measured leg from origin row i;
    ``noise_lab`` and ``rho_lab`` (full-data noise model) define the "beyond noise" label only."""
    gen = np.random.default_rng(seed)
    out = []
    for r in chunk.itertuples():
        rec = dict(record=int(r.Index))
        (tma, ka), (tmb, kb) = legs_meas[(r.cell_a, int(r.i_a))], legs_meas[(r.cell_b, int(r.i_b))]
        same_group = int(r.group_a) == int(r.group_b)
        # (1) noise-only nulls at the measured test times (identical cells): the label definition
        # (full-data noise model) and the score (training-fold noise model)
        ta, tb = tma - tma[0], tmb - tmb[0]
        match = s17.co_tested(tma, tmb) if same_group else None
        null_lab = noise_null(gen, ta, tb, match, noise_lab, rho_lab)
        null = noise_null(gen, ta, tb, match, noise, rho_co)
        for h in HORIZONS:
            v = null_lab[h][np.isfinite(null_lab[h])]
            rec[f"null_q95_H{h}"] = float(np.quantile(v, 0.95)) if len(v) else np.nan
            v = null[h][np.isfinite(null[h])]
            rec[f"fold_q95_H{h}"] = float(np.quantile(v, 0.95)) if len(v) else np.nan
            rec[f"pnoise_H{h}"] = float(np.mean(v > 1)) if len(v) else np.nan
            rec[f"nodes_H{h}"] = int(np.sum(ta <= h) + np.sum(tb <= h))      # measured tests within H
        # (2) model legs: simulated nodes matched by test key, contiguous from the origin
        legs = []
        for cell, keys, tm in ((r.cell_a, ka, tma), (r.cell_b, kb, tmb)):
            s = sims.get(cell)
            if s is None:
                legs.append(None)
                continue
            pos = {k: n for n, k in enumerate(s["keys"])}
            j = np.array([pos.get(k, -1) for k in keys])
            ok = j >= 0
            # nodes where the deterministic model has a feasible state (a fold model can fail to
            # simulate a cell beyond some age; the leg then ends there)
            ok &= np.all(np.isfinite(s["Y"][0, np.where(ok, j, 0), :]), axis=1)
            if not ok[0]:
                legs.append(None)
                continue
            n_ok = int(np.argmin(ok)) if not ok.all() else len(ok)
            legs.append((tm[:n_ok], s["Y"][:, j[:n_ok], :]))
        for h in HORIZONS:
            rec[f"model_H{h}"] = rec[f"prob_H{h}"] = rec[f"probbn_H{h}"] = np.nan
        if any(x is None for x in legs) or len(legs[0][0]) < 2 or len(legs[1][0]) < 2:
            out.append(rec)
            continue
        (sa, Ya), (sb, Yb) = legs
        ta, tb = sa - sa[0], sb - sb[0]
        det = _dinc(ta, Ya[0], tb, Yb[0], HORIZONS)
        match = s17.co_tested(sa, sb) if same_group else None
        hits = {h: [] for h in HORIZONS}
        hits_bn = {h: [] for h in HORIZONS}
        for m in range(1, Ya.shape[0]):
            ea, eb = s17.pair_noise(gen, noise, rho_co, len(ta), len(tb), match)
            A_, B_ = Ya[m] + ea, Yb[m] + eb
            if not (np.all(np.isfinite(A_)) and np.all(np.isfinite(B_))):
                continue
            for h, v in _dinc(ta, A_, tb, B_, HORIZONS).items():
                if np.isfinite(v):
                    hits[h].append(v > 1)
                    if np.isfinite(rec[f"fold_q95_H{h}"]):
                        hits_bn[h].append(v > rec[f"fold_q95_H{h}"])
        for h in HORIZONS:
            rec[f"model_H{h}"] = det[h]
            rec[f"prob_H{h}"] = float(np.mean(hits[h])) if hits[h] else np.nan
            rec[f"probbn_H{h}"] = float(np.mean(hits_bn[h])) if hits_bn[h] else np.nan
        out.append(rec)
    return out


def logistic_oof(R: pd.DataFrame, label: str, cols: list) -> np.ndarray:
    """Out-of-group predictions of a logistic regression (grouped cross-validation)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pred = np.full(len(R), np.nan)
    cnt, acc = np.zeros(len(R)), np.zeros(len(R))
    ok = R[cols].notna().all(axis=1) & R[label].notna()
    w = 1.0 / R.groupby("pair").pair.transform("size").to_numpy(float)
    for g in sorted(set(R.group_a) | set(R.group_b)):
        test = ok & ((R.group_a == g) | (R.group_b == g))
        train = ok & (R.group_a != g) & (R.group_b != g)
        y = R.loc[train, label].astype(bool)
        if test.sum() == 0 or y.nunique() < 2:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(R.loc[train, cols].to_numpy(float), y.to_numpy(), logisticregression__sample_weight=w[train.to_numpy()])
        acc[test.to_numpy()] += m.predict_proba(R.loc[test, cols].to_numpy(float))[:, 1]
        cnt[test.to_numpy()] += 1
    has = cnt > 0
    pred[has] = acc[has] / cnt[has]
    return pred


def base_rate_oof(R: pd.DataFrame, label: str) -> np.ndarray:
    """Intercept-only prediction under the grouped cross-validation of ``logistic_oof``: the weighted
    prevalence of the training records (diagnostic of the base-rate artifact of grouped folds)."""
    y = R[label].to_numpy(float)
    ok = np.isfinite(y)
    w = 1.0 / R.groupby("pair").pair.transform("size").to_numpy(float)
    acc, cnt = np.zeros(len(R)), np.zeros(len(R))
    for g in sorted(set(R.group_a) | set(R.group_b)):
        te = ok & ((R.group_a == g) | (R.group_b == g)).to_numpy()
        tr = ok & ((R.group_a != g) & (R.group_b != g)).to_numpy()
        if te.any() and tr.any():
            acc[te] += np.sum(w[tr] * y[tr]) / np.sum(w[tr])
            cnt[te] += 1
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)


def metrics(R: pd.DataFrame, label: str, score: str, gen, threshold=None, prob=False) -> dict:
    d = R[R[label].notna() & R[score].notna()].reset_index(drop=True)
    if len(d) < 5 or d[label].nunique() < 2:
        return dict(n_records=len(d))
    y = d[label].astype(bool).to_numpy()
    s = d[score].to_numpy(float)
    w = 1.0 / d.groupby("pair").pair.transform("size").to_numpy(float)

    def stat_auc(dd, ww):
        return roc_auc(y, s, ww * w)
    out = dict(n_records=len(d), n_pairs=int(d.pair.nunique()), n_cells=len(set(d.cell_a) | set(d.cell_b)),
               prevalence=float(np.sum(w * y) / np.sum(w)), auc=roc_auc(y, s, w), pr_auc=average_precision(y, s, w))
    lo, hi = percentile_ci(vertex_bootstrap(d, stat_auc, N_BOOT, gen))
    out.update(auc_ci_lo=lo, auc_ci_hi=hi)
    if threshold is not None:
        yhat = s > threshold
        sens = float(np.sum(w * (y & yhat)) / np.sum(w * y))
        prec = float(np.sum(w * (y & yhat)) / np.sum(w * yhat)) if np.sum(w * yhat) > 0 else np.nan
        out.update(balanced_accuracy=balanced_accuracy(y, yhat, w), sensitivity=sens,
                   specificity=float(np.sum(w * (~y & ~yhat)) / np.sum(w * ~y)), precision=prec,
                   f1=float(2 * prec * sens / (prec + sens)) if np.isfinite(prec) and prec + sens > 0 else np.nan)
    if prob:
        out["brier"] = brier(y, s, w)
        out["brier_reference"] = brier(y, np.full(len(y), out["prevalence"]), w)
    return out


def score_column(lab: str, sname: str, h: int) -> str:
    if sname in ("EPE-PD model", "EPE-PD stochastic", "logistic", "noise-only probability"):
        pre = "sbn" if (lab == "ybn" and sname in ("EPE-PD stochastic", "logistic")) else "s"
        return f"{pre}_{sname}_H{h}"
    return f"s_{sname}"


def score_columns(lab: str, h: int) -> list:
    """(score name, column) of every score in the AUC table of a label and horizon."""
    cols = []
    for sname in SCORES:
        if sname in ("EPE-PD model", "EPE-PD stochastic", "logistic", "noise-only probability"):
            if lab == "ybn" and sname == "noise-only probability":
                continue                       # 0.05 by construction for this label
            pre = "sbn" if (lab == "ybn" and sname in ("EPE-PD stochastic", "logistic")) else "s"
            cols.append((sname, f"{pre}_{sname}_H{h}"))
        else:
            cols.append((sname, f"s_{sname}"))
    return cols


def common_support(R: pd.DataFrame, lab: str, h: int) -> pd.DataFrame:
    """Records where the label and every score of the AUC table exist (the 'common' support)."""
    m = R[f"{lab}_H{h}"].notna()
    for _, col in score_columns(lab, h):
        m &= R[col].notna()
    return R[m].reset_index(drop=True)


PAIRED = (("EPE-PD stochastic", "noise-only probability"), ("EPE-PD stochastic", "SOH-only"),
          ("EPE-PD model", "SOH-only"), ("EPE-PD model", "noise-only probability"), ("state distance", "SOH-only"),
          ("history (age)", "SOH-only"))


def paired_common(D: pd.DataFrame, lab: str, h: int, gen) -> list:
    """AUC differences on the common support; all comparisons from the same resampled cells."""
    label = f"{lab}_H{h}"
    y = D[label].astype(bool).to_numpy()
    w = 1.0 / D.groupby("pair").pair.transform("size").to_numpy(float)
    cmap = dict(score_columns(lab, h))
    comps = [(a, b) for a, b in PAIRED if a in cmap and b in cmap]
    S = {k: D[c].to_numpy(float) for k, c in cmap.items()}
    stat = lambda _, ww: np.array([roc_auc(y, S[a], ww * w) - roc_auc(y, S[b], ww * w) for a, b in comps])
    B = vertex_bootstrap_multi(D, stat, N_BOOT_PAIRED, gen)
    out = []
    for n, (a, b) in enumerate(comps):
        bs = B[:, n]
        ok = np.isfinite(bs)
        lo, hi = percentile_ci(bs)
        out.append(dict(score_a=a, score_b=b, support="common", n_records=len(D), n_pairs=int(D.pair.nunique()),
                        auc_a=roc_auc(y, S[a], w), auc_b=roc_auc(y, S[b], w),
                        diff=roc_auc(y, S[a], w) - roc_auc(y, S[b], w), ci_lo=lo, ci_hi=hi,
                        p_le0=float(np.mean(bs[ok] <= 0)) if ok.any() else np.nan, n_boot=N_BOOT_PAIRED))
    return out


def diagnostics(R: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Paired AUC differences on the common support, AUCs within design, the intercept-only AUC of
    the grouped cross-validation, and the dependence of the stochastic score on the noise-only
    probability (why the two scores are close)."""
    gen = rng("benchmark_paired_bootstrap_common_support")
    paired, bydes, diag = [], [], []
    for lab_name, lab in LABELS.items():
        for h in HORIZONS:
            label = f"{lab}_H{h}"
            C = common_support(R, lab, h)
            if len(C) >= 5 and C[label].nunique() == 2:
                paired += [dict(label=lab_name, horizon=h, **r) for r in paired_common(C, lab, h, gen)]
            for support, d in (("available", R[R[label].notna()].reset_index(drop=True)), ("common", C)):
                wd = 1.0 / d.groupby("pair").pair.transform("size").to_numpy(float)
                diag.append(dict(label=lab_name, horizon=h, support=support, n_records=len(d),
                                 auc_intercept_only_grouped_cv=roc_auc(d[label].astype(bool).to_numpy(),
                                                                       base_rate_oof(d, label), wd)))
            for des in ("shifted", "period", "replicate"):
                D = R[R.design == des].reset_index(drop=True)
                for sname in ("SOH-only", "state distance", "noise-only probability", "EPE-PD model",
                              "EPE-PD stochastic"):
                    if lab == "ybn" and sname == "noise-only probability":
                        continue
                    col = score_column(lab, sname, h)
                    d = D[D[label].notna() & D[col].notna()]
                    row = dict(label=lab_name, horizon=h, design=des, score=sname, n_records=len(d),
                               n_pairs=int(d.pair.nunique()), n_positive=int(d[label].sum()))
                    if len(d) >= 5 and d[label].nunique() == 2:
                        w = 1.0 / d.groupby("pair").pair.transform("size").to_numpy(float)
                        row.update(prevalence=float(np.sum(w * d[label]) / np.sum(w)),
                                   auc=roc_auc(d[label].astype(bool).to_numpy(), d[col].to_numpy(float), w))
                    bydes.append(row)
        for h in HORIZONS:
            d = R[[f"pnoise_H{h}", f"prob_H{h}", f"model_H{h}", f"nodes_H{h}", f"y_H{h}", "pair"]].dropna()
            if lab == "y" and len(d) > 5:
                w = 1.0 / d.groupby("pair").pair.transform("size").to_numpy(float)
                diag.append(dict(label="D > 1", horizon=h, n_records=len(d),
                                 spearman_pnoise_nodes=float(spearmanr(d[f"pnoise_H{h}"], d[f"nodes_H{h}"])[0]),
                                 auc_nodes=roc_auc(d[f"y_H{h}"].astype(bool).to_numpy(), d[f"nodes_H{h}"].to_numpy(float), w),
                                 spearman_prob_pnoise=float(spearmanr(d[f"prob_H{h}"], d[f"pnoise_H{h}"])[0]),
                                 spearman_prob_model=float(spearmanr(d[f"prob_H{h}"], d[f"model_H{h}"])[0]),
                                 median_prob_minus_pnoise=float(np.median(d[f"prob_H{h}"] - d[f"pnoise_H{h}"])),
                                 median_model=float(np.median(d[f"model_H{h}"])),
                                 q90_model=float(np.quantile(d[f"model_H{h}"], 0.9))))
    return pd.DataFrame(paired), pd.DataFrame(bydes), pd.DataFrame(diag)


def crossdataset() -> tuple[pd.DataFrame, dict]:
    rows = []
    bp = pd.read_csv(RESULTS / "bayreuth" / "replicate_pairs.csv")
    bp = bp[np.isinf(bp.norm.astype(float))]
    km = pd.read_csv(RESULTS / "bayreuth" / "km_summary.csv")
    assert not pd.concat([bp.cell_a, bp.cell_b]).duplicated().any()   # disjoint pairs: binomial interval valid
    lo, hi = wilson_ci(float((bp.Dinc_max > 1).sum()), len(bp))
    rows.append(dict(dataset="Bayreuth", quantity="prognostic divergence", design="replicate pairs (BoL)",
                     n_pairs=len(bp), frac_initial_violation_1=float(bp["init_1"].mean()),
                     frac_Dinc_gt1=float((bp.Dinc_max > 1).mean()), median_Dinc_max=float(bp.Dinc_max.median()),
                     ci_lo=lo, ci_hi=hi))
    rho, pval = spearmanr(bp.D0, bp.Dinc_max)
    yb, sb = (bp.Dinc_max > 1).to_numpy(), bp.D0.to_numpy()
    auc = roc_auc(yb, sb)
    gen = np.random.default_rng(20261205)
    boots = []
    for _ in range(N_BOOT):                             # Bayreuth pairs are independent: ordinary bootstrap
        k = gen.integers(0, len(yb), len(yb))
        if 0 < yb[k].sum() < len(k):
            boots.append(roc_auc(yb[k], sb[k]))
    auc_ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    ox = pd.read_csv(RESULTS / "oxford" / "fixed_horizon_summary.csv")
    for r in ox.itertuples():
        dlab = "" if pd.isna(r.delta) else f", delta {r.delta:g}"
        rows.append(dict(dataset="Oxford", quantity="prognostic divergence", design=f"{r.design}, H = {int(r.H)} d{dlab}",
                         n_pairs=int(r.n_cell_pairs), frac_Dinc_gt1=float(r.frac_Dinc_gt1), ci_lo=float(r.ci_lo),
                         ci_hi=float(r.ci_hi), median_Dinc_max=float(r.median_Dincmax)))
    sf = pd.read_csv(RESULTS / "stanford" / "summary.csv")
    for r in sf.itertuples():
        rows.append(dict(dataset="Stanford", quantity=f"state non-equivalence ({r.feature_set})",
                         design=f"SOH-matched, delta {r.delta:g}", n_pairs=int(r.n_pairs),
                         n_nonequivalent=int(r.n_nonequivalent), frac_nonequivalent=float(r.frac_nonequivalent), ci_lo=float(r.ci_lo), ci_hi=float(r.ci_hi)))
    be = pd.read_csv(RESULTS / "bayreuth" / "eol_ambiguity_summary.csv")
    for r in be.itertuples():
        lo, hi = float(r.ci_lo), float(r.ci_hi)
        if pd.isna(r.delta) and not np.isfinite(lo):      # replicate reference: disjoint pairs, Wilson interval
            lo, hi = wilson_ci(round(float(r.frac_resolved) * int(r.n_pairs)), int(r.n_pairs))
        rows.append(dict(dataset="Bayreuth", quantity="state non-equivalence (EoL check-up)",
                         design=str(r.set) + ("" if pd.isna(r.delta) else f", delta {r.delta:g}"),
                         n_pairs=int(r.n_pairs), n_nonequivalent=int(r.n_resolved),
                         frac_nonequivalent=float(r.frac_resolved), ci_lo=lo, ci_hi=hi))
    oxs = pd.read_csv(RESULTS / "oxford" / "state_ambiguity_summary.csv")
    for r in oxs[(oxs.delta == 0.0025) & oxs.level.isin(["L2", "L3", "L4"])].itertuples():
        # complete-case states (stage 11): every feature of the level measured in both states
        rows.append(dict(dataset="Oxford", quantity=f"state non-equivalence ({r.level})",
                         design=f"SOH-matched ({r.design}), delta 0.0025", n_pairs=int(r.n_pairs),
                         n_cell_pairs=int(r.n_cell_pairs), n_nonequivalent=int(r.n_nonequivalent),
                         frac_nonequivalent=float(r.frac_nonequivalent), ci_lo=float(r.ci_lo), ci_hi=float(r.ci_hi),
                         frac_cell_pair_weighted=float(r.frac_cell_pair_weighted),
                         ci_cell_pair_lo=float(r.ci_cell_pair_lo), ci_cell_pair_hi=float(r.ci_cell_pair_hi)))
    info = dict(bayreuth_spearman_D0_Dinc=float(rho), bayreuth_spearman_p=float(pval), bayreuth_auc_D0=float(auc),
                bayreuth_auc_D0_ci=auc_ci, bayreuth_n_events=int(yb.sum()), bayreuth_km=km.to_dict(orient="records"))
    return pd.DataFrame(rows), info


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    rp = json.loads((RESULTS / "model" / "rom_parameters.json").read_text())
    structure = rp["selection"]["selected"]
    het = json.loads((RESULTS / "heterogeneity" / "heterogeneity.json").read_text())
    rho_lab = {k: float(v) for k, v in het["noise_correlation_cotested"].items()}
    nz = pd.read_csv(RESULTS / "heterogeneity" / "noise_residuals.csv")
    noise_lab = {k: nz[k].dropna().to_numpy() for k in ("q", "r", "e")}
    traj = pd.read_parquet(RESULTS / "oxford" / "trajectories.parquet")
    R = origin_features(load_records(), traj)
    for h in HORIZONS:
        R[f"y_H{h}"] = np.where(R[f"Dincmax_H{h}"].notna(), (R[f"Dincmax_H{h}"] > 1).astype(float), np.nan)
    log(f"{len(R)} records, {R.pair.nunique()} cell pairs; designs {R.design.value_counts().to_dict()}")

    R["fold"] = [tuple(sorted({int(a), int(b)})) for a, b in zip(R.group_a, R.group_b)]
    folds = {S: s17f.load_fold(S) for S in sorted(set(R.fold))}
    for S, f in folds.items():
        assert f["structure"] == structure
    need = sorted({(c, S) for S, a, b in zip(R.fold, R.cell_a, R.cell_b) for c in (a, b)})
    cells = [c for c in rv.load_cells() if c.group != 5]
    sims = simulate_cells(cells, folds, need, refs)
    log(f"simulations: {len(sims)} (cell, fold) combinations, {len(folds)} folds ({time.time() - t0:.0f} s)")
    tcells = {c: g.sort_values("t_days").reset_index(drop=True) for c, g in traj.groupby("cell_id")}
    legs_meas = {}
    for r in R.itertuples():
        for cell, i in ((r.cell_a, int(r.i_a)), (r.cell_b, int(r.i_b))):
            g = tcells[cell].iloc[i:]
            legs_meas[(cell, i)] = (g.t_days.to_numpy(float), [tuple(k) for k in g[KEY].to_numpy()])
    cols = ["cell_a", "i_a", "group_a", "cell_b", "i_b", "group_b"]
    jobs, k = [], 0
    for S in sorted(folds):
        idx = np.flatnonzero(np.array([f == S for f in R.fold]))
        sims_S = {c: v for (c, S2), v in sims.items() if S2 == S}
        f = folds[S]
        for ix in np.array_split(idx, max(1, int(np.ceil(len(idx) / 8)))):
            if len(ix):
                jobs.append(delayed(score_records)(R.iloc[ix][cols], legs_meas, sims_S, noise_lab, rho_lab, f["noise"],
                                                   f["noise_correlation_cotested"], 1000 + k))
                k += 1
    res = Parallel(n_jobs=N_JOBS)(jobs)
    MS = pd.DataFrame([x for part in res for x in part]).set_index("record").sort_index()
    R = pd.concat([R, MS], axis=1)
    log(f"record scores done ({time.time() - t0:.0f} s)")
    for h in HORIZONS:
        R[f"ybn_H{h}"] = np.where(R[f"Dincmax_H{h}"].notna() & R[f"null_q95_H{h}"].notna(),
                                  (R[f"Dincmax_H{h}"] > R[f"null_q95_H{h}"]).astype(float), np.nan)
        R[f"s_noise-only probability_H{h}"] = R[f"pnoise_H{h}"]
        R[f"s_EPE-PD model_H{h}"] = R[f"model_H{h}"]
        R[f"s_EPE-PD stochastic_H{h}"] = R[f"prob_H{h}"]
        R[f"sbn_EPE-PD stochastic_H{h}"] = R[f"probbn_H{h}"]
        feats = [f"d_{f}" for f in FEATS] + ["s_SOH-only", "s_history (age)"]
        R[f"s_logistic_H{h}"] = logistic_oof(R, f"y_H{h}", feats)
        R[f"sbn_logistic_H{h}"] = logistic_oof(R, f"ybn_H{h}", feats)
    R["fold"] = [s17f.fold_key(S) for S in R.fold]
    R.to_parquet(OUT / "records.parquet", index=False)

    gen = rng("benchmark_vertex_bootstrap")
    rows = []
    for lab_name, lab in LABELS.items():
        for h in HORIZONS:
            label = f"{lab}_H{h}"
            cols = score_columns(lab, h)
            for support, D in (("common", common_support(R, lab, h)), ("available", R)):
                for sname, col in cols:
                    thr = 1.0 if sname == "EPE-PD model" else (0.5 if sname in PROB_SCORES else None)
                    m = metrics(D, label, col, gen, threshold=thr, prob=sname in PROB_SCORES)
                    rows.append(dict(label=lab_name, horizon=h, score=sname, support=support, **m))
    M = pd.DataFrame(rows)
    M.to_csv(OUT / "benchmark_metrics.csv", index=False)
    PD, BD, DG = diagnostics(R)
    PD.to_csv(OUT / "benchmark_paired.csv", index=False)
    BD.to_csv(OUT / "benchmark_by_design.csv", index=False)
    DG.to_csv(OUT / "benchmark_diagnostics.csv", index=False)
    log(PD.round(3).to_string())
    log(BD.round(3).to_string())
    log(DG.round(3).to_string())
    pd.set_option("display.width", 250)
    show = ["label", "horizon", "score", "n_records", "n_pairs", "prevalence", "auc", "auc_ci_lo", "auc_ci_hi",
            "pr_auc", "balanced_accuracy", "brier", "brier_reference"]
    log(M[M.support == "common"][[c for c in show if c in M]].round(3).to_string())
    CD, info = crossdataset()
    CD.to_csv(OUT / "crossdataset.csv", index=False)
    info.update(n_records=int(len(R)), n_pairs=int(R.pair.nunique()), designs=R.design.value_counts().to_dict(),
                structure=structure, M_SIM=M_SIM, M_NULL=M_NULL, n_boot=N_BOOT, noise_correlation_label=rho_lab,
                folds={s17f.fold_key(S): dict(n_records=int(sum(1 for x in R.fold if x == s17f.fold_key(S))),
                                              noise_correlation_cotested=f["noise_correlation_cotested"],
                                              heterogeneity_sd=f["heterogeneity_sd"]) for S, f in folds.items()},
                prevalence={f"{lab}_H{h}": float(R[f"{lab}_H{h}"].mean()) for lab in LABELS.values() for h in HORIZONS},
                seconds=time.time() - t0)
    (OUT / "benchmark.json").write_text(json.dumps(info, indent=1, default=float))
    log(json.dumps({k: v for k, v in info.items() if k != "bayreuth_km"}, indent=1, default=float))


def crossdataset_only():
    """Refresh crossdataset.csv and the cross-dataset keys of benchmark.json (no benchmark recomputation)."""
    CD, info = crossdataset()
    CD.to_csv(OUT / "crossdataset.csv", index=False)
    p = OUT / "benchmark.json"
    full = json.loads(p.read_text()) if p.exists() else {}
    full.update(info)
    p.write_text(json.dumps(full, indent=1, default=float))
    log(CD.to_string())


def paired_only():
    """Recompute the paired comparisons and diagnostics from the saved records (no rescoring)."""
    R = pd.read_parquet(OUT / "records.parquet")
    PD, BD, DG = diagnostics(R)
    PD.to_csv(OUT / "benchmark_paired.csv", index=False)
    BD.to_csv(OUT / "benchmark_by_design.csv", index=False)
    DG.to_csv(OUT / "benchmark_diagnostics.csv", index=False)
    pd.set_option("display.width", 250)
    log(PD.round(3).to_string())
    log(DG.round(3).to_string())


if __name__ == "__main__":
    if "--crossdataset-only" in sys.argv:
        crossdataset_only()
    elif "--paired-only" in sys.argv:
        paired_only()
    else:
        main()
