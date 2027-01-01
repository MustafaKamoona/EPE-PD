"""Stage 22 - figure-ready derived tables (light post-processing of saved results).

The figure-production notebook only plots. The few estimators that figures need beyond the stored
results are evaluated here once, from saved results only:

* Kaplan-Meier curves of the model-based (counterfactual) incremental equivalence horizons
  T_inc,eps, per design of the SOH-matched pairs (|dq0| <= DELTA) and per future protocol (robust =
  worst case over the protocols), weights 1 / records of the cell pair;
* weighted ROC curves of the benchmark scores (stage 21, common support);
* reliability (calibration) curves of the probabilistic benchmark scores;
* real-cell coverage of the distribution-free virtual-population prediction bands (stage 18), its
  nominal level and the coverage gap, for the origins supported at each level and for the common
  set supported at every level, with 95 % confidence intervals from a cluster bootstrap over cells
  (origins of one cell are dependent);
* the primary real-cell summary on the intersection set: origins with a band at every level (L1-L4)
  in each of the three band variants (heterogeneity, + protocol error, calibrated). Coverage of an
  origin is the share of its measured test nodes (all pre-knee test nodes within 300 d of the origin;
  at least 100 d of measured follow-up) inside the band; the summary coverage is the mean over origins
  (origin weighting), with the mean of the per-cell means (cell weighting) as a sensitivity. The
  calibration cost is the median over origins of the ratio of the calibrated to the uncalibrated
  band width. All quantities of the intersection set share one set of cell resamples, so that
  differences between variants and levels are paired. Coverage is a marginal frequency of measured
  increments inside a band; it is not the equivalence probability P_equiv, and the calibration does
  not provide a finite-sample conformal guarantee for the held-out groups.

Outputs (Results/figure_data): km_counterfactual.csv, roc_curves.csv, reliability.csv,
         mpa_realcell_ci.csv (subsets 'supported', 'common' and the primary 'intersection'),
         mpa_realcell_calibration_cost.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.config import RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.stats import kaplan_meier, roc_curve  # noqa: E402

OUT = RESULTS / "figure_data"
DELTA = 0.0025
EPS = (0.5, 1.0, 2.0)
FUTURES = (0, 1, 6, 9)                 # 0 = robust (worst case over the admissible protocols)
N_BINS = 5


def km_counterfactual() -> pd.DataFrame:
    P = pd.read_parquet(RESULTS / "counterfactual" / "cf_pairs.parquet")
    P = P[P.dq0.abs() <= DELTA + 1e-12].copy()
    P["pair"] = [" | ".join(sorted([a, b])) for a, b in zip(P.cell_a, P.cell_b)]
    rows = []
    for (fut, des), g in P[P.future.isin(FUTURES)].groupby(["future", "design"]):
        w = 1.0 / g.groupby("pair").pair.transform("size").to_numpy(float)
        for eps in EPS:
            km = kaplan_meier(g[f"Tinc_{eps:g}"].to_numpy(float), g[f"eventinc_{eps:g}"].to_numpy(bool), w)
            km = km.assign(future=int(fut), design=des, eps=eps, n_records=len(g), n_cell_pairs=g.pair.nunique())
            rows.append(km)
    return pd.concat(rows, ignore_index=True)


def benchmark_curves() -> tuple[pd.DataFrame, pd.DataFrame]:
    R = pd.read_parquet(RESULTS / "benchmark" / "records.parquet")
    M = pd.read_csv(RESULTS / "benchmark" / "benchmark_metrics.csv")
    roc, rel = [], []
    labels = {"D > 1": "y", "beyond noise": "ybn"}
    for (lab_name, h), g in M[M.support == "common"].groupby(["label", "horizon"]):
        lab = f"{labels[lab_name]}_H{int(h)}"
        cols = {}
        for sname in g.score:
            if sname in ("EPE-PD model", "EPE-PD stochastic", "logistic", "noise-only probability"):
                pre = "sbn" if (labels[lab_name] == "ybn" and sname in ("EPE-PD stochastic", "logistic")) else "s"
                cols[sname] = f"{pre}_{sname}_H{int(h)}"
            else:
                cols[sname] = f"s_{sname}"
        common = R[lab].notna()
        for c in cols.values():
            common &= R[c].notna()
        D = R[common]
        w = 1.0 / D.groupby("pair").pair.transform("size").to_numpy(float)
        y = D[lab].astype(bool).to_numpy()
        for sname, c in cols.items():
            fpr, tpr = roc_curve(y, D[c].to_numpy(float), w)
            roc.append(pd.DataFrame(dict(label=lab_name, horizon=int(h), score=sname, fpr=fpr, tpr=tpr)))
            if sname in ("EPE-PD stochastic", "logistic", "noise-only probability"):
                p = D[c].to_numpy(float)
                edges = np.linspace(0, 1, N_BINS + 1)
                k = np.clip(np.digitize(p, edges[1:-1]), 0, N_BINS - 1)
                for b in range(N_BINS):
                    m = k == b
                    if m.sum() == 0:
                        continue
                    rel.append(dict(label=lab_name, horizon=int(h), score=sname, bin=b, p_lo=edges[b], p_hi=edges[b + 1],
                                    n_records=int(m.sum()), weight=float(w[m].sum()),
                                    mean_predicted=float(np.sum(w[m] * p[m]) / w[m].sum()),
                                    observed=float(np.sum(w[m] * y[m]) / w[m].sum())))
    return pd.concat(roc, ignore_index=True), pd.DataFrame(rel)


def realcell_coverage_ci(n_boot: int = 2000, seed: int = 20261205) -> pd.DataFrame:
    """Mean coverage of the distribution-free 90 % band, its nominal level (expected coverage if the measured
    future were exchangeable with the feasible members), the coverage gap and the median error of the real-cell
    check per VP variant, information level and subset ('supported': origins with a band at that level;
    'common': origins supported at L4 and hence at every level), with percentile intervals of a cluster
    bootstrap over cells."""
    R = pd.read_parquet(RESULTS / "mpa" / "mpa_realcell.parquet")
    gen = np.random.default_rng(seed)
    rows = []
    for (var, lev), g in R.groupby(["variant", "level"], sort=False):
        for subset, d in (("supported", g[g.supported]), ("common", g[g.common])):
            r = dict(variant=var, level=lev, subset=subset, n_origins_all=len(g), n_cells_all=int(g.cell_id.nunique()),
                     frac_supported=float(g.supported.mean()), n_origins=len(d), n_cells=int(d.cell_id.nunique()))
            if len(d):
                cells = d.cell_id.unique()
                by = {c: x for c, x in d.groupby("cell_id")}
                cov, gap, err = [], [], []
                for _ in range(n_boot):
                    B = pd.concat([by[c] for c in gen.choice(cells, size=len(cells), replace=True)], ignore_index=True)
                    cov.append(float(B.coverage.mean()))
                    gap.append(float((B.coverage - B.nominal).mean()))
                    err.append(float(B.err_Dmax.median()))
                r.update(coverage=float(d.coverage.mean()), coverage_lo=float(np.percentile(cov, 2.5)),
                         coverage_hi=float(np.percentile(cov, 97.5)), nominal=float(d.nominal.mean()),
                         gap=float((d.coverage - d.nominal).mean()), gap_lo=float(np.percentile(gap, 2.5)),
                         gap_hi=float(np.percentile(gap, 97.5)), median_err_Dmax=float(d.err_Dmax.median()),
                         err_lo=float(np.percentile(err, 2.5)), err_hi=float(np.percentile(err, 97.5)),
                         median_n=float(d.n.median()), width_q_pp=float(d.width_q_pp.median()),
                         width_r_pp=float(d.width_r_pp.median()), width_e_pp=float(d.width_e_pp.median()))
            rows.append(r)
    return pd.DataFrame(rows)


RC_VARIANTS = ("heterogeneity", "heterogeneity + protocol error", "heterogeneity, calibrated")
RC_LEVELS = ("L1", "L2", "L3", "L4")
N_BOOT_RC = 2000


def realcell_intersection(n_boot: int = N_BOOT_RC) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Primary real-cell summary: the origins with a band at every level in all three band variants,
    with 95 % percentile intervals of a cell-cluster bootstrap (one set of resamples for all rows)."""
    R = pd.read_parquet(RESULTS / "mpa" / "mpa_realcell.parquet")
    key = ["cell_id", "t_origin"]
    sets = [set(map(tuple, R[(R.variant == v) & R.common][key].drop_duplicates().itertuples(index=False)))
            for v in RC_VARIANTS]
    inter = set.intersection(*sets)
    R = R[R.variant.isin(RC_VARIANTS)].copy()
    R = R[pd.MultiIndex.from_frame(R[key]).isin(list(inter))]
    cells = np.array(sorted(R.cell_id.unique()))
    n_c = len(cells)
    gen = rng("realcell_intersection_cell_bootstrap")
    M = np.stack([np.bincount(gen.integers(0, n_c, n_c), minlength=n_c) for _ in range(n_boot)])   # (B, n_c)
    cidx = {c: i for i, c in enumerate(cells)}

    def boot(d: pd.DataFrame, f) -> np.ndarray:
        ci = d.cell_id.map(cidx).to_numpy()
        return np.array([f(d.iloc[np.repeat(np.arange(len(d)), M[b, ci])]) for b in range(n_boot)])

    q = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))  # noqa: E731
    cov = lambda x: float(x.coverage.mean())                                            # noqa: E731
    covc = lambda x: float(x.groupby("cell_id").coverage.mean().mean())                 # noqa: E731
    gap = lambda x: float((x.coverage - x.nominal).mean())                              # noqa: E731
    err = lambda x: float(x.err_Dmax.median())                                          # noqa: E731
    rows, cost = [], []
    for var in RC_VARIANTS:
        for lev in RC_LEVELS:
            d = R[(R.variant == var) & (R.level == lev)].sort_values(key)
            r = dict(variant=var, level=lev, subset="intersection", n_origins_all=len(d),
                     n_cells_all=int(d.cell_id.nunique()), frac_supported=1.0, n_origins=len(d),
                     n_cells=int(d.cell_id.nunique()), n_groups=int(d.group.nunique()),
                     n_nodes_total=int((d.n_nodes - 1).sum()))
            bc, bcc, bg, be = boot(d, cov), boot(d, covc), boot(d, gap), boot(d, err)
            r.update(coverage=cov(d), coverage_lo=q(bc)[0], coverage_hi=q(bc)[1], nominal=float(d.nominal.mean()),
                     gap=gap(d), gap_lo=q(bg)[0], gap_hi=q(bg)[1], median_err_Dmax=err(d), err_lo=q(be)[0],
                     err_hi=q(be)[1], median_n=float(d.n.median()), width_q_pp=float(d.width_q_pp.median()),
                     width_r_pp=float(d.width_r_pp.median()), width_e_pp=float(d.width_e_pp.median()),
                     coverage_cell_weighted=covc(d), coverage_cell_weighted_lo=q(bcc)[0],
                     coverage_cell_weighted_hi=q(bcc)[1], n_boot=n_boot)
            rows.append(r)
    # calibration cost and coverage gain of the calibrated band relative to the uncalibrated band (paired)
    for lev in RC_LEVELS:
        a = R[(R.variant == "heterogeneity") & (R.level == lev)].set_index(key)
        b = R[(R.variant == "heterogeneity, calibrated") & (R.level == lev)].set_index(key).loc[a.index]
        d = pd.DataFrame({"cell_id": a.index.get_level_values("cell_id").to_numpy(), "gain": (b.coverage - a.coverage).to_numpy(),
                          **{f"ratio_{c}": (b[f"width_{c}_pp"] / a[f"width_{c}_pp"]).to_numpy() for c in "qre"}})
        r = dict(level=lev, n_origins=len(d), n_cells=int(d.cell_id.nunique()),
                 coverage_gain=float(d.gain.mean()))
        bg = boot(d, lambda x: float(x.gain.mean()))
        r.update(coverage_gain_lo=q(bg)[0], coverage_gain_hi=q(bg)[1])
        for c in "qre":
            f = (lambda cc: (lambda x: float(x[f"ratio_{cc}"].median())))(c)
            bw = boot(d, f)
            r.update({f"width_ratio_{c}": f(d), f"width_ratio_{c}_lo": q(bw)[0], f"width_ratio_{c}_hi": q(bw)[1]})
        r["n_boot"] = n_boot
        cost.append(r)
    return pd.DataFrame(rows), pd.DataFrame(cost)


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    km = km_counterfactual()
    km.to_csv(OUT / "km_counterfactual.csv", index=False)
    print(f"km_counterfactual: {len(km)} rows")
    if (RESULTS / "mpa" / "mpa_realcell.parquet").exists():
        rc = realcell_coverage_ci()
        ri, cost = realcell_intersection()
        rc = pd.concat([rc, ri], ignore_index=True)
        rc.to_csv(OUT / "mpa_realcell_ci.csv", index=False)
        cost.to_csv(OUT / "mpa_realcell_calibration_cost.csv", index=False)
        print(cost.round(3).to_string())
        print(rc.round(3).to_string())
    if (RESULTS / "benchmark" / "records.parquet").exists():
        roc, rel = benchmark_curves()
        roc.to_csv(OUT / "roc_curves.csv", index=False)
        rel.to_csv(OUT / "reliability.csv", index=False)
        print(f"roc_curves: {len(roc)} rows; reliability: {len(rel)} rows")


if __name__ == "__main__":
    main()
