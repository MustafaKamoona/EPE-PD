"""Stage 10 - Bayreuth: state ambiguity at matched capacity at the end of the aging campaign.

At the end-of-life check-up (25 degC) every cell has a CC-CV capacity, 10-s pulse resistances and a
C/20 pseudo-OCV curve. Cells aged under different conditions (temperature 0-55 degC, rate 0.5-1.5C)
whose capacities agree within delta form "capacity-matched cross-condition pairs". If capacity
determined the electrochemical state, such pairs would differ no more than replicate pairs (the
two cells of the same condition), which share their entire history. The replicate pairs therefore
provide the reference distribution, including measurement noise and cell-to-cell variation.

Features (per cell, relative to the cell's own BoL check-up where applicable):
  q        Q_CCCV(EoL) / Q_CCCV(BoL)
  rR10     R10_discharge(EoL) / R10_discharge(BoL)        10-s discharge-pulse resistance
  rR01     R0.1s_discharge(EoL) / R0.1s_discharge(BoL)    0.1-s (ohmic) resistance
  zpk2     position of the main DVA peak on the normalized capacity axis of the C/20 discharge
           (shift = change of electrode balance)
Capacity is used only to match the pairs (|dq| <= delta); the state distance uses rR10, rR01 and
zpk2.
z_k = |difference| / robust SD of the replicate-pair differences of feature k; Dz = max_k z_k.
A pair is resolvably different when Dz exceeds the 95th percentile of Dz over the replicate pairs
(the replicate reference is in-sample: the same 24 pairs define the scales and the threshold).

Threshold comparison. zpk2 is located on the discrete grid of the differential-voltage analysis, so
Dz takes repeated values; the 95th percentile of the replicate values coincides with five of them.
The same value recomputed for other pairs differs from the threshold by floating-point rounding
(~1e-14) only. The primary rule is a tie-robust strict comparison, Dz > threshold + tol with
tol = 1e-9 |threshold| (epepd.stats.numerics), so that values equal to the threshold in exact
arithmetic are not counted as exceedances. Sensitivity: the plain floating-point comparison of the
original implementation, and the inclusive rule Dz >= threshold.
Intervals: vertex bootstrap over cells (cells appear in several matched pairs), N_BOOT resamples;
a second interval re-estimates the scales and the threshold from the resampled replicate pairs in
every resample (threshold-estimation uncertainty).

Outputs (Results/bayreuth): eol_states.csv, eol_pairs.csv, eol_ambiguity_summary.csv (primary rule),
         eol_threshold_sensitivity.csv
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.config import RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.stats import (n_ties, percentile_ci, reaches, strictly_exceeds, tie_tolerance, vertex_bootstrap,  # noqa: E402
                         vertex_bootstrap_multi, weighted_quantile)

OUT = RESULTS / "bayreuth"
FEATS = ["rR10", "rR01", "zpk2"]
DELTAS = (0.0025, 0.005, 0.01, 0.02)
N_BOOT = 2000


def states() -> pd.DataFrame:
    cf = pd.read_csv(OUT / "checkup_features.csv")
    b = cf[cf.stage == "bol"].set_index("cell")
    e = cf[cf.stage == "eol"].set_index("cell")
    s = pd.DataFrame(index=e.index)
    s["T_degC"], s["c_rate"] = e.T_degC, e.c_rate
    s["q"] = e.Q_cccv / b.Q_cccv
    s["rR10"] = e.R10_discharge / b.R10_discharge
    s["rR01"] = e.R0p1_discharge / b.R0p1_discharge
    s["zpk2"] = e.peak2_z
    return s.reset_index()


def threshold_aware_bootstrap(P: pd.DataFrame, M: pd.DataFrame, n_boot: int, gen) -> np.ndarray:
    """Share of resolved matched pairs with the scales and the threshold re-estimated in each
    vertex-bootstrap resample from the resampled replicate pairs (weighted median and weighted 95th
    percentile; tie-robust strict rule)."""
    allp = pd.concat([M.assign(_m=True), P[P.replicate].assign(_m=False)], ignore_index=True)
    is_m = allp._m.to_numpy(bool)
    D = {f: allp[f"d_{f}"].to_numpy(float) for f in FEATS}

    def stat(_, w):
        wr = w[~is_m]
        if wr.sum() <= 0 or w[is_m].sum() <= 0:
            return np.nan
        sc = {}
        for f in FEATS:
            d = D[f][~is_m]
            med = weighted_quantile(d, wr, 0.5)
            sc[f] = 1.4826 * weighted_quantile(np.abs(d - med), wr, 0.5)
        if min(sc.values()) <= 0:
            return np.nan
        Dz = np.max([np.abs(D[f]) / sc[f] for f in FEATS], axis=0)
        t = weighted_quantile(Dz[~is_m], wr, 0.95)
        res = strictly_exceeds(Dz[is_m], t)
        return float(np.sum(w[is_m] * res) / w[is_m].sum())
    from epepd.stats import vertex_bootstrap as vb
    return vb(allp, stat, n_boot, gen)


def main():
    ensure_dirs()
    s = states()
    s.to_csv(OUT / "eol_states.csv", index=False)
    rows = []
    for a, b in combinations(s.to_dict("records"), 2):
        same = (a["T_degC"] == b["T_degC"]) and (a["c_rate"] == b["c_rate"])
        r = dict(cell_a=a["cell"], cell_b=b["cell"], replicate=same, dq=a["q"] - b["q"])
        for f in FEATS:
            r[f"d_{f}"] = a[f] - b[f]
        rows.append(r)
    P = pd.DataFrame(rows)
    rep = P[P.replicate]
    scale = {f: float(1.4826 * np.median(np.abs(rep[f"d_{f}"] - rep[f"d_{f}"].median()))) for f in FEATS}
    for f in FEATS:
        P[f"z_{f}"] = P[f"d_{f}"].abs() / scale[f]
    P["Dz"] = P[[f"z_{f}" for f in FEATS]].max(axis=1)
    thr = float(P[P.replicate].Dz.quantile(0.95))
    P["resolved"] = strictly_exceeds(P.Dz, thr)
    P["resolved_original"] = P.Dz > thr
    P["resolved_inclusive"] = reaches(P.Dz, thr)
    P.to_csv(OUT / "eol_pairs.csv", index=False)
    rules = (("tie-robust strict (primary)", "resolved"), ("original floating-point comparison", "resolved_original"),
             ("inclusive (Dz >= threshold)", "resolved_inclusive"))
    gen = rng("bayreuth_eol_vertex_bootstrap")
    out, sens = [], []
    R = P[P.replicate]
    for rule, col in rules:
        sens.append(dict(rule=rule, set="replicate pairs (in-sample reference)", delta=np.nan, n_pairs=len(R),
                         n_resolved=int(R[col].sum()), frac_resolved=float(R[col].mean()),
                         n_at_threshold=n_ties(R.Dz, thr), threshold_Dz=thr, tie_tolerance=tie_tolerance(thr)))
    out.append(dict(set="replicate pairs (reference)", delta=np.nan, n_pairs=int(P.replicate.sum()),
                    n_resolved=int(R.resolved.sum()), frac_resolved=float(R.resolved.mean()), ci_lo=np.nan,
                    ci_hi=np.nan, median_Dz=float(R.Dz.median()), n_at_threshold=n_ties(R.Dz, thr)))
    for delta in DELTAS:
        M = P[~P.replicate & (P.dq.abs() <= delta)].reset_index(drop=True)
        if not len(M):
            continue
        cols = [c for _, c in rules]
        B = vertex_bootstrap_multi(M, lambda d, w: np.array([np.sum(w * d[c].to_numpy()) / np.sum(w) for c in cols]),
                                   N_BOOT, gen)
        Bt = threshold_aware_bootstrap(P, M, N_BOOT, rng(f"bayreuth_eol_threshold_bootstrap_{delta:g}"))
        for n, (rule, col) in enumerate(rules):
            lo, hi = percentile_ci(B[:, n])
            tlo, thi = percentile_ci(Bt)
            sens.append(dict(rule=rule, set="capacity-matched cross-condition", delta=delta, n_pairs=len(M),
                             n_cell_pairs=len(M), n_cells=len(set(M.cell_a) | set(M.cell_b)),
                             n_resolved=int(M[col].sum()), frac_resolved=float(M[col].mean()), ci_lo=lo, ci_hi=hi,
                             ci_threshold_aware_lo=tlo if n == 0 else np.nan,
                             ci_threshold_aware_hi=thi if n == 0 else np.nan,
                             n_at_threshold=n_ties(M.Dz, thr), threshold_Dz=thr, tie_tolerance=tie_tolerance(thr),
                             n_boot=N_BOOT))
        p0 = sens[-3]
        out.append(dict(set="capacity-matched cross-condition", delta=delta, n_pairs=len(M),
                        n_resolved=p0["n_resolved"], frac_resolved=p0["frac_resolved"], ci_lo=p0["ci_lo"],
                        ci_hi=p0["ci_hi"], ci_threshold_aware_lo=p0["ci_threshold_aware_lo"],
                        ci_threshold_aware_hi=p0["ci_threshold_aware_hi"], median_Dz=float(M.Dz.median()),
                        n_at_threshold=p0["n_at_threshold"],
                        median_abs_drR10=float(M.d_rR10.abs().median()), max_abs_drR10=float(M.d_rR10.abs().max()),
                        median_abs_dzpk2=float(M.d_zpk2.abs().median())))
    pd.DataFrame(sens).to_csv(OUT / "eol_threshold_sensitivity.csv", index=False)
    S = pd.DataFrame(out)
    S["threshold_Dz"] = thr
    for f in FEATS:
        S[f"scale_{f}"] = scale[f]
    S.to_csv(OUT / "eol_ambiguity_summary.csv", index=False)
    print(s.describe().round(4).to_string())
    print("replicate robust scales:", {k: round(v, 5) for k, v in scale.items()}, "threshold Dz:", round(thr, 3))
    print(S.round(4).to_string())


if __name__ == "__main__":
    main()
