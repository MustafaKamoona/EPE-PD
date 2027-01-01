"""Stage 12 - Oxford: distribution of predictive equivalence horizons (censored data).

Input: the pair records of stage 6 (all eligible matched pairs, Results/oxford/pairs_<delta>.parquet).
Designs with a common future protocol: replicate (BoL origins), shifted (same group, matched q at
any origins) and period (same duty cycle, different alternation period; comparable futures).
Cross-protocol pairs have different futures and are not used here.

For every design, matching tolerance delta, norm (inf, 2), divergence type (absolute D,
incremental D_inc) and equivalence tolerance eps:
  * Kaplan-Meier estimate of S(tau) = P(T_eps > tau) with the interpolated crossing times;
    initial violations enter as events at tau = 0, non-exceedance as right censoring at H_obs;
  * Turnbull NPMLE with the interval-censored brackets (T_lower, T_upper] between RPTs, which
    does not rely on interpolation between tests. The NPMLE places mass on intervals, not on
    instants, so S(t) is not identified when an interval with mass contains t: the columns
    S<t>_turnbull_lo and S<t>_turnbull_hi give the bounds (S<t>_turnbull is the upper bound);
  * every cell pair has total weight one (records of the same pair at several origins share it);
  * 95 % confidence intervals by the vertex (cell) bootstrap, B = 1000;
  * the median horizon is reported as "not reached" (inf) when S stays above 0.5.
Fixed-horizon outcomes: fraction of pairs with D_inc,max(H) > 1 among pairs observed for >= H days.

Outputs (Results/oxford): horizon_summary.csv, km_curves.parquet, horizon_by_origin.csv,
         fixed_horizon_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.config import RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.stats import percentile_ci, vertex_bootstrap  # noqa: E402
from epepd.stats.survival import kaplan_meier, km_median, km_rmst, km_value, turnbull, turnbull_bounds  # noqa: E402

OUT = RESULTS / "oxford"
DELTAS = (0.0025, 0.005, 0.01, 0.02)
EPS = (0.5, 1.0, 2.0, 3.0)
TIMES = (50.0, 100.0, 200.0)
DESIGNS = ("replicate", "shifted", "period")
N_BOOT = 1000


def columns(kind: str, eps: float) -> dict:
    tag = f"{eps:g}"
    if kind == "abs":
        return dict(T=f"T_{tag}", TL=f"TL_{tag}", TU=f"TU_{tag}", ev=f"event_{tag}")
    return dict(T=f"Tinc_{tag}", TL=f"TLinc_{tag}", TU=f"TUinc_{tag}", ev=f"eventinc_{tag}")


def pair_weights(d: pd.DataFrame) -> np.ndarray:
    n = d.groupby("pair").pair.transform("size").to_numpy(float)
    return 1.0 / n


def turnbull_S(L, R, w, times) -> list[float]:
    tb = turnbull(L, R, weights=w)
    out = []
    for t in times:
        # S(t) = 1 - mass of innermost intervals ending at or before t (mass is placed within (q, p])
        out.append(float(1.0 - tb.mass[tb.p <= t].sum()))
    return out


def summarise(d: pd.DataFrame, kind: str, eps: float, gen) -> tuple[dict, pd.DataFrame]:
    c = columns(kind, eps)
    T = d[c["T"]].to_numpy(float)
    ev = d[c["ev"]].to_numpy(bool)
    w = pair_weights(d)
    km = kaplan_meier(T, ev, w)
    res = dict(n_records=len(d), n_cell_pairs=int(d.pair.nunique()), n_cells=len(set(d.cell_a) | set(d.cell_b)),
               n_events=int(ev.sum()), frac_events_weighted=float(np.sum(w * ev) / w.sum()),
               frac_initial_violation=float(np.sum(w * (T == 0) * ev) / w.sum()),
               median_H_obs=float(d.H_obs.median()), median=km_median(km), RMST200=km_rmst(km, 200.0))
    for t in TIMES:
        res[f"S{int(t)}"] = km_value(km, t)
    # Turnbull with the interval brackets
    L = np.where(ev, d[c["TL"]].to_numpy(float), d[c["T"]].to_numpy(float))
    R = np.where(ev, d[c["TU"]].to_numpy(float), np.inf)
    L = np.where(ev & (R == 0), 0.0, L)
    try:
        for t, s in zip(TIMES, turnbull_S(L, R, w, TIMES)):
            res[f"S{int(t)}_turnbull"] = s
        tb = turnbull(L, R, weights=w)
        for t in TIMES:
            res[f"S{int(t)}_turnbull_lo"], res[f"S{int(t)}_turnbull_hi"] = turnbull_bounds(tb, t)
    except RuntimeError:
        pass
    # vertex bootstrap of S(100) and RMST(200)
    def stat_S100(df, wb):
        return km_value(kaplan_meier(T, ev, w * wb), 100.0) if np.sum(w * wb) > 0 else np.nan

    def stat_rmst(df, wb):
        return km_rmst(kaplan_meier(T, ev, w * wb), 200.0) if np.sum(w * wb) > 0 else np.nan
    if res["n_cells"] >= 3:
        res["S100_ci_lo"], res["S100_ci_hi"] = percentile_ci(vertex_bootstrap(d, stat_S100, N_BOOT, gen))
        res["RMST200_ci_lo"], res["RMST200_ci_hi"] = percentile_ci(vertex_bootstrap(d, stat_rmst, N_BOOT, gen))
    return res, km


def main():
    ensure_dirs()
    gen = rng("oxford_horizon_vertex_bootstrap")
    rows, curves, origin_rows, fixed_rows = [], [], [], []
    for delta in DELTAS:
        P = pd.read_parquet(OUT / f"pairs_{delta:g}.parquet")
        for design in DESIGNS:
            if design == "replicate" and delta != DELTAS[0]:
                continue                      # replicate records do not depend on delta
            D = P[P.design == design]
            for norm in ("inf", "2"):
                d = D[D.norm == norm].reset_index(drop=True)
                if len(d) < 3:
                    continue
                for kind in ("abs", "inc"):
                    for eps in EPS:
                        res, km = summarise(d, kind, eps, gen)
                        key = dict(design=design, delta=np.nan if design == "replicate" else delta, norm=norm,
                                   kind=kind, eps=eps)
                        rows.append(dict(key, **res))
                        curves.append(km.assign(**key))
            # fixed-horizon outcomes (inf norm)
            d = D[D.norm == "inf"].reset_index(drop=True)
            for H in (50, 100, 200):
                col = f"Dincmax_H{H}"
                if col not in d:
                    continue
                m = d[d[col].notna()].reset_index(drop=True)
                if len(m) < 3:
                    continue
                w = pair_weights(m)
                frac = float(np.sum(w * (m[col] > 1)) / w.sum())
                stat = lambda df, wb, c=col, ww=w: float(np.sum(ww * wb * (df[c] > 1)) / np.sum(ww * wb)) if np.sum(ww * wb) > 0 else np.nan
                lo, hi = percentile_ci(vertex_bootstrap(m, stat, N_BOOT, gen)) if len(set(m.cell_a) | set(m.cell_b)) >= 3 else (np.nan, np.nan)
                fixed_rows.append(dict(design=design, delta=np.nan if design == "replicate" else delta, H=H, n_records=len(m),
                                       n_cell_pairs=int(m.pair.nunique()), frac_Dinc_gt1=frac, ci_lo=lo, ci_hi=hi,
                                       median_Dincmax=float(m[col].median()), q90_Dincmax=float(m[col].quantile(0.9))))
            # dependence on the health at the origin and on the protocol (shifted design, eps = 1, inf norm)
            if design == "shifted":
                d = D[D.norm == "inf"].copy()
                d["q0_bin"] = pd.cut(0.5 * (d.q0_a + d.q0_b), [0, 0.85, 0.9, 0.95, 1.1], labels=["<0.85", "0.85-0.90", "0.90-0.95", ">=0.95"])
                for (b, ga), g in d.groupby(["q0_bin", "group_a"], observed=True):
                    g = g.reset_index(drop=True)
                    if len(g) < 2:
                        continue
                    km = kaplan_meier(g["Tinc_1"], g["eventinc_1"], pair_weights(g))
                    origin_rows.append(dict(delta=delta, q0_bin=str(b), group=int(ga), n_records=len(g),
                                            n_cell_pairs=int(g.pair.nunique()), S100=km_value(km, 100.0),
                                            S200=km_value(km, 200.0), median=km_median(km),
                                            median_H_obs=float(g.H_obs.median())))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "horizon_summary.csv", index=False)
    pd.concat(curves, ignore_index=True).to_parquet(OUT / "km_curves.parquet", index=False)
    pd.DataFrame(origin_rows).to_csv(OUT / "horizon_by_origin.csv", index=False)
    F = pd.DataFrame(fixed_rows)
    F.to_csv(OUT / "fixed_horizon_summary.csv", index=False)
    show = S[(S.norm == "inf") & (S.eps.isin([1.0]))]
    print(show[["design", "delta", "kind", "eps", "n_records", "n_cell_pairs", "n_events", "frac_initial_violation", "S50",
                "S100", "S100_ci_lo", "S100_ci_hi", "S100_turnbull", "S200", "median", "RMST200"]].round(3).to_string())
    print(F.round(3).to_string())


if __name__ == "__main__":
    main()
