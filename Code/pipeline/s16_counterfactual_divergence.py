"""Stage 16 - Oxford: model-based counterfactual prognostic divergence of measured states.

Evidence type: model-based counterfactual (degradation model of stage 14, validated on held-out
protocols; observation model of stage 8). Experimental comparisons are reported separately
(stages 11-12).

Origins: every analyzed pre-knee reference test with a resistance profile (observable state O from
the degradation-mode analysis and the pulse tests; latent state K reconstructed by simulating the
measured history of the cell with the calibrated model).
SOH-matched pairs: origins of different cells with |q_a - q_b| <= delta (delta = 0.25, 0.5, 1 pp);
designs: same group, period (same duty cycle, different alternation period), cross-protocol.
Common futures: the nominal schedules of the Oxford protocols with a test every 50 days (group 5,
continuous cycling, is excluded: its knee occurs within ~90 days and the model is calibrated before
the knee). Horizon grid 0-300 days, step 10 days.
Per pair and future protocol: D_inc,max(H) (inf-norm, weights 1/[0.01, 0.05, 0.01]), component
maxima, anchored absolute D_max(H) (measured initial difference + model increments), equivalence
horizons T_eps (censored at 300 days or at the end of the feasible model domain).
Robust divergence over the admissible futures: D_rob(tau) = max_k D_k(tau); T_eps,rob = min_k T_eps,k.
Attribution (delta = 0.25 pp): two-factor Shapley decomposition of D_inc,max(200 d) into the
observable electrode state O and the latent kinetic state K (mixed origins, symmetrised over the base).
Numerical check: discharge-grid resolution (600 vs 3000 points) on a sample of futures.

Equivalence summaries (cf_equivalence.csv). For every matched origin pair the worst case over the
admissible common futures is taken first: incremental equivalence up to H requires the robust
D_inc,max(H) <= 1, absolute equivalence requires D_abs,max(H) <= 1 under every future, and the
absolute divergence at the origin is the same for all futures. The pairs are then aggregated with
equal weight per physical cell pair, divided equally among its matched origin pairs (primary), or
with equal weight per origin pair (sensitivity). 95 % intervals: vertex bootstrap (N_BOOT_EQ
resamples; both weightings from the same resamples). An origin pair whose model trajectory ends
before H is excluded at that horizon, never counted as equivalent.

Resistance-offset sensitivity of the absolute divergence (cf_absolute_offset_sensitivity.csv): the
ohmic resistance of the first pulse tests clusters at two levels (stage 7); the anchored absolute
divergence is recomputed from the saved futures (a) for the pairs whose cells belong to the same
cluster and (b) with the resistance of every cell centered on its first pulse test. Centring also
removes genuine resistance growth before the first pulse test, which for several cells is weeks
after the beginning of life.

Outputs (Results/counterfactual): origins.csv, futures.parquet, cf_pairs.parquet,
         cf_summary.csv (origin-pair weighting, by future), cf_equivalence.csv,
         cf_absolute_offset_sensitivity.csv, cf_protocol_summary.csv, cf_decomposition.csv,
         cf_numerics.json, protocol_rates.csv
``--summaries-only`` recomputes the summaries from the saved futures and pairs without simulation.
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

from epepd.config import DATA_METADATA, DATA_PROCESSED, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.electrochem import counterfactual as cf  # noqa: E402
from epepd.electrochem import degradation as dg  # noqa: E402
from epepd.electrochem import rom  # noqa: E402
from epepd.electrochem import rom_validation as rv  # noqa: E402
from epepd.analysis.resistance import first_pulse_tests  # noqa: E402
from epepd.stats import percentile_ci, vertex_bootstrap, vertex_bootstrap_multi, weighted_quantile  # noqa: E402

OUT = RESULTS / "counterfactual"
FUTURES = (1, 2, 3, 4, 6, 7, 8, 9, 10)
HORIZON, STEP = 300.0, 10.0
HORIZONS = (50.0, 100.0, 200.0, 300.0)
EPS = (0.5, 1.0, 2.0, 3.0)
DELTAS = (0.0025, 0.005, 0.01)
SCALES = np.array([0.01, 0.05, 0.01])
W = 1.0 / SCALES
PERIOD_PAIRS = {frozenset((1, 3)), frozenset((2, 4)), frozenset((7, 8)), frozenset((9, 10))}
N_JOBS = max(1, min(14, (os.cpu_count() or 2) - 2))
N_BOOT = 1000
N_BOOT_EQ = 2000
H_MAIN = 200.0
STORAGE_GROUP = 6


def log(msg: str) -> None:
    print(msg, flush=True)


def design(ga: int, gb: int) -> str:
    if ga == gb:
        return "same group"
    return "period" if frozenset((ga, gb)) in PERIOD_PAIRS else "cross"


def futures_job(origins: list, p, rho, obs, V_full, refs, rates, n_points: int = 600) -> list:
    P = rv.avg_potentials()
    out = []
    for o in origins:
        Ys = {}
        for k in FUTURES:
            sched = cf.common_schedule(k, rates, HORIZON, STEP)
            Ys[k] = cf.future_performance(o, p, sched, rho, P, obs, V_full, refs, n_points=n_points)
        out.append(Ys)
    return out


def chunks(seq, n):
    k = max(1, int(np.ceil(len(seq) / n)))
    return [seq[i:i + k] for i in range(0, len(seq), k)]


def pair_rows(origins, F, deltas, t) -> pd.DataFrame:
    rows = []
    idx = range(len(origins))
    for i, j in combinations(idx, 2):
        a, b = origins[i], origins[j]
        if a.cell_id == b.cell_id:
            continue
        dq = a.O.y0[0] - b.O.y0[0]
        if abs(dq) > max(deltas):
            continue
        base = dict(i=i, j=j, cell_a=a.cell_id, cell_b=b.cell_id, group_a=a.group, group_b=b.group,
                    t_a=a.t_days, t_b=b.t_days, q_a=a.O.y0[0], dq0=dq, dr0=a.O.y0[1] - b.O.y0[1],
                    de0=a.O.y0[2] - b.O.y0[2], design=design(a.group, b.group),
                    dell=a.K.state.ell - b.K.state.ell, dLLI_K=a.K.state.L + a.K.state.L_n - b.K.state.L - b.K.state.L_n)
        rob = None
        for k in FUTURES:
            m = cf.divergence_metrics(F[i][k], F[j][k], t, W, HORIZONS, EPS, a.O.y0, b.O.y0)
            rows.append(dict(base, future=k, **m))
            dinc = (F[i][k] - F[i][k][0]) - (F[j][k] - F[j][k][0])
            Dk = np.max(np.abs(dinc) * W, axis=1)
            rob = Dk if rob is None else np.fmax(rob, Dk)
        # robust divergence over the admissible futures (max over protocols at every node)
        okn = np.isfinite(rob)
        n = int(np.argmin(okn)) if not okn.all() else len(rob)
        r = dict(base, future=0)
        for H in HORIZONS:
            if n > 1 and H <= t[n - 1] + 1e-9:
                r[f"Dinc_H{int(H)}"] = float(np.max(rob[:n][t[:n] <= H + 1e-9]))
        for eps in EPS:
            above = np.flatnonzero(rob[:n] > eps)
            if len(above) == 0:
                r[f"Tinc_{eps:g}"], r[f"eventinc_{eps:g}"] = float(t[n - 1]) if n else 0.0, False
            elif above[0] == 0:
                r[f"Tinc_{eps:g}"], r[f"eventinc_{eps:g}"] = 0.0, True
            else:
                jx = above[0]
                frac = (eps - rob[jx - 1]) / (rob[jx] - rob[jx - 1])
                r[f"Tinc_{eps:g}"], r[f"eventinc_{eps:g}"] = float(t[jx - 1] + frac * (t[jx] - t[jx - 1])), True
        r["valid_until"] = float(t[n - 1]) if n else 0.0
        rows.append(r)
    return pd.DataFrame(rows)


def decomposition_job(pairs: list, origins, F_pairs: list, p, rho, obs, V_full, refs, rates, t) -> list:
    """Shapley attribution; the futures of the measured origins are taken from the main run (the
    first H_MAIN days of the schedule are identical), those of the mixed origins are simulated."""
    P = rv.avg_potentials()
    out = []
    tg = t[t <= H_MAIN + 1e-9]
    n = len(tg)
    for (i, j), (Fi, Fj) in zip(pairs, F_pairs):
        a, b = origins[i], origins[j]
        M1 = cf.mixed(b, a)          # observable state of b, latent state of a
        M2 = cf.mixed(a, b)          # observable state of a, latent state of b
        for k in FUTURES:
            sched = cf.common_schedule(k, rates, H_MAIN, STEP)
            Ya, Yb = Fi[k][:n], Fj[k][:n]
            Y1 = cf.future_performance(M1, p, sched, rho, P, obs, V_full, refs)
            Y2 = cf.future_performance(M2, p, sched, rho, P, obs, V_full, refs)

            def D(Y, Z):
                m = cf.divergence_metrics(Y, Z, tg, W, (H_MAIN,), ())
                return m.get(f"Dinc_H{int(H_MAIN)}", np.nan)
            f_ab = D(Ya, Yb)
            phiO_a, phiK_a = cf.shapley_two_factor(D(Ya, Y1), D(Ya, Y2), f_ab)
            phiO_b, phiK_b = cf.shapley_two_factor(D(Yb, Y2), D(Yb, Y1), f_ab)
            out.append(dict(i=i, j=j, future=k, D=f_ab, phi_O=0.5 * (phiO_a + phiO_b), phi_K=0.5 * (phiK_a + phiK_b),
                            D_O_only_base_a=D(Ya, Y1), D_K_only_base_a=D(Ya, Y2)))
    return out


def summarise(P: pd.DataFrame, gen) -> pd.DataFrame:
    rows = []
    for delta in DELTAS:
        Pd = P[P.dq0.abs() <= delta]
        for des in ("all", "same group", "period", "cross"):
            for fut in ("robust",) + FUTURES:
                M = Pd[((Pd.design == des) if des != "all" else True) & (Pd.future == (0 if fut == "robust" else fut))]
                M = M.reset_index(drop=True)
                if len(M) < 3:
                    continue
                r = dict(delta=delta, design=des, future=fut, n_pairs=len(M),
                         n_cells=len(set(M.cell_a) | set(M.cell_b)))
                for H in HORIZONS:
                    col = f"Dinc_H{int(H)}"
                    if col not in M or M[col].notna().sum() < 3:
                        continue
                    v = M[col]
                    r[f"median_Dinc_H{int(H)}"] = float(v.median())
                    r[f"frac_Dinc_H{int(H)}_gt1"] = float((v > 1).mean())
                    if fut == "robust" and H == H_MAIN and des != "all":
                        stat = lambda d, w, c=col: float(np.sum(w * (d[c].to_numpy() > 1)) / np.sum(w)) \
                            if np.sum(w) > 0 else np.nan
                        lo, hi = percentile_ci(vertex_bootstrap(M.dropna(subset=[col]).reset_index(drop=True), stat,
                                                                N_BOOT, gen))
                        r[f"frac_Dinc_H{int(H)}_gt1_ci_lo"], r[f"frac_Dinc_H{int(H)}_gt1_ci_hi"] = lo, hi
                for eps in EPS:
                    T = M[f"Tinc_{eps:g}"]
                    ev = M[f"eventinc_{eps:g}"].astype(bool)
                    r[f"frac_event_{eps:g}"] = float(ev.mean())
                    r[f"median_T_{eps:g}_events"] = float(T[ev].median()) if ev.any() else np.nan
                if fut != "robust" and "D_H200" in M:
                    r["frac_D_H200_gt1"] = float((M["D_H200"] > 1).mean())
                    r["frac_init_1"] = float(M["init_1"].astype(float).mean())
                rows.append(r)
    return pd.DataFrame(rows)


def cell_pair(a, b) -> str:
    return " | ".join(sorted((str(a), str(b))))


def origin_pair_table(P: pd.DataFrame, delta: float) -> pd.DataFrame:
    """One row per matched origin pair: worst case over the single futures (absolute) and the robust
    record (incremental)."""
    Pd = P[P.dq0.abs() <= delta + 1e-12]
    rob = Pd[Pd.future == 0].set_index(["i", "j"])
    sing = Pd[Pd.future > 0]
    cols = ["D0"] + [f"D_H{int(H)}" for H in HORIZONS]
    worst = sing.groupby(["i", "j"])[cols].max(min_count=1)
    n_fut = sing.groupby(["i", "j"]).future.nunique()
    T = rob[["cell_a", "cell_b", "group_a", "group_b", "design", "dq0", "dr0", "de0"]
            + [f"Dinc_H{int(H)}" for H in HORIZONS] + ["valid_until"]].join(worst).join(n_fut.rename("n_futures"))
    T = T.reset_index()
    T["cell_pair"] = [cell_pair(a, b) for a, b in zip(T.cell_a, T.cell_b)]
    T["with_g6"] = (T.group_a == STORAGE_GROUP) | (T.group_b == STORAGE_GROUP)
    return T


SUBSETS = (("all", lambda T: np.ones(len(T), bool)), ("same group", lambda T: T.design == "same group"),
           ("period", lambda T: T.design == "period"), ("cross", lambda T: T.design == "cross"),
           ("cross, with a G6 cell", lambda T: (T.design == "cross") & T.with_g6),
           ("cross, without G6", lambda T: (T.design == "cross") & ~T.with_g6),
           ("all, without G6", lambda T: ~T.with_g6))


def equivalence_stats(T: pd.DataFrame) -> tuple[list, callable]:
    """Names and a vectorised statistic (shares, by weighting) for the equivalence summary."""
    def ind(col, kind):
        v = T[col].to_numpy(float)
        ok = np.isfinite(v)
        return (v <= 1.0) if kind == "le" else (v > 1.0), ok
    items = [(f"inc_equiv_H{int(H)}", ind(f"Dinc_H{int(H)}", "le")) for H in HORIZONS]
    items += [("abs_violated_at_origin", ind("D0", "gt"))]
    items += [(f"abs_equiv_H{int(H)}", ind(f"D_H{int(H)}", "le")) for H in HORIZONS]
    wc = 1.0 / T.cell_pair.map(T.cell_pair.value_counts()).to_numpy(float)
    names = [n for n, _ in items]

    def stat(_, wb):
        out = []
        for w0 in (np.ones(len(T)), wc):
            for _, (x, ok) in items:
                ww = (w0 * wb)[ok]
                out.append(float(np.sum(ww * x[ok]) / ww.sum()) if ww.sum() > 0 else np.nan)
        return np.array(out)
    return names, stat


def equivalence_summary(P: pd.DataFrame, gen) -> pd.DataFrame:
    rows = []
    for delta in DELTAS:
        T0 = origin_pair_table(P, delta)
        for name, f in SUBSETS:
            T = T0[np.asarray(f(T0), bool)].reset_index(drop=True)
            if len(T) < 3:
                continue
            names, stat = equivalence_stats(T)
            est = stat(T, np.ones(len(T)))
            B = vertex_bootstrap_multi(T, stat, N_BOOT_EQ, gen)
            k = len(names)
            for wi, wname in enumerate(("origin pair", "cell pair")):
                r = dict(delta=delta, subset=name, weighting=wname, n_origin_pairs=len(T),
                         n_cell_pairs=int(T.cell_pair.nunique()), n_cells=len(set(T.cell_a) | set(T.cell_b)),
                         n_boot=N_BOOT_EQ)
                for n, nm in enumerate(names):
                    col = f"Dinc_H{nm.split('_H')[1]}" if nm.startswith("inc") else (
                        "D0" if nm.startswith("abs_violated") else f"D_H{nm.split('_H')[1]}")
                    lo, hi = percentile_ci(B[:, wi * k + n])
                    r[nm], r[f"{nm}_ci_lo"], r[f"{nm}_ci_hi"] = est[wi * k + n], lo, hi
                    r[f"{nm}_n_missing"] = int(T[col].isna().sum())
                rows.append(r)
    return pd.DataFrame(rows)


def load_futures(FD: pd.DataFrame) -> tuple[dict, np.ndarray]:
    """futures.parquet -> {(origin, future): array (n_tau, 3)} and the tau grid."""
    t = np.sort(FD.tau.unique())
    Y = {}
    for (o, k), g in FD.sort_values(["origin", "future", "tau"]).groupby(["origin", "future"]):
        Y[(int(o), int(k))] = g[["q", "r", "e"]].to_numpy(float)
    return Y, t


def absolute_offset_sensitivity(P: pd.DataFrame, FD: pd.DataFrame, org: pd.DataFrame, fp: pd.DataFrame,
                                R_ref: float, gen) -> tuple[pd.DataFrame, dict]:
    """Anchored absolute divergence with the measured, same-cluster and first-pulse-centered
    resistance (delta = 0.25 pp, worst case over the futures, both weightings)."""
    Y, t = load_futures(FD)
    y0 = org[["q", "r", "e"]].to_numpy(float)
    r_first = org.cell_id.map(fp.set_index("cell_id").R50_first / R_ref).to_numpy(float)
    clus = org.cell_id.map(fp.set_index("cell_id").cluster).to_numpy()
    Pd = P[(P.dq0.abs() <= DELTAS[0] + 1e-12) & (P.future > 0)]
    recs, dev = [], 0.0
    for r in Pd.itertuples():
        i, j, k = int(r.i), int(r.j), int(r.future)
        out = dict(i=i, j=j, future=k)
        for mode in ("measured", "centred"):
            a0, b0 = y0[i].copy(), y0[j].copy()
            if mode == "centred":
                a0[1] -= r_first[i]
                b0[1] -= r_first[j]
            m = cf.divergence_metrics(Y[(i, k)], Y[(j, k)], t, W, (H_MAIN,), (), a0, b0)
            out[f"D0_{mode}"], out[f"DH_{mode}"] = m.get("D0", np.nan), m.get(f"D_H{int(H_MAIN)}", np.nan)
        dev = max(dev, abs(out["D0_measured"] - r.D0), abs(out["DH_measured"] - getattr(r, f"D_H{int(H_MAIN)}")))
        recs.append(out)
    A = pd.DataFrame(recs).groupby(["i", "j"]).max().drop(columns="future").reset_index()
    T = origin_pair_table(P, DELTAS[0]).merge(A, on=["i", "j"])
    T["same_cluster"] = clus[T.i] == clus[T.j]
    rows = []
    for name, f in SUBSETS[:4]:
        for variant, extra in (("measured resistance", None), ("same resistance cluster", "same_cluster"),
                               ("resistance centred on the first pulse test", None)):
            m = np.asarray(f(T), bool) & (T[extra].to_numpy(bool) if extra else True)
            S = T[m].reset_index(drop=True)
            if len(S) < 3:
                continue
            mode = "centred" if variant.startswith("resistance centred") else "measured"
            wc = 1.0 / S.cell_pair.map(S.cell_pair.value_counts()).to_numpy(float)
            x0, xH = S[f"D0_{mode}"].to_numpy() > 1, S[f"DH_{mode}"].to_numpy() <= 1

            def stat(_, wb, x0=x0, xH=xH, wc=wc):
                return np.array([np.sum(w0 * wb * x) / np.sum(w0 * wb) for w0 in (np.ones(len(x0)), wc)
                                 for x in (x0, xH)])
            est = stat(S, np.ones(len(S)))
            B = vertex_bootstrap_multi(S, stat, N_BOOT_EQ, gen)
            for wi, wname in enumerate(("origin pair", "cell pair")):
                (l0, h0), (l1, h1) = percentile_ci(B[:, 2 * wi]), percentile_ci(B[:, 2 * wi + 1])
                rows.append(dict(subset=name, variant=variant, weighting=wname, n_origin_pairs=len(S),
                                 n_cell_pairs=int(S.cell_pair.nunique()), abs_violated_at_origin=est[2 * wi],
                                 abs_violated_at_origin_ci_lo=l0, abs_violated_at_origin_ci_hi=h0,
                                 abs_equiv_H200=est[2 * wi + 1], abs_equiv_H200_ci_lo=l1, abs_equiv_H200_ci_hi=h1,
                                 n_boot=N_BOOT_EQ))
    return pd.DataFrame(rows), dict(max_abs_deviation_from_saved=dev)


def protocol_summary(P: pd.DataFrame) -> pd.DataFrame:
    """Divergence by future protocol and design (delta = 0.25 pp): origin-pair and cell-pair-weighted."""
    Pp = P[(P.dq0.abs() <= DELTAS[0] + 1e-12) & (P.future > 0)].copy()
    Pp["cell_pair"] = [cell_pair(a, b) for a, b in zip(Pp.cell_a, Pp.cell_b)]
    rows = []
    for (k, des), g in Pp.groupby(["future", "design"]):
        wc = 1.0 / g.cell_pair.map(g.cell_pair.value_counts()).to_numpy(float)
        v = g.Dinc_H200.to_numpy(float)
        rows.append(dict(future=k, design=des, n=len(g), n_cell_pairs=int(g.cell_pair.nunique()),
                         median_Dinc_H200=float(np.nanmedian(v)), q90_Dinc_H200=float(np.nanquantile(v, 0.9)),
                         frac_gt1=float(np.mean(v > 1)), med_q=float(g.Dinc_q_H200.median()),
                         med_r=float(g.Dinc_r_H200.median()), med_e=float(g.Dinc_e_H200.median()),
                         median_Dinc_H200_cell_pair=weighted_quantile(v, wc, 0.5),
                         q90_Dinc_H200_cell_pair=weighted_quantile(v, wc, 0.9),
                         frac_gt1_cell_pair=float(np.sum(wc * (v > 1)) / wc.sum())))
    return pd.DataFrame(rows)


def write_summaries(P: pd.DataFrame, FD: pd.DataFrame, org: pd.DataFrame, refs: dict) -> None:
    S = summarise(P, rng("cf_vertex_bootstrap"))
    S.to_csv(OUT / "cf_summary.csv", index=False)
    E = equivalence_summary(P, rng("cf_equivalence_vertex_bootstrap"))
    E.to_csv(OUT / "cf_equivalence.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["delta", "subset", "weighting", "n_origin_pairs", "n_cell_pairs", "inc_equiv_H100", "inc_equiv_H200",
            "inc_equiv_H200_ci_lo", "inc_equiv_H200_ci_hi", "abs_violated_at_origin", "abs_equiv_H200"]
    log(E[E.delta == DELTAS[0]][show].round(4).to_string())
    prot = protocol_summary(P)
    prot.to_csv(OUT / "cf_protocol_summary.csv", index=False)
    fp = first_pulse_tests(pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet"))
    A, info = absolute_offset_sensitivity(P, FD, org, fp, refs["R_ref_Ohm"], rng("cf_offset_vertex_bootstrap"))
    A.to_csv(OUT / "cf_absolute_offset_sensitivity.csv", index=False)
    log(A.round(4).to_string())
    log(f"absolute divergence recomputed from the saved futures: max deviation {info['max_abs_deviation_from_saved']:.2e}")


def summaries_only():
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    P = pd.read_parquet(OUT / "cf_pairs.parquet")
    FD = pd.read_parquet(OUT / "futures.parquet")
    org = pd.read_csv(OUT / "origins.csv")
    write_summaries(P, FD, org, refs)


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    rp = json.loads((RESULTS / "model" / "rom_parameters.json").read_text())
    structure = rp["selection"]["selected"]
    if rp["selection"]["resistance_law"] != "state":
        raise RuntimeError("the counterfactual futures use the state resistance law")
    p = dg.Params(**rp[structure]["all"])
    rho = np.array(rp[structure]["resistance"]["state"])
    obsj = rv.load_obs_params()
    obs, V_full = obsj["params"]["all_groups"], obsj["V_full"]
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    cells = rv.load_cells()
    rates = cf.nominal_rates(rpt)
    rates.to_csv(OUT / "protocol_rates.csv", index=False)
    origins = cf.origins_from_cells(cells, p, rpt, dmaf, refs)
    pd.DataFrame([dict(cell_id=o.cell_id, group=o.group, rpt_index=o.rpt_index, t_days=o.t_days, Ah=o.Ah,
                       q=o.O.y0[0], r=o.O.y0[1], e=o.O.y0[2], C_p=o.O.C_p, C_n=o.O.C_n, n_Li=o.O.n_Li, R50=o.O.R50,
                       K_L=o.K.state.L, K_ell=o.K.state.ell, K_m_p=o.K.state.m_p, K_m_n=o.K.state.m_n,
                       K_L_n=o.K.state.L_n, C_n0=o.K.C_n0, **o.info) for o in origins]).to_csv(OUT / "origins.csv",
                                                                                             index=False)
    log(f"{structure}; {len(origins)} origins; futures {FUTURES}; {N_JOBS} workers")
    t = np.arange(0.0, HORIZON + 1e-9, STEP)
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(futures_job)(ch, p, rho, obs, V_full, refs, rates)
                                  for ch in chunks(origins, 4 * N_JOBS))
    F = [y for part in res for y in part]
    log(f"futures done in {time.time() - t0:.0f} s")
    fut_rows = []
    for i, (o, Ys) in enumerate(zip(origins, F)):
        for k, Y in Ys.items():
            for n_, tt in enumerate(t):
                fut_rows.append(dict(origin=i, cell_id=o.cell_id, group=o.group, t_origin=o.t_days, future=k, tau=tt,
                                     q=Y[n_, 0], r=Y[n_, 1], e=Y[n_, 2]))
    FD = pd.DataFrame(fut_rows)
    FD.to_parquet(OUT / "futures.parquet", index=False)
    log(f"infeasible future nodes: {int(FD.q.isna().sum())} of {len(FD)}")

    P = pair_rows(origins, F, DELTAS, t)
    P.to_parquet(OUT / "cf_pairs.parquet", index=False)
    log(f"pairs: {P[P.future == 0].shape[0]} (delta <= {max(DELTAS)})")
    write_summaries(P, FD, pd.read_csv(OUT / "origins.csv"), refs)

    # attribution (delta = 0.25 pp)
    pr = P[(P.dq0.abs() <= DELTAS[0]) & (P.future == 0)][["i", "j"]].to_numpy().tolist()
    t1 = time.time()
    dec = Parallel(n_jobs=N_JOBS)(delayed(decomposition_job)(ch, origins, [(F[i], F[j]) for i, j in ch], p, rho, obs,
                                                             V_full, refs, rates, t)
                                  for ch in chunks(pr, 4 * N_JOBS))
    Dd = pd.DataFrame([r for part in dec for r in part])
    meta = P[P.future == 0][["i", "j", "design", "group_a", "group_b", "dq0", "dell"]]
    Dd = Dd.merge(meta, on=["i", "j"], how="left")
    Dd.to_csv(OUT / "cf_decomposition.csv", index=False)
    log(f"decomposition done in {time.time() - t1:.0f} s")
    dsum = Dd.groupby(["design"]).apply(lambda d: pd.Series(dict(
        n=len(d), D_median=d.D.median(), share_K_median=float(np.nanmedian(d.phi_K / d.D)),
        share_K_of_total=float(d.phi_K.sum() / d.D.sum()), share_O_of_total=float(d.phi_O.sum() / d.D.sum())))).reset_index()
    log(dsum.round(3).to_string())

    # numerical check: discharge-grid resolution on a sample of futures
    gen = rng("cf_numerics_sample")
    sample = gen.choice(len(origins), size=min(20, len(origins)), replace=False)
    Pp_ = rv.avg_potentials()
    dmax = 0.0
    for i in sample:
        for k in (1, 6, 9):
            sched = cf.common_schedule(k, rates, HORIZON, 50.0)
            Y1 = cf.future_performance(origins[i], p, sched, rho, Pp_, obs, V_full, refs, n_points=600)
            Y2 = cf.future_performance(origins[i], p, sched, rho, Pp_, obs, V_full, refs, n_points=3000)
            d = np.nanmax(np.abs((Y1 - Y1[0]) - (Y2 - Y2[0])) * W)
            dmax = max(dmax, float(d))
    num = dict(max_weighted_increment_change_600_vs_3000_points=dmax, n_sample=int(len(sample) * 3),
               n_infeasible_nodes=int(FD.q.isna().sum()), n_nodes=int(len(FD)),
               decomposition_summary=dsum.to_dict(orient="records"), structure=structure,
               seconds=time.time() - t0)
    (OUT / "cf_numerics.json").write_text(json.dumps(num, indent=1, default=float))
    log(json.dumps({k: v for k, v in num.items() if k != "decomposition_summary"}, indent=1, default=float))


if __name__ == "__main__":
    summaries_only() if "--summaries-only" in sys.argv else main()
