"""Stage 6 - Oxford: matched-health pairs, prognostic divergence and equivalence horizons.

Designs (all eligible pairs are used; no selection on outcomes):
  replicate    cells of the same group, origin at their first co-timed complete RPTs (tested together,
               within CO_TEST_DAYS): identical protocol and a common age at the origin. Pairs that were
               never tested together have no common origin and are excluded (listed in the log).
  shifted      cells of the same group, origins at any RPTs whose normalized capacities agree
               within the matching tolerance delta; identical future protocol, different histories.
  period       cells of groups whose protocols have the same duty cycle and differ only in the
               period of the cycling/rest alternation (G1/G3, G2/G4, G7/G8, G9/G10); origins as in
               ``shifted``; the futures share the long-run protocol but not its phase.
  crossprot    all other cross-group pairs with matched capacity (different future protocols);
               reported as a contrast only, not as evidence of predictive (non-)equivalence.

Performance vector y = [q, r, e] (C/2 capacity, 10-s pulse resistance at 50 % SoC, C/2 energy;
normalized by dataset reference values). Tolerance scales s = [0.01, 0.05, 0.01]; weights 1/s.
Time axis: days since the prediction origin. Horizons are right-censored at the end of the common
observation window and bracketed by the surrounding RPTs.

Outputs (Results/oxford): pairs_<delta>.parquet, trajectories.parquet, design_summary.csv
"""
from __future__ import annotations

import sys
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.analysis import analyse_pair, common_origin  # noqa: E402
from epepd.config import DATA_PROCESSED, RESULTS, ensure_dirs  # noqa: E402
from epepd.framework import align_pair, max_divergence  # noqa: E402

OUT = RESULTS / "oxford"
SCALES = np.array([0.01, 0.05, 0.01])
WEIGHTS = 1.0 / SCALES
PERIOD_PAIRS = {frozenset((1, 3)), frozenset((2, 4)), frozenset((7, 8)), frozenset((9, 10))}
DELTAS = (0.0025, 0.005, 0.01, 0.02)
FIXED_H = (50.0, 100.0, 200.0)
MIN_FUTURE_DAYS = 20.0
CO_TEST_DAYS = 3.0          # RPTs of two cells within 3 d are co-timed (the cells were tested together)


def load_trajectories() -> pd.DataFrame:
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    rpt = rpt[rpt.valid].merge(dmaf[["cell_id", "file_label", "anchor_seg", "LLI", "LAM_PE", "LAM_NE", "n_Li_rel",
                                     "C_p_rel", "C_n_rel", "rmse_mV"]],
                               on=["cell_id", "file_label", "anchor_seg"], how="left")
    rpt = rpt[rpt[["q", "r", "e"]].notna().all(axis=1)].sort_values(["cell_id", "t_days"]).reset_index(drop=True)
    return rpt


def design_of(ga: int, gb: int) -> str:
    if ga == gb:
        return "shifted"
    if frozenset((ga, gb)) in PERIOD_PAIRS:
        return "period"
    return "crossprot"


def fixed_horizon_metrics(t_a, Y_a, t_b, Y_b) -> dict:
    out = {}
    tg, A, B, H = align_pair(t_a, Y_a, t_b, Y_b)
    for Hf in FIXED_H:
        if H >= Hf:
            out[f"Dmax_H{int(Hf)}"] = max_divergence(tg, A - B, WEIGHTS, np.inf, Hf)
            dinc = (A - A[0]) - (B - B[0])
            out[f"Dincmax_H{int(Hf)}"] = max_divergence(tg, dinc, WEIGHTS, np.inf, Hf)
        else:
            out[f"Dmax_H{int(Hf)}"] = np.nan
            out[f"Dincmax_H{int(Hf)}"] = np.nan
    return out


def origin_features(ra: pd.Series, rb: pd.Series) -> dict:
    f = dict(q0_a=ra.q, q0_b=rb.q, dq0=ra.q - rb.q, dr0=ra.r - rb.r, de0=ra.e - rb.e,
             t0_a=ra.t_days, t0_b=rb.t_days, dage=ra.t_days - rb.t_days, efc0_a=ra.EFC, efc0_b=rb.EFC)
    for k in ("LLI", "LAM_PE", "LAM_NE", "n_Li_rel", "C_p_rel", "C_n_rel"):
        f[f"d{k}0"] = ra.get(k, np.nan) - rb.get(k, np.nan)
    return f


def build_pairs(rpt: pd.DataFrame, delta: float) -> pd.DataFrame:
    cells = {c: g.reset_index(drop=True) for c, g in rpt.groupby("cell_id")}
    group = {c: int(g.group.iloc[0]) for c, g in cells.items()}
    rows = []
    # replicate design (unordered pairs, origin at the first co-timed complete RPTs: common age)
    for a, b in permutations(sorted(cells), 2):
        if a > b or group[a] != group[b]:
            continue
        ga, gb = cells[a], cells[b]
        o = common_origin(ga.t_days.to_numpy(), gb.t_days.to_numpy(), CO_TEST_DAYS)
        if o is None:
            print(f"replicate pair {a} / {b}: never tested together (no co-timed RPT); excluded", flush=True)
            continue
        i, j = o
        ra, rb = ga.iloc[i], gb.iloc[j]
        t_a = ga.t_days.to_numpy()[i:] - ra.t_days
        t_b = gb.t_days.to_numpy()[j:] - rb.t_days
        Ya, Yb = ga[["q", "r", "e"]].to_numpy()[i:], gb[["q", "r", "e"]].to_numpy()[j:]
        for p, ptag in ((np.inf, "inf"), (2.0, "2")):
            res = analyse_pair(t_a, Ya, t_b, Yb, WEIGHTS, p=p)
            rows.append(dict(design="replicate", delta=np.nan, cell_a=a, cell_b=b, group_a=group[a], group_b=group[b],
                             i_a=i, i_b=j, norm=ptag, **origin_features(ra, rb), **res,
                             **(fixed_horizon_metrics(t_a, Ya, t_b, Yb) if ptag == "inf" else {})))
    # matched designs (ordered pairs; every eligible origin combination)
    for a, b in permutations(sorted(cells), 2):
        ga, gb = cells[a], cells[b]
        d = design_of(group[a], group[b])
        qa, qb = ga.q.to_numpy(), gb.q.to_numpy()
        ta_all, tb_all = ga.t_days.to_numpy(), gb.t_days.to_numpy()
        for i in range(len(ga)):
            if ta_all[-1] - ta_all[i] < MIN_FUTURE_DAYS:
                continue
            js = np.flatnonzero(np.abs(qb - qa[i]) <= delta)
            for j in js:
                if tb_all[-1] - tb_all[j] < MIN_FUTURE_DAYS:
                    continue
                if a > b:
                    continue   # every origin combination (i, j) is enumerated once with a < b
                t_a = ta_all[i:] - ta_all[i]
                t_b = tb_all[j:] - tb_all[j]
                Ya = ga[["q", "r", "e"]].to_numpy()[i:]
                Yb = gb[["q", "r", "e"]].to_numpy()[j:]
                res = analyse_pair(t_a, Ya, t_b, Yb, WEIGHTS, p=np.inf)
                rows.append(dict(design=d, delta=delta, cell_a=a, cell_b=b, group_a=group[a], group_b=group[b],
                                 i_a=i, i_b=j, norm="inf", **origin_features(ga.iloc[i], gb.iloc[j]), **res,
                                 **fixed_horizon_metrics(t_a, Ya, t_b, Yb)))
    out = pd.DataFrame(rows)
    # shifted design: drop mirror duplicates (a,i,b,j) == (b,j,a,i)
    if len(out):
        key = out.apply(lambda r: tuple(sorted([(r.cell_a, r.i_a), (r.cell_b, r.i_b)])) + (r.design, r.norm), axis=1)
        out = out[~key.duplicated()].reset_index(drop=True)
        out["pair"] = [" | ".join(sorted([a, b])) for a, b in zip(out.cell_a, out.cell_b)]
    return out


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    rpt = load_trajectories()
    rpt.to_parquet(OUT / "trajectories.parquet", index=False)
    summ = []
    for delta in DELTAS:
        P = build_pairs(rpt, delta)
        P.to_parquet(OUT / f"pairs_{delta:g}.parquet", index=False)
        for (des, norm), g in P.groupby(["design", "norm"]):
            summ.append(dict(delta=delta, design=des, norm=norm, n_records=len(g), n_cell_pairs=g.pair.nunique(),
                             n_cells=len(set(g.cell_a) | set(g.cell_b)), frac_initial_violation_1=float(g["init_1"].mean()),
                             frac_event_1=float(g["event_1"].mean()), median_Dinc_max=float(g.Dinc_max.median()),
                             median_Dincmax_H100=float(g.get("Dincmax_H100", pd.Series(np.nan)).median()),
                             frac_Dincmax_H100_gt1=float((g.get("Dincmax_H100", pd.Series(np.nan)) > 1).mean())))
        print(f"delta={delta}: {len(P)} records")
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "design_summary.csv", index=False)
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()
