"""Stage 11 - Oxford: electrochemical state ambiguity at matched state of health.

States: every valid full RPT with a degradation-mode analysis (DMA) and a 50 % SoC pulse.
Matching variable: q = C/2 capacity / dataset reference capacity. Pairs of states of different
cells with |dq| <= delta are "SOH-matched"; they are classified by design:
  same group   identical protocol (replicate cells, possibly different times)
  period       protocols with the same duty cycle and a different alternation period
  cross        different protocols
Features grouped by information level (incremental, nested):
  L2  dR    resistance increase since the cell's first 50 % SoC pulse, / R_ref (offset-robust:
            the ohmic resistance of fresh cells clusters at two levels ~21 mOhm apart, a fixture
            offset that a difference with respect to the cell's own first value removes)
      Rp    polarization part of the 10-s resistance (R10 - R0.05s), / R_ref (offset-free)
  L3  v     mean C/2 discharge voltage E/Q relative to the reference mean voltage
      k24   rate capability Q_C2 / Q_C24 (capacity lost to polarization at C/2)
  L4  nLi, Cp, Cn   cyclable lithium and electrode capacities (DMA, relative to the dataset median
            of first RPTs)
A matched pair is non-equivalent at level k when max_j |d feature_j| / s_j > 1 over the features
up to level k, with noise-aware tolerances s_j = max(nominal_j, 3 sqrt(2) sigma_j) and sigma_j
the measurement uncertainty of feature j: the interpolation-residual estimator of the point-to-
point noise and, for the degradation-mode quantities, the larger of that estimate and the median
block-bootstrap standard deviation of the electrode-balance fit (which also captures the
fit-to-fit variability that persists along a trajectory).

Primary comparison (complete case): the levels L2, L3 and L4 are compared on the same matched
observations, those for which every feature of L4 is available for both states. Some reference
tests lack a usable 50 % SoC pulse (dR and Rp missing); a missing measurement is never counted as
evidence of equivalence in the primary analysis. Sensitivity analyses: all available observations
(missing features ignored, i.e. counted as within tolerance), logical bounds of the share over the
undetermined observations (incomplete observations that do not exceed any available tolerance
counted as equivalent or as non-equivalent: missing-data bounds, not confidence intervals), equal
weight per physical cell pair, exclusion of the group-5 states from the knee onset onward, and
exclusion of group 5.

Dependence: pairs share cells; 95 % confidence intervals use the vertex (cell) bootstrap with
N_BOOT resamples; the shares of all levels and their differences (paired gains) are evaluated on
the same resamples. Observation weighting gives each matched observation equal weight; cell-pair
weighting gives each physical cell pair equal total weight, divided equally among its matched
observations.
Evidence type: experimental (L2, L3) and experimentally derived (L4, model-based DMA).

Outputs (Results/oxford): state_features.csv, state_pairs.csv (with the flags ``complete``,
         ``g5_from_onset`` and ``has_g5``), state_ambiguity_summary.csv (primary, complete case),
         state_ambiguity_gains.csv (paired gains), state_ambiguity_sensitivity.csv,
         state_missing_resistance.csv, state_ambiguity.json
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.analysis.knee import detect_knee  # noqa: E402
from epepd.config import DATA_METADATA, DATA_PROCESSED, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.stats import percentile_ci, vertex_bootstrap_multi  # noqa: E402

OUT = RESULTS / "oxford"
DELTAS = (0.0025, 0.005, 0.01, 0.02)
LEVELS = {"L2": ["dR", "Rp"], "L3": ["v", "k24"], "L4": ["nLi", "Cp", "Cn"]}
NOMINAL = {"dR": 0.05, "Rp": 0.05, "v": 0.005, "k24": 0.005, "nLi": 0.01, "Cp": 0.01, "Cn": 0.01}
NOISE_MULT = 3.0
PERIOD_PAIRS = {frozenset((1, 3)), frozenset((2, 4)), frozenset((7, 8)), frozenset((9, 10))}
N_BOOT = 2000


def interpolation_noise(st: pd.DataFrame, col: str, x: str = "EFC") -> float:
    z = []
    for _, g in st.groupby("cell_id"):
        g = g.dropna(subset=[col, x]).sort_values(x)
        if len(g) < 3:
            continue
        xv, y = g[x].to_numpy(float), g[col].to_numpy(float)
        dx = xv[2:] - xv[:-2]
        ok = dx > 0
        w = np.where(ok, (xv[1:-1] - xv[:-2]) / np.where(ok, dx, 1.0), 0.5)
        d = y[1:-1] - ((1 - w) * y[:-2] + w * y[2:])
        z.append((d / np.sqrt(1 + w ** 2 + (1 - w) ** 2))[ok])
    z = np.concatenate(z)
    return float(1.4826 * np.median(np.abs(z - np.median(z))))


def build_states() -> tuple[pd.DataFrame, dict]:
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    key = ["cell_id", "file_label", "anchor_seg"]
    st = rpt[rpt.valid & (rpt.rpt_type == "full")].merge(
        dmaf[key + ["n_Li_rel", "C_p_rel", "C_n_rel", "LLI", "LAM_PE", "LAM_NE", "rmse_mV"]], on=key, how="inner")
    st = st.sort_values(["cell_id", "t_days"]).reset_index(drop=True)
    R_ref = refs["R_ref_Ohm"]
    first_R = rpt[rpt.valid & rpt.R50.notna()].sort_values("t_days").groupby("cell_id").R50.first()
    st["dR"] = (st.R50 - st.cell_id.map(first_R)) / R_ref
    st["Rp"] = (st.R10_dis_50 - st.R0_dis_50) / R_ref
    st["v"] = (st.E_C2 / st.Q_C2) / (refs["E_ref_Wh"] / refs["Q_ref_Ah"])
    st["k24"] = st.Q_C2 / st.Q_C24_dis
    st["nLi"], st["Cp"], st["Cn"] = st.n_Li_rel, st.C_p_rel, st.C_n_rel
    return st, refs


def design(ga: int, gb: int) -> str:
    if ga == gb:
        return "same group"
    return "period" if frozenset((ga, gb)) in PERIOD_PAIRS else "cross"


def knee_onset_days() -> dict:
    """Time (days) of the knee onset of every cell with a knee (same rule as stage 13: capacity
    against EFC, or against time for the storage group)."""
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    v = rpt[rpt.valid & rpt.q.notna()]
    out = {}
    for cid, g in v.groupby("cell_id"):
        g = g.sort_values("t_days")
        xname = "t_days" if int(g.group.iloc[0]) == 6 else "EFC"
        k = detect_knee(g[xname], g.q)
        if k.has_knee:
            out[cid] = float(np.interp(k.knee_onset, g[xname], g.t_days))
    return out


def pair_shares(M: pd.DataFrame, cols: list, w0: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted shares of observations with ``col > 1`` (base weights ``w0`` times resampling
    weights ``w``)."""
    ww = w0 * w
    s = ww.sum()
    if s <= 0:
        return np.full(len(cols), np.nan)
    return np.array([np.sum(ww * (M[c].to_numpy() > 1)) / s for c in cols])


def cell_pair_weights(M: pd.DataFrame) -> np.ndarray:
    """Equal total weight per physical cell pair, divided equally among its observations."""
    key = pd.Series([" | ".join(sorted((a, b))) for a, b in zip(M.cell_a, M.cell_b)], index=M.index)
    return 1.0 / key.map(key.value_counts()).to_numpy(float)


def level_summary(M: pd.DataFrame, gen, analysis: str, delta: float, des: str) -> tuple[list, list]:
    """Shares of non-equivalent observations at L2-L4 (observation- and cell-pair-weighted), with
    vertex-bootstrap intervals, and the paired gains, all from the same resamples."""
    levs = list(LEVELS)
    cols = [f"Dz_{lev}" for lev in levs]
    wo = np.ones(len(M))
    wc = cell_pair_weights(M)
    est_o, est_c = pair_shares(M, cols, wo, np.ones(len(M))), pair_shares(M, cols, wc, np.ones(len(M)))
    B = vertex_bootstrap_multi(M, lambda d, w: np.r_[pair_shares(d, cols, wo, w), pair_shares(d, cols, wc, w)],
                               N_BOOT, gen)
    k = len(levs)
    n_cp = len({" | ".join(sorted((a, b))) for a, b in zip(M.cell_a, M.cell_b)})
    rows, gains = [], []
    for n, lev in enumerate(levs):
        lo, hi = percentile_ci(B[:, n])
        clo, chi = percentile_ci(B[:, k + n])
        rows.append(dict(analysis=analysis, delta=delta, design=des, level=lev, n_pairs=len(M), n_cell_pairs=n_cp,
                         n_cells=len(set(M.cell_a) | set(M.cell_b)), n_nonequivalent=int((M[cols[n]] > 1).sum()),
                         frac_nonequivalent=float(est_o[n]), ci_lo=lo, ci_hi=hi, frac_cell_pair_weighted=float(est_c[n]),
                         ci_cell_pair_lo=clo, ci_cell_pair_hi=chi, median_Dz=float(M[cols[n]].median()),
                         n_boot=N_BOOT))
    for a, b in ((1, 0), (2, 1), (2, 0)):
        for wname, off, est in (("observation", 0, est_o), ("cell pair", k, est_c)):
            d = B[:, off + a] - B[:, off + b]
            lo, hi = percentile_ci(d)
            ok = np.isfinite(d)
            gains.append(dict(analysis=analysis, delta=delta, design=des, gain=f"{levs[a]} - {levs[b]}",
                              weighting=wname, n_pairs=len(M), n_cell_pairs=n_cp, estimate=float(est[a] - est[b]),
                              ci_lo=lo, ci_hi=hi, p_le0=float(np.mean(d[ok] <= 0)) if ok.any() else np.nan,
                              n_boot=N_BOOT))
    return rows, gains


def missing_resistance(st: pd.DataFrame) -> pd.DataFrame:
    """States without a usable 50 % SoC pulse: when in the life of the cell they occur."""
    rows = []
    for cid, g in st.groupby("cell_id"):
        g = g.sort_values("t_days").reset_index(drop=True)
        for n, r in g.iterrows():
            if np.isfinite(r.dR) and np.isfinite(r.Rp):
                continue
            kind = ("beginning of life (first state of the cell)" if n == 0 else
                    "final reference test of the cell" if n == len(g) - 1 else "intermediate test")
            rows.append(dict(cell_id=cid, group=int(r.group), t_days=float(r.t_days), q=float(r.q), kind=kind,
                             n_pulses=int(r.n_pulses) if "n_pulses" in g and np.isfinite(r.n_pulses) else np.nan))
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    st, refs = build_states()
    feats = [f for v in LEVELS.values() for f in v]
    sig = {f: interpolation_noise(st, f) for f in feats + ["q"]}
    boot = pd.read_csv(OUT / "dma_bootstrap.csv")
    sig_boot = {"nLi": float(boot.n_Li_sd_rel.median()), "Cp": float(boot.C_p_sd_rel.median()),
                "Cn": float(boot.C_n_sd_rel.median())}
    for f, s in sig_boot.items():
        sig[f] = max(sig[f], s)
    tol = {f: max(NOMINAL[f], NOISE_MULT * np.sqrt(2) * sig[f]) for f in feats}
    st.to_csv(OUT / "state_features.csv", index=False)
    recs = st[["cell_id", "group", "t_days", "EFC", "q"] + feats].to_dict("records")
    rows = []
    for a, b in combinations(recs, 2):
        if a["cell_id"] == b["cell_id"] or abs(a["q"] - b["q"]) > max(DELTAS):
            continue
        r = dict(cell_a=a["cell_id"], cell_b=b["cell_id"], group_a=a["group"], group_b=b["group"],
                 t_a=a["t_days"], t_b=b["t_days"], q_a=a["q"], dq=a["q"] - b["q"], design=design(a["group"], b["group"]))
        for f in feats:
            r[f"d_{f}"] = a[f] - b[f]
            r[f"z_{f}"] = abs(a[f] - b[f]) / tol[f]
        cum = []
        for lev, fl in LEVELS.items():
            cum += fl
            z = np.array([r[f"z_{f}"] for f in cum], float)
            r[f"Dz_{lev}"] = float(np.nanmax(z)) if np.isfinite(z).any() else np.nan
        rows.append(r)
    P = pd.DataFrame(rows)
    zc = [f"z_{f}" for f in feats]
    P["complete"] = np.isfinite(P[zc].to_numpy(float)).all(axis=1)
    onset = knee_onset_days()
    after = lambda c, t: c in onset and t >= onset[c] - 1e-9
    P["g5_from_onset"] = [after(a, ta) or after(b, tb) for a, ta, b, tb in zip(P.cell_a, P.t_a, P.cell_b, P.t_b)]
    P["has_g5"] = (P.group_a == 5) | (P.group_b == 5)
    P.to_csv(OUT / "state_pairs.csv", index=False)
    designs = ("all", "same group", "period", "cross")
    sel = lambda D, delta, des: D[(D.dq.abs() <= delta) & ((D.design == des) if des != "all" else True)].reset_index(drop=True)

    # primary: complete case, every delta and design
    gen = rng("oxford_state_vertex_bootstrap")
    out, gains = [], []
    PC = P[P.complete]
    for delta in DELTAS:
        for des in designs:
            M = sel(PC, delta, des)
            if len(M) < 3:
                continue
            r, g = level_summary(M, gen, "complete case", delta, des)
            out += r
            gains += g
            for f in feats:
                out.append(dict(analysis="complete case", delta=delta, design=des, level=f"feature {f}", n_pairs=len(M),
                                n_cells=len(set(M.cell_a) | set(M.cell_b)), n_nonequivalent=int((M[f"z_{f}"] > 1).sum()),
                                frac_nonequivalent=float((M[f"z_{f}"] > 1).mean()), ci_lo=np.nan, ci_hi=np.nan,
                                median_Dz=float(M[f"z_{f}"].median()), median_abs_diff=float(M[f"d_{f}"].abs().median()),
                                max_abs_diff=float(M[f"d_{f}"].abs().max())))
    S = pd.DataFrame(out)
    S.to_csv(OUT / "state_ambiguity_summary.csv", index=False)

    # sensitivity analyses
    sens, sgains = [], []
    subsets = (("all available observations", P, DELTAS),
               ("complete case, without group-5 states from the knee onset", PC[~PC.g5_from_onset], DELTAS[:1]),
               ("complete case, without group 5", PC[~PC.has_g5], DELTAS[:1]))
    for name, D, deltas in subsets:
        g_ = rng(f"oxford_state_vertex_bootstrap {name}")
        for delta in deltas:
            for des in designs:
                M = sel(D, delta, des)
                if len(M) >= 3:
                    r, g = level_summary(M, g_, name, delta, des)
                    sens += r
                    sgains += g
    # logical bounds over the observations with a missing feature (all observations)
    for delta in DELTAS:
        for des in designs:
            M = sel(P, delta, des)
            if len(M) < 3:
                continue
            cum = []
            for lev, fl in LEVELS.items():
                cum += fl
                z = M[[f"z_{f}" for f in cum]].to_numpy(float)
                exceed = np.nanmax(np.where(np.isfinite(z), z, -np.inf), axis=1) > 1
                incomplete = ~np.isfinite(z).all(axis=1)
                und = incomplete & ~exceed
                wc = cell_pair_weights(M)
                sens.append(dict(analysis="logical bounds (missing-data bounds, not confidence intervals)",
                                 delta=delta, design=des, level=lev, n_pairs=len(M), n_incomplete=int(incomplete.sum()),
                                 n_incomplete_exceeding=int((incomplete & exceed).sum()), n_undetermined=int(und.sum()),
                                 n_nonequivalent=int(exceed.sum()), frac_lower=float(exceed.mean()),
                                 frac_upper=float((exceed | und).mean()),
                                 frac_cell_pair_lower=float(np.sum(wc * exceed) / wc.sum()),
                                 frac_cell_pair_upper=float(np.sum(wc * (exceed | und)) / wc.sum())))
    pd.DataFrame(sens).to_csv(OUT / "state_ambiguity_sensitivity.csv", index=False)
    pd.DataFrame(gains + sgains).to_csv(OUT / "state_ambiguity_gains.csv", index=False)
    MR = missing_resistance(st)
    MR.to_csv(OUT / "state_missing_resistance.csv", index=False)
    print("states without a usable 50 % SoC pulse:", len(MR), MR.kind.value_counts().to_dict())
    print(MR.groupby("group").size().to_dict())
    print(pd.DataFrame(gains).query("delta == 0.0025").round(4).to_string())
    # share of between-state variance that q does not explain (leave-one-cell-out R^2, quadratic in q)
    r2 = {}
    for f in feats:
        d = st.dropna(subset=[f, "q"])
        pred = np.full(len(d), np.nan)
        for c in d.cell_id.unique():
            tr, te = (d.cell_id != c).to_numpy(), (d.cell_id == c).to_numpy()
            pc = np.polyfit(d.q[tr], d[f][tr], 2)
            pred[te] = np.polyval(pc, d.q[te])
        y = d[f].to_numpy()
        r2[f] = float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    summary = dict(n_states=len(st), n_cells=int(st.cell_id.nunique()), noise_sd=sig, tolerances=tol, nominal=NOMINAL,
                   noise_multiplier=NOISE_MULT, loco_r2_on_q=r2, levels=LEVELS, n_boot=N_BOOT,
                   primary_analysis="complete case: observations with every L4 feature available for both states",
                   knee_onset_days=onset, n_states_missing_resistance=int(len(MR)))
    (OUT / "state_ambiguity.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("n_states", "n_cells", "noise_sd", "tolerances", "loco_r2_on_q")}, indent=1))
    print(S[S.level.str.startswith("L")].round(3).to_string())


if __name__ == "__main__":
    main()
