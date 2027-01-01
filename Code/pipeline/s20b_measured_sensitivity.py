"""Stage 20b - Oxford: sensitivity of the measured equivalence horizons to the resistance offset,
the state of charge of the pulse test and group 5; reconciliation of the group-5 crossing times.

Evidence type: experimental (measured trajectories of stage 6), re-analyzed under alternative but
defensible treatments of the resistance channel. No model is involved.

Resistance clusters. The ohmic (0.05-s) resistance of the first pulse test of each cell falls into
two clusters about 21 mOhm apart (resistance_clusters.csv), while the polarization part of cells
tested in the same campaign part is similar. The clusters coincide with whole protocol groups (G2,
G5, G6, G10) and one cell of G4 (C19). Their cause is not documented in the dataset; a test-fixture
or contact resistance and a difference between cell batches are both compatible with the data.
Within single cells the ohmic resistance also changes in non-monotonic steps (G4-C19, G10-C02),
which suggests that the series resistance of the test set-up was not constant.

Variants of the resistance channel r (C/2 capacity and energy unchanged):
  measured            r = R50 / R_ref (the analysis of stages 6 and 12; reference)
  same cluster        measured r, pairs of cells from the same cluster only (absolute divergence)
  centered             r - r(first pulse test of the cell): removes a constant offset per cell but
                      also every genuine difference in resistance growth before the first pulse
                      test, which for several cells took place weeks after the beginning of life
  ohmic part frozen   r = (R50 - R0 + R0(first pulse test)) / R_ref: removes later steps of the
                      ohmic resistance, together with any genuine ohmic growth (incremental)
  50 % SoC interpolated  R50 interpolated linearly to 50 % SoC from the pulses at the measured
                      SoC of the 20, 50 and 80 % pulse tests (the 50 % pulse of the third campaign
                      part was applied at about 54 % SoC and the G5 pulses at 42-58 % SoC); a
                      first-order correction that assumes R(SoC) is linear between pulse SoCs
  without group 5     measured r, pairs without a G5 cell (G5 reaches a knee)
Excluding the third campaign part is not used as an SoC test because it also removes protocol
groups (G7-G10).

For every variant: Kaplan-Meier S(100 d), S(200 d) and the restricted mean horizon over 200 d at
eps = 1 (inf-norm, delta = 0.25 pp, equal weight per cell pair) for the replicate, same-protocol
(shifted origin) and same-duty (other period) designs, with 95 % vertex-bootstrap intervals
(B = N_BOOT, stream per variant) and Turnbull bounds. The authoritative measured estimates and
intervals are those of stage 12 (horizon_summary.csv); the reference rows here repeat its point
estimates.

Group-5 crossings (g5_crossings.csv): the incremental crossing of eps = 1 of each G5 pair in days
since the common origin (stage 6, interpolated, with the bracketing tests), the corresponding
absolute day and EFC, and the post-knee analysis of stage 20 (crossing interpolated on the EFC axis),
relative to the earlier knee onset of the two cells. Crossings are interval-censored between tests.

Outputs (Results/oxford): horizon_sensitivity.csv, resistance_clusters.csv, pulse_soc_summary.csv,
         g5_crossings.csv, horizon_sensitivity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s06_oxford_matched_health as s06  # noqa: E402
import s12_oxford_horizons as s12  # noqa: E402
from epepd.analysis.resistance import first_pulse_tests  # noqa: E402
from epepd.config import DATA_METADATA, DATA_PROCESSED, RESULTS, ensure_dirs, rng  # noqa: E402

OUT = RESULTS / "oxford"
DELTA = 0.0025
EPS = 1.0
DESIGNS = ("replicate", "shifted", "period")
STEP_MOHM = 5.0


def resistance_table(rpt: pd.DataFrame) -> pd.DataFrame:
    """First pulse test, cluster and within-cell steps of the ohmic resistance of every cell."""
    fp = first_pulse_tests(rpt)
    rows = []
    for cid, g in rpt[rpt.valid].dropna(subset=["R0_dis_50"]).sort_values("t_days").groupby("cell_id"):
        r0 = g.R0_dis_50.to_numpy() * 1e3
        rp = (g.R10_dis_50 - g.R0_dis_50).to_numpy() * 1e3
        d = np.diff(r0)
        rows.append(dict(cell_id=cid, n_pulse_tests=len(g), R0_last_mOhm=float(r0[-1]),
                         dR0_total_mOhm=float(r0[-1] - r0[0]), dRp_total_mOhm=float(rp[-1] - rp[0]),
                         max_step_up_mOhm=float(d.max()) if len(d) else np.nan,
                         max_step_down_mOhm=float(d.min()) if len(d) else np.nan,
                         n_steps_above_5_mOhm=int(np.sum(np.abs(d) > STEP_MOHM)),
                         n_decreases_above_2_mOhm=int(np.sum(d < -2.0))))
    T = fp.merge(pd.DataFrame(rows), on="cell_id")
    for c in ("R0_first", "R50_first", "Rp_first"):
        T[f"{c}_mOhm"] = T.pop(c) * 1e3
    return T


def pulse_soc_summary(rpt: pd.DataFrame) -> pd.DataFrame:
    v = rpt[rpt.valid & rpt.soc_dis_50.notna()]
    rows = []
    groups = [((int(p),), g) for p, g in v.groupby("part")] + [((int(p), int(q)), g) for (p, q), g in
                                                               v.groupby(["part", "group"])]
    for keys, g in groups:
        key = dict(part=keys[0], group=keys[1] if len(keys) > 1 else "all")
        for col in ("soc_dis_20", "soc_dis_50", "soc_dis_80"):
            x = g[col].dropna()
            key.update({f"{col}_n": len(x), f"{col}_min": x.min(), f"{col}_median": x.median(), f"{col}_max": x.max()})
        rows.append(key)
    return pd.DataFrame(rows)


def r_variants(rpt: pd.DataFrame, fp: pd.DataFrame, R_ref: float) -> dict:
    """Trajectory tables with alternative resistance channels."""
    first = fp.set_index("cell_id")
    out = {"centred": rpt.copy(), "ohmic part frozen": rpt.copy(), "50 % SoC interpolated": rpt.copy()}
    c = out["centred"]
    c["r"] = c.r - c.cell_id.map(first.R50_first) / R_ref
    f = out["ohmic part frozen"]
    f["r"] = (f.R50 - f.R0_dis_50 + f.cell_id.map(first.R0_first)) / R_ref
    s = out["50 % SoC interpolated"]
    R = []
    for row in s[["soc_dis_20", "soc_dis_50", "soc_dis_80", "R10_dis_20", "R10_dis_50", "R10_dis_80", "R50"]].itertuples(index=False):
        x = np.array([row.soc_dis_20, row.soc_dis_50, row.soc_dis_80], float)
        y = np.array([row.R10_dis_20, row.R10_dis_50, row.R10_dis_80], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 2 and np.isfinite(row.soc_dis_50):
            o = np.argsort(x[ok])
            R.append(float(np.interp(0.5, x[ok][o], y[ok][o])))
        else:
            R.append(float(row.R50))
    s["r"] = np.array(R) / R_ref
    return out


def summarise_variant(P: pd.DataFrame, variant: str, gen) -> list:
    rows = []
    for des in DESIGNS:
        d = P[(P.design == des) & (P.norm == "inf")].reset_index(drop=True)
        if len(d) < 3:
            continue
        for kind in ("inc", "abs"):
            res, _ = s12.summarise(d, kind, EPS, gen)
            rows.append(dict(variant=variant, design=des, kind=kind, **res))
    return rows


def g5_crossings(P: pd.DataFrame, rpt: pd.DataFrame) -> pd.DataFrame:
    knees = pd.read_csv(OUT / "knee_analysis.csv").set_index("cell_id")
    summ = pd.read_csv(RESULTS / "postknee" / "g5_pair_summary.csv")
    r = P[(P.design == "replicate") & (P.norm == "inf") & (P.group_a == 5) & (P.group_b == 5)]
    cells = {c: g.sort_values("t_days") for c, g in rpt[rpt.group == 5].groupby("cell_id")}
    efc = lambda c, t: float(np.interp(t, cells[c].t_days, cells[c].EFC))
    rows = []
    for x in r.itertuples():
        a, b = x.cell_a, x.cell_b
        early = a if knees.loc[a, "knee_onset"] <= knees.loc[b, "knee_onset"] else b
        t0 = 0.5 * (x.t0_a + x.t0_b)
        tc, tl, tu = (t0 + getattr(x, k) for k in ("Tinc_1", "TLinc_1", "TUinc_1"))
        mefc = lambda t: 0.5 * (efc(a, t) + efc(b, t))
        s = summ[(summ.cell_a == a) & (summ.cell_b == b)].iloc[0]
        rows.append(dict(cell_a=a, cell_b=b, origin_day_a=x.t0_a, origin_day_b=x.t0_b, origin_EFC_a=x.efc0_a,
                         origin_EFC_b=x.efc0_b, event=bool(x.eventinc_1),
                         crossing_days_since_origin=x.Tinc_1, bracket_days_since_origin_lo=x.TLinc_1,
                         bracket_days_since_origin_hi=x.TUinc_1, crossing_day=tc, bracket_day_lo=tl, bracket_day_hi=tu,
                         crossing_EFC_from_days=mefc(tc), bracket_EFC_lo=mefc(tl), bracket_EFC_hi=mefc(tu),
                         crossing_EFC_postknee_analysis=s.EFC_cross_1, earlier_onset_cell=early,
                         onset_day=float(knees.loc[early, "t_at_onset"]), onset_EFC=float(knees.loc[early, "knee_onset"]),
                         crossing_minus_onset_days=tc - float(knees.loc[early, "t_at_onset"]),
                         crossing_minus_onset_EFC_postknee_analysis=s.EFC_cross_1_minus_onset,
                         bracket_minus_onset_EFC_lo=mefc(tl) - float(knees.loc[early, "knee_onset"]),
                         bracket_minus_onset_EFC_hi=mefc(tu) - float(knees.loc[early, "knee_onset"]),
                         Dinc_max_before_onset=s.Dinc_max_before_onset))
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    R_ref = refs["R_ref_Ohm"]
    rpt_all = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    traj = s06.load_trajectories()
    fp = first_pulse_tests(rpt_all)
    RT = resistance_table(rpt_all)
    RT.to_csv(OUT / "resistance_clusters.csv", index=False)
    PS = pulse_soc_summary(rpt_all)
    PS.to_csv(OUT / "pulse_soc_summary.csv", index=False)

    P0 = pd.read_parquet(OUT / f"pairs_{DELTA:g}.parquet")
    P0 = P0[P0.design.isin(DESIGNS)].reset_index(drop=True)
    clus = fp.set_index("cell_id").cluster
    rows = []
    hs = pd.read_csv(OUT / "horizon_summary.csv")
    hs = hs[(hs.norm.astype(str).isin(["inf", "inf.0"])) & (hs.eps == EPS)
            & ((hs.design == "replicate") | np.isclose(hs.delta.fillna(-1), DELTA))]
    for r in hs.itertuples():
        rows.append(dict(variant="measured (stage 12, authoritative)", design=r.design, kind=r.kind,
                         **{k: getattr(r, k) for k in hs.columns if k not in ("design", "kind", "delta", "norm", "eps")}))
    checks = {}
    # same resistance cluster
    same = P0[P0.cell_a.map(clus) == P0.cell_b.map(clus)].reset_index(drop=True)
    rows += summarise_variant(same, "same resistance cluster", rng("horizon_sensitivity same cluster"))
    # without group 5
    nog5 = P0[(P0.group_a != 5) & (P0.group_b != 5)].reset_index(drop=True)
    rows += summarise_variant(nog5, "without group 5", rng("horizon_sensitivity without G5"))
    # resistance-channel variants: rebuild the pairs from the modified trajectories
    for name, T in r_variants(traj, fp, R_ref).items():
        P = s06.build_pairs(T, DELTA)
        P = P[P.design.isin(DESIGNS)].reset_index(drop=True)
        checks[name] = dict(n_records=int(len(P)), same_records_as_measured=bool(
            len(P) == len(P0) and (P[["cell_a", "cell_b", "i_a", "i_b", "design"]].to_numpy()
                                   == P0[["cell_a", "cell_b", "i_a", "i_b", "design"]].to_numpy()).all()))
        rows += summarise_variant(P, name, rng(f"horizon_sensitivity {name}"))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "horizon_sensitivity.csv", index=False)
    G = g5_crossings(P0, rpt_all[rpt_all.valid])
    G.to_csv(OUT / "g5_crossings.csv", index=False)
    info = dict(delta=DELTA, eps=EPS, n_boot=s12.N_BOOT, record_checks=checks,
                clusters=RT.groupby("cluster").cell_id.apply(list).to_dict(),
                cluster_medians_mOhm=RT.groupby("cluster")[["R0_first_mOhm", "Rp_first_mOhm", "R50_first_mOhm"]]
                .median().to_dict())
    (OUT / "horizon_sensitivity.json").write_text(json.dumps(info, indent=1, default=str))
    pd.set_option("display.width", 250)
    show = ["variant", "design", "kind", "n_records", "n_cell_pairs", "frac_initial_violation", "S100", "S100_ci_lo",
            "S100_ci_hi", "S200", "RMST200", "RMST200_ci_lo", "RMST200_ci_hi", "S200_turnbull_lo", "S200_turnbull_hi"]
    print(S[[c for c in show if c in S]].round(3).to_string())
    print(RT.round(2).to_string())
    print(G.round(2).T.to_string())
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
