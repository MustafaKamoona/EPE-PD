"""Stage 9 - Stanford: electrochemical state ambiguity at matched state of health.

Dataset: 22 documented prismatic NMC/graphite cells (5 Ah) aged for 90 days under 5 calendar and 17
cycling conditions (0, 25, 40 degC); RPTs at days 0, 10, 20, 40 (not all), 70 and 90 with a capacity test
(0.2C CC-CV charge, 1C CC discharge, 2.5-4.2 V) and EIS at 25 degC and 0/25/50/75/100 % SoC.

Every cell follows its own aging condition and no condition is replicated, so the data contain no
common futures of different cells: this stage tests only whether states with matched state of
health are electrochemically equivalent (evidence type: directly experimental). It makes no
statement about prognostic divergence.

State of an RPT (cell c, day d):
  SOH     1C discharge capacity / 1C discharge capacity of the same cell at day 0
  e       1C discharge energy / day-0 energy of the same cell
  R0_s    ohmic resistance (real-axis intercept) at SoC s, relative to the cell's day-0 value
  Rp_s    polarization span Re Z(0.1 Hz) - R0 at SoC s, relative to the cell's day-0 value
Pairs of aged states (day > 0) of different cells with |dSOH| <= delta are "SOH-matched".
A matched pair is impedance-non-equivalent when max_k |d feature_k| / s_k > 1 with the noise-aware
tolerance s_k = max(nominal_k, m * sqrt(2) * sigma_k): nominal scales 5 % (R0) and 10 % (Rp),
m = 3, and sigma_k the measurement noise of feature k, estimated (upper bound) as the pooled
residual SD of per-cell quadratic trends in time. Feature sets: primary, SoC 50 % and 100 %;
sensitivity sets 0/50/100 % (the 0 % SoC spectra show no distinct semicircle, see the data
descriptor), 25/50/75/100 % and all five SoC levels. More features give more opportunities for at
least one feature to exceed its tolerance, so the share of non-equivalent pairs cannot decrease when
features are added; the per-feature exceedances are reported (feature_contributions.csv) to show
which features drive the increase.
A continuous measure of state ambiguity is the leave-one-cell-out R^2 of each feature regressed on
SOH (quadratic): the share of the between-state variance that the SOH does not explain is 1 - R^2.
The fresh states (day 0) give the cell-to-cell spread of new cells as a reference.

Cell set. Cells without an entry in the condition table of the data descriptor (S2, S18, excluded
by the dataset authors) are not used. The primary analysis uses the standard 25 degC spectra
("ACR_t25" files). Cells S5-S7 were characterized with the multi-temperature protocol and have their
25 degC spectra only in the "ACRS_t25" files; a sensitivity variant adds them.

The feature-set sensitivity (19 cells) and the population sensitivity (22 cells, adding S5-S7) are
separate analyses.

Outputs (Results/stanford): states.csv, matched_pairs.csv, noise.csv, soh_explained_variance.csv,
         summary.csv, summary.json (includes the S5-S7 sensitivity variant), summary_with_acrs_cells.csv,
         feature_contributions.csv
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.config import DATA_PROCESSED, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.stats import percentile_ci, vertex_bootstrap  # noqa: E402

OUT = RESULTS / "stanford"
DELTAS = (0.0025, 0.005, 0.01, 0.02)
SOCS = (0, 25, 50, 75, 100)
NOMINAL = {"R0": 0.05, "Rp": 0.10}      # nominal relative tolerance scales of the impedance features
NOISE_MULT = 3.0
FEATURES = [f"{k}_{s}_rel" for k in ("R0", "Rp") for s in SOCS]
_soc = lambda levels: [f"{k}_{s}_rel" for k in ("R0", "Rp") for s in levels]
# order matters for reproducibility: the bootstrap stream is consumed set by set
FEATURE_SETS = {"primary_soc50_100": _soc((50, 100)), "soc0_50_100": _soc((0, 50, 100)),
                "soc25_50_75_100": _soc((25, 50, 75, 100)), "all_five_soc": _soc(SOCS)}
FEATURE_SET_LABELS = {"primary_soc50_100": "50 and 100 % SoC (primary)", "soc0_50_100": "0, 50 and 100 % SoC",
                      "soc25_50_75_100": "25, 50, 75 and 100 % SoC", "all_five_soc": "all five SoC levels"}
N_BOOT = 2000


def noise_sd(st: pd.DataFrame, cols) -> dict:
    """Pooled residual SD of per-cell quadratic trends in time (upper bound of measurement noise)."""
    out = {}
    for f in cols:
        ss, dof = 0.0, 0
        for _, g in st.groupby("cell"):
            g = g.dropna(subset=[f])
            if len(g) >= 4:
                x, y = g.day.to_numpy(float), g[f].to_numpy(float)
                p = np.polyfit(x, y, 2)
                ss += float(np.sum((y - np.polyval(p, x)) ** 2))
                dof += len(g) - 3
        out[f] = float(np.sqrt(ss / dof)) if dof > 0 else np.nan
    return out


def loco_r2(st: pd.DataFrame, f: str) -> float:
    """Leave-one-cell-out R^2 of a quadratic regression of feature f on SOH (aged and fresh states)."""
    d = st.dropna(subset=[f, "SOH"])
    pred = np.full(len(d), np.nan)
    for c in d.cell.unique():
        tr, te = d.cell != c, d.cell == c
        p = np.polyfit(d.SOH[tr], d[f][tr], 2)
        pred[te.to_numpy()] = np.polyval(p, d.SOH[te])
    y = d[f].to_numpy()
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def build_states(include_acrs: bool = False) -> pd.DataFrame:
    """RPT states of the documented cells; ``include_acrs`` adds the 25 degC spectra of the
    multi-temperature series (cells S5-S7, "ACRS_t25" files)."""
    cap = pd.read_csv(DATA_PROCESSED / "stanford_capacity_features.csv")
    eis = pd.read_csv(DATA_PROCESSED / "stanford_eis_features.csv")
    cond = pd.read_csv(DATA_PROCESSED / "stanford_conditions.csv")
    use = eis.member.str.contains("/ACR_t25", regex=False)
    if include_acrs:
        use |= eis.member.str.contains("/ACRS_t25", regex=False)
    e = eis[(eis.T_degC == 25) & use & eis.cell.isin(cond.cell)]   # S2, S18: excluded by the authors
    e = e.groupby(["cell", "day", "soc"], as_index=False)[["R0", "R_span"]].mean()   # identical duplicates
    w = e.pivot_table(index=["cell", "day"], columns="soc", values=["R0", "R_span"])
    w.columns = [f"{'R0' if a == 'R0' else 'Rp'}_{int(s)}" for a, s in w.columns]
    w = w.reset_index()
    cap = cap.sort_values(["cell", "day", "special_file"]).drop_duplicates(["cell", "day"], keep="first")
    st = cap[["cell", "day", "Q_dis", "E_dis", "special_file"]].merge(w, on=["cell", "day"], how="inner")
    base = st[st.day == 0].set_index("cell")
    st = st[st.cell.isin(base.index)].copy()
    st["SOH"] = st.Q_dis / st.cell.map(base.Q_dis)
    st["e"] = st.E_dis / st.cell.map(base.E_dis)
    for c in [c for c in st.columns if c.startswith(("R0_", "Rp_"))]:
        st[f"{c}_rel"] = st[c] / st.cell.map(base[c])
    st = st.merge(cond[["cell", "ageing", "T_degC", "soc_range", "charge", "table_inconsistency"]], on="cell", how="left")
    return st.sort_values(["cell", "day"]).reset_index(drop=True)


def pair_table(st: pd.DataFrame, aged: bool, tol: dict) -> pd.DataFrame:
    S = st[st.day > 0] if aged else st[st.day == 0]
    rows = []
    recs = S.to_dict("records")
    for a, b in combinations(recs, 2):
        if a["cell"] == b["cell"]:
            continue
        r = dict(cell_a=a["cell"], cell_b=b["cell"], day_a=a["day"], day_b=b["day"], dSOH=a["SOH"] - b["SOH"],
                 de=a["e"] - b["e"], same_mode=a["ageing"] == b["ageing"])
        for f in FEATURES:
            r[f"d_{f}"] = a[f] - b[f]
        for name, feats in FEATURE_SETS.items():
            z = np.array([abs(r[f"d_{f}"]) / tol[f] for f in feats], float)
            r[f"Dz_{name}"] = float(np.nanmax(z)) if np.isfinite(z).any() else np.nan
            r[f"argmax_{name}"] = feats[int(np.nanargmax(z))] if np.isfinite(z).any() else ""
        # absolute (not day-0 normalized) differences for the 50 % SoC features [relative to the mean]
        for f in ("R0_50", "Rp_50"):
            r[f"d_{f}_abs_rel"] = (a[f] - b[f]) / (0.5 * (a[f] + b[f]))
        rows.append(r)
    return pd.DataFrame(rows)


def analyse(st: pd.DataFrame, seed_name: str) -> dict:
    """Noise, tolerances, explained variance, matched pairs and the non-equivalence summary of a state set."""
    sig = noise_sd(st, ["SOH"] + FEATURES)
    tol = {f: max(NOMINAL["R0" if f.startswith("R0") else "Rp"], NOISE_MULT * np.sqrt(2) * sig[f]) for f in FEATURES}
    r2 = pd.DataFrame([dict(feature=f, loco_r2_on_soh=loco_r2(st, f)) for f in FEATURES + ["e"]])
    P = pair_table(st, aged=True, tol=tol)
    F = pair_table(st, aged=False, tol=tol)
    gen = rng(seed_name)
    rows = []
    for name in FEATURE_SETS:
        col = f"Dz_{name}"
        for delta in DELTAS:
            M_all = P[P.dSOH.abs() <= delta].reset_index(drop=True)
            if len(M_all) == 0:
                continue
            # complete case: a pair enters only if every feature of the set is measured in both states, so a
            # missing measurement is never counted as equivalence; logical bounds over the incomplete pairs
            # (lower: none of the undetermined pairs non-equivalent; upper: all of them) are reported alongside
            dfe = M_all[[f"d_{f}" for f in FEATURE_SETS[name]]].to_numpy(float)
            complete = np.isfinite(dfe).all(axis=1)
            M = M_all[complete].reset_index(drop=True)
            n_inc = int((~complete).sum())
            n_inc_exc = int((M_all.loc[~complete, col] > 1).sum())
            frac = float((M[col] > 1).mean())
            stat = lambda d, w, c=col: float(np.sum(w * (d[c].to_numpy() > 1)) / np.sum(w)) if np.sum(w) > 0 else np.nan
            bs = vertex_bootstrap(M, stat, N_BOOT, gen)
            lo, hi = percentile_ci(bs)
            k_c = int((M[col] > 1).sum())
            rows.append(dict(feature_set=name, label=FEATURE_SET_LABELS[name], n_features=len(FEATURE_SETS[name]),
                             delta=delta, n_pairs=len(M), n_cells=len(set(M.cell_a) | set(M.cell_b)),
                             n_nonequivalent=k_c, n_incomplete=n_inc, n_incomplete_exceeding=n_inc_exc,
                             n_pairs_available=len(M_all), frac_lower=(k_c + n_inc_exc) / len(M_all),
                             frac_upper=(k_c + n_inc) / len(M_all),
                             frac_nonequivalent=frac, ci_lo=lo, ci_hi=hi,
                             median_Dz=float(M[col].median()), q90_Dz=float(M[col].quantile(0.9)),
                             median_abs_dR0_50=float(M["d_R0_50_rel"].abs().median()),
                             median_abs_dRp_50=float(M["d_Rp_50_rel"].abs().median()),
                             max_abs_dRp_50=float(M["d_Rp_50_rel"].abs().max()),
                             frac_mixed_mode=float((~M.same_mode).mean()),
                             top_driver=M[f"argmax_{name}"][M[col] > 1].value_counts().idxmax() if (M[col] > 1).any() else ""))
    S = pd.DataFrame(rows)
    fresh = dict(n_pairs=len(F), cv_R0_50=float(st[st.day == 0].R0_50.std() / st[st.day == 0].R0_50.mean()),
                 cv_Rp_50=float(st[st.day == 0].Rp_50.std() / st[st.day == 0].Rp_50.mean()),
                 cv_Q=float(st[st.day == 0].Q_dis.std() / st[st.day == 0].Q_dis.mean()),
                 median_abs_rel_dR0_50=float(F.d_R0_50_abs_rel.abs().median()),
                 median_abs_rel_dRp_50=float(F.d_Rp_50_abs_rel.abs().median()))
    return dict(sig=sig, tol=tol, r2=r2, P=P, S=S, fresh=fresh, C=feature_contributions(P, tol))


def feature_contributions(P: pd.DataFrame, tol: dict, delta: float = DELTAS[0]) -> pd.DataFrame:
    """Per feature (matched pairs, |dSOH| <= delta): tolerance, share of pairs exceeding it, pairs in
    which it is the only feature of the five-level set to exceed, and the five-level share without it."""
    M = P[P.dSOH.abs() <= delta]
    Z = pd.DataFrame({f: M[f"d_{f}"].abs() / tol[f] for f in FEATURES})
    exceed = Z > 1
    union = exceed.any(axis=1)
    rows = []
    for f in FEATURES:
        others = exceed.drop(columns=f).any(axis=1)
        rows.append(dict(feature=f, delta=delta, n_pairs=len(M), tolerance=tol[f], n_missing=int(Z[f].isna().sum()),
                         n_exceed=int(exceed[f].sum()), frac_exceed=float(exceed[f].mean()),
                         n_only_exceeding=int((exceed[f] & ~others).sum()),
                         frac_nonequivalent_all_five_without=float(others.mean()),
                         frac_nonequivalent_all_five=float(union.mean())))
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    st = build_states()
    st.to_csv(OUT / "states.csv", index=False)
    A = analyse(st, "stanford_vertex_bootstrap")
    sig, tol, r2, S, fresh = A["sig"], A["tol"], A["r2"], A["S"], A["fresh"]
    pd.DataFrame([dict(feature=f, noise_sd=sig[f], tolerance=tol.get(f, np.nan)) for f in sig]).to_csv(
        OUT / "noise.csv", index=False)
    r2.to_csv(OUT / "soh_explained_variance.csv", index=False)
    A["P"].to_csv(OUT / "matched_pairs.csv", index=False)
    S.to_csv(OUT / "summary.csv", index=False)
    A["C"].to_csv(OUT / "feature_contributions.csv", index=False)
    # sensitivity: add the cells characterized with the multi-temperature protocol (S5-S7)
    st_x = build_states(include_acrs=True)
    B = analyse(st_x, "stanford_vertex_bootstrap_acrs")
    B["S"].to_csv(OUT / "summary_with_acrs_cells.csv", index=False)
    sens = dict(cells_added=sorted(set(st_x.cell) - set(st.cell)), n_cells=int(st_x.cell.nunique()),
                n_states=int(len(st_x)), loco_r2=B["r2"].set_index("feature").loco_r2_on_soh.to_dict(),
                by_delta=B["S"].to_dict("records"))
    (OUT / "summary.json").write_text(json.dumps(dict(n_cells=int(st.cell.nunique()), n_states=int(len(st)),
                                                      cells=sorted(st.cell.unique()),
                                                      nominal_scales=NOMINAL, noise_multiplier=NOISE_MULT,
                                                      tolerances=tol, noise_sd=sig, fresh_reference=fresh,
                                                      loco_r2=r2.set_index("feature").loco_r2_on_soh.to_dict(),
                                                      by_delta=S.to_dict("records"),
                                                      sensitivity_with_acrs_cells=sens), indent=1))
    print(st.groupby("day").agg(n=("cell", "size"), SOH_min=("SOH", "min"), SOH_max=("SOH", "max")).to_string())
    print("cells:", sorted(st.cell.unique()))
    print("noise SD:", {k: round(v, 4) for k, v in sig.items()})
    print("tolerances:", {k: round(v, 4) for k, v in tol.items()})
    print(r2.round(3).to_string())
    print(S.round(4).to_string())
    print("fresh-cell reference:", {k: round(v, 4) for k, v in fresh.items()})
    print(f"sensitivity, adding {sens['cells_added']} ({sens['n_cells']} cells):")
    print(B["S"][["feature_set", "delta", "n_pairs", "n_cells", "frac_nonequivalent", "ci_lo", "ci_hi"]].round(4).to_string())


if __name__ == "__main__":
    main()
