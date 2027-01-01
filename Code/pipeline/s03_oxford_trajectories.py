"""Stage 3 - Oxford: assemble per-cell RPT trajectories, quality control and repeatability.

Inputs : Data/Processed/oxford_{rpt_raw,pulses,files,cycles}.parquet (stage 1)
Outputs: Data/Processed/oxford_rpt.parquet       one row per detected RPT with time, throughput,
                                                  capacity, energy, pulse resistances and QC flags
         Data/Processed/oxford_cycles_clean.parquet  profile-cycle capacities with elapsed time
         Data/Metadata/oxford_reference_values.json  dataset reference values and repeatability
         Data/Metadata/oxford_rpt_qc.csv             QC decisions for every detected RPT
         Data/Metadata/oxford_repeatability_pairs.csv near-duplicate RPT pairs used for repeatability

Definitions
-----------
t_days   elapsed test time since the start of the first record of the cell (sum of the elapsed
         times of earlier records; gaps between records are not documented and are not added)
EFC      equivalent full cycles = total charge throughput / (2 x 3.0 Ah)
Q_C2     C/2 discharge capacity (CC to 2.5 V after CC-CV charge and >= 50 min rest) [Ah]
E_C2     C/2 discharge energy [Wh]
R50      10-s resistance of the -1.5 A, 36-s discharge pulse at 50 % SoC (SoC set relative to the
         C/2 capacity of the same RPT; 53.5 % in Part 3, where the SoC adjustment of Parts 1-2 was
         kept although the 10 A pulse was removed) [Ohm]

Quality control of an RPT (all must hold for ``valid``):
  has_C2           a C/2 capacity test was found
  full_charge      the rest before the capacity test ended at >= 4.10 V (the CC-CV charge was
                   complete; in strongly aged Group 5 cells the time-limited charge is not)
  c2_gap_ok        full RPTs: the C/24 test starts 200-600 min after the capacity test
  not duplicate    > 0.5 d after the previous RPT of the cell
  no outlier       robust z-score of the capacity second difference <= 8
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.config import DATA_METADATA, DATA_PROCESSED, ensure_dirs  # noqa: E402
from epepd.data.oxford import GROUPS, NOMINAL_CAPACITY_AH  # noqa: E402

REPEAT_MAX_DAYS = 7.0       # RPT pairs closer than this are used to estimate measurement repeatability
REPEAT_MAX_DEFC = 5.0       # ... and with less than this many equivalent full cycles in between


def interpolation_noise(rpt: pd.DataFrame, cols: dict[str, str], x: str = "EFC") -> dict:
    """Measurement noise from the residual of every RPT value with respect to the straight line
    through its two neighbors (valid RPTs of the same cell, ordered in ``x``).

    For independent noise of SD sigma, the residual d_i = y_i - [(1-w) y_{i-1} + w y_{i+1}] with
    w = (x_i - x_{i-1}) / (x_{i+1} - x_{i-1}) has SD sigma * sqrt(1 + w^2 + (1-w)^2); the pooled
    robust estimate is 1.4826 * MAD of the standardized residuals. Curvature of the trajectories
    adds to the residuals, so the estimate is conservative (an upper bound)."""
    out = {}
    for k, c in cols.items():
        z = []
        for _, g in rpt[rpt.valid].groupby("cell_id"):
            g = g.dropna(subset=[c, x]).sort_values(x)
            if len(g) < 3:
                continue
            xv, y = g[x].to_numpy(float), g[c].to_numpy(float)
            dx = xv[2:] - xv[:-2]
            ok = dx > 0
            w = np.where(ok, (xv[1:-1] - xv[:-2]) / np.where(ok, dx, 1.0), 0.5)
            d = y[1:-1] - ((1 - w) * y[:-2] + w * y[2:])
            z.append((d / np.sqrt(1 + w ** 2 + (1 - w) ** 2))[ok])
        z = np.concatenate(z) if z else np.array([])
        out[k] = dict(n_residuals=int(len(z)), sd_robust=float(1.4826 * np.median(np.abs(z - np.median(z)))) if len(z) else np.nan,
                      sd=float(np.std(z, ddof=1)) if len(z) > 1 else np.nan)
    return out


def pulse_table(pul: pd.DataFrame) -> pd.DataFrame:
    """Valid pulse resistances per RPT, one column per pulse kind and nominal SoC."""
    key = ["cell_id", "file_label", "anchor_seg"]
    p = pul[pul.pulse_valid & pul.pulse_kind.isin(["pulse_dis", "pulse_ch"])].copy()
    p["tag"] = np.where(p.pulse_kind == "pulse_dis", "dis", "ch") + "_" + p.soc_nominal.astype(int).astype(str)
    p = p.sort_values(key + ["t_pulse_min"]).drop_duplicates(key + ["tag"], keep="first")
    out = None
    for col, name in (("R_10s", "R10"), ("R_1s", "R1"), ("R_0.05s", "R0"), ("soc_est", "soc")):
        w = p.pivot_table(index=key, columns="tag", values=col, aggfunc="first")
        w.columns = [f"{name}_{c}" for c in w.columns]
        out = w if out is None else out.join(w, how="outer")
    out = out.join(p.groupby(key).T_pulse.mean().rename("T_pulse"))
    return out.reset_index()


def repeatability(rpt: pd.DataFrame, cols: dict[str, str]) -> tuple[dict, pd.DataFrame]:
    """Repeatability from pairs of valid RPTs of the same cell less than ``REPEAT_MAX_DAYS`` apart.

    Each pair contributes the difference of the normalized quantity; the repeatability SD of a
    single measurement is SD(differences)/sqrt(2). Aging between the two RPTs adds to the
    differences, so the estimate is an upper bound of the measurement repeatability."""
    rows = []
    for cid, g in rpt[rpt.valid].groupby("cell_id"):
        g = g.sort_values("t_days")
        t, efc = g.t_days.to_numpy(), g.EFC.to_numpy()
        for i in range(len(g) - 1):
            if t[i + 1] - t[i] < REPEAT_MAX_DAYS and efc[i + 1] - efc[i] < REPEAT_MAX_DEFC:
                a, b = g.iloc[i], g.iloc[i + 1]
                rec = dict(cell_id=cid, group=int(a.group), file_a=a.file_label, file_b=b.file_label,
                           t_a=a.t_days, dt_days=b.t_days - a.t_days, dEFC=b.EFC - a.EFC,
                           type_a=a.rpt_type, type_b=b.rpt_type)
                for k, c in cols.items():
                    rec[f"d_{k}"] = b[c] - a[c]
                rows.append(rec)
    P = pd.DataFrame(rows)
    summ = {}
    for k in cols:
        d = P[f"d_{k}"].dropna() if len(P) else pd.Series(dtype=float)
        sd = float(d.std(ddof=1)) if len(d) > 1 else np.nan
        mad = float(1.4826 * np.median(np.abs(d - d.median()))) if len(d) > 1 else np.nan
        summ[k] = dict(n_pairs=int(len(d)), n_cells=int(P.loc[d.index, "cell_id"].nunique()) if len(d) else 0,
                       sd_difference=sd, repeatability_sd=sd / np.sqrt(2) if np.isfinite(sd) else np.nan,
                       repeatability_sd_robust=mad / np.sqrt(2) if np.isfinite(mad) else np.nan,
                       mean_difference=float(d.mean()) if len(d) else np.nan)
    return summ, P


def main():
    ensure_dirs()
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt_raw.parquet")
    pul = pd.read_parquet(DATA_PROCESSED / "oxford_pulses.parquet")
    cyc = pd.read_parquet(DATA_PROCESSED / "oxford_cycles.parquet")

    rpt["t_days"] = (rpt.t_offset_min + rpt.t_rpt_min) / 1440.0
    rpt["Ah_cum"] = rpt.Ah_offset + rpt.Ah_before_rpt
    rpt["EFC"] = rpt.Ah_cum / (2 * NOMINAL_CAPACITY_AH)
    key = ["cell_id", "file_label", "anchor_seg"]
    rpt = rpt.merge(pulse_table(pul), on=key, how="left")
    rpt["R50"] = rpt["R10_dis_50"]
    rpt["V_mean_C2"] = rpt.E_C2 / rpt.Q_C2

    # ---------------- quality control ----------------------------------------------------------
    rpt = rpt.sort_values(["cell_id", "t_days"]).reset_index(drop=True)
    qc = rpt[["cell_id", "group", "file_label", "anchor_seg", "rpt_type", "t_days", "Q_C2", "E_C2", "R50",
              "Q_C24_dis", "n_pulses", "dur_C2_min", "gap_c2_to_pocv_min", "V_rest_before_C2",
              "I_end_charge_before_C2", "gap_max_C2_min", "name_corrected"]].copy()
    qc["has_C2"] = rpt.Q_C2.notna()
    qc["full_charge"] = rpt.V_rest_before_C2 >= 4.10
    qc["c2_gap_ok"] = np.where(rpt.rpt_type == "full", rpt.gap_c2_to_pocv_min.between(200, 600), True)
    dt_prev = rpt.groupby("cell_id").t_days.diff()
    qc["duplicate_time"] = (dt_prev < 0.5).to_numpy()
    flags = []
    for cid, g in rpt.groupby("cell_id", sort=False):
        q = g.Q_C2.to_numpy()
        ok = np.isfinite(q)
        z = np.zeros(len(q))
        qq = q[ok]
        if len(qq) >= 5:
            d2 = qq[1:-1] - 0.5 * (qq[:-2] + qq[2:])
            mad = np.median(np.abs(d2 - np.median(d2))) * 1.4826 + 1e-6
            zz = np.zeros(len(qq))
            zz[1:-1] = (d2 - np.median(d2)) / mad
            z[ok] = zz
        flags.append(np.abs(z) > 8)
    qc["capacity_outlier"] = np.concatenate(flags)
    qc["valid"] = qc.has_C2 & qc.full_charge & qc.c2_gap_ok & ~qc.duplicate_time & ~qc.capacity_outlier
    qc.to_csv(DATA_METADATA / "oxford_rpt_qc.csv", index=False)
    rpt["valid"] = qc.valid.to_numpy()

    # ---------------- reference values and repeatability ---------------------------------------
    first = rpt[rpt.valid].groupby("cell_id").head(1)
    first_r = rpt[rpt.valid & rpt.R50.notna()].groupby("cell_id").head(1)
    refs = dict(Q_ref_Ah=float(first.Q_C2.median()), E_ref_Wh=float(first.E_C2.median()),
                R_ref_Ohm=float(first_r.R50.median()), Q24_ref_Ah=float(first.Q_C24_dis.median()),
                n_cells=int(rpt.cell_id.nunique()),
                first_R_rpt_days_median=float(first_r.t_days.median()),
                definition="dataset medians of the first valid RPT of every cell (R50: first valid RPT with a valid "
                           "50 % SoC discharge pulse)")
    rpt["q"] = rpt.Q_C2 / refs["Q_ref_Ah"]
    rpt["e"] = rpt.E_C2 / refs["E_ref_Wh"]
    rpt["r"] = rpt.R50 / refs["R_ref_Ohm"]
    rpt["q24"] = rpt.Q_C24_dis / refs["Q24_ref_Ah"]
    rep, pairs = repeatability(rpt, {"q": "q", "e": "e", "r": "r", "q24": "q24"})
    refs["repeatability"] = rep
    refs["repeatability_definition"] = (f"pairs of valid RPTs of the same cell < {REPEAT_MAX_DAYS:g} d and "
                                        f"< {REPEAT_MAX_DEFC:g} EFC apart; SD of a single normalised measurement = "
                                        "SD(differences)/sqrt(2) (upper bound: includes ageing between the RPTs)")
    refs["interpolation_noise"] = interpolation_noise(rpt, {"q": "q", "e": "e", "r": "r", "q24": "q24"})
    refs["interpolation_noise_definition"] = interpolation_noise.__doc__.split("\n\n")[0].replace("\n", " ")
    pairs.to_csv(DATA_METADATA / "oxford_repeatability_pairs.csv", index=False)
    (DATA_METADATA / "oxford_reference_values.json").write_text(json.dumps(refs, indent=1))

    rpt["protocol"] = rpt.group.map(lambda g: GROUPS[g]["protocol"])
    rpt["rpt_index"] = rpt.groupby("cell_id").cumcount()
    rpt.to_parquet(DATA_PROCESSED / "oxford_rpt.parquet", index=False)

    # ---------------- profile cycles -----------------------------------------------------------
    cyc["t_days"] = (cyc.t_offset_min + cyc.t0) / 1440.0
    cyc["Ah_cum"] = cyc.Ah_offset + cyc.Ah_before
    cyc["EFC"] = cyc.Ah_cum / (2 * NOMINAL_CAPACITY_AH)
    cyc["from_full"] = cyc.V0 > 4.09
    cyc.to_parquet(DATA_PROCESSED / "oxford_cycles_clean.parquet", index=False)

    full_y = rpt.valid & rpt[["q", "r", "e"]].notna().all(axis=1)
    s = rpt.assign(full_y=full_y).groupby(["group", "cell_id"]).agg(
        n_rpt=("valid", "size"), n_valid=("valid", "sum"), n_complete_y=("full_y", "sum"),
        t_end_days=("t_days", "max"), EFC_end=("EFC", "max"))
    s["q_last_valid"] = rpt[rpt.valid].groupby("cell_id").q.last().reindex(s.index.get_level_values(1)).to_numpy()
    print(s.round(3).to_string())
    print(json.dumps({k: v for k, v in refs.items() if k not in ("repeatability",)}, indent=1))
    print(pd.DataFrame(rep).T.round(6).to_string())
    print("interpolation noise:", json.dumps(refs["interpolation_noise"]))
    print("QC failure counts:", {c: int((~qc[c]).sum()) for c in ("has_C2", "full_charge", "c2_gap_ok")},
          {c: int(qc[c].sum()) for c in ("duplicate_time", "capacity_outlier")})


if __name__ == "__main__":
    main()
