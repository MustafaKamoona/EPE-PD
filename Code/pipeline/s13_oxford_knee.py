"""Stage 13 - Oxford: knee identification and degradation regimes of every RPT.

Knee point and knee onset of the C/2 capacity trajectories q(EFC) are identified with continuous
piecewise-linear (one- and two-breakpoint) least-squares fits, the zero-width limit of the
Bacon-Watts models (:mod:`epepd.analysis.knee`). A knee requires a significant improvement over a
straight line (F-test, p < 0.01) and an increase of the fade-rate magnitude by at least a factor 3.
Calendar aging (Group 6) is assessed against time, the cycled groups against EFC.

Regimes of an RPT: ``pre-knee`` (before the knee onset, or no knee), ``transition`` (between onset
and knee point) and ``post-knee``. Calibration of the degradation model uses pre-knee RPTs only;
the transition and post-knee RPTs are analyzed separately.

Evidence of the regime change from independent measurements is recorded alongside: the
rate-capability ratio k24 = Q_C2 / Q_C24, the pulse resistance and the quality of the
degradation-mode fit of the pseudo-OCV curves.

Outputs (Results/oxford): knee_analysis.csv, regime_evidence.csv;
         Data/Processed/oxford_regimes.csv (cell_id, file_label, anchor_seg, regime)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.analysis.knee import detect_knee  # noqa: E402
from epepd.config import DATA_PROCESSED, RESULTS, ensure_dirs  # noqa: E402

OUT = RESULTS / "oxford"
KEY = ["cell_id", "file_label", "anchor_seg"]


def main():
    ensure_dirs()
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    v = rpt[rpt.valid & rpt.q.notna()].copy()
    rows, reg = [], []
    for cid, g in v.groupby("cell_id"):
        g = g.sort_values("t_days")
        xname = "t_days" if int(g.group.iloc[0]) == 6 else "EFC"
        k = detect_knee(g[xname], g.q)
        rows.append(dict(cell_id=cid, group=int(g.group.iloc[0]), x=xname, n_rpt=k.n, has_knee=k.has_knee,
                         knee_point=k.knee_point, knee_onset=k.knee_onset, slope_before=k.slope_before,
                         slope_after=k.slope_after, slope_ratio=k.slope_after / k.slope_before if k.slope_before else np.nan,
                         p_value=k.p_value, q_at_onset=float(np.interp(k.knee_onset, g[xname], g.q)) if k.has_knee else np.nan,
                         q_at_knee=float(np.interp(k.knee_point, g[xname], g.q)) if k.has_knee else np.nan,
                         t_at_onset=float(np.interp(k.knee_onset, g[xname], g.t_days)) if k.has_knee else np.nan,
                         t_at_knee=float(np.interp(k.knee_point, g[xname], g.t_days)) if k.has_knee else np.nan))
        # regimes for all RPTs of the cell (valid or not)
        a = rpt[rpt.cell_id == cid]
        x_all = a[xname].to_numpy(float)
        if k.has_knee:
            r = np.where(x_all < k.knee_onset, "pre-knee", np.where(x_all < k.knee_point, "transition", "post-knee"))
        else:
            r = np.full(len(a), "pre-knee")
        reg.append(a[KEY].assign(regime=r))
    K = pd.DataFrame(rows)
    K.to_csv(OUT / "knee_analysis.csv", index=False)
    R = pd.concat(reg, ignore_index=True)
    R.to_csv(DATA_PROCESSED / "oxford_regimes.csv", index=False)
    # independent evidence of the regime change (group 5)
    e = rpt[rpt.valid].merge(R, on=KEY).merge(dmaf[KEY + ["rmse_mV", "LAM_NE", "LLI"]], on=KEY, how="left")
    e["k24"] = e.Q_C2 / e.Q_C24_dis
    ev = e.groupby(["group", "regime"]).agg(n_rpt=("q", "size"), q_median=("q", "median"), k24_median=("k24", "median"),
                                             r_median=("r", "median"), dma_rmse_mV_median=("rmse_mV", "median"),
                                             dma_rmse_mV_max=("rmse_mV", "max"),
                                             frac_LAM_NE_negative=("LAM_NE", lambda s: float((s < 0).mean()))).reset_index()
    ev.to_csv(OUT / "regime_evidence.csv", index=False)
    print(K.round(4).to_string())
    print(R.regime.value_counts().to_dict())
    print(ev[ev.group == 5].round(4).to_string())


if __name__ == "__main__":
    main()
