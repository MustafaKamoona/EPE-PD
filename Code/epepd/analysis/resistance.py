"""First pulse tests and ohmic-resistance clusters of the Oxford cells.

The ohmic (0.05-s) resistance of the first pulse test of each cell falls into two clusters, about
21 mOhm apart, while the polarization part (10-s minus 0.05-s resistance) is similar in both. The
clusters coincide with whole protocol groups and one further cell; their physical cause (for example
a test-fixture or contact resistance, or a difference between cell batches) is not documented in the
dataset. The first pulse test is not always at the beginning of life: for several cells it was
performed weeks after the start of the test program.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: Boundary between the two clusters of the first-pulse ohmic resistance (Ohm); the clusters span
#: about 31-37 mOhm and 53-59 mOhm, so any value in the gap gives the same assignment.
R0_CLUSTER_BOUNDARY_OHM = 0.045


def first_pulse_tests(rpt: pd.DataFrame) -> pd.DataFrame:
    """One row per cell: time, resistances and cluster of the first valid test with a 50 % SoC pulse
    (the same rule as the dataset audit, stage 7)."""
    v = rpt[rpt.valid].sort_values("t_days")
    first_any = v.groupby("cell_id").t_days.first()
    rows = []
    for cid, g in v.dropna(subset=["R0_dis_50"]).groupby("cell_id"):
        r = g.iloc[0]
        rows.append(dict(cell_id=cid, group=int(r.group), t_first_pulse_days=float(r.t_days),
                         t_first_valid_test_days=float(first_any[cid]), R0_first=float(r.R0_dis_50),
                         R50_first=float(r.R50), Rp_first=float(r.R10_dis_50 - r.R0_dis_50),
                         soc_first=float(r.soc_dis_50) if np.isfinite(r.soc_dis_50) else np.nan,
                         cluster="high" if r.R0_dis_50 > R0_CLUSTER_BOUNDARY_OHM else "low"))
    return pd.DataFrame(rows)
