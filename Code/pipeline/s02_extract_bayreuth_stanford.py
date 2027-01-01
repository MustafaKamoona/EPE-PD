"""Stage 2 - Bayreuth and Stanford datasets: feature extraction from the original archives.

Outputs (``Data/Processed``):
  bayreuth_meta.csv, bayreuth_checkups.parquet, bayreuth_pulses.parquet, bayreuth_curves.parquet,
  bayreuth_cycles.parquet, bayreuth_author_metrics.csv,
  stanford_conditions.csv, stanford_fcc_reported.csv, stanford_capacity_features.csv,
  stanford_curves.parquet, stanford_eis_spectra.parquet, stanford_eis_features.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from epepd.config import DATA_PROCESSED, RAW_BAYREUTH, ensure_dirs  # noqa: E402
from epepd.data import bayreuth, stanford  # noqa: E402


def run_bayreuth(workers: int = 3) -> None:
    inv = bayreuth.inventory()
    cells = inv.cell.tolist()
    res = Parallel(n_jobs=workers, verbose=2)(delayed(bayreuth.process_cell)(c) for c in cells)
    meta, chk, pulses, curves, cycles = [], [], [], [], []
    for r in res:
        c = r["cell"]
        m = dict(cell=c, T_plan_degC=r.get("T_plan_degC", np.nan))
        for stage in ("bol", "eol", "aging"):
            mm = r.get(f"{stage}_meta", {})
            for k in ("Name of Test", "Testplan", "Testchannel", "Start of Test", "End of Test", "separator",
                      "n_rows", "n_rows_unparsed"):
                m[f"{stage}_{k.replace(' ', '_').lower()}"] = mm.get(k)
        meta.append(m)
        for stage in ("bol", "eol"):
            if f"{stage}_rec" in r:
                chk.append(dict(cell=c, stage=stage, **r[f"{stage}_rec"]))
                p = r[f"{stage}_pulses"]
                if len(p):
                    pulses.append(p.assign(cell=c, stage=stage))
                cv = r[f"{stage}_curves"]
                if len(cv):
                    curves.append(cv.assign(cell=c, stage=stage))
        if "aging" in r and len(r["aging"]):
            cycles.append(r["aging"].assign(cell=c))
    meta = pd.DataFrame(meta)
    author = pd.read_excel(RAW_BAYREUTH / "extracted_degradation_metrics.xlsx").drop(columns=["Unnamed: 0"])
    author = author.rename(columns={"cell_name": "cell", "temperature": "T_degC", "c-rate": "c_rate"})
    author.to_csv(DATA_PROCESSED / "bayreuth_author_metrics.csv", index=False)
    meta = meta.merge(author[["cell", "T_degC", "c_rate"]], on="cell", how="left")
    cyc = pd.concat(cycles, ignore_index=True)
    # aging cycles proper: CC discharge at the condition's rate after the 10 min rest that follows
    # the CC-CV charge (excludes the initial discharge from the storage state and the C/20 cycles)
    cyc["is_ageing_cycle"] = (cyc.kind == "cycle") & cyc.rest_before_h.between(0.1, 0.3)
    rate = (cyc[cyc.is_ageing_cycle].groupby("cell").I_set.median().abs() / bayreuth.C_REF_AH).rename("c_rate_measured")
    meta = meta.merge(rate, on="cell", how="left")
    meta["T_consistent"] = np.isclose(meta.T_plan_degC, meta.T_degC)
    meta["rate_consistent"] = np.isclose(meta.c_rate_measured, meta.c_rate, rtol=0.03)
    meta.to_csv(DATA_PROCESSED / "bayreuth_meta.csv", index=False)
    pd.DataFrame(chk).to_parquet(DATA_PROCESSED / "bayreuth_checkups.parquet", index=False)
    pd.concat(pulses, ignore_index=True).to_parquet(DATA_PROCESSED / "bayreuth_pulses.parquet", index=False)
    pd.concat(curves, ignore_index=True).to_parquet(DATA_PROCESSED / "bayreuth_curves.parquet", index=False)
    cyc.to_parquet(DATA_PROCESSED / "bayreuth_cycles.parquet", index=False)
    print("Bayreuth:", len(meta), "cells;", int(cyc.is_ageing_cycle.sum()), "aging cycles;",
          "T consistent:", int(meta.T_consistent.sum()), "rate consistent:", int(meta.rate_consistent.sum()))


def run_stanford() -> None:
    stanford.CONDITIONS.to_csv(DATA_PROCESSED / "stanford_conditions.csv", index=False)
    stanford.fcc_table().to_csv(DATA_PROCESSED / "stanford_fcc_reported.csv", index=False)
    recs = stanford.capacity_curves()
    feats = pd.DataFrame([stanford.curve_features(r) for r in recs])
    feats.to_csv(DATA_PROCESSED / "stanford_capacity_features.csv", index=False)
    long = []
    for r in recs:
        for branch, qk, vk in (("charge", "Cchg", "Vchg0"), ("discharge", "Cdcg", "Vdcg0")):
            q, v = np.asarray(r[qk], float), np.asarray(r[vk], float)
            m = np.isfinite(q) & np.isfinite(v)
            long.append(pd.DataFrame(dict(cell=r["cell"], day=r["day"], file=r["file"], branch=branch, Q=q[m], V=v[m])))
    pd.concat(long, ignore_index=True).to_parquet(DATA_PROCESSED / "stanford_curves.parquet", index=False)
    eis = stanford.eis_table()
    eis.to_parquet(DATA_PROCESSED / "stanford_eis_spectra.parquet", index=False)
    ef = [dict(cell=c, day=d, T_degC=T, soc=s, member=m, **stanford.eis_features(g))
          for (c, d, T, s, m), g in eis.groupby(["cell", "day", "T_degC", "soc", "member"])]
    pd.DataFrame(ef).to_csv(DATA_PROCESSED / "stanford_eis_features.csv", index=False)
    print("Stanford:", feats.cell.nunique(), "cells,", len(feats), "capacity tests,", len(ef), "spectra")


if __name__ == "__main__":
    ensure_dirs()
    run_bayreuth()
    run_stanford()
