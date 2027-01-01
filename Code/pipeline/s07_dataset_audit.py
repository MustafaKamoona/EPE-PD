"""Stage 7 - Dataset audit: machine-readable summary and report of the three datasets.

Reads only processed tables and metadata (stages 0-6). The transcription of the authors' guides to
the Oxford data files (Data/Metadata/oxford_file_guide.csv) is created from the raw guides if it is
missing; this requires ``pdftotext`` (poppler). The raw files are read only.
Oxford: record cleaning diagnostics, duplicated exports, reconciliation of the detected RPTs with
the authors' guide to the data files, RPT quality control, observation windows, ohmic-resistance
clusters of fresh cells. Bayreuth: check-ups, pulses and aging cycles per cell, consistency of
the stated test conditions. Stanford: capacity tests and EIS spectra per cell and day.

Outputs: Results/audit/dataset_audit_summary.json, Results/audit/oxford_cells.csv,
         Results/audit/oxford_guide_reconciliation.csv, Results/audit/bayreuth_cells.csv,
         Results/audit/stanford_cells.csv, Results/audit/Data_Audit_Report.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.config import DATA_METADATA, DATA_PROCESSED, PROJECT_ROOT, RESULTS, ensure_dirs  # noqa: E402
from epepd.data.oxford import GROUPS  # noqa: E402
from epepd.data.oxford_guide import build_guide, procedure_of  # noqa: E402

OUT = RESULTS / "audit"
REPORT = RESULTS / "audit" / "Data_Audit_Report.md"
# naming differences between the guide and the file names (BoL records)
GUIDE_ALIASES = {"TPG5.1": "TPG5", "TPG6.1": "TPG6", "TPG7.0": "TPG7", "TPG8.0": "TPG8", "TPG9.0": "TPG9",
                 "TPG10.0": "TPG10"}


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            vals.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def oxford_audit() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    f = pd.read_parquet(DATA_PROCESSED / "oxford_files.parquet")
    raw = pd.read_parquet(DATA_PROCESSED / "oxford_rpt_raw.parquet")
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    qc = pd.read_csv(DATA_METADATA / "oxford_rpt_qc.csv")
    guide_csv = DATA_METADATA / "oxford_file_guide.csv"
    if not guide_csv.exists():
        build_guide().to_csv(guide_csv, index=False)
    guide = pd.read_csv(guide_csv)
    inv = pd.read_csv(DATA_PROCESSED / "oxford_inventory.csv")
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    # ---- guide reconciliation, aggregated per cell and procedure family
    f["procedure"] = f.file_label.map(procedure_of)
    f["guide_procedure"] = f.procedure.map(lambda p: GUIDE_ALIASES.get(p, p))
    det = raw.groupby(["cell_id", "file_label"]).size().rename("n_rpt_detected")
    f = f.merge(det, on=["cell_id", "file_label"], how="left")
    f["n_rpt_detected"] = f.n_rpt_detected.fillna(0).astype(int)
    f["file_key"] = "G" + f.group.astype(str) + "-C" + f.cell.astype(str) + "-" + f.guide_procedure
    m = f.merge(guide[["file_key", "label", "expected_rpts"]], on="file_key", how="left")
    m["status"] = np.select(
        [m.label.isna(), m.expected_rpts.isna(), m.expected_rpts == m.n_rpt_detected,
         m.overlap_min > 0, m.n_rpt_detected > m.expected_rpts, m.n_rpt_detected < m.expected_rpts],
        ["no guide entry", "guide count unspecified", "agrees", "duplicated export (counted in earlier record)",
         "more RPTs detected", "fewer RPTs detected"], default="")
    # explanation of every disagreement from the detected RPT structure of the record
    by_rec = raw.assign(head_partial=(raw.t_rpt_min < 300) & raw.Q_C2.isna(),
                        no_pulse=(raw.rpt_type == "full") & (raw.n_pulses == 0)).groupby(["cell_id", "file_label"]).agg(
        n_pulse_only=("rpt_type", lambda s: int((s == "pulse_only").sum())), n_head_partial=("head_partial", "sum"),
        n_no_pulse=("no_pulse", "sum"))
    m = m.merge(by_rec.reset_index(), on=["cell_id", "file_label"], how="left").fillna(
        {"n_pulse_only": 0, "n_head_partial": 0, "n_no_pulse": 0})
    expl = []
    for _, r in m.iterrows():
        x = ""
        if r.status == "more RPTs detected":
            surplus = r.n_rpt_detected - r.expected_rpts
            if r.n_pulse_only >= surplus:
                x = "separate pulse-only characterisation test in the record"
            elif r.n_pulse_only + r.n_no_pulse >= surplus:
                x = ("additional capacity and pseudo-OCV test without pulse block (BoL: two capacity tests and a "
                     "separate pulse test)")
            elif r.n_head_partial >= 1:
                x = "RPT split across consecutive records (counted in both; the partial part has no C/2 test)"
            elif r.expected_rpts == 0:
                x = "guide labels the record as cycling profile, the record ends with an RPT"
            else:
                x = "additional RPT in the record"
        elif r.status == "fewer RPTs detected":
            if r.procedure in ("TPG4",) and r.cell_id in ("OX-G04-C18", "OX-G04-C19"):
                x = "BoL record truncated (C18) or without an RPT (C19)"
            else:
                x = "RPT split across consecutive records (counted in the adjacent record)"
        elif r.status == "no guide entry" and r.n_rpt_detected == 0:
            x = "record without RPT and without guide entry (not assigned to any cell of the study)"
        elif r.status == "no guide entry":
            x = "final RPT record not listed in the guide"
        expl.append(x)
    m["explanation"] = expl
    recon = m[["cell_id", "group", "part", "file_label", "procedure", "label", "expected_rpts", "n_rpt_detected",
               "n_pulse_only", "overlap_min", "duration_min", "status", "explanation"]]
    # cells with at least one detected RPT; records of other cell identifiers are reported as orphans
    rpt_cells = set(raw.cell_id)
    orphans = f[~f.cell_id.isin(rpt_cells)][["cell_id", "file_label", "duration_min", "n_rows_raw"]]
    f = f[f.cell_id.isin(rpt_cells)].copy()
    # ---- per cell
    cells = []
    for cid, g in f.groupby("cell_id"):
        rr = rpt[rpt.cell_id == cid]
        v = rr[rr.valid]
        q = qc[qc.cell_id == cid]
        first_R = v.dropna(subset=["R0_dis_50"]).head(1)
        cells.append(dict(
            cell_id=cid, group=int(g.group.iloc[0]), protocol=GROUPS[int(g.group.iloc[0])]["protocol"],
            n_records=len(g), n_duplicated_exports=int((g.overlap_min > 0).sum()),
            name_corrected_records=int(g.name_corrected.sum()),
            rows_raw=int(g.n_rows_raw.sum()), rows_removed=int((g.n_rows_raw - g.n_rows_used).sum()),
            rows_sentinel=int(g.n_rows_sentinel.sum()), rows_nonfinite=int(g.n_rows_nonfinite.sum()),
            rows_implausible=int(g.n_rows_implausible.sum()), rows_isolated_corrupt=int(g.n_rows_isolated_corrupt.sum()),
            rows_out_of_order=int(g.n_rows_out_of_order.sum()), sentinel_Ah=float((g.Ah_dis_sentinel + g.Ah_ch_sentinel).sum()),
            n_rpt_detected=len(rr), n_rpt_full=int((rr.rpt_type == "full").sum()), n_rpt_valid=len(v),
            n_fail_has_C2=int((~q.has_C2).sum()), n_fail_full_charge=int((~q.full_charge).sum()),
            n_fail_c2_gap=int((~q.c2_gap_ok).sum()), n_capacity_outlier=int(q.capacity_outlier.sum()),
            t_end_days=float(rr.t_days.max()), EFC_end=float(rr.EFC.max()), q_first=float(v.q.iloc[0]) if len(v) else np.nan,
            q_last=float(v.q.iloc[-1]) if len(v) else np.nan,
            R0_first_mOhm=float(first_R.R0_dis_50.iloc[0] * 1e3) if len(first_R) else np.nan,
            T_mean_degC=float(np.nanmedian(g.T_mean)) if g.T_mean.notna().any() else np.nan))
    C = pd.DataFrame(cells)
    C["ohmic_cluster"] = np.where(C.R0_first_mOhm > 45, "high (~55 mOhm)", "low (~34 mOhm)")
    summ = dict(
        n_cells=int(C.cell_id.nunique()), n_groups=int(C.group.nunique()), n_records_inventory=int(len(inv)),
        n_records_used=int(len(f) + len(orphans)), n_records_of_study_cells=int(len(f)), n_orphan_records=int(len(orphans)),
        n_duplicate_members=int(inv.duplicate.sum()) if "duplicate" in inv else 0,
        n_duplicated_exports=int((f.overlap_min > 0).sum()), n_name_corrected=int(f.name_corrected.sum()),
        rows_raw=int(f.n_rows_raw.sum()), rows_removed=int((f.n_rows_raw - f.n_rows_used).sum()),
        rows_removed_by_reason={k: int(f[f"n_rows_{k}"].sum()) for k in ("sentinel", "nonfinite", "implausible",
                                                                       "isolated_corrupt", "out_of_order")},
        n_rpt_detected=int(len(rpt)), n_rpt_valid=int(rpt.valid.sum()), n_rpt_full_valid=int((rpt.valid & (rpt.rpt_type == "full")).sum()),
        guide_reconciliation=recon.status.value_counts().to_dict(),
        guide_reconciliation_explained={f"{s}: {e}" if e else s: int(n) for (s, e), n in
                                        recon.groupby(["status", "explanation"]).size().items()},
        orphan_records=orphans.to_dict("records"),
        reference_values={k: refs[k] for k in ("Q_ref_Ah", "E_ref_Wh", "R_ref_Ohm", "Q24_ref_Ah")},
        noise_interpolation=refs.get("interpolation_noise"),
        ohmic_clusters=C.groupby("ohmic_cluster").cell_id.apply(list).to_dict(),
        observation_window_days=dict(min=float(C.t_end_days.min()), max=float(C.t_end_days.max())),
        limitations=[
            "Absolute time between records is not recorded; the time axis is cumulative test time (idle intervals "
            "between test procedures are not included).",
            "Thirteen BoL records are duplicated exports of the end of the preceding record (identical segments); "
            "they are counted once.",
            "Fresh-cell ohmic resistance (0.05-s pulse resistance) clusters at ~34 and ~55 mOhm with equal "
            "polarisation resistance: a fixture/contact offset is likely; resistance comparisons between cells use "
            "offset-robust quantities (increase since the first test, polarisation part).",
            "Group 5 cells reach a knee and very low capacities; in strongly aged Group 5 cells the time-limited "
            "charge before the capacity test is incomplete (rest voltage < 4.10 V), and those RPTs are excluded.",
            "The BoL record of G4 cell 18 is truncated and that of G4 cell 19 contains no RPT (first RPT at ~44 d).",
            "One record (TPG2.8-Cell10, 12 h, no RPT) has no guide entry and a cell number that is not a member of "
            "Group 2 in the guide; it is not assigned to any cell of the study.",
            "Some RPTs are split across consecutive records (C/2 capacity test at the end of one record, C/24 test at "
            "the start of the next); the partial part without a C/2 test does not enter the trajectories.",
        ])
    return summ, C, recon


def bayreuth_audit() -> tuple[dict, pd.DataFrame]:
    meta = pd.read_csv(DATA_PROCESSED / "bayreuth_meta.csv")
    chk = pd.read_parquet(DATA_PROCESSED / "bayreuth_checkups.parquet")
    pul = pd.read_parquet(DATA_PROCESSED / "bayreuth_pulses.parquet")
    cyc = pd.read_parquet(DATA_PROCESSED / "bayreuth_cycles.parquet")
    rows = []
    for _, m in meta.iterrows():
        c = m.cell
        rows.append(dict(cell=c, T_degC=m.T_degC, c_rate=m.c_rate, T_consistent=bool(m.T_consistent),
                         rate_consistent=bool(m.rate_consistent), n_checkups=int((chk.cell == c).sum()),
                         n_pulses=int((pul.cell == c).sum()), n_ageing_cycles=int(((cyc.cell == c) & cyc.is_ageing_cycle).sum()),
                         rows_unparsed=int(sum(m.get(f"{s}_n_rows_unparsed", 0) or 0 for s in ("bol", "eol", "aging")))))
    B = pd.DataFrame(rows)
    q = chk.pivot_table(index="cell", columns="stage", values="Q_cccv")
    B = B.merge((q["eol"] / q["bol"]).rename("q_eol").reset_index(), on="cell", how="left")
    summ = dict(n_cells=len(B), n_conditions=int(B.groupby(["T_degC", "c_rate"]).ngroups),
                temperatures_degC=sorted(B.T_degC.unique().tolist()), c_rates=sorted(B.c_rate.unique().tolist()),
                n_inconsistent_conditions=int((~B.T_consistent | ~B.rate_consistent).sum()),
                q_eol_range=[float(B.q_eol.min()), float(B.q_eol.max())],
                measurements="BoL and EoL check-ups at 25 degC (CC-CV capacity, C/20 pseudo-OCV, 10-s pulses); ageing "
                             "cycles with capacity and pulse resistance; authors' degradation-mode estimates at EoL")
    return summ, B


def stanford_audit() -> tuple[dict, pd.DataFrame]:
    cond = pd.read_csv(DATA_PROCESSED / "stanford_conditions.csv")
    cap = pd.read_csv(DATA_PROCESSED / "stanford_capacity_features.csv")
    eis = pd.read_csv(DATA_PROCESSED / "stanford_eis_features.csv")
    rows = []
    for _, c in cond.iterrows():
        cc = cap[cap.cell == c.cell]
        ee = eis[(eis.cell == c.cell) & (eis.T_degC == 25)]
        rows.append(dict(cell=c.cell, ageing=c.ageing, T_degC=c.T_degC, soc_range=c.soc_range,
                         table_inconsistency=bool(c.table_inconsistency), n_capacity_tests=len(cc),
                         days=",".join(str(int(d)) for d in sorted(cc.day.unique())),
                         n_eis_25C=len(ee), eis_socs=",".join(str(int(s)) for s in sorted(ee.soc.unique()))))
    S = pd.DataFrame(rows)
    summ = dict(n_cells=len(S), n_calendar=int((S.ageing == "calendar").sum()), n_cycling=int((S.ageing == "cycle").sum()),
                n_table_inconsistency=int(S.table_inconsistency.sum()),
                excluded_by_authors=["S2", "S18"],
                measurements="RPTs at days 0-90: 1C capacity test and EIS (0.1 Hz-20 kHz) at 25 degC and 0/25/50/75/100 % SoC",
                limitation="No condition is replicated and the observation window is 90 days: state ambiguity can be "
                           "tested, prognostic divergence under a common future cannot.")
    return summ, S


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    so, C, recon = oxford_audit()
    sb, B = bayreuth_audit()
    ss, S = stanford_audit()
    C.to_csv(OUT / "oxford_cells.csv", index=False)
    recon.to_csv(OUT / "oxford_guide_reconciliation.csv", index=False)
    B.to_csv(OUT / "bayreuth_cells.csv", index=False)
    S.to_csv(OUT / "stanford_cells.csv", index=False)
    manifest = json.loads((PROJECT_ROOT / "All_Data" / "dataset_manifest.json").read_text()) \
        if (PROJECT_ROOT / "All_Data" / "dataset_manifest.json").exists() else {}
    summary = dict(oxford=so, bayreuth=sb, stanford=ss,
                   provenance={k: dict(identifiers=v.get("identifiers"), rights=v.get("rights"), n_files=v.get("n_files"),
                                       total_bytes=v.get("total_bytes"))
                               for k, v in manifest.get("datasets", {}).items()})
    (OUT / "dataset_audit_summary.json").write_text(json.dumps(summary, indent=1, default=str))

    # ------------------------------------------------------------------ report
    L = ["# Data audit report", "",
         "Generated by `Code/pipeline/s07_dataset_audit.py` from the processed tables; the raw files in `All_Data/` "
         "are read only and are not modified. Machine-readable summary: `Results/audit/dataset_audit_summary.json`.", ""]
    L += ["## 1. Provenance", ""]
    for k, v in summary["provenance"].items():
        L.append(f"* **{k}**: {v.get('n_files')} files, {v.get('total_bytes', 0) / 1e9:.2f} GB; "
                 f"identifiers: {', '.join(str(x) for x in (v.get('identifiers') or {}).values())}; rights: {v.get('rights')}")
    L += ["", "SHA-256 checksums of every raw file: `Data/Metadata/raw_file_checksums.csv`.", ""]
    L += ["## 2. Oxford path-dependent degradation dataset (Parts 1-3)", "",
          f"{so['n_cells']} cells in {so['n_groups']} groups; {so['n_records_used']} records used "
          f"({so['n_records_inventory']} archive members, {so['n_duplicate_members']} duplicate members). "
          f"{so['rows_raw']:,} raw rows, {so['rows_removed']:,} removed by cleaning "
          f"({', '.join(f'{k}: {v:,}' for k, v in so['rows_removed_by_reason'].items())}). "
          f"{so['n_duplicated_exports']} records are duplicated exports and {so['n_name_corrected']} records were "
          f"re-assigned to the cell named in the authors' guide.", "",
          f"RPTs: {so['n_rpt_detected']} detected, {so['n_rpt_valid']} pass quality control "
          f"({so['n_rpt_full_valid']} full RPTs with pseudo-OCV curves).", "",
          "Reconciliation of the detected RPTs with the authors' guide to the data files (records):", ""]
    L.append(md_table(pd.DataFrame(list(so["guide_reconciliation_explained"].items()),
                                   columns=["status: explanation", "records"])))
    L += ["", "Per cell:", ""]
    L.append(md_table(C[["cell_id", "protocol", "n_records", "n_duplicated_exports", "rows_removed", "n_rpt_detected",
                         "n_rpt_valid", "t_end_days", "EFC_end", "q_first", "q_last", "R0_first_mOhm", "ohmic_cluster"]]))
    L += ["", "Findings and limitations:", ""] + [f"* {x}" for x in so["limitations"]]
    L += ["", f"Measurement noise (interpolation residuals, robust SD of normalised values): "
               f"{json.dumps({k: round(v['sd_robust'], 5) for k, v in (so['noise_interpolation'] or {}).items()})}.", ""]
    L += ["## 3. Bayreuth dataset", "",
          f"{sb['n_cells']} cells, {sb['n_conditions']} conditions (temperatures {sb['temperatures_degC']} degC, "
          f"C-rates {sb['c_rates']}); {sb['n_inconsistent_conditions']} cells with a stated condition inconsistent with "
          f"the recorded data; EoL capacity retention {sb['q_eol_range'][0]:.3f}-{sb['q_eol_range'][1]:.3f}. "
          f"{sb['measurements']}.", ""]
    L.append(md_table(B))
    L += ["", "## 4. Stanford dataset", "",
          f"{ss['n_cells']} cells ({ss['n_calendar']} calendar, {ss['n_cycling']} cycling); excluded by the authors: "
          f"{', '.join(ss['excluded_by_authors'])}; {ss['n_table_inconsistency']} cells with an inconsistency between "
          f"the condition table and the recorded voltage limits. {ss['measurements']}. {ss['limitation']}", ""]
    L.append(md_table(S))
    L += ["", "## 5. Evidence types supported by each dataset", "",
          "| Dataset | State ambiguity at matched health | Prognostic divergence (common future) | Model validation |",
          "|---|---|---|---|",
          "| Oxford | experimental (capacity, resistance, voltage) and experimentally derived (DMA) | experimental "
          "(replicate and same-protocol pairs) | C/2 voltage, capacity, energy, resistance; DMA trajectories |",
          "| Bayreuth | experimental at EoL (capacity, pulse resistance, DVA) | experimental (replicate pairs, ageing "
          "cycles) | not used for the degradation model (different chemistry and protocols) |",
          "| Stanford | experimental (capacity, multi-SoC EIS) | not supported (no replicated conditions, 90 d) | - |", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({k: (v if k != "provenance" else "...") for k, v in summary.items()}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
