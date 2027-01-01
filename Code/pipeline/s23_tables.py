"""Stage 23 - numerical tables of the main and supporting results (CSV + LaTeX).

Reads saved results only (Results/**); no computation is repeated. Every table is written twice:
Tables/<name>.csv (plain text, formatted strings) and Tables/<name>.tex (booktabs table);
Tables/TABLES_INDEX.md lists captions and notes. Interval notation: estimate
[95 % interval]; "-" marks quantities that do not apply.

Main text   Table_1_literature (curated, with DOI links), Table_2_datasets,
            Table_3_validation, Table_4_state_ambiguity, Table_5_horizons, Table_6_benchmark
Supporting  Table_S1_oxford_protocols, Table_S2_stanford_sensitivity, Table_S3_noise_tolerances,
            Table_S4_rom_parameters, Table_S5_numerical_verification, Table_S6_model_comparison,
            Table_S7_replicate_calibration, Table_S8_attribution, Table_S9_information_ladder,
            Table_S10_realcell, Table_S11_sobol, Table_S12_robustness, Table_S13_benchmark_full,
            Table_S14_benchmark_diagnostics, Table_S15_postknee (numbered in order of appearance)

Tables are sized for a 15 cm text block (12 pt, A4, 3 cm margins).

Output directory: Tables/ by default (``--out <dir>`` to write elsewhere).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from epepd.config import RESULTS, ensure_dirs  # noqa: E402
from epepd.config import TABLES as TABLES_ROOT  # noqa: E402
from epepd.reporting import ci, est_ci, num, span, to_plain  # noqa: E402
from epepd.reporting import write_table as _write_table  # noqa: E402

R = RESULTS
INDEX: list[dict] = []
TABLES = TABLES_ROOT                            # set in main(); module-level default for direct calls


def write_table(*args, **kwargs):
    """Write a table; supplementary tables (Table_S*) are placed exactly where they are input ([H], float
    package; the supplement is one-column, so a wide table is an ordinary table there)."""
    out = _write_table(*args, index=INDEX, **kwargs)
    name = args[2]
    if name.startswith("Table_S"):
        p = TABLES / f"{name}.tex"
        t = p.read_text(encoding="utf-8")
        t = t.replace(r"\begin{table*}[!htbp]", r"\begin{table}[H]").replace(r"\begin{table}[!htbp]", r"\begin{table}[H]")
        p.write_text(t.replace(r"\end{table*}", r"\end{table}"), encoding="utf-8")
    return out


def rj(rel: str) -> dict:
    return json.loads((R / rel).read_text())


def rc(rel: str) -> pd.DataFrame:
    return pd.read_csv(R / rel)


# ------------------------------------------------------------------------------------------ main text

L = r">{\raggedright\arraybackslash}"          # prefix of a ragged-right paragraph column

# Selected aging studies and the pairwise questions addressed by EPE-PD:
# (study, DOI, focus, evidence or finding, EPE-PD research question).
LITERATURE = [
    ("Khan et al. (2026)", "10.1016/j.dib.2025.112282", "Impedance",
     "Spectra at five SOC levels for 22 cells",
     "Can impedance distinguish cells at matched SOH?"),
    ("Raj et al. (2020)", "10.1002/batt.202000160", "Path dependence",
     "Alternation period affected aging at C/2 more than at C/4",
     "How long do pairs with different alternation periods remain equivalent?"),
    ("Wang et al. (2026)", "10.3390/batteries12080313", "Electrode diagnosis",
     r"Pronounced path dependence of $\mathrm{LAM}_{\mathrm{NE}}$",
     "Do degradation modes distinguish pairs with similar voltage features?"),
    ("Ramasubramanian et al. (2025)", "10.1016/j.est.2025.119113", "Degradation paths",
     "Three degradation regimes across 24 aging conditions",
     "How often do replicates diverge within 70 cycles?"),
    ("Li et al. (2025)", "10.1038/s41467-025-57968-3", "Model validation",
     "Similar capacity and resistance fits but different degradation modes",
     "How sensitive is predicted divergence to model structure?"),
    ("Lin and Khoo (2024)", "10.1016/j.jpowsour.2024.234446", "Identifiability",
     "Degradation-mode sensitivity depends on the SOC range",
     "How much ambiguity remains as diagnostics are added?"),
    ("Wang et al. (2026)", "10.1016/j.jpowsour.2025.238754", "Coupled aging",
     "Coupled cycling and calendar aging in Oxford cells",
     "How much divergence is attributed to history-dependent model states?"),
    ("Movahedi et al. (2024)", "10.1016/j.ifacol.2025.01.072", "Health estimation",
     "Different simulated lifetimes at identical electrode-specific health",
     "How does additional information affect predictive equivalence?"),
    ("Ye et al. (2026)", "10.1016/j.apenergy.2026.128359", "Second-life aging",
     "Divergent aging after six first-life histories at similar SOH",
     "When does a matched pair first exceed a performance tolerance?"),
]


def table_literature():
    """Table 1. The LaTeX table links each study to its DOI (requires the hyperref package); the CSV
    gives the DOI as text. No bibliography file is needed."""
    cols = ["Study", "Focus", "Evidence or finding", "EPE-PD research question"]
    tex_rows = [dict(zip(cols, (f"@@{i}@@", f, e, q))) for i, (_, _, f, e, q) in enumerate(LITERATURE)]
    csv_rows = [dict(zip(cols, (f"{s}, doi:{d}", f, e, q))) for s, d, f, e, q in LITERATURE]
    notes = "Each study is linked to its DOI."
    write_table(pd.DataFrame(tex_rows), TABLES, "Table_1_literature",
                "Selected battery aging studies and the pairwise questions addressed by EPE-PD.",
                "tab:literature", notes, align=f"{L}p{{2.9cm}}{L}p{{2.3cm}}{L}X{L}X", wide=True,
                tabcolsep=4)
    p_tex = TABLES / "Table_1_literature.tex"

    def link(m):
        study, doi = LITERATURE[int(m.group(1))][:2]
        return rf"\href{{https://doi.org/{doi}}}{{{study.replace('et al. ', 'et al.~')}}}"

    p_tex.write_text(re.sub(r"@@(\d+)@@", link, p_tex.read_text(encoding="utf-8")), encoding="utf-8")
    to_plain(pd.DataFrame(csv_rows)).to_csv(TABLES / "Table_1_literature.csv", index=False, encoding="utf-8")


def table_datasets():
    au = rj("audit/dataset_audit_summary.json")
    ox, by, sf = au["oxford"], au["bayreuth"], au["stanford"]
    oc = rc("audit/oxford_cells.csv")
    st = rj("stanford/summary.json")
    rows = [
        dict(Dataset="Oxford path-dependent degradation",
             Cells=f"{ox['n_cells']} cells, {ox['n_groups']} protocol groups",
             Conditions="NCR18650BD (NCA/graphite), 24 °C; CC, CC-CV, float, storage, rest and continuous cycling",
             Observation=f"{num(oc.t_end_days.min(), 0)}-{num(oc.t_end_days.max(), 0)} d test time; "
                         f"{ox['n_rpt_valid']} valid check-ups",
             Use="state ambiguity; measured horizons (replicates, shifted origin, other period); model calibration"),
        dict(Dataset="Bayreuth temperature and C-rate matrix",
             Cells=f"{by['n_cells']} cells, {by['n_conditions']} conditions (2 per condition)",
             Conditions="Varta CP1654 coin cells (NMC/graphite, 120 mAh); 0-55 °C, 0.5-1.5 C",
             Observation="70 aging cycles of 5 h; check-ups at 25 °C at start and end",
             Use="replicate horizons; state ambiguity at the end of the test"),
        dict(Dataset="Stanford multi-SoC impedance aging",
             Cells=f"{sf['n_calendar'] + sf['n_cycling']} documented cells ({st['n_cells']} with standard spectra)",
             Conditions=f"{sf['n_calendar']} calendar, {sf['n_cycling']} cycling conditions; 0, 25, 40 °C",
             Observation="90 d; capacity and EIS at 0-100 % SoC (25 °C)",
             Use="state ambiguity at matched SOH (no replicated condition, no common future)")]
    notes = ("Dataset sources and licenses are listed in docs/DATA.md. Oxford test time is cumulative "
             "test time (idle periods not recorded).")
    write_table(pd.DataFrame(rows), TABLES, "Table_2_datasets", "Datasets and the evidence each one supports.",
                "tab:datasets", notes, align=f"{L}p{{2.3cm}}{L}p{{2.3cm}}{L}X{L}p{{2.6cm}}{L}X", wide=True,
                tabcolsep=4)


def table_validation():
    om = rc("oxford/observation_model_summary.csv")
    vs = rc("model/rom_validation_summary.csv")
    hy = rc("hybrid/hybrid_summary.csv")
    sel = rj("model/rom_parameters.json")["selection"]["selected"]
    cols = ["Model: quantity", "Held-out\ngroups (A)", "Early-life\ntraining (B)", "Persistence\n(A / B)"]
    rows = [{cols[0]: "-- Observation model (C/2 discharge from the measured state)"}]
    for var in ("SPM-R", "OCV-R"):
        r = om[(om.variant == var) & (om.set == "leave-one-group-out validation")].iloc[0]
        rows.append(dict(zip(cols, (f"{var}: voltage (median RMSE)", f"{num(r.median_V_rmse_mV, 0)} mV", "-", "-"))))
        rows.append(dict(zip(cols, (f"{var}: $\\Delta q$ from the modes", f"{num(r.rmse_dq_pp, 2)} pp", "-", "-"))))
    rows.append({cols[0]: "-- Degradation model (ROM) and alternatives"})
    v = vs[(vs.structure == sel) & (vs.set == "leave-one-group-out")].iloc[0]
    for k, lab in (("LLI", "LLI"), ("LAM_PE", "LAM$_{\\mathrm{PE}}$"), ("LAM_NE", "LAM$_{\\mathrm{NE}}$")):
        rows.append(dict(zip(cols, (f"ROM: {lab}", f"{num(v[f'rmse_{k}_pp'], 2)} pp", "-",
                                    f"{num(v[f'rmse_{k}_persistence_pp'], 2)} pp"))))
    for tgt, unit, lab in (("dq", "pp", "$\\Delta q$"), ("de", "pp", "$\\Delta e$"), ("dr", "%", "$\\Delta r$")):
        a = hy[(hy.scenario == "A") & (hy.target == tgt)].set_index("model")
        b = hy[(hy.scenario == "B") & (hy.target == tgt)].set_index("model")
        for m, name in (("ROM", "ROM"), ("hybrid-GP", "ROM + GP residual"), ("GBM", "GBM (data only)")):
            ref = (f"{num(a.loc['persistence', 'rmse_pp'], 2)} / {num(b.loc['persistence', 'rmse_pp'], 2)} {unit}"
                   if m == "ROM" else "-")
            rows.append(dict(zip(cols, (f"{name}: {lab}", f"{num(a.loc[m, 'rmse_pp'], 2)} {unit}",
                                        f"{num(b.loc[m, 'rmse_pp'], 2)} {unit}", ref))))
    notes = ("RMSE of out-of-sample predictions. A: leave-one-protocol-group-out; B: trained on data up to 200 d, "
             "evaluated afterwards. Persistence: no further change (for the modes, scenario A only). pp: "
             "percentage points of the initial value; $\\Delta r$ in % of the initial resistance. Selected ROM "
             f"structure: {sel}; GP: Gaussian process; GBM: gradient-boosted trees.")
    write_table(pd.DataFrame(rows).fillna(""), TABLES, "Table_3_validation",
                "Out-of-sample validation of the observation model and the reduced-order model (Oxford).",
                "tab:validation", notes, align="lrrr")


def table_state_ambiguity():
    sa = rc("oxford/state_ambiguity_summary.csv")
    cd = rc("benchmark/crossdataset.csv")
    cols = ["Dataset: design", "Pairs\n(cell pairs)", "Non-equivalent (%)\nL2", "Non-equivalent (%)\nL4 or all"]
    sa = sa[sa.analysis == "complete case"]
    rows = [{cols[0]: "-- Oxford (L2: resistance; L4: + voltage features, modes; complete case)"}]
    labels = {"all": "all matched pairs", "same group": "same protocol", "period": "same duty, other period",
              "cross": "different protocol"}
    for des, lab in labels.items():
        d = sa[(sa.delta == 0.0025) & (sa.design == des)].set_index("level")
        rows.append(dict(zip(cols, (lab, f"{int(d.loc['L4', 'n_pairs'])} ({int(d.loc['L4', 'n_cell_pairs'])})",
                                    est_ci(d.loc["L2", "frac_nonequivalent"], d.loc["L2", "ci_lo"],
                                           d.loc["L2", "ci_hi"], 0, pct=True),
                                    est_ci(d.loc["L4", "frac_nonequivalent"], d.loc["L4", "ci_lo"],
                                           d.loc["L4", "ci_hi"], 0, pct=True)))))
    rows.append({cols[0]: "-- Stanford (impedance resistances at matched SOH, 19 cells)"})
    for q, lab in (("state non-equivalence (primary_soc50_100)", "50 and 100 % SoC (primary)"),
                   ("state non-equivalence (soc0_50_100)", "0, 50 and 100 % SoC"),
                   ("state non-equivalence (soc25_50_75_100)", "25, 50, 75 and 100 % SoC"),
                   ("state non-equivalence (all_five_soc)", "all five SoC levels")):
        r = cd[(cd.dataset == "Stanford") & (cd.quantity == q) & cd.design.str.endswith("0.0025")].iloc[0]
        rows.append(dict(zip(cols, (lab, f"{int(r.n_pairs)}", "-",
                                    est_ci(r.frac_nonequivalent, r.ci_lo, r.ci_hi, 0, pct=True)))))
    rows.append({cols[0]: "-- Bayreuth (end of test, capacity-matched; state: pulse resistances, DVA peak)"})
    for des, lab in (("capacity-matched cross-condition, delta 0.0025", "different condition"),
                     ("replicate pairs (reference)", "replicates (reference)")):
        r = cd[(cd.dataset == "Bayreuth") & (cd.quantity == "state non-equivalence (EoL check-up)")
               & (cd.design == des)].iloc[0]
        rows.append(dict(zip(cols, (lab, f"{int(r.n_pairs)}", "-",
                                    est_ci(r.frac_nonequivalent, r.ci_lo, r.ci_hi, 0, pct=True)))))
    notes = ("Share of capacity- or SOH-matched pairs ($|\\Delta q| \\leq 0.25$ pp) whose measured states differ "
             "beyond the noise-aware tolerance, with 95 % intervals (vertex bootstrap over cells; Wilson interval "
             "for the disjoint Bayreuth replicate pairs). Oxford: matched state pairs (cell pairs in parentheses; a "
             "cell pair contributes several matched check-ups) with every feature of L2-L4 measured in both states "
             "(complete case); a missing measurement is never counted as equivalence. L2: resistance increase and "
             "polarization resistance; L4: adds the mean C/2 voltage, the rate capability and the degradation modes. "
             "Stanford: the four rows use different sets of impedance features of the same 19 cells; more features "
             "give more opportunities to exceed a tolerance. Bayreuth: a pair is non-equivalent if its distance "
             "(pulse resistances and DVA peak) strictly exceeds the 95th percentile of the replicate pairs (an "
             "in-sample reference); capacity is used for matching only.")
    write_table(pd.DataFrame(rows).fillna(""), TABLES, "Table_4_state_ambiguity",
                "Electrochemical state ambiguity at matched capacity in three datasets (measured).",
                "tab:ambiguity", notes, align="lrrr")


def est_ci_2l(x, lo, hi, digits: int = 2, pct: bool = False) -> str:
    """'estimate' and '[lo, hi]' on two lines (multi-line table cell)."""
    c = ci(lo, hi, digits, pct)
    return num(x, digits, pct) if c == "-" else f"{num(x, digits, pct)}\n{c}"


def table_horizons():
    hs = rc("oxford/horizon_summary.csv")
    hs["norm"] = hs.norm.astype(str).str.replace(".0", "", regex=False)
    ce = rc("counterfactual/cf_equivalence.csv")
    ce = ce[np.isclose(ce.delta, 0.0025) & (ce.weighting == "cell pair")].set_index("subset")
    bj = rj("benchmark/benchmark.json")
    S100, S200, RM = "$S(100\\,\\mathrm{d})$", "$S(200\\,\\mathrm{d})$", "RMST$_{200}$\n(d)"
    A0, A200, ARM = "Absolute:\nviolated at\norigin", "Absolute:\n$S(200\\,\\mathrm{d})$", "Absolute:\nRMST$_{200}$ (d)"
    cols = ["Design", "Cell pairs\n(origin pairs)", S100, S200, RM, A0, A200, ARM]
    rows = [{"Design": "-- Measured (common future protocol; $\\varepsilon = 1$)"}]
    for des, lab in (("replicate", "Oxford: replicates"), ("shifted", "Oxford: same protocol, shifted origin"),
                     ("period", "Oxford: same duty, other period")):
        sel = lambda kind: hs[(hs.design == des) & (hs.kind == kind) & (hs.norm == "inf") & (hs.eps == 1.0)]
        pick = lambda d: (d[d.delta.isna()] if des == "replicate" else d[np.isclose(d.delta, 0.0025)]).iloc[0]
        r, a = pick(sel("inc")), pick(sel("abs"))
        rows.append(dict(zip(cols, (lab, f"{int(r.n_cell_pairs)} ({int(r.n_records)})",
                                    est_ci_2l(r.S100, r.S100_ci_lo, r.S100_ci_hi, 2), num(r.S200, 2),
                                    est_ci_2l(r.RMST200, r.RMST200_ci_lo, r.RMST200_ci_hi, 0),
                                    num(a.frac_initial_violation, 2), num(max(a.S200, 0.0), 2),
                                    est_ci_2l(a.RMST200, a.RMST200_ci_lo, a.RMST200_ci_hi, 0)))))
    b = [k for k in bj["bayreuth_km"] if k["kind"] == "inc" and k["eps"] == 1.0 and not isinstance(k["norm"], str)
         and np.isinf(float(k["norm"]))][0]
    ba = [k for k in bj["bayreuth_km"] if k["kind"] == "abs" and k["eps"] == 1.0 and not isinstance(k["norm"], str)
          and np.isinf(float(k["norm"]))]
    rows.append(dict(zip(cols, ("Bayreuth: replicates ($S$ at 70 aging cycles)", f"{b['n']} ({b['n']})",
                                est_ci_2l(b["S_70"], b["S_70_loglog_ci_lo"], b["S_70_loglog_ci_hi"], 2)
                                if "S_70_loglog_ci_lo" in b else num(b["S_70"], 2), "-", "-",
                                num(ba[0]["frac_initial_violation"], 2) if ba and "frac_initial_violation" in ba[0]
                                else "-", "-", "-"))))
    rows.append({"Design": "-- Model counterfactual (SOH-matched origins, worst-case common future)"})
    for des, lab in (("same group", "same protocol"), ("period", "same duty, other period"),
                     ("cross", "different protocol"), ("all", "all matched pairs")):
        r = ce.loc[des]
        rows.append(dict(zip(cols, (lab, f"{int(r.n_cell_pairs)} ({int(r.n_origin_pairs)})",
                                    num(r.inc_equiv_H100, 2),
                                    est_ci_2l(r.inc_equiv_H200, r.inc_equiv_H200_ci_lo, r.inc_equiv_H200_ci_hi, 2),
                                    "-", num(r.abs_violated_at_origin, 2),
                                    est_ci_2l(r.abs_equiv_H200, r.abs_equiv_H200_ci_lo, r.abs_equiv_H200_ci_hi, 2),
                                    "-"))))
    df = pd.DataFrame(rows).fillna("")[cols]
    notes = ("Incremental columns: equivalence of the changes since the origin ($D_{\\mathrm{inc}}$, Eq. 2); "
             "absolute columns: equivalence of the performance itself, including the difference at the origin "
             "($D_{\\mathrm{abs}}$). $S(t)$: probability that the pair is still equivalent after $t$ days (measured: "
             "weighted Kaplan-Meier, weights 1 / records of the cell pair, with 95 % vertex-bootstrap intervals; "
             "Bayreuth: Kaplan-Meier with a log-log Greenwood interval; model: share of origin pairs whose divergence "
             "stays $\\leq 1$ up to $t$ under every one of the nine common futures (worst case per origin pair, "
             "incremental and absolute alike), each physical cell pair weighted equally and its weight divided "
             "equally over its origin pairs, with 95 % vertex-bootstrap intervals). RMST$_{200}$: restricted mean "
             "equivalence horizon up to 200 d. Violated at origin: share of pairs with $D_{\\mathrm{abs}}(0) > 1$. "
             "Model rows: origin pairs with $|\\Delta q_0| \\leq 0.25$ pp; cell pairs (origin pairs) in the second "
             "column. The observable/latent attribution of the model divergence is given in Table S8.")
    write_table(df, TABLES, "Table_5_horizons",
                "Incremental and absolute equivalence horizons: measured and model counterfactual.",
                "tab:horizons", notes, align=f"{L}p{{2.9cm}}rrrrrrr", wide=True, tabcolsep=2, size=r"\scriptsize")


BENCH_NAMES = {"EPE-PD stochastic": "EPE-PD, stochastic", "EPE-PD model": "EPE-PD, deterministic",
               "noise-only probability": "noise-only null", "state distance": "state distance (L4)",
               "degradation modes": "degradation modes", "voltage": "voltage features", "resistance": "resistance",
               "history (age)": "history (age)", "history (EFC)": "history (EFC)", "SOH-only": "SOH difference",
               "logistic": "logistic (grouped CV)"}


def table_benchmark():
    M0 = rc("benchmark/benchmark_metrics.csv")
    M0 = M0[M0.support == "common"]
    M, N = M0[M0.label == "D > 1"], M0[M0.label == "beyond noise"]
    names = {k: BENCH_NAMES[k] for k in ("EPE-PD stochastic", "EPE-PD model", "noise-only probability",
                                         "state distance", "degradation modes", "history (age)", "SOH-only",
                                         "logistic")}
    cols = ["Score", "AUC\n100 d", "AUC\n200 d", "Brier\n200 d", "AUC 200 d,\nbeyond noise"]
    rows = []
    for s_, lab in names.items():
        r = {"Score": lab}
        for h in (100, 200):
            d = M[(M.horizon == h) & (M.score == s_)].iloc[0]
            r[f"AUC\n{h} d"] = est_ci(d.auc, d.auc_ci_lo, d.auc_ci_hi, 2)
        d = M[(M.horizon == 200) & (M.score == s_)].iloc[0]
        r["Brier\n200 d"] = num(d.brier, 3) if np.isfinite(d.brier) else "-"
        e = N[(N.horizon == 200) & (N.score == s_)]
        r["AUC 200 d,\nbeyond noise"] = est_ci(e.auc.iloc[0], e.auc_ci_lo.iloc[0], e.auc_ci_hi.iloc[0], 2) \
            if len(e) else "(label)"
        rows.append(r)
    ref = {h: M[(M.horizon == h) & (M.score == "EPE-PD stochastic")].iloc[0] for h in (100, 200)}
    refn = N[(N.horizon == 200) & (N.score == "EPE-PD stochastic")].iloc[0]
    rows.append({"Score": "prevalence only", "AUC\n100 d": "0.50", "AUC\n200 d": "0.50",
                 "Brier\n200 d": num(ref[200].brier_reference, 3), "AUC 200 d,\nbeyond noise": "0.50"})
    df = pd.DataFrame(rows)[cols]
    notes = (f"Oxford records with a common future protocol; labels: measured $D_{{\\mathrm{{inc,max}}}}(H) > 1$ and "
             "divergence beyond the 95 % quantile of the record's own noise-only null, which the noise-only score "
             f"defines. {int(ref[100].n_records)} / {int(ref[200].n_records)} records from {int(ref[100].n_pairs)} / "
             f"{int(ref[200].n_pairs)} cell pairs (prevalence {num(ref[100].prevalence, 2)} / "
             f"{num(ref[200].prevalence, 2)}; beyond noise at 200 d: {num(refn.prevalence, 2)}) at 100 / 200 d. "
             "AUC with 95 % vertex-bootstrap intervals over cells. Model, heterogeneity and noise quantities of the "
             "EPE-PD scores are estimated without the groups of the two cells. Paired differences, within-design "
             "AUCs and all horizons: Tables S13 and S14.")
    write_table(df, TABLES, "Table_6_benchmark", "Benchmark: discrimination and calibration of equivalence scores.",
                "tab:benchmark", notes, align="lrrrr", wide=True)


# ------------------------------------------------------------------------------------------ supporting

def table_oxford_protocols():
    oc = rc("audit/oxford_cells.csv")
    g = oc.groupby(["group", "protocol"]).agg(cells=("cell_id", "size"), t_min=("t_end_days", "min"),
                                               t_max=("t_end_days", "max"), efc_min=("EFC_end", "min"),
                                               efc_max=("EFC_end", "max"), q_min=("q_last", "min"),
                                               q_max=("q_last", "max"), rpt=("n_rpt_valid", "sum")).reset_index()
    rows = [{"Group": f"G{int(r.group)}", "Protocol": re.sub(r"(\d)%", r"\1 %", r.protocol).replace("ageing", "aging"), "Cells": f"{r.cells}",
             "Valid\ncheck-ups": f"{r.rpt}", "Test time\n(d)": span(r.t_min, r.t_max, 0),
             "EFC": span(r.efc_min, r.efc_max, 0), "Final $q$": span(r.q_min, r.q_max, 2)} for r in g.itertuples()]
    notes = ("Test time: cumulative test time (idle periods not recorded); EFC: equivalent full cycles; $q$: C/2 "
             "capacity relative to the reference value; ranges over the cells of a group.")
    write_table(pd.DataFrame(rows), TABLES, "Table_S1_oxford_protocols",
                "Oxford protocol groups: cells, check-ups, test time, cycling and final capacity.", "tab:S_oxford",
                notes, align=f"l{L}p{{5.0cm}}rrrrr", wide=True, tabcolsep=4)


def table_rom_parameters():
    t = rc("model/rom_parameter_table.csv")
    t = t[~t.symbol.str.startswith("rho_exposure")]           # exposure law: not selected (sensitivity only)
    q = "$Q_{\\mathrm{nom}}$"
    spec = {  # symbol: (LaTeX symbol, meaning, display units, display scale)
        "k_rest": ("$k_{\\mathrm{rest}}$", "SEI growth constant, storage at 90 % SoC", "mAh d$^{-1/2}$", 1e3),
        "k_float": ("$k_{\\mathrm{float}}$", "SEI growth constant, float at 4.2 V", "mAh d$^{-1/2}$", 1e3),
        "k_cyc": ("$k_{\\mathrm{cyc}}$", "SEI growth constant during cycling (CC charge)", "mAh d$^{-1/2}$", 1e3),
        "k_cv": ("$k_{\\mathrm{CV}}$", "multiplier of $k_{\\mathrm{cyc}}$ for CC-CV charging", "-", 1.0),
        "ell_init": ("$\\ell_0$", "initial passivation state (lithium in the intact SEI)", "mAh", 1e3),
        "a_p": ("$a_{\\mathrm{p}}$", "PE active-material loss per equivalent full cycle", "$10^{-4}$ EFC$^{-1}$", 1e4),
        "a_n": ("$a_{\\mathrm{n}}$", "NE active-material loss per equivalent full cycle", "$10^{-4}$ EFC$^{-1}$", 1e4),
        "b_p": ("$b_{\\mathrm{p}}$", f"PE active-material loss per SEI lithium loss (relative to {q})", "-", 1.0),
        "b_n": ("$b_{\\mathrm{n}}$", f"NE active-material loss per SEI lithium loss (relative to {q})", "-", 1.0),
        "gamma": ("$\\gamma$", "SEI renewal per Ah of throughput (passivation memory)", "$10^{-3}$ Ah$^{-1}$", 1e3),
        "theta_n": ("$\\theta_n$", "lithiation of the lost graphite", "-", 1.0),
        "rho_state_LLI_tot": ("$\\rho_{\\mathrm{LLI}}$", "resistance increase per unit lithium loss (fraction of "
                              "the lithium inventory)", "m$\\Omega$", 1e3),
        "rho_state_LAM_PE_area": ("$\\rho_{\\mathrm{PE}}$", "resistance increase per unit PE area term "
                                  "$1/(1-m_{\\mathrm{p}})-1$", "m$\\Omega$", 1e3),
        "rho_state_LAM_NE_area": ("$\\rho_{\\mathrm{NE}}$", "resistance increase per unit NE area term "
                                  "$1/(1-m_{\\mathrm{n}})-1$", "m$\\Omega$", 1e3)}

    def g(x, s):
        return "-" if not np.isfinite(x) else f"{x * s:.3g}"

    def at_bound(v, lb):
        return bool(np.isfinite(v) and np.isfinite(lb) and abs(v - lb) <= 1e-12 + 1e-6 * abs(lb))

    rows = []
    for r in t.itertuples():
        symbol, meaning, units, s = spec[r.symbol]
        if r.symbol == "theta_n":
            note = "fixed (0.2-0.8 tested)"
        elif at_bound(r.estimate, r.lower_bound):
            note = "at lower bound"
        else:
            hits = [n for n, v in (("boot.", r.boot_q025), ("LOGO", r.logo_min)) if at_bound(v, r.lower_bound)]
            note = f"{', '.join(hits)} at bound" if hits else ""
        rows.append({"Symbol": symbol, "Meaning": meaning, "Units": units, "Estimate": g(r.estimate, s),
                     "Bootstrap\n95 %": f"[{g(r.boot_q025, s)}, {g(r.boot_q975, s)}]" if np.isfinite(r.boot_q025) else "-",
                     "LOGO\nrange": f"[{g(r.logo_min, s)}, {g(r.logo_max, s)}]" if np.isfinite(r.logo_min) else "-",
                     "Note": note})
    notes = ("Calibrated on the pre-knee Oxford degradation modes (NCR18650BD, 24 °C). Bootstrap: cell-level "
             "resampling; LOGO range: estimates with one protocol group held out. Selected resistance law: "
             "$\\Delta R_{50} = \\rho_{\\mathrm{LLI}}\\,\\Delta x_{\\mathrm{LLI}} + \\rho_{\\mathrm{PE}}\\,"
             "\\Delta[1/(1-m_{\\mathrm{p}})-1] + \\rho_{\\mathrm{NE}}\\,\\Delta[1/(1-m_{\\mathrm{n}})-1]$, fitted by "
             "non-negative least squares to the 50 % SoC pulse resistance ($x_{\\mathrm{LLI}}$: lithium loss as a "
             "fraction of the lithium inventory; $m$: active-material loss fraction). 'At bound': the estimate, the "
             "lower bootstrap quantile (boot.) or the lowest LOGO estimate lies at the lower parameter bound.")
    write_table(pd.DataFrame(rows), TABLES, "Table_S4_rom_parameters", "Reduced-order model parameters.",
                "tab:S_parameters", notes, align=f"l{L}X{L}p{{1.7cm}}rll{L}p{{1.6cm}}", wide=True,
                size=r"\scriptsize", tabcolsep=3)


def table_model_comparison():
    hy = rc("hybrid/hybrid_summary.csv")
    pl = rc("hybrid/hybrid_plausibility.csv")
    names = {"ROM": "ROM (physics)", "hybrid-GP": "ROM + GP residual", "hybrid-GBM": "ROM + GBM residual",
             "physfeat-GBM": "GBM, physics features", "GBM-mono": "GBM, monotone", "GBM": "GBM", "GP": "GP",
             "persistence": "persistence"}
    rows = []
    for scen in ("A", "B"):
        rows.append({"Model": f"-- Scenario {scen}: " + ("protocol group held out" if scen == "A"
                                                         else "trained on $t \\leq 200$ d")})
        agg = pl[pl.scenario == scen].groupby("model")[["n_reversals", "n_steps"]].sum()
        for m, lab in names.items():
            r = {"Model": lab}
            for tgt, head in (("dq", "RMSE $\\Delta q$\n(pp)"), ("de", "RMSE $\\Delta e$\n(pp)"),
                              ("dr", "RMSE $\\Delta r$\n(%)")):
                d = hy[(hy.scenario == scen) & (hy.target == tgt) & (hy.model == m)].iloc[0]
                r[head] = num(d.rmse_pp, 2)
                if tgt == "dq":
                    r["$\\Delta$RMSE vs ROM,\n$\\Delta q$ (pp)"] = "-" if m == "ROM" else est_ci(
                        d.rmse_minus_rom_pp, d.diff_ci_lo, d.diff_ci_hi, 2)
                    r["90 % coverage,\n$\\Delta q$"] = num(d.coverage_90, 2)
            r["Non-physical\nsteps"] = f"{num(agg.n_reversals.get(m, np.nan) / agg.n_steps.get(m, np.nan), 1, pct=True)} %" \
                if m in agg.index else "-"
            rows.append(r)
    df = pd.DataFrame(rows).fillna("")
    notes = ("RMSE in pp ($\\Delta q$, $\\Delta e$) and % ($\\Delta r$). $\\Delta$RMSE: difference to the ROM with "
             "95 % cell-cluster bootstrap interval (negative: better than the ROM). 90 % coverage: share of measured "
             "values inside the nominal 90 % prediction interval. Non-physical steps: share of forecast steps with "
             "capacity or energy gain or resistance decrease. GP: Gaussian process; GBM: gradient-boosted trees.")
    write_table(df, TABLES, "Table_S6_model_comparison", "Physics, hybrid and data-driven forecasts (Oxford).",
                "tab:S_models", notes, align=f"{L}p{{2.9cm}}rrrrrr", wide=True, size=r"\scriptsize", tabcolsep=3)


def table_replicate_calibration():
    rv = rc("heterogeneity/replicate_validation.csv")
    hj = rj("heterogeneity/heterogeneity.json")
    ks, ksc = hj["ks_pit_uniform_pvalues"], hj.get("ks_pit_uniform_pvalues_components", {})
    order = ["measured", "noise only (independent)", "noise only", "initial state + noise",
             "heterogeneity + initial state + noise", "heterogeneity + initial state (no noise)"]
    lab = {"measured": "measured", "noise only (independent)": "noise only, independent",
           "noise only": "noise only, co-test correlated", "initial state + noise": "+ initial state",
           "heterogeneity + initial state + noise": "+ cell heterogeneity",
           "heterogeneity + initial state (no noise)": "heterogeneity, no noise"}

    def p3(p):
        return "-" if p is None else ("< 0.001" if p < 1e-3 else num(p, 3))

    rows = []
    for h in (50, 100, 200):                       # long layout: sources compared within each horizon
        for s in order:
            d = rv[(rv.source == s) & (rv.horizon == h)].iloc[0]
            r = {"$H$ (d)": str(h), "Source": lab[s], "Median": num(d["median"], 2), "> 1": num(d.frac_gt1, 2),
                 "KS $p$\ntotal": p3(ks.get(f"{s}|H{h}"))}
            for k, name in zip("qre", ("capacity", "resistance", "energy")):
                r[f"KS $p$\n{name}"] = p3(ksc.get(f"{s}|H{h}|{k}"))
            rows.append(r)
    df = pd.DataFrame(rows)
    n_pairs = int(rv[rv.source == "measured"].n_pairs.max())
    notes = (f"Replicate pairs of Oxford cells ({n_pairs} pairs; origin at the first co-timed tests with a complete "
             "performance vector, i.e. a common age; groups 5 and 6 excluded). Median: median of "
             "$D_{\\mathrm{inc,max}}(H)$ over the pairs; '> 1': share of pairs with $D_{\\mathrm{inc,max}}(H) > 1$; "
             "KS $p$: Kolmogorov-Smirnov test of uniformity of the probability integral transform of the measured "
             "divergence under the stochastic model (small values reject the model), for the total divergence and "
             "for its capacity, resistance and energy components. Pairs that share a cell are not independent, so "
             "the $p$-values are approximate. Noise only: measurement noise of identical cells, independent or "
             "correlated between co-tested cells; + initial state: adds the measured state differences at the "
             "origin; + cell heterogeneity: adds the cell-specific rate multipliers.")
    write_table(df, TABLES, "Table_S7_replicate_calibration",
                "Replicate divergence: measured and nested stochastic models.", "tab:S_replicates", notes,
                align="r" + f"{L}p{{4.6cm}}" + "rrrrrr", size=r"\footnotesize", tabcolsep=4)


def table_information_ladder():
    ms = rc("mpa/mpa_summary.csv").set_index("level")
    info = json.loads((RESULTS / "mpa" / "mpa.json").read_text())
    lv = {"L1": "L1: capacity", "L2": "L2: + resistance", "L3": "L3: + voltage features", "L4": "L4: + degradation modes",
          "Hst": "H: capacity + history", "L4+Hst": "L4 + history"}
    rows = []
    for k, lab in lv.items():
        m = ms.loc[k]
        r = {"Information level": lab, "Median\nmembers": num(m.median_n_supported, 0),
             "Median $P_{\\mathrm{equiv}}$\n[95 % CI]": est_ci(m.median_P_equiv, m.median_P_equiv_lo,
                                                                m.median_P_equiv_hi, 2),
             "Median\n$\\Gamma_L^{95}$": num(m.median_Gamma95, 2), "Median\nsample range": num(m.median_Gamma, 2)}
        rows.append(r)
    n_t, n_s = int(ms.loc["L1", "n_targets"]), int(ms.loc["L1", "n_targets_supported"])
    notes = (f"Virtual population of {info['n_members']:,} members".replace(",", " ")
             + f" and {n_t} targets; the model columns are medians over the {n_s} targets with at least "
             f"{info['min_n']} members at every level (common support; "
             f"{num(100 * ms.loc['L4+Hst', 'frac_sparse'], 1)} % of all targets have fewer members at level "
             "L4 + history), with 95 % intervals from resampling the targets. Members: size of the feasible set. "
             "$P_{\\mathrm{equiv}}$: probability that a feasible member stays within the tolerance of the target for "
             "200 d (worst case over futures). $\\Gamma_L^{95}$: 95 % quantile of the divergence between two feasible "
             "members (tolerance units, worst case over futures, first 200 d); sample range: largest divergence "
             "between two members, a lower bound of the prognostic diameter that grows with the number of members. "
             "The real-cell check of the feasible sets is given in Table S10.")
    write_table(pd.DataFrame(rows), TABLES, "Table_S9_information_ladder",
                "Measurement-dependent predictive ambiguity (model).", "tab:S_ladder", notes,
                align=f"{L}p{{3.4cm}}rrrr", size=r"\scriptsize", tabcolsep=4)


def table_sobol():
    s = rc("sensitivity/sobol_indices.csv")
    lab = {"z_ur_a": "$u_r$, cell a", "z_ur_b": "$u_r$, cell b", "z_us_a": "$u_s$, cell a", "z_us_b": "$u_s$, cell b",
           "duty_f": "future duty", "cccv_f": "future CC-CV share", "float_f": "future float share",
           "rate_f": "future C-rate", "rho_LLI": "$\\rho_{\\mathrm{LLI}}$", "rho_LAMPE": "$\\rho_{\\mathrm{PE}}$",
           "theta_n": "$\\theta_n$", "dq_star": "matched loss $\\Delta q^*$", "k_cyc": "$k_{\\mathrm{cyc}}$",
           "k_cv": "$k_{\\mathrm{CV}}$", "gamma": "$\\gamma$"}
    for w in ("a", "b"):
        for n, l in (("duty", "duty"), ("cccv", "CC-CV share"), ("float", "float share"), ("rate", "C-rate")):
            lab[f"{n}_{w}"] = f"history {w}, {l}"
    d = s[s.output == "Dinc"].sort_values("ST", ascending=False).head(10)
    q = s[s.output == "Dinc_q"].set_index("input")
    rows = [{"Input": lab.get(r.input, r.input), "$S_1$": est_ci(r.S1, r.S1 - r.S1_conf, r.S1 + r.S1_conf, 2),
             "$S_T$": est_ci(r.ST, r.ST - r.ST_conf, r.ST + r.ST_conf, 2),
             "$S_T$\ncapacity": num(q.loc[r.input, "ST"], 2)} for r in d.itertuples()]
    sj = rj("sensitivity/sensitivity.json")
    notes = (f"Saltelli sampling with {sj['N_SOBOL']} base samples over {sj['problem']['num_vars']} inputs "
             f"(history and future duty limited to the validated range $\\leq 1/6$); output: counterfactual "
             "$D_{\\mathrm{inc,max}}(200\\,\\mathrm{d})$; the ten inputs with the largest total index $S_T$ are shown. "
             "$S_1$: first-order index. $S_T$ capacity: total index for the capacity component of the divergence "
             "alone. Intervals: 95 % bootstrap. The heterogeneity multipliers $u_r$ (resistance growth) and $u_s$ "
             "(SEI growth) enter as quantiles of their estimated between-cell distributions (2.5-97.5 %), varied "
             "independently.")
    write_table(pd.DataFrame(rows), TABLES, "Table_S11_sobol", "Global sensitivity of the counterfactual divergence.",
                "tab:S_sobol", notes, align=f"{L}p{{3.4cm}}rrr", tabcolsep=5)


def table_robustness():
    rm = rc("sensitivity/robust_model.csv")
    rw = rc("sensitivity/robust_weights.csv")
    rw = rw[rw.norm.astype(str) == "inf"]
    rm_all = rm[rm.subset == "all"]
    rm_g6 = rm[rm.subset == "without G6"]
    x0 = rm_all[rm_all.variant == "SEI+renewal (selected)"].iloc[0]
    rows = [{"Variant": f"-- Model structure (counterfactual, {int(x0.n_cell_pairs)} cell pairs, "
                        f"{int(x0.n_pairs)} origin pairs)"}]
    lab = {"SEI+renewal (selected)": "SEI + renewal (selected)", "SEI (no renewal)": "SEI only",
           "exposure resistance law": "exposure resistance law", "theta_n = 0.2": "$\\theta_n = 0.2$",
           "theta_n = 0.8": "$\\theta_n = 0.8$"}
    for k, l in lab.items():
        r = rm_all[rm_all.variant == k].iloc[0]
        g = rm_g6[rm_g6.variant == k].iloc[0]
        rows.append({"Variant": l, "Median": num(r.median_cell_pair, 2), "90th percentile": num(r.q90_cell_pair, 2),
                     "Share > 1": est_ci(r.frac_gt1_cell_pair, r.frac_gt1_cell_pair_ci_lo, r.frac_gt1_cell_pair_ci_hi, 2),
                     "Share > 1,\nwithout G6": num(g.frac_gt1_cell_pair, 2)})
    rows.append({"Variant": "-- Tolerance scales (measured pairs)"})
    wl = {"baseline [1, 5, 1] %": "baseline $s = [1, 5, 1]$ %", "q, e x0.5": "$s_q, s_e \\times 0.5$",
          "q, e x2": "$s_q, s_e \\times 2$", "r x0.5": "$s_r \\times 0.5$", "r x2": "$s_r \\times 2$",
          "q, e only": "$q, e$ only", "capacity only": "$q$ only", "resistance only": "$r$ only"}
    for k, l in wl.items():
        v = [rw[(rw.design == d) & (rw.variant == k)].frac_gt1_H100.iloc[0] for d in ("replicate", "shifted", "period")]
        rows.append({"Variant": l, "Median": "", "90th percentile": "", "Share > 1": " / ".join(num(x, 2) for x in v)})
    notes = ("Model-structure rows: median, 90th percentile and share above 1 of the counterfactual "
             "$D_{\\mathrm{inc,max}}(200\\,\\mathrm{d})$ under the worst-case common future, each physical cell pair "
             "weighted equally (weight divided over its origin pairs), with a 95 % vertex-bootstrap interval; "
             "without G6: origin pairs without a cell of group 6. Tolerance-scale rows: share "
             "of measured pairs with $D_{\\mathrm{inc,max}}(100\\,\\mathrm{d}) > 1$ for replicates / same protocol with "
             "shifted origin / same duty in another period; $s = [s_q, s_r, s_e]$ are the tolerance scales of "
             "capacity, resistance and energy.")
    df = pd.DataFrame(rows).fillna("")[["Variant", "Median", "90th percentile", "Share > 1", "Share > 1,\nwithout G6"]]
    write_table(df, TABLES, "Table_S12_robustness",
                "Robustness to the model structure and to the tolerance scales.", "tab:S_robust", notes,
                align="lrrrr")


def table_postknee():
    pk = rj("postknee/postknee.json")
    rows = [{"Quantity": f"knee onset, {k['cell_id'].replace('OX-', '')}", "Value": f"{num(k['knee_onset'], 0)} EFC",
             "Note": f"knee point {num(k['knee_point'], 0)} EFC"} for k in pk["knees"]]
    rows.append({"Quantity": "knee onset, mean (SD)",
                 "Value": f"{num(pk['onset_EFC_mean'], 0)} ({num(pk['onset_EFC_sd'], 0)}) EFC",
                 "Note": f"CV {num(pk['onset_EFC_cv'], 2)}"})
    order = {"pre-knee": 0, "transition": 1, "post-knee": 2}
    for e in sorted(pk["model_error_by_regime"], key=lambda e: order.get(e["regime"], 9)):
        rows.append({"Quantity": f"ROM RMSE, {e['regime']} regime",
                     "Value": f"{num(e['rmse_dq'], 1)} pp ($\\Delta q$)",
                     "Note": f"{num(e['rmse_dr'], 1)} % ($\\Delta r$); {e['n']} check-ups"})
    notes = ("Knee onset and knee point from a two-segment fit of capacity against equivalent full cycles (EFC). "
             "ROM RMSE: error of the reduced-order model calibrated before the knee, by regime of the check-up "
             "(before the onset, between onset and knee point, after the knee point).")
    write_table(pd.DataFrame(rows), TABLES, "Table_S15_postknee",
                "Group 5 (continuous C/2 cycling): knee timing and extrapolation error of the pre-knee model.",
                "tab:S_postknee", notes, align="lrl")


def table_numerics():
    nv = rj("model/rom_numerical_verification.json")
    cn = rj("counterfactual/cf_numerics.json")
    sc = nv["splitting_convergence"]
    rows = [{"Check": "storage step: closed form vs implicit Radau solver", "Result":
             f"max. abs. error {nv['storage_exact_vs_radau_abs_err_Ah']:.1e} Ah"},
            {"Check": "operator splitting, observed order (step $h \\to h/2$)", "Result":
             f"{num(nv['observed_order_L'][0], 2)}-{num(nv['observed_order_L'][-1], 2)} (theoretical 2)"},
            {"Check": f"splitting error at $h$ = {sc[-1]['h_max']:g} d", "Result":
             f"{sc[-1]['err_L']:.1e} Ah (lithium loss)"},
            {"Check": "change of the modes, $h$ = 0.25 d vs 0.03125 d", "Result":
             f"{nv['max_mode_change_hmax_0.25_vs_0.03125']:.1e} (fraction)"},
            {"Check": "monotonicity of lithium loss and active-material loss", "Result":
             f"max. decrease {nv['max_decrease_of_lithium_loss_or_LAM']:.1g}"},
            {"Check": "counterfactual grid (600 vs 3000 time points)", "Result":
             f"max. change of the weighted increment {num(cn['max_weighted_increment_change_600_vs_3000_points'], 3)}"},
            {"Check": "infeasible counterfactual nodes", "Result": f"{cn['n_infeasible_nodes']} of {cn['n_nodes']}"},
            {"Check": "run time (calibration and validation, 14 workers)", "Result":
             f"{num(nv['seconds_full_calibration_and_validation'], 0)} s"}]
    write_table(pd.DataFrame(rows), TABLES, "Table_S5_numerical_verification", "Numerical verification of the models.",
                "tab:S_numerics", None, align=f"{L}X{L}p{{6.0cm}}", wide=True)


def table_stanford_sensitivity():
    s = rj("stanford/summary.json")
    rows = []
    c0 = "Matching window $\\delta$ (pp)"
    for name, recs, n in (("Standard spectra", s["by_delta"], s["n_cells"]),
                          ("Including S5-S7 (multi-temperature spectra)", s["sensitivity_with_acrs_cells"]["by_delta"],
                           s["sensitivity_with_acrs_cells"]["n_cells"])):
        rows.append({c0: f"-- {name}, {n} cells"})
        for r in recs:
            if r["feature_set"] != "primary_soc50_100":
                continue
            rows.append({c0: num(100 * r["delta"], 2), "Pairs": f"{r['n_pairs']}",
                         "Non-equivalent (%)": est_ci(r["frac_nonequivalent"], r["ci_lo"], r["ci_hi"], 0, pct=True)})
    fs = {"primary_soc50_100": "50 and 100 % SoC (primary)", "soc0_50_100": "0, 50 and 100 % SoC",
          "soc25_50_75_100": "25, 50, 75 and 100 % SoC", "all_five_soc": "all five SoC levels"}
    for name, recs, n in (("Feature sets at $\\delta$ = 0.25 pp, standard spectra", s["by_delta"], s["n_cells"]),
                          ("Feature sets at $\\delta$ = 0.25 pp, including S5-S7",
                           s["sensitivity_with_acrs_cells"]["by_delta"], s["sensitivity_with_acrs_cells"]["n_cells"])):
        rows.append({c0: f"-- {name}, {n} cells"})
        for k, lab in fs.items():
            r = [x for x in recs if x["feature_set"] == k and np.isclose(x["delta"], 0.0025)]
            if not r:
                continue
            r = r[0]
            pairs = (f"{r['n_pairs']} of {r['n_pairs_available']}" if r.get("n_incomplete") else f"{r['n_pairs']}")
            bounds = (f" (bounds {num(r['frac_lower'], 0, pct=True)}-{num(r['frac_upper'], 0, pct=True)})"
                      if r.get("n_incomplete") else "")
            rows.append({c0: lab, "Pairs": pairs,
                         "Non-equivalent (%)": est_ci(r["frac_nonequivalent"], r["ci_lo"], r["ci_hi"], 0, pct=True)
                         + bounds})
    notes = ("Pairs of cells with $|\\Delta \\mathrm{SOH}| \\leq \\delta$; non-equivalent: share of pairs whose "
             "impedance resistances differ beyond the noise-aware tolerance, with 95 % vertex-bootstrap intervals. "
             "Upper blocks: resistances at 50 and 100 % SoC (primary set). Lower blocks: the same pairs judged with "
             "more SoC levels; each added feature is another opportunity to exceed a tolerance, so the share rises "
             "with the number of features. Pairs with a feature missing in one state are excluded (complete case, "
             "'n of N' pairs) and never counted as equivalent; bounds: logical range over all N pairs if none or "
             "all of the undetermined incomplete pairs were non-equivalent (not a confidence interval). The 19-cell rows change the features of fixed pairs; the rows including "
             "S5-S7 also change the cell population.")
    write_table(pd.DataFrame(rows).fillna(""), TABLES, "Table_S2_stanford_sensitivity",
                "Stanford: sensitivity of the state non-equivalence to the matching window, the feature set and "
                "the cell set.", "tab:S_stanford", notes, align=f"{L}p{{6.0cm}}rr")


def table_benchmark_full():
    M = rc("benchmark/benchmark_metrics.csv")
    M = M[M.support == "common"]
    H = (50, 100, 200)
    cols = ["Score"] + [f"AUC\n{h} d" for h in H] + [f"Brier\n{h} d" for h in H]
    rows, info = [], {}
    for lab_key, title in (("D > 1", "-- Label: $D_{\\mathrm{inc,max}}(H) > 1$"),
                           ("beyond noise", "-- Label: divergence beyond the noise-only null (95 % quantile)")):
        rows.append({"Score": title})
        L_ = M[M.label == lab_key]
        for s, name in BENCH_NAMES.items():
            if not ((L_.score == s).any()):
                continue
            r = {"Score": name}
            for h in H:
                d = L_[(L_.horizon == h) & (L_.score == s)].iloc[0]
                r[f"AUC\n{h} d"] = est_ci_2l(d.auc, d.auc_ci_lo, d.auc_ci_hi, 2)
                r[f"Brier\n{h} d"] = num(d.brier, 3) if np.isfinite(d.brier) else "-"
            rows.append(r)
        ref = {h: L_[(L_.horizon == h) & (L_.score == "EPE-PD stochastic")].iloc[0] for h in H}
        rows.append({"Score": "prevalence only", **{f"AUC\n{h} d": "0.50" for h in H},
                     **{f"Brier\n{h} d": num(ref[h].brier_reference, 3) for h in H}})
        info[lab_key] = ref
    df = pd.DataFrame(rows).fillna("")[cols]
    a, b = info["D > 1"], info["beyond noise"]
    notes = ("Oxford records with a common future protocol, observed for at least $H$ days: "
             + ", ".join(f"{int(a[h].n_records)} records from {int(a[h].n_pairs)} cell pairs" for h in H)
             + " at 50, 100 and 200 d. Prevalence of $D_{\\mathrm{inc,max}}(H) > 1$: "
             + " / ".join(num(a[h].prevalence, 2) for h in H) + "; beyond noise: "
             + " / ".join(num(b[h].prevalence, 2) for h in H)
             + ". The beyond-noise label compares the measured divergence with the 95 % quantile of the record's own "
             "noise-only null (identical cells observed at the record's test times), so the noise-only score defines "
             "this label and is not listed for it. AUC with 95 % vertex-bootstrap intervals over cells (weights: "
             "1 / records of the cell pair); Brier score for probabilistic scores only; prevalence only: constant "
             "prediction equal to the prevalence. The logistic model uses leave-one-group-out cross-validation.")
    write_table(df, TABLES, "Table_S13_benchmark_full",
                "Benchmark of equivalence scores for both labels and all horizons.", "tab:S_benchmark", notes,
                align=f"{L}p{{3.0cm}}rrrrrr", wide=True, size=r"\scriptsize", tabcolsep=4)


def table_noise_tolerances():
    """Measurement noise and the noise-aware tolerances of the state features (Oxford, Stanford)."""
    ox = json.loads((RESULTS / "oxford" / "state_ambiguity.json").read_text())
    st = json.loads((RESULTS / "stanford" / "summary.json").read_text())
    lab_ox = {"q": ("L1", "C/2 capacity $q$"), "dR": ("L2", "resistance increase $\\Delta R_{50}/R_{\\mathrm{ref}}$"),
              "Rp": ("L2", "polarization resistance $R_p/R_{\\mathrm{ref}}$"),
              "v": ("L3", "mean C/2 voltage $v$"), "k24": ("L3", "rate capability $k_{24}=Q_{C/2}/Q_{C/24}$"),
              "nLi": ("L4", "cyclable lithium $n_{\\mathrm{Li}}$"), "Cp": ("L4", "PE capacity $C_p$"),
              "Cn": ("L4", "NE capacity $C_n$")}
    rows = [{"Feature": "-- Oxford (relative values; tolerance = max(nominal, 3$\\sqrt{2}$ SD))"}]
    for k, (lev, lab) in lab_ox.items():
        tol = ox["tolerances"].get(k)
        rows.append({"Feature": lab, "Level": lev, "Noise SD (%)": num(100 * ox["noise_sd"][k], 2),
                     "Nominal (%)": "-" if k not in ox["nominal"] else num(100 * ox["nominal"][k], 1),
                     "Tolerance (%)": "matching" if tol is None else num(100 * tol, 2)})
    rows.append({"Feature": "-- Stanford (relative to the cell's day-0 value; tolerance = max(nominal, "
                            "3$\\sqrt{2}$ SD))"})
    rows.append({"Feature": "SOH (1C capacity)", "Level": "L1", "Noise SD (%)": num(100 * st["noise_sd"]["SOH"], 2),
                 "Nominal (%)": "-", "Tolerance (%)": "matching"})
    for k, v in st["tolerances"].items():
        kind, soc = k.split("_")[0], k.split("_")[1]
        lab = (f"ohmic resistance $R_0$, {soc} % SoC" if kind == "R0" else
               f"polarization $R_p$, {soc} % SoC")
        rows.append({"Feature": lab, "Level": "EIS", "Noise SD (%)": num(100 * st["noise_sd"][k], 2),
                     "Nominal (%)": num(100 * st["nominal_scales"][kind], 0), "Tolerance (%)": num(100 * v, 2)})
    df = pd.DataFrame(rows).fillna("")
    notes = ("Noise SD: point-to-point measurement noise (Oxford: robust SD of the interpolation residuals of each "
             "feature; for the degradation modes the larger of that value and the median block-bootstrap SD of the "
             "electrode-balance fit; Stanford: pooled residual SD of per-cell quadratic trends in time, an upper "
             "bound). The difference of two noisy measurements has SD $\\sqrt{2}$ SD, so a tolerance of "
             "3$\\sqrt{2}$ SD admits differences up to three standard deviations of pure noise. Capacity is the "
             "matching variable ($|\\Delta q| \\leq \\delta$) and has no tolerance of its own. The Stanford 0, 25 "
             "and 75 % SoC features enter sensitivity sets only.")
    write_table(df, TABLES, "Table_S3_noise_tolerances",
                "Measurement noise and noise-aware tolerances of the state features.", "tab:S_noise", notes,
                align=f"{L}p{{6.2cm}}crrr", wide=True, tabcolsep=4)



def table_benchmark_diagnostics():
    P = rc("benchmark/benchmark_paired.csv")
    G = rc("benchmark/benchmark_diagnostics.csv")
    B = rc("benchmark/benchmark_by_design.csv")
    H = (50, 100, 200)
    cols = ["Quantity"] + [f"{h} d" for h in H]
    rows = [{"Quantity": "-- Paired AUC differences, label $D_{\\mathrm{inc,max}}(H) > 1$"}]
    pairs = (("EPE-PD stochastic", "noise-only probability", "stochastic $-$ noise-only null"),
             ("EPE-PD stochastic", "SOH-only", "stochastic $-$ SOH difference"),
             ("EPE-PD model", "SOH-only", "deterministic $-$ SOH difference"),
             ("EPE-PD model", "noise-only probability", "deterministic $-$ noise-only null"),
             ("state distance", "SOH-only", "state distance $-$ SOH difference"),
             ("history (age)", "SOH-only", "history (age) $-$ SOH difference"))
    for lab_key, title in (("D > 1", None), ("beyond noise", "-- Paired AUC differences, label beyond noise")):
        if title:
            rows.append({"Quantity": title})
        for a, b_, name in pairs:
            d = P[(P.label == lab_key) & (P.score_a == a) & (P.score_b == b_)]
            if not len(d):
                continue
            r = {"Quantity": name}
            for h in H:
                x = d[d.horizon == h].iloc[0]
                r[f"{h} d"] = est_ci_2l(x["diff"], x.ci_lo, x.ci_hi, 2)
            rows.append(r)
    rows.append({"Quantity": "-- Why the stochastic score follows the noise-only null ($D > 1$)"})
    n_all = G[(G.label == "D > 1") & G.spearman_prob_pnoise.notna()].set_index("horizon").n_records
    n_common = G[(G.label == "D > 1") & (G.support == "common")].set_index("horizon").n_records
    if "support" in G:                 # Spearman rows: records with all EPE-PD scores (no support label)
        G = G[G.support.isna() | (G.support == "common")]
    g = G[(G.label == "D > 1") & G.spearman_prob_pnoise.notna()].set_index("horizon")
    for col, name, dg_ in (("spearman_prob_pnoise", "Spearman: stochastic vs noise-only", 2),
                           ("median_model", "median deterministic $D_{\\mathrm{inc,max}}$", 2),
                           ("q90_model", "90th percentile deterministic $D_{\\mathrm{inc,max}}$", 2),
                           ("spearman_pnoise_nodes", "Spearman: noise-only vs number of tests", 2)):
        rows.append({"Quantity": name, **{f"{h} d": num(g.loc[h, col], dg_) for h in H}})
    gi = G[G.auc_intercept_only_grouped_cv.notna()]
    for lab_key, name in (("D > 1", "intercept-only model, grouped CV ($D > 1$)"),
                          ("beyond noise", "intercept-only model, grouped CV (beyond noise)")):
        x = gi[gi.label == lab_key].set_index("horizon")
        rows.append({"Quantity": name, **{f"{h} d": num(x.loc[h, "auc_intercept_only_grouped_cv"], 2) for h in H}})
    rows.append({"Quantity": "-- Prevalence and stochastic-score AUC within designs ($D > 1$)"})
    for des, name in (("replicate", "replicates"), ("shifted", "same protocol, shifted origin"),
                      ("period", "same duty, other period")):
        r = {"Quantity": name}
        for h in H:
            x = B[(B.label == "D > 1") & (B.horizon == h) & (B.design == des) & (B.score == "EPE-PD stochastic")]
            r[f"{h} d"] = f"{num(x.prevalence.iloc[0], 2)} / {num(x.auc.iloc[0], 2)}" if len(x) else "-"
        rows.append(r)
    df = pd.DataFrame(rows).fillna("")[cols]
    notes = ("Paired differences: AUC of the first minus the second score on the common support of Tables 6 and "
             "S13 (records scored by every score), with 95 % vertex-bootstrap intervals over cells (2000 resamples, "
             "the same resamples for both scores and for all comparisons). Score-dependence rows (Spearman "
             "correlations and deterministic-score quantiles) use all records with both EPE-PD scores ("
             + ", ".join(str(int(n_all[h])) for h in H) + " records at " + ", ".join(str(h) for h in H)
             + " d); the intercept-only rows use the common evaluation sets ("
             + ", ".join(str(int(n_common[h])) for h in H) + " records). Intercept-only model: a "
             "constant prediction equal to the training prevalence under leave-one-group-out cross-validation; its "
             "AUC below 0.5 shows the artifact of pooling out-of-group predictions when the prevalence differs "
             "between groups, which also lowers the AUC of the logistic model. Within designs: prevalence / AUC of "
             "the stochastic EPE-PD score.")
    write_table(df, TABLES, "Table_S14_benchmark_diagnostics",
                "Benchmark diagnostics: paired comparisons, the dependence of the stochastic score on the noise "
                "model, and design composition.", "tab:S_bench_diag", notes, align=f"{L}p{{6.2cm}}rrr",
                size=r"\scriptsize", tabcolsep=4)


def table_attribution():
    S0 = rc("counterfactual/cf_attribution_sensitivity.csv")
    S = S0[S0.weighting == "cell pair"]
    cols = ["Model; pairs", "Cell pairs\n(origin pairs)", "Median\n$D_{\\mathrm{inc,max}}$", "Latent\nshare",
            "Latent share,\nworst future", "|Interaction|\n/ divergence", "Passivation\nonly", "Kinetic state\nwithout $\\ell$"]
    subs = {"same group": "same protocol", "period": "same duty, other period", "cross": "different protocol",
            "cross, with a G6 cell": "different protocol, with a G6 cell",
            "cross, without G6": "different protocol, without G6"}
    rows = []
    for var, g in S.groupby("variant", sort=False):
        rows.append({"Model; pairs": f"-- {var}"})
        for k, lab in subs.items():
            d = g[g.subset == k]
            if not len(d):
                continue
            x = d.iloc[0]
            rows.append({"Model; pairs": lab, "Cell pairs\n(origin pairs)": f"{int(x.n_cell_pairs)} ({int(x.n_pairs)})",
                         "Median\n$D_{\\mathrm{inc,max}}$": num(x.median_D, 2),
                         "Latent\nshare": est_ci_2l(x.share_K, x.share_K_ci_lo, x.share_K_ci_hi, 0, pct=True),
                         "Latent share,\nworst future": f"{num(x.share_K_worst_future, 0, pct=True)} %",
                         "|Interaction|\n/ divergence": num(x.interaction_share, 2),
                         "Passivation\nonly": num(x.get("ell_only_over_D", np.nan), 2)
                         if np.isfinite(x.get("ell_only_over_D", np.nan)) else "-",
                         "Kinetic state\nwithout $\\ell$": num(x.get("K_without_ell_over_D", np.nan), 2)
                         if np.isfinite(x.get("K_without_ell_over_D", np.nan)) else "-"})
    o = S0[(S0.weighting == "origin pair") & S0.variant.str.startswith("selected")]
    rows.append({"Model; pairs": "-- selected model, origin-pair weighting (sensitivity)"})
    for k, lab in subs.items():
        d = o[o.subset == k]
        if len(d):
            x = d.iloc[0]
            rows.append({"Model; pairs": lab, "Cell pairs\n(origin pairs)": f"{int(x.n_cell_pairs)} ({int(x.n_pairs)})",
                         "Median\n$D_{\\mathrm{inc,max}}$": num(x.median_D, 2),
                         "Latent\nshare": est_ci_2l(x.share_K, x.share_K_ci_lo, x.share_K_ci_hi, 0, pct=True),
                         "Latent share,\nworst future": f"{num(x.share_K_worst_future, 0, pct=True)} %",
                         "|Interaction|\n/ divergence": num(x.interaction_share, 2)})
    df = pd.DataFrame(rows).fillna("")[cols]
    notes = ("Model-based interpretation, not a measurement. Counterfactual $D_{\\mathrm{inc,max}}(200\\,\\mathrm{d})$ "
             "of the matched origin pairs of Table 5 under the nine common futures. Latent share: "
             "$\\sum\\phi_K / \\sum D$ of the two-factor Shapley decomposition into the observable state $O$ "
             "(degradation modes, resistance profile, performance at the origin) and the latent model state $K$ "
             "(consumed lithium, passivation state $\\ell$, active-material losses, exposures reconstructed from the "
             "measured history), over pairs and futures; worst future: the future with the largest divergence of "
             "each pair only. Aggregation: records (origin pair $\\times$ future) weighted so that every physical cell "
             "pair has equal total weight, divided equally over its origin pairs and futures; 95 % vertex-bootstrap "
             "intervals over cells (2000 resamples). Interaction: $f_{OK} - f_O - f_K$ (mean over both base cells), which the Shapley "
             "values split equally. Passivation only / kinetic state without $\\ell$: divergence caused by "
             "replacing only $\\ell$, or every latent quantity except $\\ell$, by that of the other cell "
             "(one at a time, relative to $\\sum D$). Without renewal, $\\ell$ is fixed by the consumed lithium and "
             "is not swapped separately.")
    write_table(df, TABLES, "Table_S8_attribution",
                "Sensitivity of the observable/latent attribution of counterfactual divergence (model).",
                "tab:S_attribution", notes, align=f"{L}p{{3.6cm}}rrrrrrr", wide=True, size=r"\scriptsize",
                tabcolsep=3)


def table_realcell():
    rcl = rc("figure_data/mpa_realcell_ci.csv")
    lam = rc("mpa/mpa_realcell_calibration.csv")
    info = json.loads((RESULTS / "mpa" / "mpa.json").read_text())
    variants = {"heterogeneity": "heterogeneity", "heterogeneity + protocol error": "+ protocol error",
                "heterogeneity, calibrated": "heterogeneity, calibrated"}
    lv = {"L1": "L1", "L2": "L2", "L3": "L3", "L4": "L4"}
    cols = ["Band; level", "Origins\n(cells)", "Coverage\n[95 % CI]", "Width $q$\n(pp)", "Width $r$\n(pp)",
            "Width $e$\n(pp)", "$\\lambda_q$ / $\\lambda_r$ / $\\lambda_e$\n(median)"]
    rows = []
    for subset, title in (("intersection", "primary: origins with a band at every level in all three variants"),
                          ("common", "sensitivity: origins with a band at every level, per variant"),
                          ("supported", "sensitivity: all origins with a band")):
        rows.append({"Band; level": f"-- {title.capitalize()}"})
        for var, vl in variants.items():
            for k, l in lv.items():
                d = rcl[(rcl.variant == var) & (rcl.level == k) & (rcl.subset == subset)]
                if not len(d) or not np.isfinite(d.coverage.iloc[0]):
                    continue
                x = d.iloc[0]
                lam_s = "-"
                if var.endswith("calibrated"):
                    m = lam[(lam.level == k)].dropna(subset=["lambda_q"])
                    lam_s = " / ".join(num(m[f"lambda_{c}"].median(), 2) for c in ("q", "r", "e")) if len(m) else "-"
                rows.append({"Band; level": f"{vl}, {l}", "Origins\n(cells)": f"{int(x.n_origins)} ({int(x.n_cells)})",
                             "Coverage\n[95 % CI]": est_ci(x.coverage, x.coverage_lo, x.coverage_hi, 2),
                             "Width $q$\n(pp)": num(x.width_q_pp, 1), "Width $r$\n(pp)": num(x.width_r_pp, 1),
                             "Width $e$\n(pp)": num(x.width_e_pp, 1), "$\\lambda_q$ / $\\lambda_r$ / $\\lambda_e$\n(median)": lam_s})
    cc = rc("figure_data/mpa_realcell_calibration_cost.csv")
    rows.append({"Band; level": "-- Calibration cost: calibrated / uncalibrated width (median; primary set)"})
    for x in cc.itertuples():
        rows.append({"Band; level": f"{x.level}; coverage gain {num(x.coverage_gain, 2)}",
                     "Origins\n(cells)": f"{int(x.n_origins)} ({int(x.n_cells)})",
                     "Width $q$\n(pp)": num(x.width_ratio_q, 2), "Width $r$\n(pp)": num(x.width_ratio_r, 2),
                     "Width $e$\n(pp)": num(x.width_ratio_e, 2)})
    df = pd.DataFrame(rows).fillna("")[cols]
    rc_info = info.get("realcell", {})
    notes = ("Share of the measured future increments (capacity, resistance, energy at all pre-knee test nodes "
             "within 300 d of the origin; origins with at least "
             f"{rc_info.get('H_check', 100):g} d of measured follow-up) of real cells inside the 90 % band of the feasible members of a virtual "
             "population built without the cell's protocol group (stage-17 fold estimates of the model, observation "
             "model, heterogeneity and noise), with 95 % cell-cluster bootstrap intervals. Heterogeneity: "
             "distribution-free band (order statistics of the members); + protocol error: members also carry the "
             "between-group multiplier covariance; calibrated: band half-width scaled by $\\lambda$ per output, the "
             "group-balanced 90 % quantile of the scores of inner folds that exclude the held-out group as well "
             "(no outcome of the held-out group enters its own calibration). Widths: median band width in percentage "
             "points of the reference value. Coverage: share of an origin's test nodes inside the band, averaged over "
             "origins; it is a marginal coverage, not the equivalence probability $P_{\\mathrm{equiv}}$. Coverage "
             "expected for futures exchangeable with the members: 0.90; the calibration gives no finite-sample "
             "conformal guarantee for the held-out groups. Calibration-cost rows: median ratio of the calibrated to "
             "the uncalibrated width per origin, and the coverage gain.")
    write_table(df, TABLES, "Table_S10_realcell",
                "Real-cell check of the feasible sets: coverage and width of the prediction bands, original and "
                "calibrated.", "tab:S_realcell", notes, align=f"{L}p{{3.6cm}}rrrrrr", wide=True,
                size=r"\scriptsize", tabcolsep=3)

def main():
    global TABLES
    ensure_dirs()
    if "--out" in sys.argv:
        TABLES = Path(sys.argv[sys.argv.index("--out") + 1]).resolve()
    TABLES.mkdir(parents=True, exist_ok=True)
    for f in (table_literature, table_datasets, table_validation, table_state_ambiguity, table_horizons,
              table_benchmark, table_oxford_protocols, table_stanford_sensitivity, table_noise_tolerances,
              table_rom_parameters, table_numerics, table_model_comparison, table_replicate_calibration,
              table_attribution, table_information_ladder, table_realcell, table_sobol, table_robustness,
              table_benchmark_full, table_benchmark_diagnostics, table_postknee):
        f()
        print(f"{f.__name__}: done")
    lines = ["# Tables", "", "Generated by `Code/pipeline/s23_tables.py` from saved results (`Results/`); do not edit "
             "by hand. Each table exists as `<name>.csv` (plain text) and `<name>.tex` (LaTeX, booktabs). Interval "
             "notation: estimate [95 % interval]; '-' marks quantities that do not apply.", ""]
    for e in INDEX:
        lines += [f"## {e['name']} (`{e['label']}`)", "", e["caption"], ""]
        if e["notes"]:
            lines += [f"Notes: {e['notes']}", ""]
    (TABLES / "TABLES_INDEX.md").write_text("\n".join(lines), encoding="utf-8")
    print(sorted(p.name for p in TABLES.glob("*.csv")))


if __name__ == "__main__":
    main()
