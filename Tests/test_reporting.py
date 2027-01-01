"""Tests of the table formatting helpers and of the Wilson interval."""
import numpy as np
import pandas as pd
import pytest

from epepd.reporting import (ci, column_types, est_ci, latex_escape, num, plain_text, span, to_latex, to_plain,
                             write_table)
from epepd.stats import wilson_ci


def test_number_formatting():
    assert num(0.12345, 2) == "0.12"
    assert num(-0.0001, 2) == "0.00"                 # no negative zero
    assert num(float("nan")) == "-"
    assert num(0.256, 1, pct=True) == "25.6"
    assert ci(0.1, 0.9, 1) == "[0.1, 0.9]"
    assert est_ci(0.5, float("nan"), 0.9) == "0.50"
    assert span(3.0, 3.0, 0) == "3"
    assert span(1.0, 2.0, 1) == "1.0-2.0"


def test_latex_escape_text_and_math():
    assert latex_escape("95 % interval") == r"95 \% interval"
    assert latex_escape("< 0.001") == r"\textless{} 0.001"
    assert latex_escape("272-947 d") == "272--947 d"
    assert latex_escape("[-0.34, 0.08]") == "[$-$0.34, 0.08]"
    assert latex_escape("1.75-1.98") == "1.75--1.98"
    assert latex_escape("CC-CV, G05-C05") == "CC-CV, G05-C05"
    assert latex_escape("-") == "--"
    assert latex_escape("$D_{\\mathrm{inc}} > 1$ and a_b") == "$D_{\\mathrm{inc}} > 1$ and a\\_b"
    assert latex_escape("24 °C") == r"24 \textdegree{}C"


def test_plain_text_conversion():
    assert plain_text("$S(100\\,\\mathrm{d})$") == "S(100 d)"
    assert plain_text("RMSE $\\Delta q$ (pp)") == "RMSE Δq (pp)"
    assert plain_text("$\\rho_{\\mathrm{LLI}}$") == "ρ_LLI"
    assert plain_text("mAh d$^{-1/2}$") == "mAh d^-1/2"
    assert plain_text("$\\varepsilon = 1$") == "ε = 1"
    assert plain_text("3$\\sqrt{2}$ SD, $\\sqrt{n+1}$") == "3√2 SD, √(n+1)"
    assert plain_text(3) == 3


def test_to_latex_section_rows_and_notes():
    df = pd.DataFrame({"Design": ["-- Measured", "replicates"], "S": ["", "0.63 [0.30, 0.94]"]})
    tex = to_latex(df, "Caption with 95 % CI", "tab:x", notes="Notes with 50 % SoC and $x_{1}$.")
    assert r"\multicolumn{2}{l}{\textit{Measured}} \\" in tex
    assert r"Caption with 95 \% CI" in tex
    assert r"50 \% SoC and $x_{1}$." in tex
    assert tex.count(r"\toprule") == tex.count(r"\bottomrule") == 1


def test_column_types_of_alignment_strings():
    assert column_types("lrrr") == ["l", "r", "r", "r"]
    assert column_types(r">{\raggedright\arraybackslash}p{2.6cm}X>{\centering}m{1cm}c") == ["l", "l", "l", "c"]
    assert column_types("@{}l|r@{\\,}c@{}") == ["l", "r", "c"]


def test_to_latex_multiline_cells_and_options():
    df = pd.DataFrame({"Design": ["replicates"], "Median\n(d)": ["134"], "S": ["0.63\n[0.30, 0.94]"]})
    tex = to_latex(df, "Cap", "tab:y", align=r">{\raggedright\arraybackslash}Xrr", tabcolsep=4)
    assert r"\begin{tabularx}{\linewidth}" in tex and r"\end{tabularx}" in tex
    assert r"\setlength{\tabcolsep}{4pt}" in tex
    assert r"\makecell[rb]{Median \\ (d)}" in tex                 # header: bottom-aligned
    # body cell: top-aligned; a line starting with "[" is protected from the optional argument of \\
    assert r"\makecell[rt]{0.63 \\ {}[0.30, 0.94]}" in tex
    tex2 = to_latex(pd.DataFrame({"a": ["[1, 2]", "x"], "b": ["3", "4"]}), "Cap", "tab:z")
    assert "\n{}[1, 2] & 3 \\\\\n" in tex2
    plain = to_plain(df)
    assert list(plain.columns) == ["Design", "Median (d)", "S"] and plain.iloc[0, 2] == "0.63 [0.30, 0.94]"
    with pytest.raises(ValueError):
        to_latex(df, "Cap", "tab:y", align="lr")                  # 2 alignment columns for 3 table columns


def test_write_table_outputs(tmp_path):
    df = pd.DataFrame({"$\\Delta q$ (pp)": ["1.0"], "Note": ["< 0.001"]})
    idx = []
    p_csv, p_tex = write_table(df, tmp_path, "T", "Cap", "tab:t", notes="n", index=idx)
    back = pd.read_csv(p_csv, dtype=str)
    assert list(back.columns) == ["Δq (pp)", "Note"] and back.iloc[0, 1] == "< 0.001"
    assert r"$\Delta q$ (pp)" in p_tex.read_text(encoding="utf-8")
    assert idx == [dict(name="T", label="tab:t", caption="Cap", notes="n")]


@pytest.mark.parametrize("k,n", [(0, 10), (3, 24), (12, 20), (24, 24)])
def test_wilson_interval_matches_statsmodels(k, n):
    from statsmodels.stats.proportion import proportion_confint
    lo, hi = wilson_ci(k, n)
    lo_ref, hi_ref = proportion_confint(k, n, alpha=0.05, method="wilson")
    assert lo == pytest.approx(lo_ref, abs=1e-12)
    assert hi == pytest.approx(hi_ref, abs=1e-12)
    assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_wilson_interval_empty_sample():
    assert all(np.isnan(wilson_ci(0, 0)))
