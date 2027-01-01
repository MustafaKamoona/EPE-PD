"""Formatting helpers for numerical tables (CSV and LaTeX booktabs).

A table is a ``pandas.DataFrame`` of already formatted strings. Cells, column names, captions and
notes may contain inline LaTeX math (``$...$``). Each table is written twice:

* ``<name>.csv``: plain UTF-8 text; inline math is converted to readable Unicode
  (``$\\Delta q$`` -> ``Δq``), so the file is usable without LaTeX;
* ``<name>.tex``: a booktabs ``table`` environment; text outside math is escaped, numeric ranges get
  en dashes and negative numbers a true minus sign.

Rows whose first cell starts with ``"-- "`` are section rows: they span the LaTeX table in italics and
are kept as they are in the CSV. A line break (``"\\n"``) in a column name or a cell gives a
multi-line LaTeX cell (``\\makecell``, package makecell) and a space in the CSV. An alignment string containing
``X`` gives a ``tabularx`` table of the full line width (package tabularx).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{",
                  "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}",
                  ">": r"\textgreater{}", "°": r"\textdegree{}", "×": r"$\times$", "±": r"$\pm$",
                  "≤": r"$\leq$", "≥": r"$\geq$"}

_PLAIN = {r"\varepsilon": "ε", r"\epsilon": "ε", r"\Delta": "Δ", r"\delta": "δ", r"\Gamma": "Γ", r"\gamma": "γ",
          r"\theta": "θ", r"\rho": "ρ", r"\sigma": "σ", r"\Omega": "Ω", r"\mu": "μ", r"\ell": "ℓ",
          r"\infty": "∞", r"\leq": "≤", r"\geq": "≥", r"\times": "×", r"\pm": "±", r"\approx": "≈",
          r"\to": "→", r"\cdot": "·", r"\,": " ", r"\;": " ", r"\ ": " "}


def num(x, digits: int = 2, pct: bool = False) -> str:
    """Format a number with fixed decimals ('-' for missing values); ``pct`` multiplies by 100."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    v = 100.0 * float(x) if pct else float(x)
    s = f"{v:.{digits}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def ci(lo, hi, digits: int = 2, pct: bool = False) -> str:
    """Format a confidence interval as '[lo, hi]'."""
    if lo is None or hi is None or any(isinstance(v, float) and not math.isfinite(v) for v in (lo, hi)):
        return "-"
    return f"[{num(lo, digits, pct)}, {num(hi, digits, pct)}]"


def est_ci(x, lo, hi, digits: int = 2, pct: bool = False) -> str:
    """Format 'estimate [lo, hi]'."""
    c = ci(lo, hi, digits, pct)
    return num(x, digits, pct) if c == "-" else f"{num(x, digits, pct)} {c}"


def span(lo, hi, digits: int = 2) -> str:
    """Format a range 'lo-hi', collapsed to a single value when both ends agree at this precision."""
    a, b = num(lo, digits), num(hi, digits)
    return a if a == b else f"{a}-{b}"


def _split_math(s: str) -> list[tuple[bool, str]]:
    """Split a string into (is_math, segment) parts at unescaped '$'."""
    parts = s.split("$")
    if len(parts) % 2 == 0:                       # unbalanced: treat everything as text
        return [(False, s)]
    return [(i % 2 == 1, p) for i, p in enumerate(parts)]


def _escape_text(t: str) -> str:
    t = "".join(_LATEX_SPECIAL.get(ch, ch) for ch in t)
    t = re.sub(r"(?<=\d)-(?=\d)", "--", t)                      # numeric range: en dash
    t = re.sub(r"(?<![\w).\-])-(?=\.?\d)", "$-$", t)            # negative number: minus sign
    return t


def latex_escape(s, math_ok: bool = True) -> str:
    """Escape LaTeX special characters outside ``$...$`` (math kept verbatim when ``math_ok``).

    Outside math, a hyphen between digits becomes an en dash (range) and a hyphen before a number a
    minus sign; a cell that is only '-' (not applicable) becomes an en dash.
    """
    s = s if isinstance(s, str) else str(s)
    if s.strip() == "-":
        return "--"
    if not math_ok:
        return _escape_text(s)
    return "".join(f"${seg}$" if is_math else _escape_text(seg) for is_math, seg in _split_math(s))


def plain_text(s):
    """Readable plain text: inline LaTeX math converted to Unicode (non-strings returned unchanged)."""
    if not isinstance(s, str) or "$" not in s:
        return s
    out = []
    for is_math, seg in _split_math(s):
        if is_math:
            seg = re.sub(r"\\(?:mathrm|text|mathit|mathbf)\{([^{}]*)\}", r"\1", seg)
            seg = re.sub(r"\\sqrt\{([^{}]*)\}", lambda m: "√" + (m.group(1) if len(m.group(1)) == 1
                                                                 else f"({m.group(1)})"), seg)
            for k in sorted(_PLAIN, key=len, reverse=True):
                seg = seg.replace(k, _PLAIN[k])
            seg = re.sub(r"_\{([^{}]*)\}", r"_\1", seg)
            seg = re.sub(r"\^\{([^{}]*)\}", r"^\1", seg)
            seg = seg.replace("{", "").replace("}", "")
            seg = re.sub(r"([Δδ])\s+(?=\w)", r"\1", seg)                # '\Delta q' -> 'Δq'
        out.append(seg)
    return "".join(out)


def _is_section(v) -> bool:
    return isinstance(v, str) and v.startswith("-- ")


def column_types(align: str) -> list[str]:
    """Horizontal alignment ('l', 'c' or 'r') of every column of a tabular alignment string.

    ``>{...}``, ``<{...}`` and ``@{...}`` decorations and rules are ignored; ``p{..}``, ``m{..}``,
    ``b{..}`` and ``X`` columns count as left-aligned."""
    s = re.sub(r"[><@!]\{(?:[^{}]|\{[^{}]*\})*\}", "", align)
    s = re.sub(r"[pmb]\{[^{}]*\}", "l", s)
    return [ch if ch in "lcr" else "l" for ch in s if ch in "lcrX"]


def _protect_bracket(s: str) -> str:
    """``{}`` before a leading ``[``, which a preceding ``\\\\`` would read as its optional argument."""
    return "{}" + s if s.startswith("[") else s


def _multiline_cell(text: str, kind: str, valign: str) -> str:
    """Cell text; a line break gives a multi-line ``\\makecell`` (alignment ``kind``, ``valign`` t/b)."""
    if "\n" not in text:
        return latex_escape(text)
    return (rf"\makecell[{kind}{valign}]{{"
            + r" \\ ".join(_protect_bracket(latex_escape(p.strip())) for p in text.split("\n")) + "}")


def _header_cell(name: str, kind: str) -> str:
    """Column name; a line break gives a bottom-aligned multi-line header."""
    return _multiline_cell(name, kind, "b")


def to_latex(df: pd.DataFrame, caption: str, label: str, notes: str | None = None, align: str | None = None,
             size: str = r"\footnotesize", wide: bool = False, tabcolsep: float | None = None) -> str:
    """LaTeX ``table`` environment with booktabs rules; cells may contain inline math ($...$).

    ``tabcolsep`` (pt) narrows the column separation; an ``X`` column in ``align`` selects ``tabularx``
    with the full line width."""
    align = align or ("l" + "r" * (df.shape[1] - 1))
    kinds = column_types(align)
    if len(kinds) != df.shape[1]:
        raise ValueError(f"alignment '{align}' has {len(kinds)} columns, the table {df.shape[1]}")
    env = "table*" if wide else "table"
    tab = (rf"\begin{{tabularx}}{{\linewidth}}{{{align}}}", r"\end{tabularx}") if "X" in align else \
          (rf"\begin{{tabular}}{{{align}}}", r"\end{tabular}")
    lines = [rf"\begin{{{env}}}[!htbp]", r"\centering", size]
    if tabcolsep is not None:
        lines.append(rf"\setlength{{\tabcolsep}}{{{tabcolsep:g}pt}}")
    lines += [rf"\caption{{{latex_escape(caption)}}}", rf"\label{{{label}}}", tab[0], r"\toprule",
              " & ".join(_header_cell(c, k) for c, k in zip(df.columns, kinds)) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        raw = row.tolist()
        if raw and _is_section(raw[0]):                  # section row: spans the table
            lines.append(rf"\multicolumn{{{df.shape[1]}}}{{l}}{{\textit{{{latex_escape(raw[0][3:].strip())}}}}} \\")
            continue
        lines.append(_protect_bracket(" & ".join("" if v == "" else (_multiline_cell(v, k, "t") if isinstance(v, str)
                                                                      else latex_escape(v))
                                                 for v, k in zip(raw, kinds))) + r" \\")
    lines += [r"\bottomrule", tab[1]]
    if notes:
        lines += [r"\par\smallskip", rf"\parbox{{\linewidth}}{{\scriptsize {latex_escape(notes)}}}"]
    lines.append(rf"\end{{{env}}}")
    return "\n".join(lines) + "\n"


def to_plain(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` with inline math in column names and cells converted to plain text (line breaks
    in column names become spaces)."""
    out = df.copy()
    def flat(v):
        return " ".join(p.strip() for p in v.split("\n")) if isinstance(v, str) else v

    out.columns = [plain_text(flat(c)) for c in df.columns]
    return out.apply(lambda col: col.map(lambda v: plain_text(flat(v))))


def write_table(df: pd.DataFrame, out_dir: Path, name: str, caption: str, label: str, notes: str | None = None,
                align: str | None = None, wide: bool = False, index: list | None = None,
                size: str = r"\footnotesize", tabcolsep: float | None = None) -> tuple[Path, Path]:
    """Write ``<name>.csv`` (plain text) and ``<name>.tex``; append (name, caption, notes) to ``index``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p_csv, p_tex = out_dir / f"{name}.csv", out_dir / f"{name}.tex"
    to_plain(df).to_csv(p_csv, index=False, encoding="utf-8")
    p_tex.write_text(to_latex(df, caption, label, notes, align, size=size, wide=wide, tabcolsep=tabcolsep),
                     encoding="utf-8")
    if index is not None:
        index.append(dict(name=name, label=label, caption=plain_text(caption),
                          notes=plain_text(notes) if notes else ""))
    return p_csv, p_tex
