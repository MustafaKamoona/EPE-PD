"""Result manifest: the stage that writes every saved result and the figures and tables that use it.

Usage (from the project root)::

    python Code/scripts/build_results_manifest.py

Writes

* ``Results/results_manifest.csv``: one row per file of ``Results/`` and ``Models/`` with its size,
  SHA-256 checksum, producing pipeline stage and the figures and tables that read it;
* ``Results/RESULTS_MANIFEST.md``: the same information arranged by figure, by table and by file.

The producing stage of a file in ``Results/<folder>/`` is the first stage, in stage-number order, that
writes to that folder (``OUT = RESULTS / "<folder>"``) and names the file in its source code (a string
literal, or an f-string whose literal parts match the file name). Figures are mapped through the
``read("...")`` calls of the cells of ``EPE-PD_Figures_Production.ipynb``, tables through the result paths
named in the table functions of ``Code/pipeline/s23_tables.py``. Only source code is inspected; no
stage is run. Files in ``Results/verification/`` are written by ``Code/scripts/verify_key_results.py``.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "Code" / "pipeline"
RESULTS = ROOT / "Results"
MODELS = ROOT / "Models"
NOTEBOOK = ROOT / "EPE-PD_Figures_Production.ipynb"
EXTENSIONS = (".csv", ".parquet", ".json", ".npy", ".npz", ".h5")
SKIP_DIRS = {"cache", "_smoke"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def literal_patterns(tree: ast.AST) -> tuple[set[str], list[re.Pattern]]:
    """String literals and f-string patterns (formatted parts as wildcards) that look like file names."""
    consts, patterns = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            consts.add(node.value)
        elif isinstance(node, ast.JoinedStr):
            parts, literal = [], ""
            for v in node.values:
                if isinstance(v, ast.Constant):
                    parts.append(re.escape(v.value))
                    literal += v.value
                else:
                    parts.append(r"[^/]+")
            stem = literal.rsplit(".", 1)[0] if literal.endswith(EXTENSIONS) else ""
            if len(re.sub(r"[^A-Za-z0-9]", "", stem)) >= 2:      # enough literal text to be specific
                patterns.append(re.compile("(?:.*/)?" + "".join(parts) + r"\Z"))
    return consts, patterns


def names_file(consts: set[str], patterns: list[re.Pattern], rel: str) -> bool:
    base = rel.rsplit("/", 1)[-1]
    if base in consts or rel in consts or any(c.endswith("/" + base) for c in consts):
        return True
    return any(p.match(base) or p.match(rel) for p in patterns)


def stage_sources() -> list[dict]:
    out = []
    for f in sorted(PIPELINE.glob("s[0-9][0-9]*_*.py")):          # includes s16b, s20b (pipeline order)
        src = f.read_text(encoding="utf-8")
        m = re.search(r'^OUT\s*=\s*RESULTS\s*/\s*(.+)$', src, flags=re.M)
        lits = re.findall(r'"([\w/]+)"', m.group(1)) if m else []
        # OUT = RESULTS / "a" / "b" -> "a/b"; a conditional expression -> its last literal (the regular folder)
        folder = (lits[-1] if " if " in m.group(1) else "/".join(lits)) if lits else None
        consts, patterns = literal_patterns(ast.parse(src))
        out.append(dict(stage=f.stem, folder=folder, consts=consts, patterns=patterns))
    return out


def producer(rel: str, stages: list[dict]) -> str:
    """Producing stage of ``rel`` (relative to the project root)."""
    parts = rel.split("/")
    if rel.startswith("Results/verification/"):
        return "verify_key_results"
    if parts[0] == "Results":
        d = "/".join(parts[1:-1])
        for s in stages:
            f = s["folder"]
            if f and (d == f or d.startswith(f + "/")):
                sub = rel[len("Results/" + f + "/"):]
                if names_file(s["consts"], s["patterns"], sub) or names_file(s["consts"], s["patterns"], parts[-1]):
                    return s["stage"]
        return "?"
    for s in stages:                        # Models/...: any stage
        if names_file(s["consts"], s["patterns"], "/".join(parts[1:])):
            return s["stage"]
    return "?"


def figure_inputs() -> dict[str, list[re.Pattern]]:
    """Figure name -> patterns of the result paths read by its notebook cell."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    out = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        m = re.search(r'FIG_NAME\s*=\s*"([^"]+)"', src)
        if not m:
            continue
        pats = [re.compile(re.escape(p) + r"\Z") for p in re.findall(r'\bread\(\s*"([^"]+)"\s*[,)]', src)]
        for p in re.findall(r'\bread\(\s*f"([^"]+)"\s*[,)]', src):
            pats.append(re.compile(re.sub(r"\\\{[^}]*\\\}", "[^/]+", re.escape(p)) + r"\Z"))
        out[m.group(1)] = pats
    return out


def _path(node) -> str | None:
    """'a/b' for an expression R / "a" / "b" (R or RESULTS), else None."""
    if isinstance(node, ast.Name) and node.id in ("R", "RESULTS"):
        return ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and isinstance(node.right, ast.Constant):
        left = _path(node.left)
        if left is not None and isinstance(node.right.value, str):
            return f"{left}/{node.right.value}".lstrip("/")
    return None


def table_inputs() -> dict[str, set[str]]:
    """Table name -> result paths (relative to Results/) named in its s23 function."""
    tree = ast.parse((PIPELINE / "s23_tables.py").read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    helpers = {name: n for name, n in funcs.items() if not name.startswith("table_")}

    def paths_in(fn, seen=()) -> set[str]:
        found = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and "/" in node.value \
                    and node.value.endswith(EXTENSIONS) and " " not in node.value:
                found.add(node.value)
            p = _path(node)
            if p and p.endswith(EXTENSIONS):
                found.add(p)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in helpers \
                    and node.func.id not in seen:
                found |= paths_in(helpers[node.func.id], seen + (node.func.id,))
        return found

    out = {}
    for name, fn in funcs.items():
        if not name.startswith("table_"):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "write_table" and len(node.args) >= 3 \
                    and isinstance(node.args[2], ast.Constant):
                out[node.args[2].value] = paths_in(fn)
    return out


def main() -> int:
    stages = stage_sources()
    files = sorted(p for base in (RESULTS, MODELS) for p in base.rglob("*")
                   if p.is_file() and p.suffix in EXTENSIONS and p.name != "results_manifest.csv"
                   and not SKIP_DIRS & set(p.relative_to(ROOT).parts))
    figs, tabs = figure_inputs(), table_inputs()
    rows, by_fig, by_tab = [], defaultdict(list), defaultdict(list)
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        sub = rel.split("/", 1)[1]
        used_f = sorted(f for f, pats in figs.items() if any(pt.match(sub) for pt in pats))
        used_t = sorted(t for t, paths in tabs.items() if sub in paths)
        row = dict(path=rel, bytes=p.stat().st_size, sha256=sha256(p), stage=producer(rel, stages),
                   figures=";".join(used_f), tables=";".join(used_t))
        rows.append(row)
        for f in used_f:
            by_fig[f].append(row)
        for t in used_t:
            by_tab[t].append(row)

    with open(RESULTS / "results_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    missing = sorted({(f, pt.pattern) for f, pats in figs.items() for pt in pats
                      if not any(pt.match(r["path"].split("/", 1)[1]) for r in rows)})
    missing += sorted({(t, p) for t, paths in tabs.items() for p in paths
                       if not any(r["path"] == f"Results/{p}" for r in rows)})

    def fmt(r):
        return f"`{r['path']}` ({r['stage']})"

    md = ["# Result manifest", "",
          "Generated by `Code/scripts/build_results_manifest.py` from the source code of the pipeline, the",
          "figure-production notebook and the saved files; do not edit by hand. Stage: the pipeline stage",
          "(`Code/pipeline/<stage>.py`) that writes the file. Checksums (SHA-256) are listed in",
          "`results_manifest.csv`.", "", "## Figures (EPE-PD_Figures_Production.ipynb)", "",
          "| Figure | Saved results read (producing stage) |", "| --- | --- |"]
    for f in sorted(figs):
        md.append(f"| {f} | " + "<br>".join(fmt(r) for r in by_fig.get(f, [])) + " |")
    md += ["", "## Tables (Code/pipeline/s23_tables.py)", "",
           "| Table | Saved results read (producing stage) |", "| --- | --- |"]
    for t in sorted(tabs, key=lambda s: (s.startswith("Table_S"), int(re.findall(r"\d+", s)[0]))):
        md.append(f"| {t} | " + "<br>".join(fmt(r) for r in by_tab.get(t, [])) + " |")
    md += ["", "## Files", "", "| File | Size (kB) | Stage | Used by |", "| --- | ---: | --- | --- |"]
    for r in rows:
        used = ", ".join(x for x in (r["figures"].replace(";", ", "), r["tables"].replace(";", ", ")) if x)
        size = f"{r['bytes'] / 1024:,.0f}" if r["bytes"] >= 512 else "< 1"
        md.append(f"| `{r['path']}` | {size} | {r['stage']} | {used} |")
    if missing:
        md += ["", "## Unresolved references", ""] + [f"- {a}: `{b}`" for a, b in missing]
    (RESULTS / "RESULTS_MANIFEST.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    unknown = [r["path"] for r in rows if r["stage"] == "?"]
    print(f"{len(rows)} files, {len(figs)} figures, {len(tabs)} tables; producer unknown: {len(unknown)}; "
          f"unresolved references: {len(missing)}")
    for u in unknown:
        print("  producer unknown:", u)
    for a, b in missing:
        print("  unresolved:", a, b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
