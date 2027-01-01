"""Machine-readable transcription of the authors' guides to the Oxford data files.

The guides (Part 1: ``Guide_to_Datafiles.xlsx``; Parts 2 and 3: ``Guide_to_Datafiles_2.pdf`` and
``Guide_to_Datafiles_3.pdf``) list, for every cell, the records and their content ("BoL RPT",
"Profile", "RPT 5", "Profile + RPT1-RPT4", "CCCV", "EoL", "-", ...). They are used only to check the
signature-based RPT detection (data audit); the extraction itself does not depend on them.

The PDF guides are converted with ``pdftotext -layout`` (poppler). The resulting table is stored in
``Data/Metadata/oxford_file_guide.csv`` so that the audit can be repeated without poppler.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RAW_OXFORD
from .oxford import GROUPS

_LINE = re.compile(r"^\s*(?:(?P<cell>\d+)\s+)?(?P<proc>TPG\d+(?:\.\d+|\.EoL|\s+EoL)?)(?:\s+(?P<label>.*?))?\s*$")


def _normalise_proc(p: str) -> str:
    p = re.sub(r"\s+EoL$", ".EoL", p.strip())
    return p


def expected_rpts(label: str) -> float:
    """Number of RPTs a guide entry announces (BoL and EoL RPTs count as one); NaN if unknown."""
    lab = (label or "").strip()
    if lab in ("", "-", "nan"):
        return np.nan
    low = lab.lower()
    if low.startswith("bol"):
        return 1.0
    n = 0
    used = []
    for m in re.finditer(r"RPT\s*(\d+)\s*[-–]\s*(?:RPT\s*)?(\d+)", lab, flags=re.IGNORECASE):
        n += int(m.group(2)) - int(m.group(1)) + 1
        used.append(m.span())
    for m in re.finditer(r"RPT\s*(\d+)", lab, flags=re.IGNORECASE):
        if not any(a <= m.start() < b for a, b in used):
            n += 1
    if n:
        return float(n)
    if low in ("eol",):
        return np.nan                 # end-of-life characterization; content not specified
    return 0.0                        # Profile, CCCV, Tester Malfunction


def parse_part1(xlsx: Path) -> pd.DataFrame:
    d = pd.read_excel(xlsx, header=None)
    grp, cell, rows = None, None, []
    for _, r in d.iterrows():
        a, b, c = r[0], r[1], r[2]
        if isinstance(a, str) and a.strip().startswith("Group"):
            grp = int(re.findall(r"Group\s*(\d+)", a)[0])
            continue
        if isinstance(a, (int, float)) and not pd.isna(a):
            cell = int(a)
        if isinstance(b, str) and b.strip().startswith("TPG"):
            rows.append(dict(part=1, group=grp, cell=cell, procedure=b.strip(), label=str(c).strip()))
    return pd.DataFrame(rows)


def parse_pdf_text(text: str, part: int) -> pd.DataFrame:
    grp, cell, rows, seen = None, None, [], {}
    for line in text.splitlines():
        g = re.match(r"^\s*Group\s+(\d+)", line)
        if g:
            grp = int(g.group(1))
            cell = None
            seen.setdefault(grp, [])
            continue
        m = _LINE.match(line)
        if not m or grp is None:
            continue
        proc = _normalise_proc(m.group("proc"))
        if m.group("cell"):
            cell = int(m.group("cell"))
        elif re.fullmatch(r"TPG\d+", proc):
            # a BoL entry without a cell number starts the next cell of the group
            remaining = [c for c in GROUPS[grp]["cells"] if c not in seen[grp]]
            cell = remaining[0] if remaining else cell
        if cell is not None and cell not in seen[grp]:
            seen[grp].append(cell)
        rows.append(dict(part=part, group=grp, cell=cell, procedure=proc, label=(m.group("label") or "").strip()))
    return pd.DataFrame(rows)


def build_guide(root: Path = RAW_OXFORD) -> pd.DataFrame:
    parts = [parse_part1(root / "Guide_to_Datafiles.xlsx")]
    exe = shutil.which("pdftotext")
    if exe is None:
        raise RuntimeError("pdftotext (poppler) is required to transcribe the Part 2-3 guides")
    for part, rel in ((2, "Part_2/Guide_to_Datafiles_2.pdf"), (3, "Part_3/Guide_to_Datafiles_3.pdf")):
        txt = subprocess.run([exe, "-layout", str(root / rel), "-"], capture_output=True, text=True, check=True).stdout
        parts.append(parse_pdf_text(txt, part))
    g = pd.concat(parts, ignore_index=True)
    g["procedure"] = g.procedure.map(_normalise_proc)
    g["expected_rpts"] = g.label.map(expected_rpts)
    g["file_key"] = [f"G{gr}-C{c}-{p}" for gr, c, p in zip(g.group, g.cell, g.procedure)]
    return g


def procedure_of(file_label: str) -> str:
    """Map a record name such as 'TPG1.4 - Cell 15' or 'TPG7.EoL-Cell4' to the guide's procedure."""
    p = re.split(r"-\s*Cell", file_label, flags=re.IGNORECASE)[0]
    p = re.sub(r"\s+", "", p)
    m = re.fullmatch(r"(TPG\d+\.\d+)\.?EoL", p, flags=re.IGNORECASE)
    return m.group(1) if m else p
