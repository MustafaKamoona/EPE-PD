"""Build the EPE-PD research data record: archives, file manifest, data dictionary and checksums.

Usage (from the repository root, after the pipeline has produced ``Results/``, ``Models/`` and
``Data/``)::

    python Code/scripts/build_data_archive.py [--out dist/data_record] [--version 1.0.0]
    python Code/scripts/build_data_archive.py --out <record folder> --docs-only \
        [--data-doi ... --data-record-id ... --software-doi ... --software-concept-doi ...]

Contents of the output folder:

    EPE-PD_results_v<version>.zip          Results/ and Models/ (original results of this study)
    EPE-PD_processed_data_v<version>.zip   Data/Processed/ and Data/Metadata/ (derived from the
                                           three public datasets)
    MANIFEST.csv                           every archived file: archive, path, size, SHA-256,
                                           producing stage, source dataset, license, format
    DATA_DICTIONARY.csv                    every table: columns, data types, rows, missing values,
                                           numeric ranges; arrays: shape and type; JSON: keys
    README.md, LICENSES.md                 description of the record and its licenses
    SHA256SUMS.txt                         SHA-256 of every file of the record

The archives are deterministic: files are stored in sorted order with a fixed time stamp, so the
same inputs give byte-identical archives. Not archived: ``Data/Cache/`` (extraction cache, rebuilt
by stage s01) and ``Results/mpa/cache/`` (temporary checkpoints of stage s18).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "docs" / "data_record"
STAMP = (2027, 1, 1, 0, 0, 0)
EXCLUDE_DIRS = ("Data/Cache", "Results/mpa/cache")
EXCLUDE_SUFFIXES = (".tmp", ".part", ".log", ".pyc")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect(folders: list[str]) -> list[str]:
    out = []
    for folder in folders:
        for p in sorted((ROOT / folder).rglob("*")):
            rel = p.relative_to(ROOT).as_posix()
            if p.is_file() and not rel.startswith(EXCLUDE_DIRS) and p.suffix not in EXCLUDE_SUFFIXES:
                out.append(rel)
    return out


def write_zip(path: Path, files: list[str]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in files:
            info = zipfile.ZipInfo(rel, date_time=STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(ROOT / rel, "rb") as src, zf.open(info, "w") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)


def stage_headlines() -> dict[str, str]:
    """First docstring line of every pipeline stage."""
    out = {}
    for f in sorted((ROOT / "Code" / "pipeline").glob("s*.py")):
        doc = ast.get_docstring(ast.parse(f.read_text(encoding="utf-8"))) or ""
        out[f.stem] = doc.strip().splitlines()[0] if doc else ""
    for f in sorted((ROOT / "Code" / "scripts").glob("*.py")):
        doc = ast.get_docstring(ast.parse(f.read_text(encoding="utf-8"))) or ""
        out[f.stem] = doc.strip().splitlines()[0] if doc else ""
    return out


DATA_PRODUCERS = {  # Data/ files: writing stage (stages read them afterwards)
    "raw_file_checksums.csv": "s00_dataset_manifest",
    "oxford_file_guide.csv": "s07_dataset_audit",
    "oxford_rpt_qc.csv": "s03_oxford_trajectories",
    "oxford_repeatability_pairs.csv": "s03_oxford_trajectories",
    "oxford_reference_values.json": "s03_oxford_trajectories",
    "oxford_cycles_clean.parquet": "s03_oxford_trajectories",
    "oxford_half_cell_ocp.csv": "s05_oxford_dma",
    "oxford_dma.parquet": "s05_oxford_dma",
    "oxford_regimes.csv": "s13_oxford_knee",
}


def producer(rel: str, results_stage: dict[str, str]) -> str:
    if rel in results_stage:
        return results_stage[rel]
    name = Path(rel).name
    if name in DATA_PRODUCERS:
        return DATA_PRODUCERS[name]
    if rel.startswith("Data/Processed/oxford_"):
        return "s01_extract_oxford"
    if rel.startswith(("Data/Processed/bayreuth_", "Data/Processed/stanford_")):
        return "s02_extract_bayreuth_stanford"
    if rel.startswith("Results/") and Path(rel).name.startswith(("RESULTS_MANIFEST", "results_manifest")):
        return "build_results_manifest"
    if rel == "Results/audit/Data_Audit_Report.md":
        return "s07_dataset_audit"
    return ""


def source_dataset(rel: str) -> str:
    """Third-party dataset(s) from which the file is derived."""
    name = Path(rel).name
    parts = Path(rel).parts
    if rel.startswith("Data/"):
        if name.startswith("oxford_"):
            return "Oxford"
        if name.startswith("bayreuth_"):
            return "Bayreuth"
        if name.startswith("stanford_"):
            return "Stanford"
        return "Oxford; Bayreuth; Stanford"           # raw_file_checksums.csv
    if len(parts) > 1 and parts[1] == "bayreuth":
        return "Bayreuth"
    if len(parts) > 1 and parts[1] == "stanford":
        return "Stanford"
    if len(parts) > 1 and parts[1] == "audit":
        for key in ("oxford", "bayreuth", "stanford"):
            if name.startswith(key):
                return key.capitalize()
        return "Oxford; Bayreuth; Stanford"
    if name.startswith("crossdataset") or name in ("benchmark.json", "RESULTS_MANIFEST.md", "results_manifest.csv",
                                                  "key_results_verification.csv"):
        return "Oxford; Bayreuth; Stanford"
    return "Oxford"


def license_of(source: str) -> str:
    return "ODbL-1.0" if "Oxford" in source else "CC-BY-4.0"


def describe(rel: str) -> list[dict]:
    """Data-dictionary rows of one file."""
    p = ROOT / rel
    rows = []
    try:
        if p.suffix in (".csv", ".parquet"):
            d = pd.read_csv(p, low_memory=False) if p.suffix == ".csv" else pd.read_parquet(p)
            for c in d.columns:
                s = d[c]
                num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
                fin = s[np.isfinite(s.to_numpy(float))] if num else None
                rows.append(dict(path=rel, field=str(c), dtype=str(s.dtype), n_rows=len(d),
                                 n_missing=int(s.isna().sum()),
                                 min="" if not num or fin.empty else f"{fin.min():.6g}",
                                 max="" if not num or fin.empty else f"{fin.max():.6g}",
                                 example="" if num or s.dropna().empty else str(s.dropna().iloc[0])[:60]))
        elif p.suffix == ".npy":
            a = np.load(p, mmap_mode="r")
            rows.append(dict(path=rel, field="(array)", dtype=str(a.dtype), n_rows=a.shape[0],
                             n_missing="", min="", max="", example=f"shape {tuple(a.shape)}"))
        elif p.suffix == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            keys = list(obj) if isinstance(obj, dict) else [f"list of {len(obj)}"]
            for k in keys:
                v = obj[k] if isinstance(obj, dict) else obj
                rows.append(dict(path=rel, field=str(k), dtype=type(v).__name__, n_rows="", n_missing="",
                                 min="", max="", example=json.dumps(v)[:60] if not isinstance(v, (dict, list)) else ""))
        else:
            rows.append(dict(path=rel, field="(document)", dtype=p.suffix.lstrip("."), n_rows="", n_missing="",
                             min="", max="", example=""))
    except Exception as exc:                                    # pragma: no cover - reported, not hidden
        rows.append(dict(path=rel, field="(unreadable)", dtype="", n_rows="", n_missing="", min="", max="",
                         example=str(exc)[:60]))
    return rows


def write_documents(out: Path, manifest: pd.DataFrame, version: str, ids: dict | None = None) -> None:
    """Write README.md and LICENSES.md of the record from the templates, with the version, the
    persistent identifiers in ``ids`` and the license counts of ``manifest``, and (re)write
    SHA256SUMS.txt for every file of the record."""
    src, lic = manifest.source_dataset.astype(str), manifest.license.astype(str)
    fill = {"{version}": version, **{"{" + k + "}": v for k, v in (ids or {}).items()},
            "{n_odbl}": str(int((lic == "ODbL-1.0").sum())),
            "{n_bayreuth}": str(int(((lic == "CC-BY-4.0") & (src == "Bayreuth")).sum())),
            "{n_stanford}": str(int(((lic == "CC-BY-4.0") & (src == "Stanford")).sum()))}
    for name in ("README.md", "LICENSES.md"):
        text = (TEMPLATES / name).read_text(encoding="utf-8")
        for k, v in fill.items():
            text = text.replace(k, v)
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    sums = [f"{sha256(p)}  {p.name}" for p in sorted(out.iterdir()) if p.name != "SHA256SUMS.txt"]
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="dist/data_record", help="output folder (created; must be empty or absent)")
    ap.add_argument("--version", default="1.0.0")
    for key, what in (("data-doi", "DOI of this data record"), ("data-record-id", "Zenodo record id of this data record"),
                      ("software-doi", "version DOI of the software record"),
                      ("software-concept-doi", "concept DOI of the software record")):
        ap.add_argument(f"--{key}", default="", help=what)
    ap.add_argument("--docs-only", action="store_true",
                    help="rewrite README.md, LICENSES.md and SHA256SUMS.txt of an existing record in --out "
                         "from its MANIFEST.csv; the archives are not changed")
    a = ap.parse_args(argv)

    out = (ROOT / a.out).resolve() if not Path(a.out).is_absolute() else Path(a.out)
    ids = {"data_doi": a.data_doi, "data_record_id": a.data_record_id or "<record-id>",
           "software_doi": a.software_doi, "software_concept_doi": a.software_concept_doi}
    if a.docs_only:
        write_documents(out, pd.read_csv(out / "MANIFEST.csv"), a.version, ids)
        print((out / "SHA256SUMS.txt").read_text(encoding="utf-8"))
        return 0
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output folder is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(ROOT / "Results" / "results_manifest.csv")
    results_stage = dict(zip(man.path, man.stage))
    heads = stage_headlines()
    archives = {f"EPE-PD_results_v{a.version}.zip": collect(["Results", "Models"]),
                f"EPE-PD_processed_data_v{a.version}.zip": collect(["Data/Processed", "Data/Metadata"])}

    rows, dic = [], []
    for zname, files in archives.items():
        print(f"{zname}: {len(files)} files")
        write_zip(out / zname, files)
        for rel in files:
            st = producer(rel, results_stage)
            src = source_dataset(rel)
            rows.append(dict(archive=zname, path=rel, bytes=(ROOT / rel).stat().st_size, sha256=sha256(ROOT / rel),
                             stage=st, stage_description=heads.get(st, ""), source_dataset=src,
                             license=license_of(src), format=Path(rel).suffix.lstrip(".")))
            dic += describe(rel)
    pd.DataFrame(rows).to_csv(out / "MANIFEST.csv", index=False, lineterminator="\n")
    pd.DataFrame(dic).to_csv(out / "DATA_DICTIONARY.csv", index=False, lineterminator="\n")
    write_documents(out, pd.DataFrame(rows), a.version, ids)
    unknown = [r["path"] for r in rows if not r["stage"]]
    print(f"{len(rows)} files archived; {len(dic)} dictionary rows; producer unknown: {len(unknown)}")
    for u in unknown:
        print(f"  producer unknown: {u}")
    with open(out / "SHA256SUMS.txt", encoding="utf-8") as f:
        print(f.read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
