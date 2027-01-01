"""Restore the archived numerical results of EPE-PD and verify them against their SHA-256 manifest.

The research data record on Zenodo contains two archives and a manifest:

    EPE-PD_results_v<version>.zip          Results/ (all numerical results) and Models/ (parameters)
    EPE-PD_processed_data_v<version>.zip   Data/Processed/ and Data/Metadata/ (derived from the
                                           third-party datasets; see LICENSES.md of the record)
    MANIFEST.csv                           path, size and SHA-256 of every archived file

Usage (from the repository root)::

    python Code/scripts/fetch_results.py --record <zenodo-record-id>   # download, extract, verify
    python Code/scripts/fetch_results.py --from <folder>               # use files downloaded by hand
    python Code/scripts/fetch_results.py --verify                      # check the restored files only

Files are extracted into the repository root (``Results/``, ``Models/``, ``Data/``). Existing files
are kept unless ``--overwrite`` is given. Every extracted file is checked against ``MANIFEST.csv``;
the exit code is 1 if a file is missing or differs. Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS = ROOT / "downloads"
USER_AGENT = "epepd-fetch-results/1.0"
ARCHIVES = ("EPE-PD_results_", "EPE-PD_processed_data_")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _get(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=300)


def download_record(record: str, target: Path) -> Path:
    """Download every file of a public Zenodo record into ``target`` (MD5-checked)."""
    target.mkdir(parents=True, exist_ok=True)
    with _get(f"https://zenodo.org/api/records/{record}") as r:
        meta = json.load(r)
    for f in meta["files"]:
        name, url = f["key"], f["links"]["self"]
        md5 = f.get("checksum", "").removeprefix("md5:")
        dest = target / name
        if dest.exists() and (not md5 or hashlib.md5(dest.read_bytes()).hexdigest() == md5):
            print(f"  present: {name}")
            continue
        part = dest.with_name(dest.name + ".part")
        h = hashlib.md5()
        with _get(url) as r, open(part, "wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
                h.update(chunk)
        if md5 and h.hexdigest() != md5:
            part.unlink()
            raise SystemExit(f"MD5 mismatch for {name}")
        part.replace(dest)
        print(f"  downloaded: {name}")
    return target


def read_manifest(folder: Path) -> list[dict]:
    path = folder / "MANIFEST.csv"
    if not path.exists():
        raise SystemExit(f"MANIFEST.csv not found in {folder}")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def extract(folder: Path, overwrite: bool) -> None:
    zips = sorted(p for p in folder.glob("*.zip") if p.name.startswith(ARCHIVES))
    if not zips:
        raise SystemExit(f"no EPE-PD archives found in {folder}")
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            n_new = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                dest = (ROOT / info.filename).resolve()
                if ROOT.resolve() not in dest.parents:
                    raise SystemExit(f"unsafe path in archive: {info.filename}")
                if dest.exists() and not overwrite:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
                n_new += 1
        print(f"  {z.name}: {n_new} files extracted")


def verify(manifest: list[dict]) -> int:
    bad = 0
    for row in manifest:
        p = ROOT / row["path"]
        if not p.exists():
            print(f"  MISSING  {row['path']}")
            bad += 1
        elif sha256(p) != row["sha256"]:
            print(f"  CHANGED  {row['path']}")
            bad += 1
    print(f"{len(manifest) - bad} of {len(manifest)} archived files present and identical")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--record", help="Zenodo record id of the EPE-PD research data")
    src.add_argument("--from", dest="folder", help="folder with the downloaded record files")
    src.add_argument("--verify", action="store_true", help="verify restored files against downloads/MANIFEST.csv")
    ap.add_argument("--overwrite", action="store_true", help="replace existing files")
    a = ap.parse_args(argv)

    if a.verify:
        folder = DOWNLOADS
    elif a.record:
        folder = download_record(a.record, DOWNLOADS)
    else:
        folder = Path(a.folder).expanduser().resolve()
    manifest = read_manifest(folder)
    if not a.verify:
        extract(folder, a.overwrite)
        if folder != DOWNLOADS:
            DOWNLOADS.mkdir(exist_ok=True)
            shutil.copy2(folder / "MANIFEST.csv", DOWNLOADS / "MANIFEST.csv")
    return verify(manifest)


if __name__ == "__main__":
    sys.exit(main())
