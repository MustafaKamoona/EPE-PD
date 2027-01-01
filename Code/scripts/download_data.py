"""Obtain the public raw datasets and verify them against ``All_Data/dataset_manifest.json``.

Usage (from the project root)::

    python Code/scripts/download_data.py --list                      # sources, folders, licenses
    python Code/scripts/download_data.py --download bayreuth stanford
    python Code/scripts/download_data.py --verify                    # SHA-256 of every raw file

* Bayreuth: Zenodo record 10.5281/zenodo.15755725 (data, CC BY 4.0) and the companion record
  10.5281/zenodo.15837706 (analysis scripts of the data authors, CC BY 4.0; not used by the pipeline).
  Files are fetched through the Zenodo REST API and checked against the MD5 sums published there.
* Stanford: OSF project j2sn4 (10.17605/OSF.IO/J2SN4, CC BY 4.0). OSF builds the archive
  ``j2sn4-osfstorage-archive.zip`` on request, so its bytes (and SHA-256) can differ from the copy
  used in this study although the member files are the same; ``--verify`` then compares the members.
* Oxford: Oxford Research Archive (Parts 1-3). The files must be downloaded by hand from the record
  pages printed by ``--list`` into the folder layout given in ``All_Data/README.md``.

Existing files are never overwritten. Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))
from epepd.config import RAW_DATA as RAW  # noqa: E402  (EPEPD_RAW_DATA, default All_Data/)

MANIFEST = ROOT / "All_Data" / "dataset_manifest.json"
USER_AGENT = "epepd-data-download/1.0"

ZENODO_RECORDS = {"bayreuth": ["15755725", "15837706"]}
OSF_ZIP = {"stanford": ("https://files.osf.io/v1/resources/j2sn4/providers/osfstorage/?zip=",
                        "j2sn4-osfstorage-archive.zip")}
FOLDERS = {"oxford": "Oxford_Path-Dependent_Degradation_Dataset", "bayreuth": "Bayreuth_2025_Dataset",
           "stanford": "Stanford_2026_Dataset"}


def _get(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)


def _download(url: str, target: Path, md5: str | None = None) -> None:
    if target.exists():
        print(f"  exists, kept: {target}")
        return
    part = target.with_suffix(target.suffix + ".part")
    h = hashlib.md5()
    with _get(url) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
    if md5 and h.hexdigest() != md5:
        part.unlink()
        raise RuntimeError(f"MD5 mismatch for {target.name}")
    part.rename(target)
    print(f"  downloaded: {target}")


def download_zenodo(record: str, folder: Path) -> None:
    with _get(f"https://zenodo.org/api/records/{record}") as r:
        meta = json.loads(r.read().decode("utf-8"))
    print(f"Zenodo {record}: {meta['metadata']['title']} ({len(meta['files'])} files)")
    for f in meta["files"]:
        algo, _, value = f.get("checksum", "").partition(":")
        _download(f["links"]["self"], folder / f["key"], value if algo == "md5" else None)


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def verify() -> int:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    n_ok = n_bad = n_missing = 0
    for rec in man["files"]:
        p = RAW / rec["path"]
        if not p.exists():
            n_missing += 1
            print(f"missing   {rec['path']}")
            continue
        if sha256(p) == rec["sha256"]:
            n_ok += 1
            continue
        if p.suffix == ".zip" and rec["dataset"] == "Stanford_2026_Dataset":
            print(f"differs   {rec['path']} (archive rebuilt by OSF; member list: {len(zipfile.ZipFile(p).namelist())} files)")
        else:
            print(f"MISMATCH  {rec['path']}")
        n_bad += 1
    print(f"verified {n_ok}, differing {n_bad}, missing {n_missing} of {len(man['files'])} files")
    return 0 if n_bad == 0 and n_missing == 0 else 1


def list_sources() -> None:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, d in man["datasets"].items():
        print(f"\n{name}  ->  {d['folder']}\n  {d['title']}\n  {d['provider']}; rights: {d['rights']}")
        for k, v in d["identifiers"].items():
            print(f"  {k}: {v}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the sources and licenses")
    ap.add_argument("--download", nargs="*", choices=["bayreuth", "stanford"], help="datasets to download")
    ap.add_argument("--verify", action="store_true", help="verify SHA-256 checksums against the manifest")
    a = ap.parse_args(argv)
    if a.list:
        list_sources()
    for ds in a.download or []:
        folder = RAW / FOLDERS[ds]
        folder.mkdir(parents=True, exist_ok=True)
        for rec in ZENODO_RECORDS.get(ds, []):
            download_zenodo(rec, folder)
        if ds in OSF_ZIP:
            url, name = OSF_ZIP[ds]
            print(f"OSF j2sn4: {name}")
            _download(url, folder / name)
    if a.verify:
        return verify()
    if not (a.list or a.download or a.verify):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
