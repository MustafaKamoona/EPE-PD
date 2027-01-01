"""Stage 0 - Provenance manifest of the raw data (All_Data); the raw files are only read.

For every file below All_Data the size and SHA-256 checksum are recorded; dataset-level metadata
(source, persistent identifier, license or copyright statement, citation) are taken from the
providers' records and read-me files. Checksums are cached by (path, size, modification time) in
Data/Cache so that the stage is fast when nothing has changed.

Outputs: All_Data/dataset_manifest.json, Data/Metadata/raw_file_checksums.csv
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from epepd.config import DATA_CACHE, DATA_METADATA, PROJECT_ROOT, RAW_DATA, ensure_dirs  # noqa: E402

RAW = RAW_DATA                                   # raw datasets (EPEPD_RAW_DATA, default All_Data/)
MANIFEST = PROJECT_ROOT / "All_Data" / "dataset_manifest.json"
SKIP = {"README.md", "dataset_manifest.json", "SOURCE.md"}

DATASETS = {
    "Oxford_Path-Dependent_Degradation_Dataset": dict(
        title="Path Dependent Battery Degradation Dataset, Parts 1-3",
        provider="Battery Intelligence Lab, University of Oxford (Oxford Research Archive, ORA)",
        authors="T. Raj, D. A. Howey (dataset read-me files)",
        identifiers={
            "Part 1 (folder root: Group_1-4.zip, EIS.zip, Half_Cell.zip, guides)": "https://doi.org/10.5287/bodleian:v0ervBv6p",
            "Part 2 (folder Part_2)": "https://doi.org/10.5287/bodleian:2zvyknyRg",
            "Part 3 (folder Part_3)": "https://doi.org/10.5287/bodleian:j1a2ed7ow",
        },
        rights=("Open Data Commons Open Database License (ODbL) v1.0, as stated in the Oxford Research Archive "
                "records; copyright (c) 2020 (Part 1) and 2021 (Parts 2-3), The Chancellor, Masters and Scholars of "
                "the University of Oxford and the dataset researchers (see Readme.txt of each part). Not "
                "redistributed in this repository."),
        related_publication="T. Raj, A. A. Wang, C. W. Monroe, D. A. Howey, Batteries & Supercaps 3 (2020) 1377-1385, "
                            "https://doi.org/10.1002/batt.202000160",
        cells="Panasonic NCR18650BD (NCA/graphite, 3 Ah), 10 groups, 24 degC"),
    "Bayreuth_2025_Dataset": dict(
        title="Degradation path indicators for lithium-ion batteries (dataset)",
        provider="University of Bayreuth (Zenodo)",
        authors="F. Röder, C. Plank, M. A. Danzer, S. Ramasubramanian (Zenodo record creators)",
        identifiers={"record": "https://doi.org/10.5281/zenodo.15755725"},
        rights="Creative Commons Attribution 4.0 International (CC BY 4.0), as stated in the Zenodo record",
        related_publication="S. Ramasubramanian, C. Plank, M. A. Danzer, F. Röder, J. Energy Storage 140 (2025) 119113, "
                            "https://doi.org/10.1016/j.est.2025.119113",
        cells="48 cells, 24 conditions (0-55 degC, 0.5-1.5C), two cells per condition"),
    "Stanford_2026_Dataset": dict(
        title="Calendar and cycle aging dataset for lithium-ion batteries with multi-SOC electrochemical "
              "impedance spectroscopy measurements",
        provider="Stanford University (Open Science Framework, project j2sn4)",
        authors="C. Chu, S. Onori, M. A. Khan (DataCite record creators)",
        identifiers={"record": "https://doi.org/10.17605/OSF.IO/J2SN4", "project": "https://osf.io/j2sn4/"},
        rights="Creative Commons Attribution 4.0 International (CC BY 4.0), as stated in the DataCite/OSF record",
        related_publication="M. A. Khan, C. Chu, S. Onori, Data in Brief 64 (2026) 112282, "
                            "https://doi.org/10.1016/j.dib.2025.112282",
        cells="22 documented prismatic NMC/graphite cells (5 Ah); 5 calendar and 17 cycling conditions "
              "(condition table of the data article; S2 and S18 excluded by the authors), 90 days"),
}


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ensure_dirs()
    cache_path = DATA_CACHE / "raw_checksums_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    rows = []
    for p in sorted(RAW.rglob("*")):
        if not p.is_file() or p.name in SKIP:
            continue
        rel = p.relative_to(RAW).as_posix()
        st = p.stat()
        key = f"{rel}|{st.st_size}|{int(st.st_mtime)}"
        if key not in cache:
            cache[key] = sha256(p)
        rows.append(dict(dataset=rel.split("/")[0], path=rel, size_bytes=st.st_size, sha256=cache[key]))
    cache_path.write_text(json.dumps(cache, indent=0))
    files = pd.DataFrame(rows)
    files.to_csv(DATA_METADATA / "raw_file_checksums.csv", index=False)
    manifest = dict(
        description="Raw datasets used in this study. The files are not part of the repository; download them "
                    "from the identifiers below into the folders listed and verify them with the checksums.",
        manifest_date=str(date.today()),
        datasets={k: dict(v, folder=f"All_Data/{k}", n_files=int((files.dataset == k).sum()),
                          total_bytes=int(files[files.dataset == k].size_bytes.sum()))
                  for k, v in DATASETS.items()},
        files=files.to_dict("records"))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(files.groupby("dataset").agg(n=("path", "size"), GB=("size_bytes", lambda s: s.sum() / 1e9)).round(3))


if __name__ == "__main__":
    main()
