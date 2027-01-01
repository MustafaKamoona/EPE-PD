# Data availability

EPE-PD uses two kinds of data, which are distributed separately. [Back to the README](../README.md)

| | Third-party experimental datasets | EPE-PD research data |
| --- | --- | --- |
| Content | raw measurements of the Oxford, Bayreuth, and Stanford aging studies | processed data, numerical results, model parameters, virtual population, figure and table source data |
| Producer | the original data publishers | this study (EPE-PD pipeline, version 1.0.0) |
| Where | the publishers' repositories (DOIs below) | [Zenodo dataset 10.5281/zenodo.25856827](https://doi.org/10.5281/zenodo.25856827) |
| In this repository | no (only a README and a SHA-256 manifest in `All_Data/`) | `Models/Parameters/` is included. Restore `Results/` and `Data/` using `Code/scripts/fetch_results.py`. |
| License | ODbL 1.0 (Oxford), CC BY 4.0 (Bayreuth, Stanford) | ODbL 1.0 for the 222 files derived wholly or partly from the Oxford dataset; CC BY 4.0 for the 49 files derived only from the Bayreuth or Stanford dataset (per-file list in the record's `MANIFEST.csv`) |

The figures (`Figures/`) and tables (`Tables/`) are included in this repository.

## Third-party experimental datasets

The raw data are **not redistributed**. Obtain them from the publishers.

| Dataset | Identifier | License | Data article |
| --- | --- | --- | --- |
| Oxford Path-Dependent Battery Degradation Dataset, Part 1 | [10.5287/bodleian:v0ervBv6p](https://doi.org/10.5287/bodleian:v0ervBv6p) | ODbL 1.0 | Raj et al., *Batteries & Supercaps* 3 (2020) 1377-1385, [10.1002/batt.202000160](https://doi.org/10.1002/batt.202000160) |
| Oxford Path-Dependent Battery Degradation Dataset, Part 2 | [10.5287/bodleian:2zvyknyRg](https://doi.org/10.5287/bodleian:2zvyknyRg) | ODbL 1.0 | as above |
| Oxford Path-Dependent Battery Degradation Dataset, Part 3 | [10.5287/bodleian:j1a2ed7ow](https://doi.org/10.5287/bodleian:j1a2ed7ow) | ODbL 1.0 | as above |
| Bayreuth: Degradation path indicators for lithium-ion batteries | [10.5281/zenodo.15755725](https://doi.org/10.5281/zenodo.15755725) | CC BY 4.0 | Ramasubramanian et al., *Journal of Energy Storage* 140 (2025) 119113, [10.1016/j.est.2025.119113](https://doi.org/10.1016/j.est.2025.119113) |
| Stanford: Calendar and cycle aging dataset with multi-SOC EIS | [10.17605/OSF.IO/J2SN4](https://doi.org/10.17605/OSF.IO/J2SN4) | CC BY 4.0 | Khan, Chu, and Onori, *Data in Brief* 64 (2026) 112282, [10.1016/j.dib.2025.112282](https://doi.org/10.1016/j.dib.2025.112282) |

[`All_Data/README.md`](../All_Data/README.md) gives the required file names and the expected folder
layout. [`All_Data/dataset_manifest.json`](../All_Data/dataset_manifest.json) lists the size and
SHA-256 checksum of every raw file used. To download and check the data:

```bash
python Code/scripts/download_data.py --list                         # sources and target folders
python Code/scripts/download_data.py --download bayreuth stanford   # Zenodo and OSF
python Code/scripts/download_data.py --verify                       # compare with the manifest
```

The Oxford parts must be downloaded by hand from their record pages. The archives are read in place
and do not need to be unpacked. To keep the raw data in another location, set `EPEPD_RAW_DATA`.

## EPE-PD research data record

[EPE-PD: Processed Data and Results for Electrochemical Predictive Equivalence and Prognostic Divergence in Lithium-Ion Batteries](https://doi.org/10.5281/zenodo.25856827)
(version 1.0.0) has Zenodo record ID `25856827`. Use this DOI when citing the data.
The [reproduction guide](REPRODUCIBILITY.md#restoring-the-archived-results) covers both
direct downloads after publication and restoration from local files.

The record contains the following files.

| File | Content |
| --- | --- |
| `EPE-PD_results_v1.0.0.zip` | `Results/` (243 files): every numerical result of the 27 stages, the 200,000-member virtual population, verification output, result manifest; `Models/Parameters/`: calibrated model parameters |
| `EPE-PD_processed_data_v1.0.0.zip` | `Data/Processed/` and `Data/Metadata/` (28 files): reference tests, pulses, voltage curves, impedance features, degradation modes, quality control, reference values, raw-file checksums |
| `MANIFEST.csv` | archive, path, size, SHA-256, producing stage, source dataset, license, and format of every file |
| `DATA_DICTIONARY.csv` | columns, data types, row counts, missing values, and numeric ranges of every table; shapes of arrays; keys of JSON files |
| `README.md`, `LICENSES.md`, `SHA256SUMS.txt` | loading instructions and conventions; licenses and dataset attribution; checksums |

The formats are CSV, Apache Parquet, JSON, Markdown, and NumPy `.npy`. The archives are 147 MB
(results) and 47 MB (processed data). The largest file is the virtual-population futures
(`Results/mpa/vp_futures.npy`, 115 MB uncompressed, float32 array of shape `(200000, 3, 16, 3)`). It is
archived because it could otherwise be regenerated only by rerunning stage s18 (about 5 h).

Two reproducible intermediate folders are not archived:

- `Data/Cache/` (43 MB): the extraction cache of stage s01, rebuilt by `s01`;
- `Results/mpa/cache/`: temporary checkpoints of stage s18, deleted at the end of the stage.

The record is built with `python Code/scripts/build_data_archive.py`. The build is deterministic:
the same inputs give byte-identical archives.

### Licenses and attribution

The license of every file is given in the `license` column of `MANIFEST.csv`, and the dataset it is
derived from in the `source_dataset` column:

| Files | Number | License |
| --- | --- | --- |
| derived wholly or partly from the Oxford dataset: processed Oxford data, all model-based results (the models are calibrated on Oxford data), and eight cross-dataset summaries | 222 (206 results, 16 processed data) | ODbL 1.0 |
| derived only from the Bayreuth dataset | 34 | CC BY 4.0 |
| derived only from the Stanford dataset | 15 | CC BY 4.0 |

The data record maps each file to its source and license in `MANIFEST.csv`. See `LICENSES.md`
in the record for attribution and a description of how the measurements were processed.
The source measurements remain the work of their creators. The calibrated model parameters in
[`Models/Parameters/`](../Models/Parameters) are also distributed under ODbL 1.0.

## Data processing

Stages s01 to s05 extract and clean the raw records:

- detection and quality control of the reference-performance tests;
- removal of sentinel, non-finite, implausible, and out-of-order samples;
- duplicated exports and corrected record names;
- interpolation, normalization, and feature extraction.

Stage s07 writes a dataset audit (`Results/audit/Data_Audit_Report.md`). It reports the records used,
the removed rows by reason, the reconciliation of the detected tests with the authors' guides, and
the test conditions of every cell.
