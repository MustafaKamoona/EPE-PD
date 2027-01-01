# Licenses and attribution, EPE-PD research data, version {version}

This record contains original results of the EPE-PD study and data derived from three public
datasets. It contains **no raw files** of these datasets. The license of every archived file is listed
in the `license` column of `MANIFEST.csv`, and the dataset it is derived from in the `source_dataset`
column.

## Licenses of the archived files

| Files | Number | License |
| --- | --- | --- |
| Files derived wholly or partly from the Oxford dataset (`source_dataset` contains `Oxford`). These include all model-based results, because the degradation and observation models are calibrated on Oxford data, and eight cross-dataset summaries | {n_odbl} | Open Data Commons Open Database License (ODbL) v1.0, <https://opendatacommons.org/licenses/odbl/1-0/> |
| Files derived only from the Bayreuth dataset | {n_bayreuth} | Creative Commons Attribution 4.0 International (CC BY 4.0), <https://creativecommons.org/licenses/by/4.0/> |
| Files derived only from the Stanford dataset | {n_stanford} | Creative Commons Attribution 4.0 International (CC BY 4.0), <https://creativecommons.org/licenses/by/4.0/> |

The University of Oxford distributes the three source databases under ODbL 1.0. This record
uses ODbL 1.0 for the Oxford-derived data identified in `MANIFEST.csv`. Rights in individual
items may differ from rights in the database. See [Section 2.4 of the ODbL](https://opendatacommons.org/licenses/odbl/1-0/)
and the original records below.

The Bayreuth and Stanford datasets and the files derived solely from them are distributed
under CC BY 4.0. Bayreuth and Stanford values in the eight cross-dataset summaries retain
their original CC BY 4.0 attribution terms.

## Ownership of the source measurements

The processed files contain measurements extracted from the source datasets. These measurements
remain the work of the dataset creators, and the licenses of the source datasets continue to apply to
them. This record does not claim ownership of them. The licenses stated above cover the adaptation of
the source data and the original results of the EPE-PD study.

Cite this record and the relevant source datasets. Retain the applicable attribution and
license notices. When sharing a derivative database publicly, follow the share-alike terms
in [Section 4.4 of the ODbL](https://opendatacommons.org/licenses/odbl/1-0/). For work that
uses the Oxford data, an example attribution is given below.

> Contains information from the Path Dependent Battery Degradation Dataset, Parts 1–3
> (University of Oxford), made available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).

## Source datasets

**Oxford Path-Dependent Battery Degradation Dataset, Parts 1-3**, University of Oxford. License: ODbL v1.0.

- T. Raj, Path Dependent Battery Degradation Dataset Part 1, University of Oxford, 2020.
  <https://doi.org/10.5287/bodleian:v0ervBv6p>
- T. Raj, Path Dependent Battery Degradation Dataset Part 2, University of Oxford, 2021.
  <https://doi.org/10.5287/bodleian:2zvyknyRg>
- T. Raj, Path Dependent Battery Degradation Dataset Part 3, University of Oxford, 2021.
  <https://doi.org/10.5287/bodleian:j1a2ed7ow>
- Related article: T. Raj, A. A. Wang, C. W. Monroe, D. A. Howey, Investigation of path-dependent
  degradation in lithium-ion batteries, Batteries & Supercaps 3 (2020) 1377-1385.
  <https://doi.org/10.1002/batt.202000160>

**Bayreuth Degradation Path Indicators Dataset**, University of Bayreuth. License: CC BY 4.0.

- F. Röder, C. Plank, M. A. Danzer, S. Ramasubramanian, Degradation path indicators for lithium-ion
  batteries (dataset, version 1), Zenodo, 2025. <https://doi.org/10.5281/zenodo.15755725>
- Related article: S. Ramasubramanian, C. Plank, M. A. Danzer, F. Röder, Degradation path indicators
  for lithium-ion batteries, Journal of Energy Storage 140 (2025) 119113.
  <https://doi.org/10.1016/j.est.2025.119113>

**Stanford Calendar and Cycle Aging Dataset with multi-SOC impedance**, Stanford University. License: CC BY 4.0.

- M. A. Khan, C. Chu, S. Onori, Calendar and cycle aging dataset for lithium-ion batteries with
  multi-SOC electrochemical impedance spectroscopy measurements (dataset), OSF, 2025.
  <https://doi.org/10.17605/OSF.IO/J2SN4>
- Related article: M. A. Khan, C. Chu, S. Onori, Calendar and cycle aging dataset for lithium-ion
  batteries with multi-SOC electrochemical impedance spectroscopy measurements, Data in Brief 64
  (2026) 112282. <https://doi.org/10.1016/j.dib.2025.112282>

## Changes made to the source data

The processed files are extractions and transformations of the raw records. They include:

- detection and quality control of reference-performance tests;
- removal of sentinel, non-finite, implausible, and out-of-order samples;
- interpolation onto common grids;
- normalization by reference values;
- feature extraction (pulse resistances, voltage features, impedance features, degradation modes).

The procedures are implemented in stages s01 to s05 of the EPE-PD software and summarized in
`Results/audit/Data_Audit_Report.md`. The source datasets themselves were not modified.

## Disclaimer

The files are provided as is, without warranty of any kind. The original data publishers are not
responsible for this derived record.
