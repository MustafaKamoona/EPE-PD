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

The Oxford dataset is published under the ODbL v1.0. That license requires adapted databases that are
shared publicly to be offered under the ODbL as well; the Oxford-derived files of this record are
therefore released under it. Any individual contents of the Oxford database are additionally subject
to the Database Contents License, as stated in the ODbL.

The Bayreuth and Stanford datasets are published under CC BY 4.0. Their derived files are released
under the same license; the Bayreuth and Stanford values contained in the eight cross-dataset
summaries remain available under CC BY 4.0 with attribution to their creators.

## Ownership of the source measurements

The processed files contain measurements extracted from the source datasets. These measurements
remain the work of the dataset creators, and the licenses of the source datasets continue to apply to
them. This record does not claim ownership of them. The licenses stated above cover the adaptation of
the source data and the original results of the EPE-PD study.

When you use these files, cite this record and the source datasets below. Reuse of the Oxford-derived
files must keep the ODbL notices, and adapted databases that you share publicly must be offered under
the ODbL v1.0. A suitable notice is: "Contains information from the Path Dependent Battery Degradation
Dataset, Parts 1-3 (University of Oxford), which is made available under the ODbL v1.0."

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

- C. Chu, S. Onori, M. A. Khan, Calendar and cycle aging dataset for lithium-ion batteries with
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
