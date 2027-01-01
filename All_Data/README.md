# Raw data

The raw experimental data are third-party datasets. They are **not** redistributed with this code.
Download them from the original publishers into the folders below. Do not modify or unpack the
archives: the pipeline reads them in place. Processed data are written to `Data/`.

`dataset_manifest.json` lists every raw file used in this study with its size and SHA-256
checksum. Check a local copy with:

```bash
python Code/scripts/download_data.py --verify
```

## Datasets

| Folder | Dataset | Identifier | License or rights | Related article |
| --- | --- | --- | --- | --- |
| `Oxford_Path-Dependent_Degradation_Dataset/` | Path Dependent Battery Degradation Dataset, Parts 1-3 (University of Oxford) | Part 1: [10.5287/bodleian:v0ervBv6p](https://doi.org/10.5287/bodleian:v0ervBv6p); Part 2: [10.5287/bodleian:2zvyknyRg](https://doi.org/10.5287/bodleian:2zvyknyRg); Part 3: [10.5287/bodleian:j1a2ed7ow](https://doi.org/10.5287/bodleian:j1a2ed7ow) | ODbL 1.0 (Oxford Research Archive records; see also `Readme.txt` of each part) | Raj et al., Batteries & Supercaps 3 (2020) 1377-1385, [10.1002/batt.202000160](https://doi.org/10.1002/batt.202000160) |
| `Bayreuth_2025_Dataset/` | Degradation path indicators for lithium-ion batteries (University of Bayreuth), with the companion analysis scripts | data: [10.5281/zenodo.15755725](https://doi.org/10.5281/zenodo.15755725); scripts: [10.5281/zenodo.15837706](https://doi.org/10.5281/zenodo.15837706) | CC BY 4.0 | Ramasubramanian et al., J. Energy Storage 140 (2025) 119113, [10.1016/j.est.2025.119113](https://doi.org/10.1016/j.est.2025.119113) |
| `Stanford_2026_Dataset/` | Calendar and cycle aging dataset for lithium-ion batteries with multi-SOC EIS measurements (Stanford University) | [10.17605/OSF.IO/J2SN4](https://doi.org/10.17605/OSF.IO/J2SN4) | CC BY 4.0 | Khan, Chu, Onori, Data in Brief 64 (2026) 112282, [10.1016/j.dib.2025.112282](https://doi.org/10.1016/j.dib.2025.112282) |

## Obtaining the files

- **Bayreuth and Stanford**: `python Code/scripts/download_data.py --download bayreuth stanford`.
  This fetches the Zenodo files (with their published MD5 sums) and the OSF project archive.
  OSF builds `j2sn4-osfstorage-archive.zip` on request, so a new download can have a different
  checksum than the copy used here even when the member files are the same.
- **Oxford**: download by hand from the three record pages above.

## Folder layout

```text
All_Data/
  dataset_manifest.json
  Oxford_Path-Dependent_Degradation_Dataset/
    Readme.txt, Guide_to_Datafiles.pdf/.xlsx, EIS.zip, Half_Cell.zip, Group_1.zip ... Group_4.zip   (Part 1)
    Part_2/  Readme.txt, Guide_to_Datafiles_2.pdf/.xlsx, EIS.zip, Group_1.zip ... Group_6.zip       (Part 2)
    Part_3/  Readme.txt, Guide_to_Datafiles_3.pdf/.xlsx, EIS.zip, Group_7.zip ... Group_10.zip      (Part 3)
  Bayreuth_2025_Dataset/
    F0001.zip ... F0156.zip (48 cells), extracted_degradation_metrics.xlsx,
    data_processing_*.py, plot_figure_*.py   (companion scripts; not used by this pipeline)
  Stanford_2026_Dataset/
    j2sn4-osfstorage-archive.zip
```

Oxford group and cell numbers are read from the record names (`TPG<group>.<index>-Cell<n>.mat`).
They are the same in all three parts: Part 2 continues Groups 1-4 and adds Groups 5-6, and Part 3
adds Groups 7-10. The protocols of the ten groups and the record-level audit are in
`Results/audit/Data_Audit_Report.md` (written by stage `s07`).
