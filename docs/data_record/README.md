# EPE-PD: Processed Data and Results for Electrochemical Predictive Equivalence and Prognostic Divergence in Lithium-Ion Batteries

**Mustafa A. Kamoona** · Universidad de Sevilla · [ORCID 0000-0002-2873-6218](https://orcid.org/0000-0002-2873-6218)

| Record | Details |
| --- | --- |
| Version | {version} |
| Data DOI | <https://doi.org/{data_doi}> |
| Source code | <https://github.com/MustafaKamoona/EPE-PD> |

This dataset contains processed battery measurements, calibrated model parameters, and numerical
results. Use it with EPE-PD version {version} to verify reported values and regenerate the tables
and figures without repeating the simulations. See [Related records](#related-records) for the
archived software.

## Contents

| File | Content |
| --- | --- |
| `EPE-PD_results_v{version}.zip` | `Results/`: all numerical results of the 27 analysis stages, including the 200,000-member virtual population; `Models/Parameters/`: calibrated reduced-order model parameters |
| `EPE-PD_processed_data_v{version}.zip` | `Data/Processed/` and `Data/Metadata/`: reference-performance tests, pulse resistances, voltage curves, impedance features, and metadata extracted from the three public datasets |
| `MANIFEST.csv` | one row per archived file: archive, path, size, SHA-256, producing stage, stage description, source dataset, license, format |
| `DATA_DICTIONARY.csv` | one row per column of every table (data type, rows, missing values, numeric range, example value); shape and type of arrays; keys of JSON files |
| `LICENSES.md` | licenses of the archived files and attribution of the source datasets |
| `SHA256SUMS.txt` | SHA-256 checksums of the other six files in the record |

## Restoring the results

1. Install [EPE-PD version {version}](https://doi.org/{software_doi}) using the software README.
2. From the repository root, run one of the following commands. The first downloads the data
   from Zenodo. For the second, replace the path with the folder containing the two ZIP archives
   and `MANIFEST.csv`.

   ```bash
   python Code/scripts/fetch_results.py --record {data_record_id}
   # For files already downloaded
   python Code/scripts/fetch_results.py --from "path/to/downloaded/files"
   ```

   Both commands restore `Results/`, `Models/Parameters/`, and `Data/` and verify the extracted
   files against the SHA-256 checksums in `MANIFEST.csv`.

3. Regenerate the figure data, the tables, and the figures without simulation:

   ```bash
   python Code/scripts/run_all.py --only s22 s23 --skip-tests
   python Code/scripts/verify_key_results.py
   ```

   To edit an individual figure, open `EPE-PD_Figures_Production.ipynb` and run the setup cell
   followed by the corresponding figure cell.

## Organization of `Results/`

| Folder | Content | Stages |
| --- | --- | --- |
| `audit/` | dataset audit: record cleaning, test detection, reconciliation with the authors' guides | s07 |
| `oxford/` | Oxford trajectories, matched pairs, degradation modes, state comparison, measured horizons, knee analysis, observation model | s05, s06, s08, s11-s13 |
| `bayreuth/`, `stanford/` | Bayreuth replicate horizons and end-of-test state comparison; Stanford impedance comparison | s04, s09, s10 |
| `model/`, `hybrid/` | reduced-order model calibration, selection, identifiability, numerical checks; hybrid and data-driven baselines | s14, s15 |
| `counterfactual/` | counterfactual divergence of matched origins under nine common futures; Shapley attribution and its sensitivity | s16, s16b |
| `heterogeneity/` | measurement noise, kinetic heterogeneity, replicate simulations; `folds/`: training-only estimates for 46 exclusion sets | s17 |
| `mpa/` | virtual population, feasible sets, predictive ambiguity, Monte Carlo convergence, real-cell prediction bands and calibration | s18 |
| `sensitivity/` | Sobol indices, model-structure and tolerance robustness, sensitivity of the measured horizons | s19, s20b |
| `postknee/` | knee timing and post-knee analysis of group G5 | s20 |
| `benchmark/` | leakage-free benchmark of divergence scores; cross-dataset summary | s21 |
| `figure_data/` | figure-ready aggregates | s22 |
| `verification/` | independent check of key reported values | `verify_key_results.py` |
| `RESULTS_MANIFEST.md`, `results_manifest.csv` | producing stage of every file and the figures and tables that read it | `build_results_manifest.py` |

## Virtual population

- `Results/mpa/vp_members.parquet` holds one row per member (200,000 rows). Columns:
  - `seed`: the member's own random seed;
  - `base_cell`, `base_group`: the measured base state;
  - `param_index`: the bootstrap parameter vector;
  - `log_us`, `log_ul`, `log_ur`: the kinetic multipliers;
  - `hist_group`, `age`, `ell`: the usage history;
  - `q`, `dR`, `v`, `k24`, `nLi`, `Cp`, `Cn`: the noise-free diagnostics at the origin.
- `Results/mpa/vp_futures.npy` is a float32 array of shape `(200000, 3, 16, 3)`. Its axes are:
  - member, in the row order of `vp_members.parquet`;
  - common future protocol: those of Oxford groups 1, 6, and 9;
  - time node: 0 to 300 days in steps of 20 days;
  - output: normalized capacity $q$, resistance $r$, and energy $e$.

  Non-finite entries mark future nodes outside the feasible state range. Load the array with
  `numpy.load(path, mmap_mode="r")`.
- Any member can be regenerated from its seed with `Code/scripts/check_vp_reproducibility.py`.

## Conventions

- Time is in days unless a column name says otherwise. EFC is equivalent full cycles.
- `q`, `r`, and `e` are capacity, resistance, and energy normalized by the reference values in
  `Data/Metadata/oxford_reference_values.json`.
- `D`/`D_inc` are absolute and incremental prognostic divergence, in units of the tolerances
  $s = [0.01, 0.05, 0.01]$.
- Columns `T_<eps>`, `TL_<eps>`, `TU_<eps>`, and `event_<eps>` are the equivalence horizon, its
  bracketing test times, and the event indicator at tolerance `eps`. The prefix `Tinc`/`eventinc`
  denotes the incremental divergence.
- Columns ending in `ci_lo` and `ci_hi` are 95 % confidence limits. Most come from the vertex
  (cell-cluster) bootstrap; the header of the producing stage gives the method. Columns ending in
  `turnbull_lo` and `turnbull_hi` are the bounds of the Turnbull estimate.
- `pair` and `cell_pair` identify a physical cell pair. Records of the same pair at several origins
  share a total weight of one.

## Excluded intermediate files

- `Data/Cache/` (43 MB) is a per-record extraction cache of stage s01. It is rebuilt when s01 runs.
- `Results/mpa/cache/` holds temporary checkpoints of stage s18. They are deleted at the end of the
  stage.

All other outputs of the pipeline are included.

## Provenance and reproducibility

- All files were produced by the EPE-PD pipeline, version {version}, from the public datasets listed
  in `LICENSES.md`.
- Random numbers come from named streams derived from the master seed 20261205 (`epepd.config.rng`).
  Every virtual-population member has its own seed.
- With the pinned environment of the software (`requirements.txt`), the archived results can be
  checked without a full rerun:
  - `Code/scripts/verify_key_results.py` recomputes key reported values independently;
  - `Code/scripts/check_vp_reproducibility.py` regenerates sampled virtual-population members from
    their seeds.

## Related records

- [EPE-PD data, version {version}](https://doi.org/{data_doi})
- [EPE-PD software, version {version}](https://doi.org/{software_doi})
- [All versions of the software](https://doi.org/{software_concept_doi})
- [Source code and documentation](https://github.com/MustafaKamoona/EPE-PD)
- Third-party source datasets: see `LICENSES.md`.
