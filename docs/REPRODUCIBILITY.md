# Reproducibility guide

This guide covers four things: the execution modes of EPE-PD, the analysis stages, the random-number
policy, the run times, and how to verify a reproduction. All commands are run from the repository
root. [Back to the README](../README.md)

## Environment

- **Python 3.10.** The reported results were computed with CPython 3.10.9 on Windows 10 (x86-64).
- **Packages.** The exact versions are pinned in [`requirements.txt`](../requirements.txt).
  [`pyproject.toml`](../pyproject.toml) lists the minimum versions for use as a library.
- **Paths.** The code uses only relative paths, resolved from the repository root by
  [`Code/epepd/config.py`](../Code/epepd/config.py). Two locations can be redirected with environment
  variables, given as an absolute path or relative to the repository root:

  | Variable | Default | Content |
  | --- | --- | --- |
  | `EPEPD_RAW_DATA` | `All_Data/` | third-party raw datasets |
  | `EPEPD_RESULTS` | `Results/` | numerical results |

- **Optional tool.** Stage s07 needs `pdftotext` (from poppler) only when
  `Data/Metadata/oxford_file_guide.csv` is absent. This file is a transcription of the Oxford
  authors' guides to the data files and is included in the processed-data archive.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Execution modes

| Mode | Needs | What runs | Output |
| --- | --- | --- | --- |
| Quick start | nothing | `examples/quickstart.py` on synthetic data | console |
| Unit tests | nothing | `python -m pytest -q Tests` | console |
| Restore archived results | the research data record | `Code/scripts/fetch_results.py` | `Results/`, `Models/`, `Data/` |
| Figures and tables | archived results | stages s22 and s23, the notebook | `Results/figure_data/`, `Tables/`, `Figures/` |
| Summaries without simulation | archived results | `s16 --summaries-only`, `s16b --summaries-only`, `s19 --summaries-only`, `s21 --paired-only`, `s21 --crossdataset-only` | summary tables of these stages |
| Full reproduction | raw datasets | `Code/scripts/run_all.py` | everything |

### Restoring the archived results

The [EPE-PD dataset on Zenodo](https://doi.org/10.5281/zenodo.25856827) has record ID `25856827`.
Run the commands from the repository root. Choose one of the two ways to restore the files.

**Download from Zenodo.** Once the data record is public, the following command downloads the
record files and checks them against Zenodo's MD5 checksums.

```bash
python Code/scripts/fetch_results.py --record 25856827
```

**Use local files.** Put both ZIP archives and `MANIFEST.csv` in one folder. Replace the example
path with that folder.

```bash
python Code/scripts/fetch_results.py --from "path/to/downloaded/files"
```

Both options extract the archives and check each file against its SHA-256 checksum in
`MANIFEST.csv`. Existing files are kept unless you specify `--overwrite`. A missing or changed
file produces a nonzero exit code. To check the restored files again without downloading them,
run the following command.

```bash
python Code/scripts/fetch_results.py --verify
```

The script always extracts into the repository root. If you set `EPEPD_RESULTS`, move `Results/`
to that location afterwards.

### Regenerating figures and tables without simulation

```bash
python Code/scripts/run_all.py --only s22 s23 --skip-tests   # figure data, tables, notebook, manifest
python Code/scripts/verify_key_results.py                    # 98 independent checks
```

`run_all.py` executes the notebook in memory; the notebook file itself is not modified, but the
figures are written to `Figures/`. To work on a single figure, open
[`EPE-PD_Figures_Production.ipynb`](../EPE-PD_Figures_Production.ipynb), run the setup cell, and then
run the cell of that figure. Each figure cell starts with its editable settings (size, fonts, colors,
labels, limits) and saves a vector PDF and a 600-dpi PNG.

`s23` writes the tables to `Tables/` (CSV and LaTeX). With `--out <folder>`, it writes them to
another folder instead, for comparison with the distributed tables:

```bash
python Code/pipeline/s23_tables.py --out regenerated_tables
```

### Full reproduction from the public datasets

1. Download the datasets as described in [`All_Data/README.md`](../All_Data/README.md):

   ```bash
   python Code/scripts/download_data.py --list
   python Code/scripts/download_data.py --download bayreuth stanford
   ```

   The Oxford Parts 1-3 are downloaded by hand from their record pages. The OSF service builds the
   Stanford archive on request, so its checksum can differ from the one in the manifest even when
   the files inside are identical.

2. Check the downloaded files:

   ```bash
   python Code/scripts/download_data.py --verify
   ```

3. Run the pipeline:

   ```bash
   python Code/scripts/run_all.py
   ```

`run_all.py` runs the 27 stages in dependency order, logging each stage to `Logs/<stage>.log`. It
stops at the first failing stage. After the stages, it runs the unit tests, executes the notebook,
and rebuilds the result manifest. Options:

- `--from <stage>` resumes from a stage;
- `--only <stage> ...` runs selected stages;
- `--skip-tests` and `--skip-notebook` skip the tests and the notebook.

## Stages

The stages run in numerical order, except that s13 runs before s08: the observation model (s08)
uses the degradation regimes from the knee analysis (s13). Each stage documents its inputs, methods,
and outputs in the header of its script.

| Stage | Content | Main outputs | Time |
| --- | --- | --- | --- |
| s00 | SHA-256 manifest of the raw files | `All_Data/dataset_manifest.json`, `Data/Metadata/raw_file_checksums.csv` | not timed separately |
| s01 | Oxford extraction: record cleaning, reference-test detection, pulses, curves (`--workers`, default 3) | `Data/Processed/oxford_*` | 26 min |
| s02 | Bayreuth and Stanford extraction | `Data/Processed/bayreuth_*`, `stanford_*` | 3 min |
| s03 | Oxford trajectories, quality control, reference values, measurement repeatability | `Data/Metadata/oxford_*` | < 1 min |
| s04 | Bayreuth replicate divergence and horizons | `Results/bayreuth/` | < 1 min |
| s05 | degradation-mode analysis with block bootstrap | `Data/Processed/oxford_dma.parquet`, `Results/oxford/dma_*` | 4 min |
| s06 | Oxford matched pairs and trajectories | `Results/oxford/pairs_*`, `trajectories.parquet` | 2 min |
| s07 | dataset audit | `Results/audit/` | < 1 min |
| s13 | knee detection and degradation regimes | `Results/oxford/knee_analysis.csv`, `Data/Processed/oxford_regimes.csv` | < 1 min |
| s08 | SPM-R and OCV-R observation models | `Results/oxford/observation_model*` | 2 min |
| s09 | Stanford state comparison at matched SOH | `Results/stanford/` | < 1 min |
| s10 | Bayreuth end-of-test state comparison | `Results/bayreuth/eol_*` | < 1 min |
| s11 | Oxford state comparison (complete-case, noise-derived tolerances) | `Results/oxford/state_*` | < 1 min |
| s12 | measured equivalence horizons (Kaplan-Meier, Turnbull, vertex bootstrap) | `Results/oxford/horizon_*`, `km_curves.parquet` | 6 min |
| s14 | reduced-order model calibration, selection, identifiability, numerical checks | `Results/model/`, `Models/Parameters/` | 3 min |
| s15 | hybrid and data-driven baselines (nested leave-one-group-out) | `Results/hybrid/` | 21 min |
| s16 | counterfactual divergence, Shapley attribution | `Results/counterfactual/` | 2 min |
| s16b | attribution sensitivity (three model structures) | `Results/counterfactual/cf_attribution_sensitivity*` | 14 min |
| s17 (fold estimates) | training-only estimates for 46 exclusion sets | `Results/heterogeneity/folds/` | 2 min |
| s17 (heterogeneity) | measurement noise, kinetic heterogeneity, replicate simulations | `Results/heterogeneity/` | 1 min |
| s18 | virtual population, predictive ambiguity, convergence, real-cell check (`--realcell-only`) | `Results/mpa/` | about 5 h |
| s19 | Sobol indices, robustness to model structure and tolerances | `Results/sensitivity/` | 7 min |
| s20 | knee and post-knee analysis of G5 | `Results/postknee/` | < 1 min |
| s20b | sensitivity of the measured horizons | `Results/sensitivity/` | < 1 min |
| s21 | leakage-free benchmark, cross-dataset assessment | `Results/benchmark/` | 1 min |
| s22 | figure-ready data | `Results/figure_data/` | 1 min |
| s23 | tables | `Tables/` | < 1 min |

The times were measured on a Windows 10 laptop with an AMD Ryzen 9 5900HX processor (8 cores, 16
threads) and 16 GB of memory:

- all stages except s18, with the tests and the notebook: 1 h 20 min;
- stage s18: about 5 h, of which about 2 h is the real-cell check.

The model stages use the number of logical processors minus two (at most 14 workers). Peak memory
stayed within 16 GB. During s18, the checkpoints of the real-cell check occupy up to about 0.7 GB in
`Results/mpa/cache/`; they are deleted when the stage completes.

## Random numbers and determinism

- **Named random streams.** Every stochastic computation draws from its own generator,
  `epepd.config.rng(label)`. The generator's seed is derived from the master seed `20261205` and a
  fixed label with SHA-256, for example `rng("cf_attribution_vertex_bootstrap")`. Adding, removing,
  or reordering other stochastic computations therefore never changes the random numbers of a given
  one, and results do not depend on the number of parallel workers.
- **Virtual population.** Every member of the virtual population has its own seed, stored in
  `Results/mpa/vp_members.parquet`. `python Code/scripts/check_vp_reproducibility.py` regenerates a
  random sample of members from their seeds and compares them with the archived population. The
  futures are stored in single precision. The check needs the archived results and one raw file,
  `Half_Cell.zip` of the Oxford Part 1 record: the half-cell potentials are rebuilt from it exactly
  as in the pipeline.
- **Stochastic procedures.** The pipeline includes these stochastic procedures:
  - the vertex (cell-cluster) bootstrap of the confidence intervals (1,000 or 2,000 resamples,
    depending on the analysis);
  - paired bootstrap resamples shared between compared scores;
  - the block bootstrap of the degradation-mode fits;
  - the parameter bootstrap of the reduced-order model;
  - kinetic heterogeneity and measurement noise in the replicate simulations and the virtual
    population;
  - Saltelli sampling for the Sobol indices.

## Verification

```bash
python -m pytest -q Tests                       # 113 unit tests
python Code/scripts/verify_key_results.py       # 98 checks
python Code/scripts/check_vp_reproducibility.py # virtual-population members from their seeds
```

The first two commands need no raw data. `check_vp_reproducibility.py` also needs `Half_Cell.zip`
from the Oxford Part 1 record in `All_Data/` (or in `EPEPD_RAW_DATA`).

- **Unit tests.** They run on synthetic data and do not need the datasets or the results. They test
  the definitions and propositions of the framework, the statistics against independent
  implementations, the electrochemical models, the robust estimators, the Oxford record cleaning,
  and the table formatting.
- **Key-value checks.** `verify_key_results.py` recomputes key reported values from the saved
  record-level results with code independent of the pipeline. For each value it writes the reported
  value, the independent recomputation, the pipeline value, and a PASS or FAIL status to
  `Results/verification/key_results_verification.csv`.
- **Result manifest.** `Results/RESULTS_MANIFEST.md` lists the stage that writes each saved file and
  the figures and tables that read it.
