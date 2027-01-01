# Contributing to EPE-PD

Contributions are welcome:

- bug reports;
- questions about the methods;
- adapters for further battery datasets;
- improvements to the code and documentation.

## Reporting issues

Please open an issue on the repository with the following information:

- the command you ran and the complete error message or unexpected output;
- your operating system, Python version, and the output of `python -m pip freeze`;
- for numerical questions, the result file and the column concerned (see
  `Results/RESULTS_MANIFEST.md`).

## Proposing changes

1. Fork the repository and create a branch for your change.
2. Install the pinned environment: `python -m pip install -r requirements.txt`.
3. Make your change. New functions need docstrings that state the definition, the units, and the
   assumptions.
4. Add or update unit tests in `Tests/`. Tests must run on synthetic data, without the raw datasets or
   the archived results.
5. Run `python -m pytest -q Tests`. If your change can affect saved results, also run
   `python Code/scripts/verify_key_results.py` with the archived results.
6. Open a pull request that explains what the change does and why.

## Reproducibility rules

- **Reported results.** Changes must not alter the reported results silently. If a change alters
  any saved result, the pull request must say which results change, by how much, and why. The
  change will be released as a new version.
- **Random numbers.** Draw random numbers only through `epepd.config.rng("<unique label>")`, with a
  label that is new and descriptive.
- **Paths.** Use the paths of `epepd.config`, not absolute or user-specific paths.
- **Raw data.** Never commit raw data from third-party datasets. Respect the licenses of the datasets
  you use.

## Adding a dataset

A new dataset needs three parts:

- a reader in `Code/epepd/data/` that returns tidy tables (one row per test or measurement, with
  explicit units);
- an extraction stage that writes them to `Data/Processed/`;
- analysis stages that reuse the functions of `epepd.framework` and `epepd.stats`.

Document the source, the license, the expected files, and their SHA-256 checksums in
`All_Data/README.md` and `All_Data/dataset_manifest.json`.

## Code of conduct

Please be respectful and constructive in all interactions.
