# Changelog

All notable changes to EPE-PD are documented in this file. The project follows
[Semantic Versioning](https://semver.org/).

## [1.0.0]

First public release.

### Framework (`Code/epepd/`)

- **Divergence and equivalence.** The package provides the following:
  - incremental and absolute prognostic divergence;
  - the exact maximum divergence for piecewise-linear trajectories;
  - equivalence horizons with exact crossing times and censoring;
  - robust divergence over protocol families;
  - feasible sets, the prognostic diameter, and the probability of equivalence.
- **Statistics.** The package provides the following:
  - weighted Kaplan-Meier and Turnbull estimators;
  - the vertex (cell-cluster) bootstrap with cell-pair weighting and paired resamples;
  - Wilson intervals and order-statistic prediction bands;
  - ROC, AUC, and Brier metrics, and tie-robust threshold rules.
- **Electrochemistry.** The package provides the following:
  - half-cell potentials and degradation-mode analysis with block bootstrap;
  - the SPM-R observation model;
  - a reduced-order degradation model (SEI growth with renewal, multiplicative active-material loss,
    and a state-based resistance law);
  - counterfactual simulation and two-factor Shapley attribution.
- **Readers.** The package reads the Oxford, Bayreuth, and Stanford datasets.

### Pipeline and tools

- 27 analysis stages (`Code/pipeline/`) from raw data to figure data and tables.
- `run_all.py` for the complete workflow or selected stages. Stage s13 runs before s08, which uses
  its degradation regimes.
- `download_data.py` for the third-party datasets and `fetch_results.py` for the archived results,
  both with checksum verification.
- `build_data_archive.py` for the deterministic research data record (archives, manifest, data
  dictionary, checksums).
- `build_results_manifest.py` to map saved results to the stages, figures, and tables.
- `verify_key_results.py` (98 independent checks) and `check_vp_reproducibility.py` (virtual
  population regenerated from member seeds).
- `EPE-PD_Figures_Production.ipynb` for all 22 figures from saved results.
- `examples/quickstart.py`, a self-contained example on synthetic data.
- 113 unit tests on synthetic data.
- Stage s07 creates the transcription of the Oxford data-file guides when it is absent. The
  transcription matches the archived file exactly.
- Configurable data locations (`EPEPD_RAW_DATA`, `EPEPD_RESULTS`) and a pinned environment
  (`requirements.txt`).
