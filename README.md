# EPE-PD: Electrochemical Predictive Equivalence and Prognostic Divergence

**A reproducible Python framework for electrochemical predictive equivalence, prognostic divergence,
and uncertainty quantification in lithium-ion batteries.**

EPE-PD answers a pairwise question that state of health (SOH) alone cannot: *for how long will two
lithium-ion cells with the same capacity continue to behave alike under the same future use?* The
framework combines electrochemical diagnostics, a reduced-order degradation model, survival analysis
for censored horizons, counterfactual simulation, and a virtual population for uncertainty
quantification. It is demonstrated on three public aging datasets (Oxford, Bayreuth, Stanford).

| | |
| --- | --- |
| **Version** | [1.0.0](https://github.com/MustafaKamoona/EPE-PD/releases/tag/v1.0.0) |
| **Source code** | <https://github.com/MustafaKamoona/EPE-PD> |
| **Author** | Mustafa A. Kamoona, Department of Electrical Engineering, Universidad de Sevilla ([ORCID 0000-0002-2873-6218](https://orcid.org/0000-0002-2873-6218)) |
| **Language** | Python 3.10 (tested with CPython 3.10.9) |
| **License** | Software: MIT ([`LICENSE`](LICENSE)). Figures, tables, and documentation: CC BY 4.0. Research data: ODbL 1.0 for Oxford-derived files, CC BY 4.0 for files derived solely from Bayreuth or Stanford (see [License and attribution](#license-and-attribution)) |
| **Archived software** | [![Software DOI 10.5281/zenodo.25857209](https://zenodo.org/badge/DOI/10.5281/zenodo.25857209.svg)](https://doi.org/10.5281/zenodo.25857209) |
| **Research data** | [![Data DOI 10.5281/zenodo.25856827](https://zenodo.org/badge/DOI/10.5281/zenodo.25856827.svg)](https://doi.org/10.5281/zenodo.25856827) · [Archive contents](#research-data-archive) |

---

## Contents

1. [Scientific motivation](#scientific-motivation)
2. [Research objectives](#research-objectives)
3. [Methodological contributions](#methodological-contributions)
4. [The EPE-PD framework](#the-epe-pd-framework)
5. [Computational workflow](#computational-workflow)
6. [Experimental datasets](#experimental-datasets)
7. [Main findings](#main-findings)
8. [Representative figures](#representative-figures)
9. [Selected numerical results](#selected-numerical-results)
10. [Model validation, uncertainty quantification, and sensitivity](#model-validation-uncertainty-quantification-and-sensitivity)
11. [Installation](#installation)
12. [Quick start](#quick-start)
13. [Reproducing the results](#reproducing-the-results)
14. [Running individual analysis stages](#running-individual-analysis-stages)
15. [Figures, tables, and the figure-production notebook](#figures-tables-and-the-figure-production-notebook)
16. [Repository structure](#repository-structure)
17. [Research data archive](#research-data-archive)
18. [Computational requirements](#computational-requirements)
19. [Testing and verification](#testing-and-verification)
20. [Assumptions and limitations](#assumptions-and-limitations)
21. [Citation](#citation)
22. [License and attribution](#license-and-attribution)
23. [Acknowledgments](#acknowledgments)

---

## Scientific motivation

Cells with equal capacity are routinely treated as interchangeable when they are graded, paired in
modules, qualified for second-life use, or compared in fleet analytics. Capacity, however, is a single
projection of a high-dimensional electrochemical state. Cells that reach the same capacity through
different operating histories can differ in resistance, electrode balance, passivation state, and
degradation kinetics, and they can therefore degrade differently afterwards. Whether two cells will
*remain* alike depends on the pair, the future protocol, the acceptable deviation, and the time span.
EPE-PD makes this question precise and testable.

## Research objectives

1. Define when two cells are equivalent for their future use, and quantify how long equivalence lasts
   when horizons are censored.
2. Measure how often capacity-matched cells differ in their electrochemical state.
3. Measure how long replicate and capacity-matched cells remain equivalent under a common future, and
   separate the roles of measurement noise, initial-state differences, and cell-to-cell kinetic
   variability.
4. Attribute model-based divergence to the observable electrode state and to a latent,
   history-dependent degradation state.
5. Quantify how much electrochemical diagnostics and usage history reduce predictive ambiguity, and
   test the predicted uncertainty against held-out real cells.
6. Benchmark divergence scores, including the SOH difference, without information leakage.

## Methodological contributions

- **Pairwise equivalence with tolerances.** Incremental and absolute prognostic divergence, predictive
  equivalence, robust divergence over a family of future protocols, and the equivalence horizon, with
  proven pseudometric, monotonicity, information, and piecewise-linear exactness properties.
- **Survival analysis of equivalence.** Weighted Kaplan-Meier estimates, restricted mean equivalence
  horizons, and Turnbull bounds for interval-censored crossings, with each physical cell pair
  weighted equally and uncertainty from a vertex (cell-cluster) bootstrap.
- **Noise-aware state comparison.** Complete-case comparison of diagnostic states at matched capacity
  with tolerances derived from measured noise, and logical bounds for incomplete records.
- **Counterfactual divergence and attribution.** Simulation of measured, capacity-matched states under
  common futures with a reduced-order model (SEI growth with renewal and multiplicative active-material
  loss), and a two-factor Shapley attribution to observable and latent state components.
- **Measurement-dependent predictive ambiguity.** Feasible sets of states that the diagnostics cannot
  distinguish, the prognostic diameter, and the probability of equivalence in a 200,000-member
  virtual population, with Monte Carlo convergence checks.
- **Real-cell calibration.** Distribution-free order-statistic prediction bands tested on held-out
  protocol groups, with group-wise split-conformal calibration that uses no outcomes of the held-out
  group.
- **Leakage-free benchmark.** Model-based scores fitted without the protocol groups of the evaluated
  cells, paired AUC comparisons on common records, and a noise-only reference.

## The EPE-PD framework

<p align="center"><img src="Figures/Fig01_Framework.png" alt="EPE-PD framework: diagnostics, electrochemical state, degradation model, prognostic divergence, equivalence horizon, and predictive ambiguity" width="95%"></p>

*Figure 1. The EPE-PD framework. Panels 5 and 6 are illustrative sketches, not data.*

### Performance vector and prognostic divergence

A cell $i$ is characterized at reference performance tests by the normalized capacity, pulse
resistance, and energy,

```math
\mathbf{y}_i(t) = \left[q_i(t),\,r_i(t),\,e_i(t)\right]^\top
= \left[\frac{Q_i(t)}{Q_{\mathrm{ref}}},\,\frac{R_i(t)}{R_{\mathrm{ref}}},\,\frac{E_i(t)}{E_{\mathrm{ref}}}\right]^\top .
```

For a prediction origin $t_i$, elapsed time $\tau \ge 0$, and common future protocol $u$, the changes
since the origin are $\Delta\mathbf{y}_i(\tau;u) = \mathbf{y}_i(t_i+\tau;u) - \mathbf{y}_i(t_i)$. The
**incremental** and **absolute** prognostic divergences of cells $i$ and $j$ are

```math
\begin{aligned}
D_{\mathrm{inc},ij}(\tau;u)
&= \left\lVert \mathbf{W}\left[\Delta\mathbf{y}_i(\tau;u) - \Delta\mathbf{y}_j(\tau;u)\right]\right\rVert_\infty ,\\
D_{\mathrm{abs},ij}(\tau;u)
&= \left\lVert \mathbf{W}\left[\mathbf{y}_i(t_i+\tau;u) - \mathbf{y}_j(t_j+\tau;u)\right]\right\rVert_\infty ,
\end{aligned}
```

with $\mathbf{W} = \mathrm{diag}(1/s_q,\ 1/s_r,\ 1/s_e)$ and application tolerances
$\mathbf{s} = [0.01,\ 0.05,\ 0.01]$ (1 % of the reference capacity and energy, 5 % of the reference
resistance). $D = 1$ means that the difference in at least one quantity reaches its tolerance.
Incremental divergence measures agreement in *subsequent degradation*; absolute divergence measures
agreement in *performance*. By the triangle inequality,

```math
\left| D_{\mathrm{abs}}(\tau) - D_{\mathrm{inc}}(\tau) \right| \le D_{\mathrm{abs}}(0),
```

so absolute equivalence within $\varepsilon$ implies incremental equivalence within $2\varepsilon$.

### Predictive equivalence, robust divergence, and the equivalence horizon

```math
\begin{aligned}
D_{\mathrm{inc,max},ij}(H;u) &= \sup_{0\le\tau\le H} D_{\mathrm{inc},ij}(\tau;u),\\
D_{\mathrm{rob},ij}(H) &= \sup_{u\in\mathcal{U}} D_{\mathrm{inc,max},ij}(H;u).
\end{aligned}
```

Cells $i$ and $j$ are **predictively equivalent** under $u$ when $D_{\mathrm{inc,max},ij}(H;u)\le\varepsilon$,
and robustly equivalent over the protocol family $\mathcal{U}$ when $D_{\mathrm{rob},ij}(H)\le\varepsilon$.
The **equivalence horizon** and its population summaries are

```math
\begin{aligned}
T_{\varepsilon,ij}(u) &= \inf\lbrace \tau\ge 0 : D_{\mathrm{inc},ij}(\tau;u) > \varepsilon \rbrace,\\
S_\varepsilon(\tau) &= P(T_\varepsilon > \tau),\\
\mathrm{RMST}_H &= \int_0^H S_\varepsilon(\tau)\,\mathrm{d}\tau .
\end{aligned}
```

A horizon without an observed exceedance is right-censored at the end of the common observation
window. For trajectories interpolated linearly between tests, the divergence is convex on every
segment, so its maximum occurs at a node and the first crossing is located exactly by bisection on the
first segment with an exceedance.

### Measurement-dependent predictive ambiguity

At information level $L$ (L1 capacity; L2 adds resistance; L3 adds voltage features; L4 adds the
degradation modes; H is capacity plus usage history; L4+H combines both), the states that the
diagnostics $\mathbf{z}_L$ cannot distinguish from a target $x^\ast$ form the feasible set

```math
\begin{aligned}
\mathcal{F}_L(x^\ast) &= \left\lbrace x\in\mathcal{X} :
\left| z_{L,k}(x) - z_{L,k}(x^\ast) \right| \le \kappa\,\sigma_k,\quad k=1,\dots,m_L \right\rbrace,\\
\kappa &= 3\sqrt{2},
\end{aligned}
```

with the prognostic diameter, the probability of equivalence, and the predictive ambiguity

```math
\begin{aligned}
\Gamma_L(x^\ast) &= \sup_{x,x'\in\mathcal{F}_L(x^\ast)} D_{\mathrm{rob},xx'}(H),\\
P_L^{\mathrm{equiv}}(x^\ast) &= P\left[ D_{\mathrm{rob},xx^\ast}(H) \le \varepsilon \mid x\in\mathcal{F}_L(x^\ast)\setminus\lbrace x^\ast \rbrace \right],\\
A_L &= 1 - P_L^{\mathrm{equiv}}.
\end{aligned}
```

Additional diagnostics give nested feasible sets and cannot increase $\Gamma_L$, but $P_L^{\mathrm{equiv}}$
need not increase.

### Counterfactual attribution

For a matched origin pair, the observable state $O$ (measured electrode state) and the latent state $K$
(history-dependent passivation and kinetic state reconstructed by the model) are exchanged between the
two cells. The two-factor Shapley values of the divergence $f_{OK}$ are

```math
\begin{aligned}
\phi_O &= \tfrac{1}{2}\left[f_O + (f_{OK} - f_K)\right],\\
\phi_K &= \tfrac{1}{2}\left[f_K + (f_{OK} - f_O)\right],
\end{aligned}
```

averaged over both base cells. The latent share is $`\sum w\,\phi_K / \sum w\,f_{OK}`$, with each
physical cell pair weighted equally. The attribution describes the model, not a unique physical
partition of the degradation mechanisms.

## Computational workflow

```mermaid
flowchart LR
    A[Public raw datasets<br/>Oxford, Bayreuth, Stanford] --> B[s00-s03, s07<br/>checksums, extraction,<br/>quality control, audit]
    B --> C[s05, s13<br/>degradation modes,<br/>knee detection]
    B --> D[s04, s06, s09-s12<br/>measured state ambiguity<br/>and equivalence horizons]
    C --> E[s08, s14, s15<br/>observation model,<br/>reduced-order model,<br/>hybrid baselines]
    E --> F[s16, s16b<br/>counterfactual divergence,<br/>Shapley attribution]
    E --> G[s17<br/>noise, heterogeneity,<br/>training-fold estimates]
    G --> H[s18<br/>virtual population,<br/>ambiguity, real-cell bands]
    F --> I[s19, s20, s20b<br/>Sobol, robustness,<br/>knee, sensitivity]
    G --> J[s21<br/>leakage-free benchmark]
    D --> K[s22, s23<br/>figure data and tables]
    H --> K
    I --> K
    J --> K
    K --> L[EPE-PD_Figures_Production.ipynb<br/>figures]
```

The workflow consists of 27 stage scripts in [`Code/pipeline/`](Code/pipeline). Each stage reads the
raw data or the saved outputs of earlier stages and writes its own outputs, so every analysis can be
inspected, rerun, or extended on its own.

## Experimental datasets

The raw data are third-party datasets and are **not** redistributed. Download them from the original
publishers (see [`All_Data/README.md`](All_Data/README.md) and [`docs/DATA.md`](docs/DATA.md)).

| Dataset | Cells and conditions | Role in EPE-PD | Identifier and license |
| --- | --- | --- | --- |
| Oxford Path-Dependent Battery Degradation Dataset, Parts 1-3 | 28 Panasonic NCR18650BD cells (NCA/graphite, 3 Ah), 10 protocol groups of cycling, rest, and float at 24 °C | matched states and horizons, degradation modes, model calibration and validation, counterfactuals, virtual population, benchmark | [10.5287/bodleian:v0ervBv6p](https://doi.org/10.5287/bodleian:v0ervBv6p), [10.5287/bodleian:2zvyknyRg](https://doi.org/10.5287/bodleian:2zvyknyRg), [10.5287/bodleian:j1a2ed7ow](https://doi.org/10.5287/bodleian:j1a2ed7ow); ODbL 1.0 |
| Bayreuth Degradation Path Indicators Dataset | 48 Varta CP1654 coin cells (NMC/graphite, 120 mAh), 24 temperature (0-55 °C) and C-rate (0.5-1.5C) conditions, two replicates each | replicate equivalence horizons, end-of-test state comparison | [10.5281/zenodo.15755725](https://doi.org/10.5281/zenodo.15755725); CC BY 4.0 |
| Stanford Calendar and Cycle Aging Dataset (multi-SOC impedance) | 22 prismatic cells (5 Ah), 5 calendar and 17 cycling conditions at 0, 25, and 40 °C, 90 days, impedance at five SOC levels | impedance-based state comparison at matched SOH | [10.17605/OSF.IO/J2SN4](https://doi.org/10.17605/OSF.IO/J2SN4); CC BY 4.0 |

Associated data articles: Raj et al., *Batteries & Supercaps* 3 (2020) 1377-1385,
[10.1002/batt.202000160](https://doi.org/10.1002/batt.202000160); Ramasubramanian et al., *Journal of
Energy Storage* 140 (2025) 119113, [10.1016/j.est.2025.119113](https://doi.org/10.1016/j.est.2025.119113);
Khan, Chu, and Onori, *Data in Brief* 64 (2026) 112282,
[10.1016/j.dib.2025.112282](https://doi.org/10.1016/j.dib.2025.112282).

## Main findings

Results are grouped by the type of evidence. Brackets are 95 % intervals (vertex bootstrap over cells
unless stated otherwise).

### Experimental measurements

- **Equal capacity does not imply an equal electrochemical state.** Among 1,095 capacity-matched
  Oxford test pairs with complete diagnostics (342 physical cell pairs), 92.3 % [84.7, 96.7] had
  distinguishable states; resistance alone distinguished 88.9 %. Adding voltage features raised the
  distinguishable share by 3.1 pp [0.9, 6.1] and adding degradation modes by a further 0.4 pp
  [0.0, 1.1] (paired bootstrap, 2,000 resamples). For SOH-matched Stanford pairs, the
  share was 9.3 % with impedance at 50 and 100 % SOC and 29.9 % with all five SOC levels; 16.0 % of
  capacity-matched Bayreuth cross-condition pairs were distinguishable.
- **Equivalence under identical use is often short-lived.** An estimated 56 % of Oxford replicate pairs
  remained incrementally equivalent for 200 days (restricted mean horizon 148 [100, 191] days), compared
  with 20 % of pairs with the same duty cycle but a different alternation period. Six of 24 Bayreuth
  replicate pairs diverged within 70 aging cycles (all at 0 or 10 °C); the probability of remaining
  equivalent through 70 cycles was 0.75 [0.53, 0.88].

### Model-based results (reduced-order model calibrated on Oxford data)

- **Degradation agreement differs from performance agreement.** In counterfactual simulations of
  matched Oxford states under nine common futures, 93 % of the weighted comparisons remained
  incrementally equivalent for 200 days under all futures, whereas only 13 % satisfied absolute
  equivalence; 84 % already exceeded an absolute tolerance at matching (69 % [55, 81] when both cells
  belong to the same initial resistance cluster, so this conclusion does not depend on the unexplained
  resistance offset).
- **Latent, history-dependent state.** For pairs with different past protocols, the selected model
  attributed 60.9 % [51.5, 68.8] of the divergence to the latent state (57.3 % without the single
  storage cell; 48-72 % across model structures).
- **Sensitivity.** The resistance-growth multipliers of the two cells had the largest total Sobol
  indices (0.32 and 0.30), followed by the future duty cycle (0.25).

### Virtual-population and real-cell uncertainty results

- **Information reduces ambiguity.** In a 200,000-member virtual population (387 targets), the median
  probability of equivalence over 200 days rose from 0.65 (capacity only) to 0.72 with all
  electrochemical diagnostics, 0.88 with usage history, and 0.93 with both.
- **Calibration on held-out cells.** For 90 prediction origins of 25 held-out Oxford cells, the nominal
  90 % prediction bands covered 69-73 % of the measured changes; group-wise calibration raised coverage
  to 86-87 %, at the cost of wider capacity and energy bands.
- **Benchmark.** The deterministic EPE-PD score had the highest AUC for tolerance exceedance at all
  horizons (0.73 [0.50, 0.91] at 100 days), but every paired difference included zero (versus the SOH
  difference: 0.20 [-0.12, 0.52]). No evaluated score reliably discriminated divergence beyond
  measurement noise.

## Representative figures

All figures are generated by [`EPE-PD_Figures_Production.ipynb`](EPE-PD_Figures_Production.ipynb)
from saved results. The complete set, including the 15 supplementary figures, is shown in
[`docs/GALLERY.md`](docs/GALLERY.md).

<p align="center"><img src="Figures/Fig02_Model_Validation.png" alt="Validation of the observation and degradation models on held-out Oxford protocol groups" width="90%"></p>

*Figure 2 (model validation). The SPM-R observation model and the reduced-order degradation model on
held-out Oxford protocol groups.*

<p align="center"><img src="Figures/Fig03_Matched_State.png" alt="Resistance growth and electrochemical state differences at matched Oxford capacities" width="90%"></p>

*Figure 3 (measured). Resistance growth and electrochemical state differences at matched Oxford cell
capacities.*

<p align="center"><img src="Figures/Fig04_Equivalence_Horizon.png" alt="Measured and simulated equivalence horizons for Oxford cells and measured equivalence over 70 Bayreuth aging cycles" width="85%"></p>

*Figure 4 (measured and model-based). Equivalence horizons of Oxford replicate and matched pairs, model
counterfactuals, and Bayreuth replicates.*

<p align="center"><img src="Figures/Fig05_Prognostic_Divergence.png" alt="Counterfactual divergence and Shapley attribution to observable and latent states" width="90%"></p>

*Figure 5 (model-based). Counterfactual divergence of capacity-matched Oxford states and Shapley
attribution to observable and latent state components.*

<p align="center"><img src="Figures/Fig06_Information_Ambiguity.png" alt="Predictive equivalence in the virtual population and prediction-band coverage for held-out Oxford cells" width="90%"></p>

*Figure 6 (virtual population and real-cell check). Probability of equivalence by information level,
and coverage and width of the prediction bands for held-out Oxford cells.*

<p align="center"><img src="Figures/Fig07_Benchmark.png" alt="Discrimination of prognostic scores for divergence beyond the tolerance and beyond measurement noise" width="85%"></p>

*Figure 7 (benchmark). Discrimination of the divergence scores for exceedance of the tolerance and of
measurement noise.*

## Selected numerical results

**Electrochemical state comparison at matched capacity** (share of pairs with distinguishable states,
%, 95 % interval; complete-case Oxford comparisons).

| Dataset and design | Pairs (cell pairs) | Resistance only (L2) | All diagnostics |
| --- | --- | --- | --- |
| Oxford, all matched pairs | 1,095 (342) | 89 [82, 94] | 92 [85, 97] |
| Oxford, same protocol | 127 (26) | 54 [29, 78] | 56 [30, 81] |
| Oxford, same duty, other period | 124 (33) | 84 [52, 96] | 91 [62, 100] |
| Oxford, different protocol | 844 (283) | 95 [91, 98] | 98 [95, 100] |
| Stanford, impedance at 50 and 100 % SOC | 204 | - | 9 [2, 20] |
| Stanford, impedance at five SOC levels | 204 | - | 30 [15, 44] |
| Bayreuth, different aging condition | 106 | - | 16 [3, 33] |

**Equivalence horizons** (Kaplan-Meier, each physical cell pair weighted equally; $\varepsilon = 1$).

| Design | Cell pairs (origin pairs) | $`S(100\,\mathrm{d})`$ | $`S(200\,\mathrm{d})`$ | $\mathrm{RMST}_{200}$ (d) |
| --- | --- | --- | --- | --- |
| Measured: Oxford replicates | 25 (25) | 0.68 [0.32, 1.00] | 0.56 | 148 [100, 191] |
| Measured: Oxford same protocol, shifted origin | 26 (119) | 0.65 [0.34, 0.92] | 0.52 | 137 [79, 181] |
| Measured: Oxford same duty, other period | 31 (109) | 0.41 [0.10, 0.70] | 0.20 | 100 [56, 147] |
| Model: all matched pairs, incremental | 326 (977) | 0.99 | 0.93 [0.83, 1.00] | - |
| Model: all matched pairs, absolute | 326 (977) | - | 0.13 [0.08, 0.21] | - |

**Benchmark** (weighted AUC for $D_{\mathrm{inc,max}}(H) > 1$; scores estimated without the protocol
groups of the evaluated cells).

| Score | AUC, 100 d | AUC, 200 d | AUC beyond noise, 200 d |
| --- | --- | --- | --- |
| EPE-PD, deterministic | 0.73 [0.50, 0.91] | 0.66 [0.38, 0.90] | 0.57 [0.31, 0.85] |
| EPE-PD, stochastic | 0.63 [0.39, 0.88] | 0.63 [0.40, 0.89] | 0.50 [0.23, 0.78] |
| Noise-only reference | 0.57 [0.36, 0.84] | 0.63 [0.39, 0.87] | (defines the label) |
| SOH difference | 0.53 [0.34, 0.72] | 0.56 [0.35, 0.78] | 0.59 [0.28, 0.87] |

All tables are regenerated by stage `s23` in [`Tables/`](Tables) (CSV and LaTeX; captions in
[`Tables/TABLES_INDEX.md`](Tables/TABLES_INDEX.md)).

## Model validation, uncertainty quantification, and sensitivity

- **Observation model.** The SPM-R model reproduced held-out C/2 discharge curves with a median RMSE of
  44 mV (70 mV for an OCV-R model).
- **Degradation model.** Leave-one-group-out RMSEs of 1.15 (LLI), 1.07 ($`\mathrm{LAM}_{\mathrm{PE}}`$), and 2.06 pp
  ($`\mathrm{LAM}_{\mathrm{NE}}`$), and 2.54 pp for the capacity change (12.75 pp for persistence). Including SEI
  renewal reduced the mean mode RMSE from 1.56 to 1.43 pp; the state-based resistance law gave
  15.4 % of $R_{\mathrm{ref}}$ (56.6 % for persistence). A gradient-boosted model was more accurate within
  the training range (1.88 pp) but less accurate when extrapolating in time (5.64 versus 2.36 pp).
- **Uncertainty propagation.** Parameter bootstrap, cell-to-cell kinetic heterogeneity, and
  co-test-correlated measurement noise; vertex bootstrap over cells for every reported interval; paired
  resamples for differences.
- **Monte Carlo convergence.** Nested subsamples of 5,000 to 200,000 members in five random orderings;
  with at least 50,000 members, median equivalence probabilities differed from the full population by at
  most 0.016.
- **Global sensitivity.** Saltelli sampling with 29 inputs and 1,024 base samples (31,744 model
  evaluations) for first-order and total Sobol indices.
- **Robustness.** Tolerances, norm, matching window, model structure, resistance law, and graphite
  lithiation fraction; the share of counterfactual pairs with $`D_{\mathrm{rob}}(200\,\mathrm{d}) > 1`$ ranged
  from 0.04 to 0.29 across these model variants (0.07 for the selected model).

## Installation

Python 3.10 is required (tested with CPython 3.10.9 on Windows 10, x86-64). The code uses only
cross-platform Python packages and relative paths.

```bash
git clone https://github.com/MustafaKamoona/EPE-PD.git
cd EPE-PD
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
python -m pip install -r requirements.txt     # exact versions used for the reported results
python -m pip install -e .                    # optional: makes `import epepd` available everywhere
```

Main dependencies: NumPy 2.2, SciPy 1.15, pandas 2.3, Matplotlib 3.10, PyArrow 19, h5py 3.13,
scikit-learn 1.6, statsmodels 0.14, SALib 1.5, mat-io 0.4, and joblib 1.4. The pinned requirements
also include the packages that execute the notebook non-interactively (nbclient, nbconvert, ipykernel),
but not an interactive editor. To open and edit the notebook, install JupyterLab once:

```bash
python -m pip install jupyterlab
```

All commands below are run from the repository root.

## Quick start

The quick-start example needs neither the raw datasets nor the archived results:

```bash
python examples/quickstart.py
```

It aligns two synthetic cell trajectories with different test schedules, computes the absolute and
incremental divergence, locates both equivalence horizons (one censored, one observed), and estimates
the Kaplan-Meier survival of equivalence for a synthetic population of pairs. The core API:

```python
import sys
import numpy as np
sys.path.insert(0, "Code")                         # not needed after `pip install -e .`
from epepd.framework import align_pair, incremental_divergence, max_divergence, equivalence_horizon

# Two cells tested on different schedules: time (days) and rows [q, r, e]
t_a = np.array([0.0, 50.0, 100.0, 150.0, 200.0, 250.0])
Y_a = np.column_stack([1 - 4e-4 * t_a, 1 + 2.0e-3 * t_a, 1 - 4e-4 * t_a])
t_b = np.array([0.0, 60.0, 120.0, 180.0, 240.0])
Y_b = np.column_stack([0.995 - 5e-4 * t_b, 1.02 + 2.2e-3 * t_b, 0.995 - 5e-4 * t_b])

W = 1.0 / np.array([0.01, 0.05, 0.01])             # tolerance scales of q, r, e
t, Ya, Yb, H_obs = align_pair(t_a, Y_a, t_b, Y_b)  # common window on the union of the test times
dY = (Ya - Ya[0]) - (Yb - Yb[0])                   # difference of the changes since the origin
D_inc = incremental_divergence(Ya, Yb, W, p=np.inf)
D_max = max_divergence(t, dY, W, p=np.inf, H=200.0)
h = equivalence_horizon(t, dY, W, eps=1.0, p=np.inf, H_obs=H_obs)
print(f"D_inc,max(200 d) = {D_max:.2f}; T = {h.T:.1f} d, event = {h.event}, censored = {h.censored}")
```

Other modules: `epepd.stats` (weighted Kaplan-Meier and Turnbull estimators, vertex bootstrap, Wilson
intervals, order-statistic bands, ROC and calibration metrics), `epepd.electrochem` (degradation-mode
analysis, SPM-R observation model, reduced-order degradation model, counterfactual simulation), and
`epepd.data` (dataset readers). Every public function documents its definition and units.

## Reproducing the results

| Mode | Input | Command | Time |
| --- | --- | --- | --- |
| 1. Quick start | none | `python examples/quickstart.py` | seconds |
| 2. Restore archived results | Zenodo research data record | `python Code/scripts/fetch_results.py --record 25856827` | minutes |
| 3. Figures and tables from archived results | restored `Results/` | `python Code/scripts/run_all.py --only s22 s23` and the notebook | a few minutes |
| 4. Full reproduction from raw data | public datasets in `All_Data/` | `python Code/scripts/run_all.py` | about 6.5 h |
| 5. Individual components | as required by the stage | `python Code/pipeline/<stage>.py` | stage dependent |

**Restore the archived results** (mode 2). Run one of the following commands from the repository root.
The first downloads the files from [Zenodo](https://doi.org/10.5281/zenodo.25856827).
The second uses a local folder containing both ZIP archives and `MANIFEST.csv`.

```bash
python Code/scripts/fetch_results.py --record 25856827
# Alternatively, replace the path below with your download folder.
python Code/scripts/fetch_results.py --from "path/to/downloaded/files"
```

Both commands extract the archives and verify the files against the SHA-256 checksums in
`MANIFEST.csv`.

**Regenerate figures and tables without simulation** (mode 3):

```bash
python Code/scripts/run_all.py --only s22 s23 --skip-tests   # figure-ready data and all tables
python -m pip install jupyterlab                             # once, if JupyterLab is not installed
jupyter lab EPE-PD_Figures_Production.ipynb                  # or execute it top to bottom
python Code/scripts/verify_key_results.py                    # independent check of key values
```

Several stages refresh their summaries from saved record-level results without repeating simulations:
`s16 --summaries-only`, `s16b --summaries-only`, `s19 --summaries-only`, `s21 --paired-only`, and
`s21 --crossdataset-only`.

**Full reproduction from the public datasets** (mode 4):

```bash
python Code/scripts/download_data.py --list                        # sources, folders, licenses
python Code/scripts/download_data.py --download bayreuth stanford  # Zenodo and OSF
# Oxford Parts 1-3: download by hand from the record pages (layout in All_Data/README.md)
python Code/scripts/download_data.py --verify                      # SHA-256 against All_Data/dataset_manifest.json
python Code/scripts/run_all.py                                     # all stages, tests, notebook, manifest
```

The raw data can be kept elsewhere by setting `EPEPD_RAW_DATA`; the results folder can be redirected
with `EPEPD_RESULTS`. Details: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Running individual analysis stages

```bash
python Code/scripts/run_all.py --only s12          # one stage (log in Logs/s12_oxford_horizons.log)
python Code/scripts/run_all.py --from s14          # resume from a stage
python Code/pipeline/s18_mpa_virtual_population.py --realcell-only   # a stage with its own options
```

| Stage | Purpose |
| --- | --- |
| s00-s03, s07 | raw-data checksums; Oxford, Bayreuth, and Stanford extraction; reference-test quality control; data audit |
| s05, s13 | degradation-mode analysis with bootstrap; knee detection |
| s04, s06, s09-s12 | Bayreuth replicates; Oxford matched pairs; state comparison (Stanford, Bayreuth, Oxford); measured horizons |
| s08, s14, s15 | SPM-R observation model; reduced-order model calibration, selection, identifiability, numerical verification; hybrid and data-driven baselines |
| s16, s16b | counterfactual divergence and Shapley attribution; attribution sensitivity |
| s17 (two scripts) | training-fold estimates; measurement noise, kinetic heterogeneity, replicate simulations |
| s18 | virtual population, predictive ambiguity, Monte Carlo convergence, real-cell bands and calibration |
| s19, s20, s20b | Sobol and robustness; knee and post-knee analysis; sensitivity of the measured horizons |
| s21 | leakage-free benchmark and cross-dataset assessment |
| s22, s23 | figure-ready data; numerical tables (CSV and LaTeX) |

The inputs, outputs, and options of every stage are documented in its header and in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Figures, tables, and the figure-production notebook

[`EPE-PD_Figures_Production.ipynb`](EPE-PD_Figures_Production.ipynb) contains one setup cell and one
independent cell per figure (7 main and 15 supplementary figures). Each figure cell

- reads saved results only (`Results/`), so no simulation is repeated;
- starts with a block of editable settings (dimensions, fonts, colors, labels, axis limits, legends);
- writes the figure as a vector PDF and a 600-dpi PNG to `Figures/` or `Figures/Supplementary/`.

Open it with `jupyter lab EPE-PD_Figures_Production.ipynb` (JupyterLab is installed separately, see
[Installation](#installation)). Run the setup cell once, then any figure cell on its own. To execute
the whole notebook without an editor, use
`jupyter nbconvert --to notebook --execute --inplace EPE-PD_Figures_Production.ipynb`;
`Code/scripts/run_all.py` executes it in memory without changing the file. `Results/RESULTS_MANIFEST.md` (in the data
archive) maps every figure and table to the saved files it reads and the stage that writes them.

## Repository structure

```text
EPE-PD/
├── README.md, LICENSE, CITATION.cff, CHANGELOG.md, CONTRIBUTING.md, .zenodo.json
├── pyproject.toml, requirements.txt      package metadata; pinned environment
├── EPE-PD_Figures_Production.ipynb       figure-production notebook (reads saved results only)
├── examples/quickstart.py                self-contained example on synthetic data
├── Code/
│   ├── epepd/                            the Python package
│   │   ├── framework/                    divergence, equivalence, horizons, robust divergence, ambiguity
│   │   ├── stats/                        Kaplan-Meier, Turnbull, vertex bootstrap, bands, metrics, tie rules
│   │   ├── electrochem/                  half-cell potentials, DMA, SPM-R, reduced-order model, counterfactuals
│   │   ├── analysis/                     pair construction, curve features, knee detection, resistance tests
│   │   ├── data/                         Oxford, Bayreuth, and Stanford readers
│   │   ├── figures/                      shared style and color palette
│   │   ├── reporting.py, config.py       table formatting; paths and seed policy
│   ├── pipeline/                         27 analysis stages (s00-s23, s16b, s17_fold_estimates, s20b)
│   └── scripts/                          run_all, download_data, fetch_results, verify_key_results,
│                                         check_vp_reproducibility, build_results_manifest, build_data_archive
├── Tests/                                unit tests (synthetic data only)
├── Figures/                              main figures (PDF, PNG); Supplementary/ figures S1-S15
├── Tables/                               numerical tables (CSV, LaTeX) and TABLES_INDEX.md
├── Models/Parameters/                    calibrated reduced-order model parameters (JSON)
├── All_Data/                             README and SHA-256 manifest of the raw datasets (data not included)
└── docs/                                 DATA.md, REPRODUCIBILITY.md, GALLERY.md; data_record/ (record README, licenses)
```

`Results/` and `Data/` are not part of the Git repository; they are restored from the research data
archive or regenerated by the pipeline.

## Research data archive

The [companion dataset for version 1.0.0](https://doi.org/10.5281/zenodo.25856827) contains the
processed measurements and numerical results.

| File | Size | Content |
| --- | --- | --- |
| `EPE-PD_results_v1.0.0.zip` | 147 MB | `Results/` (243 files: every numerical result, including the 200,000-member virtual population) and `Models/Parameters/` |
| `EPE-PD_processed_data_v1.0.0.zip` | 47 MB | `Data/Processed/` and `Data/Metadata/` (28 files extracted from the three public datasets) |
| `MANIFEST.csv`, `DATA_DICTIONARY.csv`, `SHA256SUMS.txt` | 0.4 MB | path, SHA-256, producing stage, source dataset, and license of every file; columns, types, and ranges of every table |
| `README.md`, `LICENSES.md` | | loading instructions and conventions; licenses and dataset attribution |

See [Data availability](docs/DATA.md) for file formats, source datasets, licenses, and excluded
intermediate files. The [reproduction guide](docs/REPRODUCIBILITY.md#restoring-the-archived-results)
explains how to restore and verify the results.

## Computational requirements

The reported results were computed on a Windows 10 laptop with an AMD Ryzen 9 5900HX processor (8
cores, 16 threads) and 16 GB of memory.

| Task | Time |
| --- | --- |
| Quick start, unit tests | seconds |
| Figures from saved results (notebook) | about 1 min |
| All stages except s18, from raw data, with tests and notebook | about 1 h 20 min |
| s18 (virtual population, convergence, sensitivity, real-cell check) | about 5 h |

Disk space: raw data 9.3 GB (downloaded separately), processed data 0.1 GB, results 0.2 GB. Model stages
use the logical processors minus two (at most 14 workers).

## Testing and verification

```bash
python -m pytest -q Tests                       # 113 unit tests on synthetic data
python Code/scripts/verify_key_results.py       # 98 independent checks of key reported values
python Code/scripts/check_vp_reproducibility.py # regenerates sampled virtual-population members
```

The tests and the key-value checks need no raw data. The virtual-population check also needs the
Oxford half-cell file `Half_Cell.zip` (Part 1).

The unit tests cover the framework mathematics (pseudometric properties, monotonicity, censoring,
exact piecewise-linear crossings, nested feasible sets), the statistics (Kaplan-Meier, Turnbull,
Wilson, and order-statistic coverage against independent implementations), the electrochemical models
(closed-form solutions, lithium balance, splitting order, parameter recovery), the robust estimators
(tie rules, paired bootstrap, cell-pair weighting, missing-data handling), the Oxford record cleaning, and
the table formatting. `verify_key_results.py` recomputes key values from the saved record-level results
with code independent of the pipeline (plain NumPy and pandas, statsmodels, scikit-learn, and SciPy)
and writes `Results/verification/key_results_verification.csv`.

## Assumptions and limitations

- The Oxford model results concern one cell type (NCA/graphite) at a single temperature, with limited
  replication; three continuously cycled cells reached the knee and lie outside the validated pre-knee
  regime.
- Counterfactual, attribution, virtual-population, and sensitivity results are model-based. The
  attribution depends on the assumed degradation mechanisms (48-72 % across model structures) and does
  not establish a unique physical partition.
- Two clusters of initial ohmic resistance in the Oxford data have no documented cause; they affect
  absolute, not incremental, comparisons.
- The real-cell prediction bands remained slightly below nominal coverage after calibration, and the
  calibration has no finite-sample guarantee under protocol shift.
- No evaluated score reliably discriminated divergence beyond measurement noise, and all paired AUC
  differences included zero.
- The tolerances $\mathbf{s} = [1, 5, 1]$ % are application choices; results for other tolerances are
  reported in the sensitivity analyses.

## Citation

Cite the software when you use EPE-PD. If you use the processed measurements or numerical results,
also cite the companion dataset. Machine-readable references are in [`CITATION.cff`](CITATION.cff).

- **Software.** M. A. Kamoona, *EPE-PD: Electrochemical Predictive Equivalence and Prognostic
  Divergence*, version 1.0.0, Zenodo (2027). [10.5281/zenodo.25857209](https://doi.org/10.5281/zenodo.25857209).
- **Research data.** M. A. Kamoona, *EPE-PD: Processed Data and Results for Electrochemical
  Predictive Equivalence and Prognostic Divergence in Lithium-Ion Batteries*, version 1.0.0,
  Zenodo (2027). [10.5281/zenodo.25856827](https://doi.org/10.5281/zenodo.25856827).

Please also cite the original experimental datasets that your use depends on (DOIs in
[Experimental datasets](#experimental-datasets) and [`docs/DATA.md`](docs/DATA.md)):

- T. Raj, *Path Dependent Battery Degradation Dataset*, Parts 1-3, University of Oxford (2020-2021),
  [10.5287/bodleian:v0ervBv6p](https://doi.org/10.5287/bodleian:v0ervBv6p),
  [10.5287/bodleian:2zvyknyRg](https://doi.org/10.5287/bodleian:2zvyknyRg),
  [10.5287/bodleian:j1a2ed7ow](https://doi.org/10.5287/bodleian:j1a2ed7ow).
- F. Röder, C. Plank, M. A. Danzer, S. Ramasubramanian, *Degradation path indicators for lithium-ion
  batteries*, Zenodo (2025), [10.5281/zenodo.15755725](https://doi.org/10.5281/zenodo.15755725).
- M. A. Khan, C. Chu, S. Onori, *Calendar and cycle aging dataset for lithium-ion batteries with
  multi-SOC electrochemical impedance spectroscopy measurements*, OSF (2025),
  [10.17605/OSF.IO/J2SN4](https://doi.org/10.17605/OSF.IO/J2SN4).

## License and attribution

- **Software** (`Code/`, `Tests/`, `examples/`, the notebook): MIT License, see [`LICENSE`](LICENSE).
- **Figures, tables, and documentation** (`Figures/`, `Tables/`, `docs/`, this README): Creative
  Commons Attribution 4.0 International (CC BY 4.0). Figures and tables that present results derived
  from the Oxford dataset contain information from the Oxford Path-Dependent Battery Degradation
  Dataset, which is made available under the Open Data Commons Open Database License (ODbL) 1.0.
- **Calibrated model parameters** (`Models/Parameters/`): ODbL 1.0, because they are estimated from
  the Oxford dataset.
- **Research data record** (271 files, license of each file in its `MANIFEST.csv`):
  - ODbL 1.0 for the 222 files derived wholly or partly from the Oxford dataset. These include all
    model-based results, because the models are calibrated on Oxford data, and eight cross-dataset
    summaries;
  - CC BY 4.0 for the 49 files derived only from the Bayreuth (34) or the Stanford (15) dataset.
- **Third-party measurements.** The processed files contain values extracted from the public
  datasets. These measurements remain the work of the dataset creators; EPE-PD claims no ownership of
  them. The licenses above cover the adaptation and the original results of this project, and the
  licenses of the source datasets continue to apply to the source data.
- **Third-party datasets** are not redistributed and remain under the licenses of their publishers:
  Oxford (ODbL 1.0), Bayreuth (CC BY 4.0), Stanford (CC BY 4.0). Please cite them when using EPE-PD
  results derived from them.

## Acknowledgments

This work was supported by the Ministerio de Ciencia e Innovación (MCIN), Agencia Estatal de
Investigación (AEI), 10.13039/501100011033, through the European Regional Development Fund (ERDF),
"A way of making Europe," under Grant PID2021-124571OB-I00; by CDTI under Project Ad-Grhid
MIG-20221009, 127835OB-I00; and by the European Commission through the projects COCOON (COoperative
Cyber prOtectiON for modern power grids) under Grant 101120221 and SUNRISE under Grant 101079200.

The analyses use the public datasets of the Battery Intelligence Lab, University of Oxford; the
University of Bayreuth; and Stanford University. We thank their authors for making them openly
available.
