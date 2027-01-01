# Figure gallery

All figures are produced by [`EPE-PD_Figures_Production.ipynb`](../EPE-PD_Figures_Production.ipynb)
from the saved results (`Results/`). Each figure exists as a vector PDF and a 600-dpi PNG. The label in
brackets gives the type of evidence: **measured** (experimental data), **model** (reduced-order model
calibrated on Oxford data), **virtual population** (simulated cells), or **mixed**.

[Main figures](#main-figures) · [Supplementary figures](#supplementary-figures) · [Back to the README](../README.md)

## Main figures

### Figure 1. EPE-PD framework [concept]

<img src="../Figures/Fig01_Framework.png" alt="EPE-PD framework" width="100%">

Framework for assessing predictive equivalence and prognostic divergence: diagnostics, electrochemical
state, degradation model, divergence under a common future, equivalence horizon, and predictive
ambiguity. Panels 5 and 6 are illustrative sketches, not data.

### Figure 2. Model validation [model, held-out measurements]

<img src="../Figures/Fig02_Model_Validation.png" alt="Validation of the observation and degradation models" width="100%">

Validation of the SPM-R observation model and the reduced-order degradation model on held-out Oxford
protocol groups.

### Figure 3. Matched electrochemical states [measured]

<img src="../Figures/Fig03_Matched_State.png" alt="Resistance growth and state differences at matched capacities" width="100%">

Resistance growth and electrochemical state differences of Oxford cells at matched capacities.

### Figure 4. Equivalence horizons [measured and model]

<img src="../Figures/Fig04_Equivalence_Horizon.png" alt="Measured and simulated equivalence horizons" width="93%">

Measured and simulated equivalence horizons of Oxford cell pairs and measured equivalence of Bayreuth
replicates over 70 aging cycles.

### Figure 5. Counterfactual divergence and attribution [model]

<img src="../Figures/Fig05_Prognostic_Divergence.png" alt="Counterfactual divergence and Shapley attribution" width="100%">

Counterfactual divergence of capacity-matched Oxford states under common futures and Shapley
attribution to the observable and latent state components.

### Figure 6. Predictive ambiguity and real-cell calibration [virtual population and held-out measurements]

<img src="../Figures/Fig06_Information_Ambiguity.png" alt="Predictive equivalence and prediction-band coverage" width="100%">

Probability of equivalence in the virtual population by information level, and coverage and width of
the prediction bands for held-out Oxford cells.

### Figure 7. Benchmark [model scores, measured outcomes]

<img src="../Figures/Fig07_Benchmark.png" alt="Discrimination of prognostic scores" width="100%">

Discrimination of the divergence scores for exceedance of the tolerance and for divergence beyond
measurement noise.

## Supplementary figures

### Figure S1. Oxford trajectories [measured]

<img src="../Figures/Supplementary/FigS01_Oxford_Trajectories.png" alt="Measured performance and degradation modes of Oxford cells" width="100%">

Measured performance and inferred degradation modes of the Oxford cells.

### Figure S2. Degradation-mode identifiability [measured]

<img src="../Figures/Supplementary/FigS02_DMA_Identifiability.png" alt="Electrode parameter profiles and fitting-window sensitivity" width="93%">

Electrode parameter profiles and sensitivity of the degradation-mode analysis to the fitting window.

### Figure S3. Degradation model by protocol group [model, held-out measurements]

<img src="../Figures/Supplementary/FigS03_ROM_Validation_Groups.png" alt="Capacity and resistance changes in held-out Oxford groups" width="100%">

Predicted and measured capacity and resistance changes in held-out Oxford groups.

### Figure S4. Parameter uncertainty [model]

<img src="../Figures/Supplementary/FigS04_ROM_Parameters.png" alt="Parameter uncertainty and identifiability" width="100%">

Parameter uncertainty and identifiability of the degradation model.

### Figure S5. Hybrid and data-driven models [model]

<img src="../Figures/Supplementary/FigS05_Hybrid_Models.png" alt="Forecast errors by horizon, model, and protocol group" width="95%">

Forecast errors by horizon, model, and protocol group.

### Figure S6. Kinetic variability and measurement noise [measured and model]

<img src="../Figures/Supplementary/FigS06_Heterogeneity_Noise.png" alt="Kinetic variability, measurement noise, and replicate checks" width="88%">

Cell-to-cell kinetic variability, measurement noise, and replicate model checks.

### Figure S7. Replicate divergence [measured and model]

<img src="../Figures/Supplementary/FigS07_Replicate_Model_Check.png" alt="Measured and simulated replicate divergence at 200 days" width="100%">

Measured and simulated divergence of Oxford replicates at 200 days.

### Figure S8. Horizon sensitivity [measured]

<img src="../Figures/Supplementary/FigS08_Horizon_Sensitivity.png" alt="Sensitivity of equivalence horizons" width="93%">

Sensitivity of the measured equivalence horizons to the matching rule and the future use.

### Figure S9. Monte Carlo convergence [virtual population]

<img src="../Figures/Supplementary/FigS09_Convergence.png" alt="Convergence and sensitivity of the simulation results" width="80%">

Convergence and sensitivity of the virtual-population results.

### Figure S10. Robustness [model]

<img src="../Figures/Supplementary/FigS10_Robustness.png" alt="Effects of model structure, tolerances, and norm" width="100%">

Effects of model structure, performance tolerances, and norm on the divergence.

### Figure S11. Benchmark ROC curves [model scores, measured outcomes]

<img src="../Figures/Supplementary/FigS11_Benchmark_ROC.png" alt="Weighted ROC curves" width="100%">

Weighted ROC curves for tolerance exceedance and for divergence beyond measurement noise.

### Figure S12. Benchmark calibration [model scores, measured outcomes]

<img src="../Figures/Supplementary/FigS12_Benchmark_Reliability.png" alt="Probability calibration of the divergence scores" width="100%">

Probability calibration of the divergence scores at three prediction horizons.

### Figure S13. Stanford and Bayreuth [measured]

<img src="../Figures/Supplementary/FigS13_CrossDataset.png" alt="Stanford impedance-based state equivalence and Bayreuth replicate divergence" width="93%">

Impedance-based state equivalence of Stanford cells and replicate divergence of Bayreuth cells.

### Figure S14. Cross-dataset summary [measured]

<img src="../Figures/Supplementary/FigS14_CrossDataset_Summary.png" alt="Measured divergence and state non-equivalence across three datasets" width="100%">

Measured prognostic divergence and state non-equivalence across the three datasets.

### Figure S15. Knee and post-knee behavior of group G5 [measured and model]

<img src="../Figures/Supplementary/FigS15_PostKnee_G5.png" alt="Knee onset, replicate divergence, and model extrapolation in G5" width="87%">

Knee onset, replicate divergence, and pre-knee model extrapolation for the continuously cycled
group G5.
