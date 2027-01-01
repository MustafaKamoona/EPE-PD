"""EPE-PD: electrochemical predictive equivalence and prognostic divergence of lithium-ion cells.

Sub-packages and modules
------------------------
framework       Prognostic divergence, predictive equivalence, equivalence horizon (with censoring)
                and measurement-dependent predictive ambiguity (pure NumPy implementations).
stats           Weighted Kaplan-Meier and Turnbull estimators for censored horizons, vertex (cell
                cluster) bootstrap, Wilson intervals and discrimination/calibration metrics.
data            Readers and feature extraction for the Oxford, Bayreuth and Stanford datasets.
electrochem     Half-cell open-circuit potentials, degradation-mode analysis, the SPM-R observation
                model, the reduced-order degradation model (SEI growth with renewal, active-material
                loss) and the counterfactual simulation of matched cells under common futures.
analysis        Pair construction, divergence curves and knee detection used by the pipeline.
figures         Shared figure style and color palette (figures read saved results only).
reporting       Formatting of the numerical tables (CSV and LaTeX).
config          Project paths and the seed policy (one master seed, named random streams).
"""
__version__ = "1.0.0"
