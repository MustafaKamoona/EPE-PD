"""Electrochemical models of the EPE-PD framework.

ocp             Electrode open-circuit potentials of the Oxford NCR18650BD cells from the measured
                half cells.
dma             Degradation-mode analysis (LLI, LAM_PE, LAM_NE) by electrode balancing of pseudo-OCV
                curves.
performance     Quasi-static observation model (SPM-R): electrochemical state -> C/2 capacity,
                energy and resistance.
degradation     Reduced-order degradation dynamics: SEI growth with a passivation-memory (renewal)
                state, coupled active-material loss, operator-splitting integrator.
rom             Cell-level interface: data assembly, calibration, resistance law and predictions.
rom_validation  Leave-one-group-out and early-life validation utilities.
counterfactual  Counterfactual futures of measured electrochemical states under common protocols.

The modules are imported explicitly (``from epepd.electrochem import rom``) to keep imports light.
"""
