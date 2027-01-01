"""Core mathematics of the EPE-PD framework.

The implementation follows the definitions summarized in the README (section "The EPE-PD framework"):

* ``trajectories``  alignment of two performance trajectories on a common elapsed-time grid;
* ``divergence``    instantaneous, incremental, time-averaged and maximum prognostic divergence;
* ``equivalence``   predictive-equivalence indicator, equivalence horizon with censoring, robust
                    (protocol-family) divergence and horizon;
* ``ambiguity``     measurement-dependent predictive ambiguity (prognostic diameter of nested
                    feasible sets) and pair certification.

Trajectories are treated as piecewise-affine between observation times. Under this convention the
weighted norm of the performance difference is convex on every grid segment, which makes the
maximum divergence exactly computable from grid nodes and the first tolerance crossing unique within
its bracketing segment.
"""
from .trajectories import align_pair, interpolate_rows
from .divergence import (weighted_norm, divergence, incremental_divergence, component_divergence,
                         max_divergence, time_averaged_divergence)
from .equivalence import (HorizonResult, equivalence_indicator, equivalence_horizon,
                          equivalence_horizons, robust_divergence, robust_horizon)
from .ambiguity import (prognostic_diameter, pairwise_divergence_quantile, chebyshev_radius_inf, nested_masks,
                        relative_ambiguity_reduction, certify_pair)

__all__ = [
    "align_pair", "interpolate_rows", "weighted_norm", "divergence", "incremental_divergence",
    "component_divergence", "max_divergence", "time_averaged_divergence", "HorizonResult",
    "equivalence_indicator", "equivalence_horizon", "equivalence_horizons", "robust_divergence",
    "robust_horizon", "prognostic_diameter", "pairwise_divergence_quantile", "chebyshev_radius_inf",
    "nested_masks", "relative_ambiguity_reduction", "certify_pair",
]
