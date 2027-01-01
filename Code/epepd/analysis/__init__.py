"""Analysis layer: pair construction and divergence summaries used by the pipeline stages."""
from .pairs import DEFAULT_EPS, analyse_pair, common_origin, divergence_curve

__all__ = ["DEFAULT_EPS", "analyse_pair", "common_origin", "divergence_curve"]
