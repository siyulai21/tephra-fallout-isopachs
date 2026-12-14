"""Use the tested full-mixture solver from the package in the timing study.

The original numerical experiment remains available at revision f2287152.
The competing scalar algorithm is frozen in enco_timing.baseline.
"""
from src.empirical_isopach.core.mixture_quantiles import LOG_ATOL, probability_budget, quantiles

__all__ = ["LOG_ATOL", "probability_budget", "quantiles"]
