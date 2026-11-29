"""Compatibility path for the published classical fits."""
from src.empirical_isopach.thickness_area.classical_thinning import (
    Power, Segments, choose_count, exponential_segments, joined_segments, models,
    ordered_ranks, outward_weibull,
)

__all__ = ["Power", "Segments", "choose_count", "exponential_segments", "joined_segments",
           "models", "ordered_ranks", "outward_weibull"]
