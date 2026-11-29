"""Compatibility path for the published thickness–area experiment."""
from src.empirical_isopach.thickness_area.area_laws import (
    FAMILIES, SCREENS, Law, exponential_integral, fit_law, fitting_points,
    line_at, normalized_power, supported_band, volume_curve,
)

__all__ = ["FAMILIES", "SCREENS", "Law", "exponential_integral", "fit_law", "fitting_points",
           "line_at", "normalized_power", "supported_band", "volume_curve"]
