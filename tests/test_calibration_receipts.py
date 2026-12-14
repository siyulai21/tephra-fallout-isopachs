"""Verify the effective mode from all 96 geometries without reading any prospective fits."""

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_design import LATITUDE, MODES, cases
from benchmarks.wrapped_angular.calibration_receipts import effective_transport
from benchmarks.wrapped_angular.calibration_replay import inputs
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import directional_support


def test_directional_fallback_matches_archived_svd_on_every_layout():
    designs = [(0., obs.xy) for _, obs in inputs()]
    designs += [(LATITUDE, data.xy) for _, _, _, _, data in cases()]
    assert len(designs) == 12 + 84
    for latitude, xy in designs:
        scale = EarthDomain.wgs84(latitude).axis_scale
        support = directional_support(xy*[1./scale, scale])
        expected = MODES[0] if support else "crosswind-polar"
        assert effective_transport(MODES[0], xy, latitude) == expected
        for mode in MODES[1:]:
            assert effective_transport(mode, xy, latitude) == mode


def test_repeated_sites_and_boundary_do_not_create_directional_support():
    theta = np.arange(24) * 2*np.pi/24.
    axis = EarthDomain.wgs84(0.).axis_scale
    xy = 4.*np.column_stack((np.sin(theta), np.cos(theta))) * [axis, 1./axis]
    assert effective_transport(MODES[0], xy, 0.) == MODES[0]
    assert effective_transport(MODES[0], np.repeat(xy[:3], 12, axis=0), 0.) == "crosswind-polar"
    assert effective_transport(MODES[0], 4.*xy, 0.) == "crosswind-polar"
    # At a regular 24-site ring the two eigenvalues both equal
    # 12 (1-r²/144)² r²/(r²+9). Find a radius giving 2 in each.
    from scipy.optimize import brentq
    radius = brentq(lambda r: 12.*(1.-r**2/144.)**2*r**2/(r**2+9.)-2., .1, 4.)
    with pytest.raises(ValueError, match="fallback boundary"):
        effective_transport(MODES[0], radius*xy/4., 0.)
