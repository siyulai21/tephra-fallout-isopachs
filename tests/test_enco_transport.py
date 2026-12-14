"""Independent algebra checks of the two advection adjustments."""

import numpy as np
import pytest
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import (
    BEARING_INDEX, CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, SCALES,
    SHAPES, TAPERED_ADVECTION, Continuation, transported_mean,
)


@pytest.mark.parametrize("support", [0., .6])
@pytest.mark.parametrize("scale", SCALES)
def test_tapered_advection_formula_and_bounds(support, scale):
    """Compute the proposed exponent in factored form rather than by subtraction."""
    domain = EarthDomain.wgs84(-39.927)
    axis = domain.axis_scale
    radii = np.r_[0., 1.e-5, .5, 3., scale, np.geomspace(1, 1.e4, 19), domain.rho_max]
    theta = np.arange(len(radii)) * np.sqrt(2.)
    east, north = radii * np.sin(theta), radii * np.cos(theta)
    xy = np.column_stack([axis * east, north / axis])
    upwind = tuple(np.linspace(0., 1., 16))
    config = Continuation(TAPERED_ADVECTION, 3., upwind, support)
    actual = transported_mean(xy, axis, scale, config)
    reach, e, bearing = np.asarray(SHAPES).T[:, :, None]
    q = np.hypot(radii, scale)
    rim = np.sqrt(np.maximum(0., 1. - (radii / domain.rho_max)**2))
    d = radii * np.cos(theta - bearing) * rim
    length = reach * (1 - e)
    exponent = -(q - scale) * (1 - e*d/q) / length
    amplification = np.log((length + q) / (length + scale))
    ordinary = np.log(100.) + amplification - 3.*np.log(q/scale) + exponent
    deflection, core = 1 - d/q, scale/q
    common = e / (1-e) * (1-core)
    ordinary -= 3.*np.log1p(np.asarray(upwind)[BEARING_INDEX, None] * common * core * (deflection/2)**3)
    expected = np.concatenate((ordinary, ordinary - 3.*np.log1p(common*deflection*core),
                               ordinary - 3.*np.log1p(common*deflection)))
    np.testing.assert_allclose(actual, expected, atol=3.e-12, rtol=2.e-12)
    upper = np.log(100.) - 2.*np.log(q/scale) - (q-scale)/reach
    assert np.all(actual <= np.tile(upper, (3, 1)) + 2.e-11)
    np.testing.assert_allclose(actual[:, 0], np.log(100.))

    old = Continuation(LOCAL_DIRECTION if support else CROSSWIND_POLAR, 3., upwind, support)
    baseline = transported_mean(xy, axis, scale, old)
    normalized = transported_mean(xy, axis, scale, Continuation(NORMALIZED_TRANSPORT, 3., upwind, support))
    gain = scale * (1. - np.sqrt(1.-e**2)) / length
    np.testing.assert_allclose(normalized, baseline - np.tile(gain, (3, 1)), atol=1.e-12)
    assert np.all(normalized <= np.log(100.) - 2.*np.log(q/scale) + 2.e-11)
