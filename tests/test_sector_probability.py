"""Independent product quadrature and limiting checks on the continuum bounds."""
from math import log

import numpy as np
import pytest
from scipy.special import ndtr, roots_legendre

from benchmarks.wrapped_angular.sector_probability import (
    ANGLES, Sector, best_bounds, mean_basis, mean_transport_floor, sector_bounds, tail_floor,
)
from src.empirical_isopach.models.wrapped_angular.field import Coefficients, RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import (
    SHAPES, CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION,
    Continuation, basis, transported_mean,
)


def integration_points(sector, bearing, axis):
    lr, wr = roots_legendre(36)
    lt, wt = roots_legendre(24)
    r = sector.start + (lr + 1) * (sector.end - sector.start) / 2.
    angles = bearing + lt * sector.half
    weights = np.outer(wr * r, wt) * (sector.end - sector.start) * sector.half / 2.
    xy = np.column_stack([(r[:, None] * np.sin(angles)*axis).ravel(),
                          (r[:, None] * np.cos(angles)/axis).ravel()])
    assert weights.sum() == pytest.approx(sector.area, rel=1.e-13)
    return xy, weights.ravel()/sector.area


@pytest.mark.parametrize("mode,support,design,sector", [
    (CROSSWIND_POLAR, 0., (192., 2., 2.), Sector(400., 1000., 9.)),
    (LOCAL_DIRECTION, .99, (48., 1., 1.), Sector(4., 15., 35.)),
    (NORMALIZED_TRANSPORT, 0., (3., .3, 1.), Sector(50., 200., .2)),
    (TAPERED_ADVECTION, .5, (192., .9, 2.), Sector(11700., 12700., 85.)),
])
def test_sector_encloses_independent_area_means(mode, support, design, sector):
    continuation = Continuation(mode, 1., tuple(np.arange(16)/15.), support)
    k, axis = 11, 1.001
    xy, weights = integration_points(sector, ANGLES[k], axis)
    design_rows = basis(xy, axis, *design, "wrapped", continuation)
    actual = weights @ design_rows
    centre, error = mean_basis(sector, design, support, 1024)
    assert np.all(np.abs(actual - centre[k]) <= error[k] + 2.e-11)
    means = transported_mean(xy, axis, design[0], continuation) @ weights
    floor = mean_transport_floor(sector, design[0], 1024, mode)
    relevant = np.tile(np.array(SHAPES)[:, 2] == ANGLES[k], 3)
    assert np.all(floor[relevant] <= means[relevant])
    # Compare to the Gaussian law for the numerically integrated sector log.
    shapes = np.flatnonzero(relevant)[[2, 10, 24, 34]]
    rng = np.random.default_rng(120209)
    dim = len(actual)
    z = rng.normal(size=(dim, dim)) / np.sqrt(4.*dim)
    cov = z @ z.T + .04*np.eye(dim)
    beta = rng.normal(size=(len(shapes), dim))
    group = Coefficients(design, np.arange(len(shapes)), shapes, beta, cov)
    regional = RegionalField(axis, np.full(len(shapes), 1./len(shapes)), [group], "wrapped", continuation)
    mu = means[shapes] + beta @ actual + log(1.e-5 * sector.area)
    sd = np.sqrt(actual @ cov @ actual)
    thresholds = np.exp(np.clip(mu, -350, 350))
    bound = sector_bounds(regional, sector, thresholds, 1024)
    comparison = ndtr((mu[:, None] - np.log(thresholds))/sd)
    assert np.all(bound <= comparison + 2.e-12)
    mixed = best_bounds(regional, thresholds, 1024, [(sector.start, sector.end, sector.half_degrees)]*2)[0]
    np.testing.assert_allclose(mixed, bound.mean(axis=0))


def test_gaussian_tail_uses_opposite_extremes_for_opposite_margins():
    diff = np.array([-3., -1., 1., 3., 0.])
    prob = tail_floor(diff, np.array([0., .5, .5, 1., 0.]), np.array([3., 3., 2., 2., 0.]))
    np.testing.assert_allclose(prob, [0., ndtr(-2.), ndtr(.5), ndtr(1.5), 0.])
    for args in [(0, 2, 30), (1, 2, 90), (1, 1, 10), (50, 13000, 10)]:
        with pytest.raises(ValueError):
            Sector(*args)


def test_subdivision_tightens_the_variance_and_transport_enclosures():
    sector = Sector(300., 1200., 10.)
    args = (sector, (48., 2., 1.), .54)
    c1, e1 = mean_basis(*args, 16)
    c2, e2 = mean_basis(*args, 64)
    assert np.all(c1 - e1 <= c2 - e2 + 1.e-13)
    assert np.all(c1 + e1 >= c2 + e2 - 1.e-13)
    t1 = mean_transport_floor(sector, 48., 16)
    t2 = mean_transport_floor(sector, 48., 64)
    assert np.min(t2 - t1) > 0.
