"""Independent rectangular integrals and direct sector checks for tilted bounds."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr, roots_legendre

from benchmarks.wrapped_angular.enco_censored import bounds, event_box
from benchmarks.wrapped_angular.enco_tilt import (
    Conditional, Sectors, lower_bound, make_sectors, sector_terms, tilted_box,
)
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation, CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION,
    SHAPES, basis, transported_mean,
)


def direct(g, w):
    """Integrate over the two event logs via conditional standard normals."""
    H, mu, lo, hi = g.H, g.mu[0], g.lo, g.hi
    remaining = g.C-g.T.T @ g.T

    def inner(y, x):
        v = np.array([x, y])
        return np.exp(-.5*v @ v + w @ (g.b[0]+g.T.T @ v) + .5*w @ remaining @ w)/(2.*np.pi)

    def outer(x):
        m = mu[1]+H[1, 0]*x
        return quad(inner, (lo[1]-m)/H[1, 1], (hi[1]-m)/H[1, 1], args=(x,),
                    epsabs=1.e-14, epsrel=1.e-11)[0]

    return quad(outer, (lo[0]-mu[0])/H[0, 0], (hi[0]-mu[0])/H[0, 0],
                epsabs=1.e-14, epsrel=1.e-11)[0]


def shifted(g, w):
    """Complete the square analytically, then integrate just the shifted probability."""
    H, lo, hi = g.H, g.lo, g.hi
    mu = g.mu[0]+H @ g.T @ w

    def outer(x):
        m = mu[1]+H[1, 0]*x
        chance = ndtr((hi[1]-m)/H[1, 1])-ndtr((lo[1]-m)/H[1, 1])
        return np.exp(-.5*x*x)*chance/np.sqrt(2.*np.pi)

    mass = quad(outer, (lo[0]-mu[0])/H[0, 0], (hi[0]-mu[0])/H[0, 0],
                epsabs=1.e-14, epsrel=1.e-11)[0]
    return mass*np.exp(w @ g.b[0]+.5*w @ g.C @ w)


@pytest.mark.parametrize("first,last", [(-np.inf, .35), (-.5, .4), (-np.inf, -2.4)])
def test_tilted_identity_and_uniform_lower_bound(first, last):
    m = 3*len(SHAPES)
    g = Conditional(
        (3., 1., 1.), np.zeros(m), np.tile([.6, -.3], (m, 1)), np.array([[.7, -.2], [-.2, .5]]),
        np.array([[.35, .12], [-.2, .4]]), np.tile([.3, -.2], (m, 1)),
        np.array([[.8, 0.], [.45, .65]]), np.array([first, -.4]), np.array([last, .5]))
    c, e = np.array([.8, -1.1]), np.array([.03, .08])
    sectors = Sectors((None,), np.tile(c, (1, 16, 1)), np.tile(e, (1, 16, 1)), np.zeros((1, m)), 1)
    values, norm, _ = sector_terms(g, sectors, skip=False)
    np.testing.assert_allclose(values, values[0, 0], rtol=1.e-13)
    assert np.all(values >= norm)
    for d in (np.zeros(2), e, -e, e*[1., -1.], e*[-1., 1.]):
        true = direct(g, c+d)
        assert true == pytest.approx(shifted(g, c+d), rel=1.e-9, abs=1.e-14)
        assert 0. < np.exp(values[0, 0]) <= true


def test_tilted_box_reproduces_reference_including_extreme_one_sided_readings():
    chol = np.array([[.5, 0.], [.3, .7]])
    mu = np.random.default_rng(4).normal(size=(3, 40, 2))
    lo, hi = np.array([-np.inf, 50.]), np.array([-60., 51.])
    J, z = tilted_box(mu, chol, lo, hi)
    ref = event_box(mu.reshape(-1, 2), chol, lo, hi)
    np.testing.assert_allclose(z.reshape(-1, 2), ref.z, rtol=1.e-12)
    np.testing.assert_allclose(J.ravel(), ref.log_floor, rtol=1.e-12)


@pytest.mark.parametrize("mode", [CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION])
def test_sector_averages_against_independent_geometry_evaluations(mode):
    earth = EarthDomain.wgs84(-49.)
    axis = earth.axis_scale
    continuation = Continuation(mode, 50., (.78,)*16, .65 if mode != CROSSWIND_POLAR else 0.)
    design = (192., 2., 1.)
    sectors = make_sectors(design, continuation, earth, 256, [100., 150.], [.5, 15.])
    x, w = roots_legendre(14)
    for h, sector in enumerate(sectors.regions):
        r = sector.start + (x+1.)*(sector.end-sector.start)/2.
        weights = np.outer(r*w, w).ravel()
        weights /= weights.sum()
        for j in (0, 5, 9, 13):
            a = 2.*np.pi*j/16. + x*sector.half
            xy = np.column_stack(((r[:, None]*np.sin(a)*axis).ravel(), (r[:, None]*np.cos(a)/axis).ravel()))
            exact = weights @ basis(xy, axis, *design, "wrapped", continuation)
            assert np.all(np.abs(exact-sectors.centres[h, j]) <= sectors.errors[h, j])
            labels = np.tile(np.array(SHAPES)[:, 2] == 2.*np.pi*j/16., 3)
            mean = transported_mean(xy, axis, design[0], continuation)[labels] @ weights
            assert labels.any() and np.all(mean + np.log(sector.area*1.e-5) >= sectors.log_kernel[h, labels])
    with pytest.raises(ValueError):
        make_sectors(design, continuation, earth, 256, [100., 300., 200.])


@pytest.mark.parametrize("events", [False, True])
def test_rare_term_shortcut_and_event_denominator(events):
    d = Observations(xy=[[1., 2.], [1., 2.], [4., 2.], [9., 8.]],
                     log_value=[0., .2, -.3, .5], log_sd=[.02, .02, .05, .1],
                     censored=[False, True, True, False], lower_censored=[False, False, True, False],
                     interval_log_upper=[np.nan, np.nan, .5, np.nan], row_ids=np.arange(4))
    if not events:
        d = d.subset(~d.censored)
    domain = EarthDomain.wgs84(31.)
    settings = dict(scales=(48.,), noises=(.55,), geometries=((1., 1.),), archives=((.5, 30., 1.),))
    reference = bounds(d, domain, NORMALIZED_TRANSPORT, **settings)
    for skip in (False, True):
        result, bands = lower_bound(d, domain, NORMALIZED_TRANSPORT, 32, radii=[100., 150., 200.],
                                    angles=[.5, 5., 15.], skip=skip, **settings)
        for key in ("log_event_floor", "log_event_ceiling"):
            assert result[key] == pytest.approx(reference[key], abs=1.e-12)
        assert len(bands) == result["bands"] == 2
        assert result["fixed_floor_km3"] <= result["best_floor_km3"] <= reference["ceiling_km3"]
        if not skip:
            full = result
            assert full["coordinate_terms"] == full["terms"]
        else:
            assert result["coordinate_terms"] < result["terms"]
            for key in ("fixed_log_floor", "best_log_floor", "norm_log_floor"):
                assert result[key] == pytest.approx(full[key], abs=1.e-12)
