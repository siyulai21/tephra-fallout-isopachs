"""Independent checks of moment orders, interval events and strict Gaussian tails."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.special import log_ndtr, logsumexp, roots_legendre

from benchmarks.wrapped_angular.enco_censored import event_box, interior_width
from benchmarks.wrapped_angular.enco_envelope import envelope, log_ceiling, posterior_bounds
from benchmarks.wrapped_angular.enco_moments import (
    ORDERS, Sectors, log_gaussian_tail, log_norms, log_upper_terms, lower_bounds, sector_log_tails,
    thresholds, upper_bounds,
)
from benchmarks.wrapped_angular.enco_oracle import CORE, LABEL, controls, isotropic_volume
from benchmarks.wrapped_angular.enco_tilt import Conditional, tilted_box
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    NORMALIZED_TRANSPORT, TAPERED_ADVECTION, Continuation, transported_mean,
)


def example():
    return Conditional(
        (12., 1., 1.), np.zeros(3), np.array([[.4, .7], [-3., 1.], [2., -1.]]), np.eye(2)*.9,
        np.array([[.12, .32], [-.42, .15]]), np.array([[.1, -.4], [1., .2], [1.5, -.25]]),
        np.array([[.45, 0.], [-.52, .33]]), np.array([-.4, -.8]), np.array([.6, -.1]))


def test_strict_tie_with_a_possible_atom_and_rare_gaussian_tail():
    values = log_gaussian_tail([0., 0., 1., -1., 1., -1., -100.],
                               [0., 2., 0., 0., .2, .3, .25],
                               [1., 2., 0., 1., .5, 2., .9])
    np.testing.assert_allclose(values, [-np.inf, np.log(.5), 0., -np.inf, log_ndtr(2.),
                                        log_ndtr(-1./.3), log_ndtr(-400.)])
    with pytest.raises(ValueError):
        log_gaussian_tail(0., .5, .4)


def test_inward_rounding_of_decimal_bounds_only_when_guard_fails():
    centre = np.array([-.39939735387976305, .39939735387976305, .0])
    width = np.array([.5987947077595261, .5987947077595261, .5])
    lo, hi = np.array([-.8, .1, -1.]), np.array([-.1, .8, 1.])
    assert centre[0]+width[0]/2. > hi[0] and centre[1]-width[1]/2. < lo[1]
    safe = interior_width(centre, width, lo, hi)
    np.testing.assert_array_equal(safe, np.r_[np.nextafter(width[:2], 0.), width[2]])
    assert (centre-safe/2. >= lo).all() and (centre+safe/2. <= hi).all()
    with pytest.raises(ArithmeticError):
        interior_width(lo, width, lo, hi)
    g = example()
    box = event_box(g.mu, g.H, g.lo, g.hi)
    j, _ = tilted_box(g.mu[None], g.H, g.lo, g.hi)
    np.testing.assert_allclose(j[0], box.log_floor, atol=1.e-12, rtol=0.)


def test_order_by_order_identity_against_rescaled_first_moment_formula():
    rng = np.random.default_rng(247)
    p = posterior_bounds(example())
    c, d = rng.normal(size=(15, 2)), rng.uniform(0., .1, (15, 2))
    kernel = rng.normal(size=(15, 3))
    kernel[2, :] = -1200.
    log_area = rng.normal(size=(15, 1))
    actual = log_norms(log_area+kernel, c, d, p)
    for row, order in zip(actual, ORDERS, strict=True):
        expected = logsumexp(log_area+kernel+log_ceiling(order*c, order*d, p)/order, axis=0)
        np.testing.assert_allclose(row, expected, atol=1.e-12, rtol=0.)
    with pytest.raises(ValueError):
        log_norms(log_area+kernel, c, d, p, orders=[.9])
    with pytest.raises(ValueError):
        log_norms(log_area+kernel, c, d, replace(p, covariance=np.diag([1.01, .4])))
    with pytest.raises(ValueError):
        log_norms(log_area+kernel, c, d, replace(p, covariance=np.diag([-.01, .4])))


def test_component_clipping_and_different_optimal_orders():
    # A highly concentrated component benefits from a high order. A second
    # component has broad lognormal uncertainty and prefers the first moment.
    loga = np.log([.99, .01])
    q = np.asarray(ORDERS)
    norms = np.column_stack((np.zeros(len(q)), .5*2.*q))
    raw, clipped, best = log_upper_terms(loga, np.zeros(2), norms, [2., 4.])
    assert (best <= clipped.min(axis=0)).all()
    assert best[1] < clipped[:, 1].min()
    assert (clipped <= raw).all()
    assert np.exp(clipped[0, 0]) == pytest.approx(.99/2.+.01)
    assert np.exp(best[1]) == pytest.approx(.99/4.**8+.01*np.e/4.)
    with pytest.raises(ValueError):
        log_upper_terms(loga, np.zeros(2), norms, [0.])


def test_interval_sector_floor_holds_over_perturbed_bases_and_joint_readings():
    g = example()
    p = posterior_bounds(g)
    c = np.array([[[.4, -.25], [.1, .7]], [[-.5, -.25], [.35, -.7]]])
    d = np.full_like(c, .012)
    regions = Sectors(c, d, np.array([[.4, .7, 2.], [.2, -.6, 1.]]), np.array([1, 0, 1]), 1)
    levels = np.array([.5, 1.5, 8.])
    floor = sector_log_tails(regions, p, levels)
    for reading in (g.lo, g.hi, np.array([g.lo[0], g.hi[1]]), .5*(g.lo+g.hi)):
        beta = g.b + np.linalg.solve(g.H, (reading-g.mu).T).T @ g.T
        for signs in ((1., 1.), (-1., -1.), (-1., 1.), (1., -1.)):
            w = (c+d*signs)[:, regions.axes]
            margin = regions.log_base + np.einsum("kij,ij->ki", w, beta)
            sd = np.sqrt(np.sum((w @ (g.C-g.T.T @ g.T))*w, axis=-1))
            direct = log_ndtr((margin[:, :, None]-np.log(levels))/sd[:, :, None])
            assert (floor[0] <= direct[0]+1.e-11).all()
            assert (floor[1] <= direct.max(axis=0)+1.e-11).all()


def rectangle_control(g, w, levels, order):
    """Integrate in the original reading coordinates using a Schur complement."""
    nodes, masses = np.polynomial.legendre.leggauss(order)
    pairs = np.array(list(product(nodes, repeat=2)))
    half = .5*(g.hi-g.lo)
    readings = .5*(g.hi+g.lo) + half*pairs
    cov = g.H @ g.H.T
    cross = g.H @ g.T
    precision = np.linalg.inv(cov)
    gain = precision @ cross
    conditional = g.C - cross.T @ gain
    sd = np.sqrt(w @ conditional @ w)
    log_area = np.log(np.outer(masses, masses).ravel()) + np.log(half).sum()
    log_area -= np.log(2.*np.pi) + .5*np.log(np.linalg.det(cov))
    mass, tail, joint = [], [], []
    for mu, b in zip(g.mu, g.b, strict=True):
        x = readings-mu
        d = log_area - .5*((x @ precision)*x).sum(axis=1)
        mean = b @ w + x @ (gain @ w)
        mass.append(logsumexp(d))
        tail.append([logsumexp(d+log_ndtr((mean-np.log(t))/sd)) for t in levels])
        joint.append([logsumexp(d+q*mean)+.5*(q*sd)**2 for q in ORDERS])
    return np.array(mass), np.array(tail), np.array(joint)


def test_joint_moment_and_tail_bounds_against_bivariate_reading_integrals():
    """Regression from the independent review of the correlated interval example."""
    g = example()
    p = posterior_bounds(g)
    c = np.array([[.4, -.25]])
    d = np.full_like(c, .012)
    levels = np.array([.5, 1.5, 8.])
    sectors = Sectors(c[None], d[None], np.zeros((1, 3)), np.zeros(3, int), 1)
    lower = sector_log_tails(sectors, p, levels)[0]+p.lower[:, None]
    upper = log_norms(np.zeros((1, 3)), c, d, p).T*ORDERS
    for signs in product((-1., 0., 1.), repeat=2):
        w = c[0]+d[0]*signs
        reference = rectangle_control(g, w, levels, 64)
        other = rectangle_control(g, w, levels, 32)
        for x, y in zip(reference, other, strict=True):
            np.testing.assert_allclose(x, y, atol=1.e-11, rtol=0.)
        mass, tail, joint = reference
        assert (p.lower <= mass).all() and (mass <= p.upper).all()
        assert (lower <= tail).all() and (joint <= upper).all()


@pytest.mark.parametrize("mode", [NORMALIZED_TRANSPORT, TAPERED_ADVECTION])
def test_analytic_oracle_against_actual_transport_and_interval_gaussian_moments(mode):
    domain = EarthDomain.wgs84(-39.)
    x, w = roots_legendre(32)
    edges = [0., 3., 12., 60., 300., 1200., 5000., domain.rho_max]
    total = 0.
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        r = .5*(a+b)+.5*(b-a)*x
        xy = np.column_stack((r*domain.axis_scale, np.zeros_like(r)))
        logs = transported_mean(xy, domain.axis_scale, CORE, Continuation(mode, 0., (0.,)*16))[LABEL]
        total += np.pi*(b-a)*1.e-5*np.dot(w, r*np.exp(logs))
    assert total == pytest.approx(isotropic_volume(domain.rho_max), rel=1.e-13)
    for bounded in (False, True):
        tails, moments = controls(mode, bounded)
        assert len(tails) == 12 and len(moments) == 14
        for row in tails:
            assert row["log_lower"] <= row["log_oracle"] <= row["log_upper"]
            if not bounded and row["threshold_km3"] == 100.:
                assert row["log_oracle"] == pytest.approx(np.log(.5))


@pytest.mark.parametrize("bounded", [True, False])
def test_complete_reduced_mixture_with_coincident_measurements(bounded):
    data = Observations(
        xy=[[2., 3.], [2., 3.], [-1., 3.], [-5., 2.]], row_ids=np.arange(4),
        log_value=[.6, .15, .3, -.6], log_sd=[.08, .1, 0., .2],
        censored=[False, True, False, False], lower_censored=[False, True, False, False],
        interval_log_upper=[np.nan, .4, np.nan, np.nan], reported_minimum=[False, False, True, False])
    if not bounded:
        data = data.subset(~data.censored)
    domain = EarthDomain.wgs84(-30.)
    mode = NORMALIZED_TRANSPORT
    settings = dict(scales=(12.,), noises=(.55,), geometries=((1., 1.),), archives=((.5, 30., 1.),))
    a, lower = lower_bounds(data, domain, mode, cells=12, **settings)
    b, raw, clipped, best = upper_bounds(data, domain, mode, 0, **settings)
    old, _ = envelope(data, domain, mode, 0, **settings)
    assert a["components"] == b["components"] == old["components"]
    np.testing.assert_allclose(raw[0]+np.log(thresholds(domain)), np.log(old["upper_km3"]), atol=1.e-10)
    assert (lower <= best+1.e-10).all() and (best <= clipped+1.e-10).all()
