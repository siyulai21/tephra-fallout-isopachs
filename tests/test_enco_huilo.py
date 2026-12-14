"""Independent probability and volume controls for the two-reading audit."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import log_ndtr, logsumexp, roots_legendre

from benchmarks.wrapped_angular import enco_huilo_study as study
from benchmarks.wrapped_angular.enco_envelope import mesh
from benchmarks.wrapped_angular.enco_huilo import (
    annular_log_masses, event_upper, log_moment, mass_range, occupied_counts,
    order_pair, original_transport, pair_brackets,
)
from benchmarks.wrapped_angular.enco_oracle import CORE, LABEL, isotropic_volume
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular import geometry as geo


def standard(rho):
    return np.array([[1., 0.], [rho, np.sqrt(1.-rho*rho)]])


def test_restore_uses_the_saved_prior_and_requires_exact_discrete_order(monkeypatch):
    saved = geo.Continuation(geo.CROSSWIND_POLAR, 1., (.2,)*16)
    coordinate = replace(saved, upwind_variance=(.2+1.e-13,)*16)
    field = SimpleNamespace(axis=1., continuation=saved)
    n = len(saved.log_shape_prior)
    # Smoothly varying masses, each above 10⁻⁵, so all labels must be selected.
    expected = np.column_stack((np.zeros(n, dtype=int), np.arange(n)[::-1]))
    fixture = study.Plan(None, 1., coordinate, [], expected)
    def groups(data, axis, law):
        assert law == saved
        yield SimpleNamespace(mean=np.arange(n)*.001-law.log_shape_prior,
                              gram=None, independent=None, prior=1.)
    monkeypatch.setattr(study, "groups_for", groups)
    algorithm = SimpleNamespace(screen=lambda data, mean, gram, noise: mean)
    monkeypatch.setattr(study, "regional", algorithm)
    current = study.restore(fixture, field)
    assert current.continuation == saved and len(current.groups) == 1
    np.testing.assert_array_equal(current.selected, expected)
    assert study.restore(current, field) is current
    with pytest.raises(AssertionError):
        study.restore(replace(fixture, selected=expected[::-1]), field)
    with pytest.raises(AssertionError):
        study.restore(replace(fixture, continuation=replace(saved, upwind_variance=(.3,)*16)), field)
    with pytest.raises(ValueError):
        study.restore(replace(fixture, axis=1.001), field)


@pytest.mark.parametrize("rho", (-.83, -.3, 0., .2, .92))
def test_exact_orthants_independent_margins_and_nesting(rho):
    lo, hi = np.full(2, -np.inf), np.zeros(2)
    table = pair_brackets(np.zeros((1, 2)), standard(rho), lo, hi)
    expected = .25+np.arcsin(rho)/(2.*np.pi)
    a, b, c, d = np.exp(table[0])
    assert a <= c+1.e-14 and d <= b+1.e-14
    assert c-1.e-14 <= expected <= d+1.e-14
    np.testing.assert_allclose(b-a, 4.*(d-c), atol=1.e-14, rtol=0.)
    if not rho:
        np.testing.assert_allclose(np.exp(table), .25, atol=1.e-14, rtol=0.)


@pytest.mark.parametrize("l,h,b,rho", [(-2., -.1, .5, .6), (1., 3., -1., -.75),
                                        (8., 8.5, -5., .55), (-37., -36.5, 4., -.2)])
def test_conditional_brackets_against_independent_log_integral(l, h, b, rho):
    lower, upper = np.array([-np.inf, l]), np.array([b, h])
    m = np.zeros((1, 2))
    a, z, _, r = order_pair(m, standard(rho), lower, upper)
    np.testing.assert_allclose([a[0], z[0], r[0]], [-h, -l, -rho] if l > 0. else [l, h, rho])
    bounds = pair_brackets(m, standard(rho), lower, upper)[0]

    def log_density(x):
        return -.5*(x*x+np.log(2.*np.pi))+log_ndtr((b-rho*x)/np.sqrt(1.-rho*rho))
    shift = max(log_density(x) for x in np.linspace(l, h, 20))
    v, err = quad(lambda x: np.exp(log_density(x)-shift), l, h, epsabs=1.e-13, epsrel=1.e-13)
    assert err/v < 1.e-11
    exact = np.log(v)+shift
    assert bounds[2]-1.e-10 <= exact <= bounds[3]+1.e-10


def test_duplicate_occupancy_empty_exclusions_and_mass_bounds():
    stage = np.array([[0, 1, 2], [3, 3, 3]])
    assignments = np.array([[1, 1], [1, 0], [1, 0], [1, 2]])
    kept, counts = occupied_counts(stage, assignments, np.array([0., .2, .5, .3]))
    np.testing.assert_array_equal(counts, [[0, 0, 0], [2, 0, 1]])
    np.testing.assert_array_equal(kept, [[0, 1, 2], [3, 2, 3]])
    with pytest.raises(ValueError):
        occupied_counts(stage, np.array([[0, 1]]), np.ones(1))
    np.testing.assert_array_equal(mass_range((-np.inf, -np.inf), (-1., 0.)), [0., 0.])
    np.testing.assert_array_equal(mass_range((-1., 0.), (-np.inf, -np.inf)), [1., 1.])
    np.testing.assert_allclose(mass_range(np.log([.5, 1.]), np.log([1., 2.])), [.2, .5])
    with pytest.raises(ValueError):
        mass_range((-np.inf, -np.inf), (-np.inf, -np.inf))


def test_unconditioned_analytic_disk_and_original_transport_all_branches():
    domain = EarthDomain.wgs84(-39.)
    law = geo.Continuation(geo.CROSSWIND_POLAR, 4.5, tuple(np.linspace(0., 1., 16)))
    grid = mesh(domain, 4.5, 0)
    base = original_transport(grid, CORE, law)
    c = np.ones((len(grid.area), 1))
    log_mass = annular_log_masses(grid, base, c, np.zeros_like(c), np.zeros((1, 1)),
                                 np.eye(1), np.array([LABEL]))
    assert np.log(isotropic_volume(domain.rho_max))+.5 <= logsumexp(log_mass)
    selected = np.arange(len(grid.area)).reshape(-1, grid.count)[:, [0, 6, 15, -1]].ravel()
    for s in geo.SCALES:
        upper = original_transport(grid, s, law)
        for r, theta in ((grid.low, grid.theta-grid.half), (grid.high, grid.theta+grid.half),
                         (.37*grid.low+.63*grid.high, grid.theta+.72*grid.half)):
            xy = np.column_stack((r*np.sin(theta), r*np.cos(theta)))[selected]
            actual = geo.transported_mean(xy, 1., s, law)
            assert actual.shape[0] == 882
            assert np.max(actual.T-upper[selected]) <= 1.e-8
    with pytest.raises(ValueError):
        annular_log_masses(grid, base, c, np.zeros_like(c), np.zeros((1, 1)),
                           np.eye(1)*1.2, np.array([LABEL]))


def conditional_direct(ell, h, scales, beta, C, mu, H, T, w, n):
    """Integrate the coefficient expectation given two readings by positive product quadrature."""
    roots, weight = roots_legendre(n)
    center = np.where(np.isfinite(ell), ell, mu-10.*scales)
    half = .5*(h-center)
    points = np.column_stack([a.ravel() for a in np.meshgrid(roots, roots)])
    y = center+half*(1.+points)
    z = np.linalg.solve(H, (y-mu).T).T
    density = -.5*np.sum(z*z, axis=1)-np.log(2.*np.pi*np.linalg.det(H))
    terms = density+(beta+z@T)@w+.5*w@(C-T.T@T)@w
    return logsumexp(terms+np.log(np.outer(weight, weight).ravel()*np.prod(half)))


@pytest.mark.parametrize("interval", [False, True])
def test_exact_exponential_tilt_and_enclosures(interval):
    T = np.array([[.18, .36, -.12], [-.27, .15, .04]])
    C = T.T@T+np.diag([.30, .15, .22])
    H = np.array([[.8, 0.], [-.43, .52]])
    scales = np.linalg.norm(H, axis=1)
    mu = np.array([.5, -.27])
    lo, hi = np.array([-np.inf, -.7 if interval else -np.inf]), np.array([.8, .2])
    beta = np.array([1., -.3, .7])
    center, delta = np.array([.25, .15, -.42]), np.array([.22, .12, .19])
    upper = event_upper(center[None], delta[None], mu[None], H, H@T, lo, hi).item()
    bound = upper+log_moment(center[None], delta[None], beta[None], C).item()
    vectors = np.vstack((np.zeros(3), np.asarray(list(np.ndindex(2, 2, 2)))*2.-1.))
    for u in vectors:
        w = center+delta*u
        q = [conditional_direct(lo, hi, scales, beta, C, mu, H, T, w, n) for n in (36, 64)]
        np.testing.assert_allclose(*q, atol=1.e-9, rtol=0.)
        exact = q[1]-beta@w-.5*w@C@w
        joint = pair_brackets((mu+H@T@w)[None], H, lo, hi)[0]
        assert joint[2]-1.e-10 <= exact <= joint[3]+1.e-10
        assert exact <= upper+1.e-10 and q[1] <= bound+1.e-10
