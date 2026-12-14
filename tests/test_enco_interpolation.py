"""Local tests for signed interpolation and positive geographic weights."""

import numpy as np
import pytest
from scipy.special import logsumexp, roots_legendre

from benchmarks.wrapped_angular.enco_censored import CANDIDATES
from benchmarks.wrapped_angular.enco_envelope import mesh
from benchmarks.wrapped_angular.enco_interpolation import (
    corners, fraction_steps, incident, refinement, vertex_subset, vertices, weights,
)
from benchmarks.wrapped_angular.enco_interpolation_check import DOMAIN, direct_basis, synthetic
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation


def test_angular_seam_and_radial_extremes():
    cells = np.array([[3., -1., 2., 5.], [4., 7., -2., 8.]])
    np.testing.assert_array_equal(incident(cells, np.maximum),
                                  [[5., 3., 2., 5.], [8., 7., 7., 8.], [8., 7., 7., 8.]])
    np.testing.assert_array_equal(incident(cells, np.minimum),
                                  [[3., -1., -1., 2.], [3., -1., -2., -2.], [4., 4., -2., -2.]])
    with pytest.raises(ValueError):
        fraction_steps(0)


@pytest.mark.parametrize("a,b", [(0., 4.), (3.72, 4.5), (12288., DOMAIN.rho_max)])
def test_exact_annular_coefficients_and_asymmetric_corner_sums(a, b):
    n, steps = 5, 4
    sub, lam = refinement(a, b, n, steps)
    # Independent 3×3 integration on each strip and parent sector.
    u, w = roots_legendre(3)
    mass = np.exp(-.5*(np.arange(len(sub.area)) % 6.))
    x = (sub.low[:, None]+(sub.high-sub.low)[:, None]*(u+1.)/2.-a)/(b-a)
    r = (a+(b-a)*x)
    y = (np.arange(len(sub.area)) % steps)[:, None]/steps+(u+1.)/(2.*steps)
    total = np.zeros((2, n))
    indices = np.arange(len(sub.area))//steps % n
    for i in (0, 1):
        for j in (0, 1):
            wr = np.sum(r*(x if i else 1.-x)*w, axis=1)*(sub.high-sub.low)/2.
            wt = np.sum((y if j else 1.-y)*w, axis=1)*sub.half
            amount = wr*wt
            reference = np.tile(lam[i*2+j].reshape(steps, 1, steps), (1, n, 1)).ravel()
            np.testing.assert_allclose(amount/sub.area, reference, atol=1.e-13, rtol=0.)
            np.add.at(total[i], (indices+j) % n, mass*amount)
    x, y = corners(np.log(mass*sub.area)[:, None], n, steps, lam)
    np.testing.assert_allclose(np.exp(np.hstack((x, y))).T, total, rtol=1.e-12)


def test_tiny_subcell_mass_is_rounded_up():
    grid, lam = refinement(0., 3., 4, 2)
    a = np.full((len(grid.area), 2), -5000.)
    a[::2, 0] = -300.
    b, t = corners(a, 4, 2, lam)
    np.testing.assert_allclose(logsumexp(np.vstack((b, t)), axis=0), logsumexp(a, axis=0), atol=1.e-10)
    assert np.isfinite(b).all() and np.isfinite(t).all()


@pytest.mark.parametrize("support", [0., 1.])
def test_explicit_interior_values_at_boundary_and_over_seam(support):
    grid = mesh(DOMAIN, 5.6, 0)
    law = Continuation(CANDIDATES[0], 5.6, (.3,)*16, support)
    n = len(grid.edges)-1
    locations = np.arange(n), np.full(n, grid.count-1), np.linspace(0., 1., n), np.linspace(.9, .1, n)
    for design in ((3., 1., 2.), (192., 2., 1.)):
        a = vertices(grid, design, law, 8)
        b = vertices(grid, design, law, 16)
        assert vertex_subset(a, b) <= 1.e-8
        for s in (a, b):
            count, error, excess = direct_basis(grid, design, law, s, locations)
            assert count == n and error > 0. and excess < 1.e-8
            np.testing.assert_array_equal(s[0][:, 0], 4.)
            np.testing.assert_array_equal(s[1][:, 0], 0.)
    corrupted = tuple(x.copy() for x in b)
    corrupted[1][4, 5] = 100.
    with pytest.raises(ArithmeticError):
        vertex_subset(a, corrupted)
    with pytest.raises(ValueError):
        weights(grid, 3., law, 3, check_nested=True)


def test_manufactured_joint_controls_cover_all_functionals():
    rows = list(synthetic())
    assert len(rows) == 144
    assert {x["covariance"] for x in rows} == {"singular", "positive", "deterministic"}
    assert all(x["log_direct"] <= x["log_upper"]+1.e-8 for x in rows)
    assert {x["perturbed"] for x in rows} == {0, 1}
