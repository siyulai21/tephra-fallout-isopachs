"""Exact controls for sums over a common Gaussian field on disjoint areas."""

import numpy as np
import pytest
from scipy.special import log_ndtr, logsumexp, ndtr

from benchmarks.wrapped_angular.enco_sector import Cells, combine, floors, normalized, search, simplex


def sample(m, u):
    m = np.atleast_2d(np.asarray(m, dtype=float))
    u = np.asarray(u, dtype=float).reshape(*m.shape, -1)
    return Cells(m, u, np.zeros_like(u))


@pytest.mark.parametrize("s", [.1, 1., 6.])
def test_lognormal_with_unequal_cell_areas_and_same_loading(s):
    m = np.array([-.3, .6, 2., -999.])
    levels = np.exp(np.arange(-2., 10.))
    joined = floors(sample(m, np.full(len(m), s)), levels)
    exact = log_ndtr((logsumexp(m)-np.log(levels))/s)
    np.testing.assert_allclose(joined.log_probability[0], exact, rtol=1.e-12, atol=1.e-12)
    split = np.r_[m[:-1], m[-1], m[0]+np.log(.25)]
    split[0] += np.log(.75)
    other = floors(sample(split, np.full(len(split), s)), levels)
    np.testing.assert_allclose(other.log_probability, joined.log_probability, rtol=1.e-12, atol=1.e-12)
    assert np.isfinite(joined.mean).all()


def test_degenerate_tie_and_duplicate_area_counterexample():
    t = [0.5, 1., 1.5, 2., 2.1]
    x = floors(sample([0.], [0.]), t)
    np.testing.assert_array_equal(np.exp(x.log_probability), [[1, 0, 0, 0, 0]])
    twice = floors(sample([0., 0.], [0., 0.]), t)
    np.testing.assert_array_equal(np.exp(twice.log_probability), [[1, 1, 1, 0, 0]])
    # V=1 for one physical cell. Calling it two disjoint cells would wrongly
    # infer a certain exceedance at 1.5.
    assert x.log_probability[0, 2] < twice.log_probability[0, 2]


def test_cancellation_in_a_two_sided_tail():
    z = np.array([.125, 1., 2., 4., 8.])
    t = np.r_[1., 2., 2.*np.cosh(z)]
    x = sample([0., 0.], [1., -1.])
    m, v, lo, hi = combine(x, np.full((1, 2), .5))
    np.testing.assert_allclose(m, np.log(2.))
    assert lo == hi == 0. and (v == 0.).all()
    lower = np.exp(floors(x, t).log_probability[0])
    exact = np.r_[1., 1., 2.*ndtr(-z)]
    assert np.all(lower <= exact+1.e-14)
    assert lower[0] == 1.
    # At the minimum T=2 the exact tail is one. A tangent captures
    # nearly one half, reached in the limit from either direction.
    np.testing.assert_allclose(lower[1:], exact[1:]/2., rtol=2.e-4)
    reflection = floors(sample([0., 0.], [-1., 1.]), t)
    np.testing.assert_allclose(np.exp(reflection.log_probability[0]), lower, atol=1.e-14)


def test_sublevel_search_uses_convexity_in_the_presence_of_both_signs():
    m = np.array([[1., -3.]])
    slope = np.array([[-3., 2.]])
    t = 1.45
    p, slack, tail = search(m, slope, t, np.array([False]))
    assert 0. < slack[0] < .001
    assert p[0, 1] > .99
    witness = sample(m, slope)
    a, _, lo, _ = combine(witness, p)
    assert a < t and log_ndtr((a-t)/lo) >= tail
    # The certificate for nonpositive projection itself forces positive margin.
    m = np.array([[5., 2.]])
    for alpha in (np.array([[-.5, -.3]]), np.zeros((1, 2))):
        z = 3.
        p = simplex(m+z*alpha)
        assert logsumexp(m+z*alpha) > t and np.sum(p*alpha) <= 0.
        a, _, lo, hi = combine(sample(m, [0., 0.]), p)
        assert lo == hi == 0. and a > t


def test_multivariate_basis_uncertainty_encloses_every_signed_perturbation():
    c = np.array([[.5, .1], [-.3, .8], [.3, -.5]])
    d = np.array([[.04, .015], [.02, .04], [.01, .06]])
    b = np.array([.9, -.7])
    covariance = np.array([[.75, -.25], [-.25, .6]])
    assert np.linalg.eigvalsh(covariance)[-1] < 1.
    L = np.linalg.cholesky(covariance)
    mean = c @ b-d @ np.abs(b)
    sample_box = Cells(mean[None], (c @ L)[None], d[None])
    p = simplex(np.array([[.4, .15, .45]]))
    a, u, low, high = combine(sample_box, p)
    h = normalized(u)[0]
    assert np.isclose(np.linalg.norm(h), 1.)
    alpha = c @ L @ h-np.linalg.norm(d, axis=1)
    for j in range(2**6):
        signs = np.array([1. if j & (1 << k) else -1. for k in range(6)]).reshape(c.shape)
        w = c+signs*d
        assert np.all(alpha <= w @ L @ h+1.e-14)
        exact_radius = np.sqrt((p @ w) @ covariance @ (p @ w).T).item()
        assert low <= exact_radius <= high
        assert a <= np.sum(p*(w @ b-np.log(p)))+1.e-14
    x = floors(sample_box, np.array([.3, 1., 3., 12.]))
    assert (x.checks > 0).all()
    assert np.all(np.diff(x.log_probability) <= 0.)


def test_vectorized_candidate_search_matches_independent_rows():
    m = np.array([[.1, 3.], [.2, -2.], [-7., -6.], [0., 0.]])
    u = np.array([[.25, -.15], [-1., .5], [0., 0.], [1., -.6]])
    t = [.5, 2., 8.]
    many = floors(sample(m, u), t)
    for j in range(len(m)):
        single = floors(sample(m[j], u[j]), t)
        np.testing.assert_allclose(single.log_probability[0], many.log_probability[j])


def test_rejects_nonfinite_inputs_negative_radii_and_bad_weights():
    c = np.ones((1, 2, 3))
    with pytest.raises(ValueError):
        Cells(np.zeros((1, 2)), c, -c)
    with pytest.raises(ValueError):
        Cells(np.ones((1, 2), dtype=int), c, c)
    with pytest.raises(ValueError):
        simplex([[1., np.nan]])
    x = sample([1., 2.], [1., 2.])
    with pytest.raises(ValueError):
        combine(x, np.array([[-.1, 1.1]]))
    with pytest.raises(ValueError):
        floors(x, [1., 1.])
    with pytest.raises(ValueError):
        search(x.mean, x.mean, .2, np.array([True]))
